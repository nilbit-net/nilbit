//! Box-to-crop interface for the ALPR pipeline: candidate extraction from the
//! zoomer's per-token predictions, NMS / weighted box fusion, multi-candidate
//! refinement + OCR, and the selection rules compared in the v3.1 sweep.
//!
//! Pure Rust inference only; no model weights are changed.

use super::infer::{
    fit_features, head_forward, is_ocr_v4, ocr_strip_dims, padded_crop, run_ocr_scored, run_refine,
    trunk,
};
use super::{
    BBox, Image, OCR_TOKENS, OCR_V4_FRAMES, Quad, ZOOM_H, ZOOM_W, order_quad, quad_from_bbox,
    quad_iou, rectify_plate, zoom_features_at,
};
use crate::html_extract::CsrBundle;

/// One zoomer token decoded into a normalized plate box + confidence.
#[derive(Clone, Copy, Debug)]
pub struct Cand {
    pub bbox: [f32; 4],
    pub conf: f32,
}

/// Normalize a candidate box: clamp the centre, force positive width/height.
pub fn norm_box(c: &Cand) -> [f32; 4] {
    [
        c.bbox[0].clamp(0.0, 1.0),
        c.bbox[1].clamp(0.0, 1.0),
        c.bbox[2].abs().clamp(0.01, 1.0),
        c.bbox[3].abs().clamp(0.01, 1.0),
    ]
}

fn iou_norm(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let (ax0, ay0, ax1, ay1) = (
        a[0] - a[2] * 0.5,
        a[1] - a[3] * 0.5,
        a[0] + a[2] * 0.5,
        a[1] + a[3] * 0.5,
    );
    let (bx0, by0, bx1, by1) = (
        b[0] - b[2] * 0.5,
        b[1] - b[3] * 0.5,
        b[0] + b[2] * 0.5,
        b[1] + b[3] * 0.5,
    );
    let ix0 = ax0.max(bx0);
    let iy0 = ay0.max(by0);
    let ix1 = ax1.min(bx1);
    let iy1 = ay1.min(by1);
    let inter = (ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0);
    let union = a[2] * a[3] + b[2] * b[3] - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

/// All per-token zoomer predictions, row-major over the token grid.
pub fn zoom_candidates(bundle: &CsrBundle, image: &Image) -> Vec<Cand> {
    let tokens = bundle
        .tensor("tokens")
        .map(|v| v[0] as usize)
        .unwrap_or(super::ZOOM_TOKENS);
    let gw = bundle
        .tensor("grid_w")
        .map(|v| v[0] as usize)
        .unwrap_or(super::grid_width(1));
    let gh = (tokens / gw).max(1);
    let view = image.resize(ZOOM_W, ZOOM_H);
    let patch = if tokens <= 300 { 8 } else { 4 };
    let feats = fit_features(&zoom_features_at(&view, patch), tokens, bundle.feature_dim);
    let nf = trunk(bundle, tokens, &feats);
    let z = head_forward(bundle, &nf, tokens);
    (0..tokens)
        .map(|k| {
            let gx = k % gw;
            let gy = k / gw;
            let ccx = (gx as f32 + 0.5) / gw as f32;
            let ccy = (gy as f32 + 0.5) / gh as f32;
            Cand {
                bbox: [
                    z[k * 5] + ccx,
                    z[k * 5 + 1] + ccy,
                    z[k * 5 + 2],
                    z[k * 5 + 3],
                ],
                conf: 1.0 / (1.0 + (-z[k * 5 + 4]).exp()),
            }
        })
        .collect()
}

/// Greedy non-maximum suppression by confidence.
pub fn nms(cands: &[Cand], iou_thr: f32, k: usize) -> Vec<Cand> {
    let mut pool = cands.to_vec();
    pool.sort_by(|a, b| b.conf.total_cmp(&a.conf));
    let mut keep: Vec<Cand> = Vec::new();
    for c in pool {
        if keep.len() >= k {
            break;
        }
        let nb = norm_box(&c);
        if keep.iter().all(|q| iou_norm(&norm_box(q), &nb) < iou_thr) {
            keep.push(c);
        }
    }
    keep
}

/// Weighted boxes fusion: merge overlapping boxes, weighted by confidence.
pub fn wbf(cands: &[Cand], iou_thr: f32, conf_thr: f32, k: usize) -> Vec<Cand> {
    let mut pool: Vec<Cand> = cands
        .iter()
        .filter(|c| c.conf >= conf_thr)
        .cloned()
        .collect();
    pool.sort_by(|a, b| b.conf.total_cmp(&a.conf));
    let mut fused: Vec<(Cand, f32)> = Vec::new();
    for c in pool {
        let nb = norm_box(&c);
        if let Some((f, wsum)) = fused
            .iter_mut()
            .find(|(f, _)| iou_norm(&norm_box(f), &nb) >= iou_thr)
        {
            let w = c.conf.max(1e-6);
            let tot = *wsum + w;
            for j in 0..4 {
                f.bbox[j] = (f.bbox[j] * *wsum + nb[j] * w) / tot;
            }
            f.conf = f.conf.max(c.conf);
            *wsum = tot;
        } else {
            fused.push((
                Cand {
                    bbox: nb,
                    conf: c.conf,
                },
                c.conf.max(1e-6),
            ));
        }
    }
    fused.sort_by(|a, b| b.0.conf.total_cmp(&a.0.conf));
    fused.into_iter().take(k).map(|(c, _)| c).collect()
}

/// One refined + read candidate.
#[derive(Clone)]
pub struct Proc {
    pub crop: BBox,
    pub corners: Quad,
    pub corners_abs: Quad,
    pub strip: Image,
    pub text: String,
    pub beam_logp: f32,
    pub ocr_conf: f32,
}

/// Stage 2 + rectification + stage 3 for one candidate crop.
pub fn process_candidate(
    cand: &Cand,
    pad: f32,
    image: &Image,
    refine: &CsrBundle,
    ocr: &CsrBundle,
) -> Proc {
    let crop = padded_crop(norm_box(cand), image, pad);
    let crop_img = image.crop(crop.x0, crop.y0, crop.x1, crop.y1);
    let corners = run_refine(refine, &crop_img);
    let cw = (crop.x1 - crop.x0).max(1.0);
    let ch = (crop.y1 - crop.y0).max(1.0);
    let mut corners_abs: Quad = [(0.0, 0.0); 4];
    for i in 0..4 {
        corners_abs[i] = (crop.x0 + corners[i].0 * cw, crop.y0 + corners[i].1 * ch);
    }
    let ordered = order_quad(&corners_abs);
    let (sw, sh) = ocr_strip_dims(ocr);
    let strip = rectify_plate(image, &ordered, sw, sh);
    let (text, beam_logp) = run_ocr_scored(ocr, &strip);
    let norm_frames = if is_ocr_v4(ocr) {
        OCR_V4_FRAMES
    } else {
        OCR_TOKENS
    };
    let ocr_conf = (beam_logp / norm_frames as f32).exp().clamp(0.0, 1.0);
    Proc {
        crop,
        corners,
        corners_abs: ordered,
        strip,
        text,
        beam_logp,
        ocr_conf,
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum CandMode {
    Max,
    TopK,
    Nms(f32),
    Wbf(f32),
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Sel {
    Ocr,
    Combined(f32),
}

#[derive(Clone, Debug)]
pub struct Strategy {
    pub name: String,
    pub pad: f32,
    pub k: usize,
    pub mode: CandMode,
    pub sel: Sel,
    pub conf_floor: f32,
    /// Oracle mode: replace stage-1 output with this normalized box.
    pub box_override: Option<[f32; 4]>,
}

impl Strategy {
    pub fn new(name: impl Into<String>, pad: f32, k: usize, mode: CandMode, sel: Sel) -> Self {
        Self {
            name: name.into(),
            pad,
            k,
            mode,
            sel,
            conf_floor: 0.05,
            box_override: None,
        }
    }
}

/// Per-scene evaluation of one strategy.
#[derive(Clone, Default)]
pub struct Eval {
    pub zoom_iou: f32,
    pub warp_iou: f32,
    pub exact: bool,
    pub substr: bool,
    pub cer: f32,
    pub has_text: bool,
    pub text: String,
    pub n_candidates: usize,
}

/// Run one strategy on one image. `gt_box` is normalized, `gt_quad` is in
/// image pixels.
#[allow(clippy::too_many_arguments)]
pub fn run_strategy(
    zoom: &CsrBundle,
    refine: &CsrBundle,
    ocr: &CsrBundle,
    image: &Image,
    gt_box: Option<[f32; 4]>,
    gt_quad: Option<Quad>,
    gt_text: Option<&str>,
    st: &Strategy,
) -> Eval {
    let cands = match st.box_override {
        Some(b) => vec![Cand { bbox: b, conf: 1.0 }],
        None => zoom_candidates(zoom, image),
    };
    let selected: Vec<Cand> = match st.mode {
        CandMode::Max => vec![
            *cands
                .iter()
                .max_by(|a, b| a.conf.total_cmp(&b.conf))
                .unwrap(),
        ],
        CandMode::TopK => {
            let mut v: Vec<Cand> = cands
                .iter()
                .filter(|c| c.conf >= st.conf_floor)
                .cloned()
                .collect();
            v.sort_by(|a, b| b.conf.total_cmp(&a.conf));
            v.truncate(st.k);
            if v.is_empty() {
                vec![
                    *cands
                        .iter()
                        .max_by(|a, b| a.conf.total_cmp(&b.conf))
                        .unwrap(),
                ]
            } else {
                v
            }
        }
        CandMode::Nms(iou) => {
            let v = nms(&cands, iou, st.k);
            if v.is_empty() {
                vec![
                    *cands
                        .iter()
                        .max_by(|a, b| a.conf.total_cmp(&b.conf))
                        .unwrap(),
                ]
            } else {
                v
            }
        }
        CandMode::Wbf(iou) => {
            let v = wbf(&cands, iou, st.conf_floor, st.k);
            if v.is_empty() {
                vec![
                    *cands
                        .iter()
                        .max_by(|a, b| a.conf.total_cmp(&b.conf))
                        .unwrap(),
                ]
            } else {
                v
            }
        }
    };
    let procs: Vec<Proc> = selected
        .iter()
        .map(|c| process_candidate(c, st.pad, image, refine, ocr))
        .collect();
    let best = match st.sel {
        Sel::Ocr => procs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.ocr_conf.total_cmp(&b.1.ocr_conf))
            .map(|(i, _)| i)
            .unwrap_or(0),
        Sel::Combined(wz) => procs
            .iter()
            .enumerate()
            .max_by(|a, b| {
                let sa = wz * selected[a.0].conf + (1.0 - wz) * a.1.ocr_conf;
                let sb = wz * selected[b.0].conf + (1.0 - wz) * b.1.ocr_conf;
                sa.total_cmp(&sb)
            })
            .map(|(i, _)| i)
            .unwrap_or(0),
    };
    let chosen = &procs[best];
    let mut ev = Eval {
        n_candidates: procs.len(),
        text: chosen.text.clone(),
        ..Eval::default()
    };
    if let Some(g) = gt_box {
        let nb = norm_box(&selected[best]);
        let gb = BBox::new(
            g[0] - g[2] * 0.5,
            g[1] - g[3] * 0.5,
            g[0] + g[2] * 0.5,
            g[1] + g[3] * 0.5,
        );
        let pb = BBox::new(
            nb[0] - nb[2] * 0.5,
            nb[1] - nb[3] * 0.5,
            nb[0] + nb[2] * 0.5,
            nb[1] + nb[3] * 0.5,
        );
        ev.zoom_iou = gb.iou(&pb);
    }
    if let Some(gq) = gt_quad {
        ev.warp_iou = quad_iou(&chosen.corners_abs, &gq);
    }
    if let Some(gt) = gt_text {
        let label: String = gt
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '-')
            .map(|c| c.to_ascii_uppercase())
            .collect();
        ev.has_text = true;
        ev.exact = !chosen.text.is_empty() && chosen.text == label;
        ev.substr = !chosen.text.is_empty() && label.contains(&chosen.text);
        ev.cer = super::cer(&chosen.text, &label);
    }
    ev
}

/// Ground-truth box passed straight to stages 2/3 (upper bound).
pub fn oracle_strategy(pad: f32) -> Strategy {
    Strategy {
        name: format!("Oracle GT box +{:.0}%", pad * 100.0),
        pad,
        k: 1,
        mode: CandMode::Max,
        sel: Sel::Ocr,
        conf_floor: 0.0,
        box_override: Some([0.5, 0.5, 0.2, 0.1]),
    }
}

/// Helper for building the oracle strategy from an actual GT box.
pub fn oracle_for(gt_box: [f32; 4], pad: f32) -> Strategy {
    let mut s = oracle_strategy(pad);
    s.box_override = Some(gt_box);
    s
}

/// Normalize a pixel-space bbox into `[cx, cy, w, h]`.
pub fn norm_from_px(b: &BBox, w: usize, h: usize) -> [f32; 4] {
    [
        b.cx() / w as f32,
        b.cy() / h as f32,
        b.w() / w as f32,
        b.h() / h as f32,
    ]
}

/// Ground-truth quad for a bbox-only dataset.
pub fn quad_of_bbox(b: &BBox) -> Quad {
    quad_from_bbox(b)
}
