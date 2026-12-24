//! Shared CPU inference for the three ALPR stages, reading the exported
//! `BQCSR001` container. Used by the end-to-end CLI and by trainer parity
//! audits.

use super::{
    BBox, BeamCfg, Image, OCR_H, OCR_RAW_DIM, OCR_TOKENS, OCR_V4_GRID_H, OCR_V4_GRID_W, OCR_V4_H,
    OCR_V4_W, OCR_W, Quad, REFINE_H, REFINE_TOKENS, REFINE_W, ZOOM_H, ZOOM_W,
    ctc_beam_decode_scored, ctc_beam_decode_transition, ocr_features, ocr_features_for_bundle,
    ocr_raw_features, refine_features, zoom_decode, zoom_features_at, zoom_wbf,
};
use crate::html_extract::{CsrBundle, CsrMatrix};

/// Returns true when the OCR CSR bundle uses the v4 2-D architecture.
pub fn is_ocr_v4(bundle: &CsrBundle) -> bool {
    bundle
        .tensor("arch_ver")
        .is_ok_and(|v| v.first().copied().unwrap_or(0.0) as u32 >= 4)
}

/// Canonical `(width, height)` strip resolution expected by an OCR CSR bundle.
pub fn ocr_strip_dims(bundle: &CsrBundle) -> (usize, usize) {
    if let (Ok(w), Ok(h)) = (bundle.tensor("strip_w"), bundle.tensor("strip_h")) {
        return (w[0] as usize, h[0] as usize);
    }
    if is_ocr_v4(bundle) {
        (OCR_V4_W, OCR_V4_H)
    } else {
        (OCR_W, OCR_H)
    }
}

fn ocr_grid(bundle: &CsrBundle) -> (usize, usize) {
    let gw = bundle
        .tensor("grid_w")
        .map(|v| v[0] as usize)
        .unwrap_or(OCR_V4_GRID_W);
    let gh = bundle
        .tensor("grid_h")
        .map(|v| v[0] as usize)
        .unwrap_or(OCR_V4_GRID_H);
    (gw, gh)
}

fn dwconv2d(
    x: &[f32],
    w: &[f32],
    batch: usize,
    tokens: usize,
    gw: usize,
    gh: usize,
    h: usize,
) -> Vec<f32> {
    let t = batch * tokens;
    let mut out = vec![0.0f32; t * h];
    for r in 0..t {
        let k = r % tokens;
        let sbase = r - k;
        let gx = k % gw;
        let gy = k / gw;
        for i in 0..h {
            let mut acc = w[7 * h + i] + w[i] * x[r * h + i];
            if gx >= 1 {
                acc += w[h + i] * x[(r - 1) * h + i];
            }
            if gx + 1 < gw {
                acc += w[2 * h + i] * x[(r + 1) * h + i];
            }
            if gx >= 2 {
                acc += w[3 * h + i] * x[(r - 2) * h + i];
            }
            if gx + 2 < gw {
                acc += w[4 * h + i] * x[(r + 2) * h + i];
            }
            if gy >= 1 {
                acc += w[5 * h + i] * x[(sbase + k - gw) * h + i];
            }
            if gy + 1 < gh {
                acc += w[6 * h + i] * x[(sbase + k + gw) * h + i];
            }
            out[r * h + i] = acc;
        }
    }
    out
}

/// Pure-CSR forward for Stage 3 v4 (`160x48` -> `40x3` 2-D grid -> `80` CTC frames).
pub fn ocr_v4_forward(bundle: &CsrBundle, features: &[f32]) -> Vec<f32> {
    let h = bundle.hidden;
    let ff = bundle.ff;
    let fd = bundle.feature_dim;
    let gw = bundle
        .tensor("grid_w")
        .map(|v| v[0] as usize)
        .unwrap_or(OCR_V4_GRID_W);
    let gh = bundle
        .tensor("grid_h")
        .map(|v| v[0] as usize)
        .unwrap_or(OCR_V4_GRID_H);
    let tokens = gw * gh;
    let frames = bundle
        .tensor("ctc_frames")
        .map(|v| v[0] as usize)
        .unwrap_or(2 * gw);

    // 1-bit CSR stem: matrix(0, 0), [H x fd]
    let stem = bundle.matrix(0, 0).unwrap();
    let mut x = vec![0.0f32; tokens * h];
    for r in 0..tokens {
        let y = stem.forward(&features[r * fd..(r + 1) * fd]);
        x[r * h..(r + 1) * h].copy_from_slice(&y);
    }

    // Dual pre-norm residual trunk:
    //   u = x + M0(SiLU(dwconv2d(RMSNorm_1(x))))
    //   x = u + M2(SiLU(M1(RMSNorm_2(u))))
    for li in 0..bundle.layers {
        let gain1 = bundle.tensor(&format!("L{li}.norm")).unwrap();
        let dw_w = bundle.tensor(&format!("L{li}.dw")).unwrap();
        let nrm1 = rms_norm_rows(&x, h, gain1);
        let dw = dwconv2d(&nrm1, dw_w, 1, tokens, gw, gh, h);
        let dw_act: Vec<f32> = dw.iter().map(|&v| silu(v)).collect();
        let m0 = bundle.matrix(li + 1, 0).unwrap();
        for r in 0..tokens {
            let y = m0.forward(&dw_act[r * h..(r + 1) * h]);
            for o in 0..h {
                x[r * h + o] += y[o];
            }
        }

        let gain2 = bundle.tensor(&format!("L{li}.norm2")).unwrap();
        let nrm2 = rms_norm_rows(&x, h, gain2);
        let m1 = bundle.matrix(li + 1, 1).unwrap();
        let m2 = bundle.matrix(li + 1, 2).unwrap();
        let mut proj = vec![0.0f32; tokens * ff];
        for r in 0..tokens {
            let y = m1.forward(&nrm2[r * h..(r + 1) * h]);
            proj[r * ff..(r + 1) * ff].copy_from_slice(&y);
        }
        let hid: Vec<f32> = proj.iter().map(|&v| silu(v)).collect();
        for r in 0..tokens {
            let y = m2.forward(&hid[r * ff..(r + 1) * ff]);
            for o in 0..h {
                x[r * h + o] += y[o];
            }
        }
    }

    let gain_f = bundle.tensor("norm_final").unwrap();
    let nf = rms_norm_rows(&x, h, gain_f);

    // Pack [gh, gw, H] -> [gw, gh * H]
    let mut col_in = vec![0.0f32; gw * gh * h];
    for gx in 0..gw {
        for gy in 0..gh {
            let src = (gy * gw + gx) * h;
            let dst = gx * (gh * h) + gy * h;
            col_in[dst..dst + h].copy_from_slice(&nf[src..src + h]);
        }
    }

    // 1-bit CSR column fusion: matrix(L + 1, 0), [2H x 3H]
    let m_col = bundle.matrix(bundle.layers + 1, 0).unwrap();
    let mut col_out = vec![0.0f32; gw * 2 * h];
    for gx in 0..gw {
        let y = m_col.forward(&col_in[gx * gh * h..(gx + 1) * gh * h]);
        for o in 0..2 * h {
            col_out[gx * 2 * h + o] = silu(y[o]);
        }
    }

    // Unpack [gw, 2H] -> [2*gw, H] (Stream 0 = 0..gw, Stream 1 = gw..2*gw)
    let mut seq = vec![0.0f32; frames * h];
    for gx in 0..gw {
        seq[gx * h..(gx + 1) * h].copy_from_slice(&col_out[gx * 2 * h..gx * 2 * h + h]);
        seq[(gw + gx) * h..(gw + gx + 1) * h]
            .copy_from_slice(&col_out[gx * 2 * h + h..gx * 2 * h + 2 * h]);
    }

    let gain_seq = bundle.tensor("norm_seq").unwrap();
    let nf_seq = rms_norm_rows(&seq, h, gain_seq);
    head_forward(bundle, &nf_seq, frames)
}

fn rms_norm_rows(x: &[f32], h: usize, gain: &[f32]) -> Vec<f32> {
    let rows = x.len() / h;
    let mut y = vec![0.0f32; x.len()];
    for r in 0..rows {
        let mut ss = 0.0f32;
        for i in 0..h {
            let v = x[r * h + i];
            ss += v * v;
        }
        let inv = 1.0 / (ss / h as f32 + 1e-5).sqrt();
        for i in 0..h {
            y[r * h + i] = x[r * h + i] * inv * gain[i];
        }
    }
    y
}

fn mix2d(
    x: &[f32],
    rows: usize,
    cols: usize,
    grid_w: usize,
    tokens: usize,
    dil: usize,
) -> Vec<f32> {
    let dil = dil.max(1);
    let grid_h = (tokens / grid_w.max(1)).max(1);
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let k = r % tokens;
        let gx = k % grid_w;
        let gy = k / grid_w;
        let mut nb = vec![r];
        if gx >= dil {
            nb.push(r - dil);
        }
        if gx + dil < grid_w {
            nb.push(r + dil);
        }
        if gy >= dil {
            nb.push(r - dil * grid_w);
        }
        if gy + dil < grid_h {
            nb.push(r + dil * grid_w);
        }
        for i in 0..cols {
            let mut acc = 0.0f32;
            for &n in &nb {
                acc += x[n * cols + i];
            }
            out[r * cols + i] = acc / nb.len() as f32;
        }
    }
    out
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

/// Keep the first `dim` values of each token. The v3 cell descriptor extends
/// the v1/v2 64-dim descriptor in place, so this reproduces the old features
/// exactly for bundles exported with a smaller feature width.
pub fn fit_features(f: &[f32], tokens: usize, dim: usize) -> Vec<f32> {
    if dim == super::FEAT_DIM {
        return f.to_vec();
    }
    let mut out = Vec::with_capacity(tokens * dim);
    for k in 0..tokens {
        out.extend_from_slice(&f[k * super::FEAT_DIM..k * super::FEAT_DIM + dim]);
    }
    out
}

/// Trunk forward for one sample; returns the final normalized hidden states.
pub fn trunk(bundle: &CsrBundle, tokens: usize, features: &[f32]) -> Vec<f32> {
    let h = bundle.hidden;
    let fd = bundle.feature_dim;
    let gw = bundle
        .tensor("grid_w")
        .map(|v| v[0] as usize)
        .unwrap_or(tokens);
    let mut x = vec![0.0f32; tokens * h];
    if let Ok(stem) = bundle.tensor("stem") {
        // Learned dense f32 raw-pixel patch embedding.
        for r in 0..tokens {
            for o in 0..h {
                let mut acc = 0.0f32;
                for i in 0..fd {
                    acc += stem[o * fd + i] * features[r * fd + i];
                }
                x[r * h + o] = acc;
            }
        }
    } else {
        let embed = bundle.matrix(0, 0).unwrap();
        for r in 0..tokens {
            let y = embed.forward(&features[r * fd..(r + 1) * fd]);
            x[r * h..(r + 1) * h].copy_from_slice(&y);
        }
    }
    for li in 0..bundle.layers {
        let gain = bundle.tensor(&format!("L{li}.norm")).unwrap();
        let nrm = rms_norm_rows(&x, h, gain);
        let dil = bundle
            .tensor("mix_dilate")
            .ok()
            .and_then(|v| v.get(li).copied())
            .map(|v| v as usize)
            .unwrap_or(1);
        let mixed = mix2d(&nrm, tokens, h, gw, tokens, dil);
        let m0: &CsrMatrix = bundle.matrix(li + 1, 0).unwrap();
        let m1 = bundle.matrix(li + 1, 1).unwrap();
        let m2 = bundle.matrix(li + 1, 2).unwrap();
        let mut ctxm = vec![0.0f32; tokens * h];
        let mut proj = vec![0.0f32; tokens * bundle.ff];
        for r in 0..tokens {
            ctxm[r * h..(r + 1) * h].copy_from_slice(&m0.forward(&mixed[r * h..(r + 1) * h]));
            proj[r * bundle.ff..(r + 1) * bundle.ff]
                .copy_from_slice(&m1.forward(&ctxm[r * h..(r + 1) * h]));
        }
        let hid: Vec<f32> = proj.iter().map(|&v| silu(v)).collect();
        for r in 0..tokens {
            let y = m2.forward(&hid[r * bundle.ff..(r + 1) * bundle.ff]);
            for o in 0..h {
                x[r * h + o] += y[o];
            }
        }
    }
    let gain = bundle.tensor("norm_final").unwrap();
    rms_norm_rows(&x, h, gain)
}

/// Dense head over `rows` hidden vectors.
pub fn head_forward(bundle: &CsrBundle, hidden: &[f32], rows: usize) -> Vec<f32> {
    let h = bundle.hidden;
    let head = bundle.tensor("head").unwrap();
    let bias = bundle.tensor("bias").unwrap();
    let out = bias.len();
    let mut z = vec![0.0f32; rows * out];
    for r in 0..rows {
        for o in 0..out {
            let mut acc = bias[o];
            for i in 0..h {
                acc += head[o * h + i] * hidden[r * h + i];
            }
            z[r * out + o] = acc;
        }
    }
    z
}

/// Stage 1 on a full image: normalized bbox `[cx, cy, w, h]` + confidence.
/// The token grid and patch size are read from the bundle, so v1 (8x8, 300
/// tokens) and v2 (4x4, 1,200 tokens) models both run.
pub fn run_zoom(bundle: &CsrBundle, image: &Image) -> ([f32; 4], f32) {
    let tokens = bundle
        .tensor("tokens")
        .map(|v| v[0] as usize)
        .unwrap_or(super::ZOOM_TOKENS);
    let gw = bundle
        .tensor("grid_w")
        .map(|v| v[0] as usize)
        .unwrap_or(super::grid_width(1));
    let zoom_w = bundle
        .tensor("zoom_w")
        .map(|v| v[0] as usize)
        .unwrap_or(ZOOM_W);
    let zoom_h = bundle
        .tensor("zoom_h")
        .map(|v| v[0] as usize)
        .unwrap_or(ZOOM_H);
    let view = image.resize(zoom_w, zoom_h);
    let patch = bundle
        .tensor("patch")
        .map(|v| v[0] as usize)
        .unwrap_or(if tokens <= 300 { 8 } else { 4 });
    let feats = fit_features(&zoom_features_at(&view, patch), tokens, bundle.feature_dim);
    let nf = trunk(bundle, tokens, &feats);
    let z = head_forward(bundle, &nf, tokens);
    // v5 bundles opt into weighted box fusion; older bundles keep the
    // single max-confidence cell so historical numbers stay reproducible.
    if bundle.tensor("wbf").is_ok() {
        zoom_wbf(&z, tokens, gw, 0.05, 0.30)
    } else {
        zoom_decode(&z, tokens, gw)
    }
}

/// Stage 2 on a padded crop: four corners in normalized crop coordinates.
pub fn run_refine(bundle: &CsrBundle, crop: &Image) -> Quad {
    let view = crop.resize(REFINE_W, REFINE_H);
    let feats = fit_features(&refine_features(&view), REFINE_TOKENS, bundle.feature_dim);
    let nf = trunk(bundle, REFINE_TOKENS, &feats);
    let h = bundle.hidden;
    let mut pooled = vec![0.0f32; h];
    for r in 0..REFINE_TOKENS {
        for i in 0..h {
            pooled[i] += nf[r * h + i] / REFINE_TOKENS as f32;
        }
    }
    let z = head_forward(bundle, &pooled, 1);
    [(z[0], z[1]), (z[2], z[3]), (z[4], z[5]), (z[6], z[7])]
}

/// Stage 3 on a rectified strip: prefix beam search CTC string.
pub fn run_ocr(bundle: &CsrBundle, strip: &Image) -> String {
    run_ocr_scored(bundle, strip).0
}

/// Place the top and bottom halves of a tall plate crop left to right.
/// Two-line plates become a single strip the CTC reader can scan.
pub fn unwrap_two_line(img: &Image) -> Image {
    let mid = (img.h / 2).max(1);
    let overlap = (img.h / 10).max(1);
    let top = img.crop(0.0, 0.0, img.w as f32, (mid + overlap).min(img.h) as f32);
    let bot = img.crop(
        0.0,
        mid.saturating_sub(overlap) as f32,
        img.w as f32,
        img.h as f32,
    );
    let h = top.h.max(bot.h).max(1);
    let top = top.resize(top.w.max(1), h);
    let bot = bot.resize(bot.w.max(1), h);
    let w = top.w + bot.w;
    let mut gray = vec![255u8; w * h];
    for y in 0..h {
        let dst = y * w;
        gray[dst..dst + top.w].copy_from_slice(&top.gray[y * top.w..(y + 1) * top.w]);
        gray[dst + top.w..dst + w].copy_from_slice(&bot.gray[y * bot.w..(y + 1) * bot.w]);
    }
    Image::from_gray(w, h, gray)
}

/// Read a plate crop. When `two_line` is set and the crop is not already a
/// wide single-line strip, also decode a top/bottom unwrap and keep the
/// higher beam score if that reading is long enough to be a plate.
pub fn run_ocr_plate(bundle: &CsrBundle, crop: &Image, two_line: bool) -> String {
    run_ocr_plate_ex(bundle, crop, two_line, false)
}

/// Same as [`run_ocr_plate`], with optional rotation search before the reader.
/// The unrotated crop stays a candidate, so a bad angle cannot replace a
/// stronger reading.
pub fn run_ocr_plate_ex(bundle: &CsrBundle, crop: &Image, two_line: bool, deskew: bool) -> String {
    let (mut text, mut score) = run_ocr_scored(bundle, crop);
    if deskew && crop.w >= 16 && crop.h >= 12 {
        for deg in [-24.0f32, -16.0, -8.0, 8.0, 16.0, 24.0] {
            let rotated = crop.rotate_expand(deg, 255);
            let (text2, score2) = run_ocr_scored(bundle, &rotated);
            let n2 = text2.chars().filter(|c| c.is_ascii_alphanumeric()).count();
            let n1 = text.chars().filter(|c| c.is_ascii_alphanumeric()).count();
            if score2 > score && n2 >= 4 && n2 + 1 >= n1 {
                text = text2;
                score = score2;
            }
        }
    }
    if !two_line || crop.h < 16 {
        return text;
    }
    let aspect = crop.w as f32 / crop.h.max(1) as f32;
    if aspect >= 2.8 {
        return text;
    }
    let wide = unwrap_two_line(crop);
    let (text2, score2) = run_ocr_scored(bundle, &wide);
    let n2 = text2.chars().filter(|c| c.is_ascii_alphanumeric()).count();
    let n1 = text.chars().filter(|c| c.is_ascii_alphanumeric()).count();
    if score2 > score && n2 >= 4 && n2 + 1 >= n1 {
        text2
    } else {
        text
    }
}

/// Stage 3 with the beam log-probability of the decoded prefix.
pub fn run_ocr_scored(bundle: &CsrBundle, strip: &Image) -> (String, f32) {
    if is_ocr_v4(bundle) {
        let (sw, sh) = ocr_strip_dims(bundle);
        let (gw, gh) = ocr_grid(bundle);
        let view = strip.resize(sw, sh);
        let feats = ocr_features_for_bundle(&view, sw, sh, gw, gh);
        return ocr_from_features_scored(bundle, &feats);
    }
    let view = strip.resize(OCR_W, OCR_H);
    let feats = if bundle.feature_dim == OCR_RAW_DIM {
        ocr_raw_features(&view)
    } else {
        fit_features(&ocr_features(&view), OCR_TOKENS, bundle.feature_dim)
    };
    ocr_from_features_scored(bundle, &feats)
}

/// Stage 3 from precomputed token features (used by the evaluation CLI).
pub fn ocr_from_features(bundle: &CsrBundle, feats: &[f32]) -> String {
    ocr_from_features_scored(bundle, feats).0
}

pub fn ocr_from_features_scored(bundle: &CsrBundle, feats: &[f32]) -> (String, f32) {
    let (z, frames) = if is_ocr_v4(bundle) {
        let (gw, gh) = ocr_grid(bundle);
        let frames = bundle
            .tensor("ctc_frames")
            .map(|v| v[0] as usize)
            .unwrap_or(2 * gw);
        debug_assert_eq!(feats.len(), gw * gh * bundle.feature_dim);
        (ocr_v4_forward(bundle, feats), frames)
    } else {
        let nf = trunk(bundle, OCR_TOKENS, feats);
        (head_forward(bundle, &nf, OCR_TOKENS), OCR_TOKENS)
    };
    let out = bundle.tensor("bias").unwrap().len();
    if let Ok(bc) = bundle.tensor("beam_cfg")
        && bc.len() >= 4
    {
        let cfg = BeamCfg {
            beam: (bc[0].round() as usize).max(1),
            temp: bc[1].max(0.1),
            char_bonus: bc[2],
            trans_weight: bc[3],
        };
        return ctc_beam_decode_transition(&z, frames, out, &cfg);
    }
    let mut probs = vec![0.0f32; frames * out];
    for t in 0..frames {
        let row = &z[t * out..(t + 1) * out];
        let m = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let s: f32 = row.iter().map(|&v| (v - m).exp()).sum();
        for c in 0..out {
            probs[t * out + c] = (row[c] - m).exp() / s;
        }
    }
    ctc_beam_decode_scored(&probs, frames, out, 8)
}

/// Full pipeline result with per-stage intermediates for reporting.
pub struct PipelineResult {
    pub zoom_bbox: [f32; 4],
    pub zoom_conf: f32,
    pub crop: BBox,
    pub corners: Quad,
    pub corners_abs: Quad,
    pub strip: Image,
    pub text: String,
}

/// Expand a normalized plate box into an image-space crop, clamped to the
/// image and with a minimum size.
pub fn padded_crop(bbox: [f32; 4], image: &Image, pad: f32) -> BBox {
    let cx = bbox[0].clamp(0.0, 1.0) * image.w as f32;
    let cy = bbox[1].clamp(0.0, 1.0) * image.h as f32;
    let w = bbox[2].abs().clamp(0.02, 1.0) * image.w as f32;
    let h = bbox[3].abs().clamp(0.02, 1.0) * image.h as f32;
    let mut crop = BBox::new(
        (cx - w * 0.5 - w * pad).max(0.0),
        (cy - h * 0.5 - h * pad).max(0.0),
        (cx + w * 0.5 + w * pad).min(image.w as f32),
        (cy + h * 0.5 + h * pad).min(image.h as f32),
    );
    if crop.w() < 16.0 || crop.h() < 16.0 {
        crop = BBox::new(
            (cx - 8.0).clamp(0.0, image.w as f32),
            (cy - 8.0).clamp(0.0, image.h as f32),
            (cx + 8.0).clamp(0.0, image.w as f32),
            (cy + 8.0).clamp(0.0, image.h as f32),
        );
    }
    crop
}

/// Run stage 1 -> 2 -> 3 on a full grayscale image.
pub fn run_pipeline(
    zoom: &CsrBundle,
    refine: &CsrBundle,
    ocr: &CsrBundle,
    image: &Image,
) -> PipelineResult {
    run_pipeline_with(zoom, Some(refine), ocr, image, 0.30)
}

/// Pipeline with an optional corner refiner and crop padding.
/// `refine = None` rectifies the padded detector box as an axis-aligned strip.
pub fn run_pipeline_with(
    zoom: &CsrBundle,
    refine: Option<&CsrBundle>,
    ocr: &CsrBundle,
    image: &Image,
    pad: f32,
) -> PipelineResult {
    run_pipeline_ex(zoom, refine, ocr, image, pad, false)
}

/// Same as [`run_pipeline_with`], with optional two-line plate unwrapping.
pub fn run_pipeline_ex(
    zoom: &CsrBundle,
    refine: Option<&CsrBundle>,
    ocr: &CsrBundle,
    image: &Image,
    pad: f32,
    two_line: bool,
) -> PipelineResult {
    run_pipeline_deskew(zoom, refine, ocr, image, pad, two_line, false)
}

/// Full pipeline with optional two-line unwrap and classical deskew.
pub fn run_pipeline_deskew(
    zoom: &CsrBundle,
    refine: Option<&CsrBundle>,
    ocr: &CsrBundle,
    image: &Image,
    pad: f32,
    two_line: bool,
    deskew: bool,
) -> PipelineResult {
    let (bbox, conf) = run_zoom(zoom, image);
    // Optional crop expansion stored on the zoomer bundle. Detection metrics
    // still use the raw box; only the OCR crop grows, so a slightly tight
    // prediction can still include the plate edges.
    let scale_w = zoom
        .tensor("box_scale_w")
        .ok()
        .and_then(|v| v.first().copied())
        .unwrap_or(1.0)
        .clamp(1.0, 2.0);
    let scale_h = zoom
        .tensor("box_scale_h")
        .ok()
        .and_then(|v| v.first().copied())
        .unwrap_or(1.0)
        .clamp(1.0, 2.0);
    let crop_box = [
        bbox[0],
        bbox[1],
        (bbox[2] * scale_w).min(1.0),
        (bbox[3] * scale_h).min(1.0),
    ];
    let crop = padded_crop(crop_box, image, pad);
    let crop_img = image.crop(crop.x0, crop.y0, crop.x1, crop.y1);
    let cw = (crop.x1 - crop.x0).max(1.0);
    let ch = (crop.y1 - crop.y0).max(1.0);
    let corners = if let Some(refine) = refine {
        run_refine(refine, &crop_img)
    } else {
        [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    };
    let mut corners_abs: Quad = [(0.0, 0.0); 4];
    for i in 0..4 {
        corners_abs[i] = (crop.x0 + corners[i].0 * cw, crop.y0 + corners[i].1 * ch);
    }
    let ordered = super::order_quad(&corners_abs);
    let (sw, sh) = ocr_strip_dims(ocr);
    let strip = super::rectify_plate(image, &ordered, sw, sh);
    let text = if deskew && refine.is_none() {
        run_ocr_plate_ex(ocr, &crop_img, two_line, true)
    } else {
        run_ocr_plate_ex(ocr, &strip, two_line, deskew)
    };
    PipelineResult {
        zoom_bbox: bbox,
        zoom_conf: conf,
        crop,
        corners,
        corners_abs: ordered,
        strip,
        text,
    }
}
