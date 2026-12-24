//! End-to-end ALPR CLI: stage 1 -> stage 2 -> stage 3 on a single image, with
//! per-stage diagnostics and optional artifact dumps.

use std::path::PathBuf;

use nilbit::alpr::Image;
use nilbit::alpr::infer::{run_ocr_plate_ex, run_pipeline_deskew, run_zoom};
use nilbit::html_extract::{BLOCK, CsrBundle, CsrMatrix};
use rayon::prelude::*;

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let get = |flag: &str| -> Option<String> {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("run");
    let zoom_path = get("--zoom").unwrap_or_else(|| "models/alpr_zoomer_v3.csr".to_string());
    let refine_path = get("--refine").unwrap_or_else(|| "models/alpr_refiner.csr".to_string());
    let ocr_path = get("--ocr").unwrap_or_else(|| "models/alpr_ocr_v3.csr".to_string());
    let out_dir = PathBuf::from(get("--out").unwrap_or_else(|| "output".into()));
    let pad = get("--pad").and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let two_line = args.iter().any(|a| a == "--two-line");
    let deskew = !args.iter().any(|a| a == "--no-deskew");
    // The v1 refiner emits nearly constant corners and hurts OCR, so it runs
    // only when `--refine` is passed explicitly.
    let use_refine =
        args.iter().any(|a| a == "--refine") && !args.iter().any(|a| a == "--no-refine");
    match cmd {
        "run" => {
            let path = get("--image").ok_or("--image is required")?;
            let img = Image::load(&path)?;
            let zoom = CsrBundle::load(std::path::Path::new(&zoom_path))?;
            let ocr = CsrBundle::load(std::path::Path::new(&ocr_path))?;
            let refine = if use_refine {
                Some(CsrBundle::load(std::path::Path::new(&refine_path))?)
            } else {
                None
            };
            let r = run_pipeline_deskew(&zoom, refine.as_ref(), &ocr, &img, pad, two_line, deskew);
            println!("image: {path} ({}x{})", img.w, img.h);
            println!(
                "stage1 zoom: bbox=[{:.4},{:.4},{:.4},{:.4}] conf={:.4}",
                r.zoom_bbox[0], r.zoom_bbox[1], r.zoom_bbox[2], r.zoom_bbox[3], r.zoom_conf
            );
            println!(
                "stage1 crop: [{:.1},{:.1},{:.1},{:.1}]",
                r.crop.x0, r.crop.y0, r.crop.x1, r.crop.y1
            );
            println!(
                "stage2 corners: [({:.4},{:.4}),({:.4},{:.4}),({:.4},{:.4}),({:.4},{:.4})]",
                r.corners[0].0,
                r.corners[0].1,
                r.corners[1].0,
                r.corners[1].1,
                r.corners[2].0,
                r.corners[2].1,
                r.corners[3].0,
                r.corners[3].1
            );
            println!("stage3 text: {:?}", r.text);
            if args.iter().any(|a| a == "--save") {
                std::fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
                r.strip.save_png(out_dir.join("strip.png"))?;
            }
        }
        "ocr" => {
            let path = get("--image").ok_or("--image is required")?;
            let img = Image::load(&path)?;
            let ocr = CsrBundle::load(std::path::Path::new(&ocr_path))?;
            let two_line = args.iter().any(|a| a == "--two-line");
            println!(
                "stage3 text: {:?}",
                run_ocr_plate_ex(&ocr, &img, two_line, deskew)
            );
        }
        "eval-ocr" => {
            let path = get("--dataset")
                .unwrap_or_else(|| "artifacts/alpr_v1/data/ocr_val.bin".to_string());
            let ocr = CsrBundle::load(std::path::Path::new(&ocr_path))?;
            let ds = nilbit::alpr::AlprDataset::load(&path)?;
            let results: Vec<(u32, String, String, f64)> = ds
                .samples
                .par_iter()
                .map(|s| {
                    let pred = nilbit::alpr::infer::ocr_from_features(&ocr, &s.features);
                    let label: String = s
                        .text
                        .iter()
                        .filter(|&&c| c > 0)
                        .filter_map(|&c| nilbit::alpr::SYMBOLS.get(c as usize - 1))
                        .collect();
                    let err = nilbit::alpr::cer(&pred, &label) as f64;
                    (s.group, pred, label, err)
                })
                .collect();
            let mut real = (0usize, 0usize, 0.0f64);
            let mut syn = (0usize, 0usize, 0.0f64);
            let mut shown = 0usize;
            let mut shown_syn = 0usize;
            for (group, pred, label, err) in &results {
                if *group < 1_000_000 && shown < 6 {
                    shown += 1;
                    println!("  example: pred={pred:?} label={label:?}");
                }
                if *group >= 1_000_000 && pred == label && shown_syn < 3 {
                    shown_syn += 1;
                    println!("  synthetic hit: pred={pred:?} label={label:?}");
                }
                let slot = if *group < 1_000_000 {
                    &mut real
                } else {
                    &mut syn
                };
                slot.0 += 1;
                if pred == label {
                    slot.1 += 1;
                }
                slot.2 += *err;
            }
            println!(
                "ocr eval: real n={} exact={:.4} cer={:.4} | synthetic n={} exact={:.4} cer={:.4}",
                real.0,
                real.1 as f64 / real.0.max(1) as f64,
                real.2 / real.0.max(1) as f64,
                syn.0,
                syn.1 as f64 / syn.0.max(1) as f64,
                syn.2 / syn.0.max(1) as f64
            );
            let all_n = real.0 + syn.0;
            let all_ex = real.1 + syn.1;
            let all_cer = real.2 + syn.2;
            println!(
                "ocr eval all: n={all_n} exact={:.4} cer={:.4}",
                all_ex as f64 / all_n.max(1) as f64,
                all_cer / all_n.max(1) as f64
            );
        }
        "diag-ocr" => {
            let path = get("--dataset")
                .unwrap_or_else(|| "artifacts/alpr_v4/v4d/data/ocr_ext_val.bin".to_string());
            let ocr = CsrBundle::load(std::path::Path::new(&ocr_path))?;
            let ds = nilbit::alpr::AlprDataset::load(&path)?;
            let out_dim = ocr.tensor("bias").unwrap().len();
            let frames = if nilbit::alpr::infer::is_ocr_v4(&ocr) {
                ocr.tensor("ctc_frames")
                    .map(|v| v[0] as usize)
                    .unwrap_or(nilbit::alpr::OCR_V4_FRAMES)
            } else {
                nilbit::alpr::OCR_TOKENS
            };
            let trans_cfg = ocr
                .tensor("beam_cfg")
                .ok()
                .filter(|b| b.len() >= 4)
                .map(|b| nilbit::alpr::BeamCfg {
                    beam: (b[0].round() as usize).max(1),
                    temp: b[1].max(0.1),
                    char_bonus: b[2],
                    trans_weight: b[3],
                })
                .unwrap_or_else(nilbit::alpr::BeamCfg::plate_default);
            let std_beam_cfg = nilbit::alpr::BeamCfg {
                beam: 12,
                temp: 1.0,
                char_bonus: 0.0,
                trans_weight: 0.0,
            };
            let rows: Vec<_> = ds
                .samples
                .par_iter()
                .map(|s| {
                    let z = if nilbit::alpr::infer::is_ocr_v4(&ocr) {
                        nilbit::alpr::infer::ocr_v4_forward(&ocr, &s.features)
                    } else {
                        let nf =
                            nilbit::alpr::infer::trunk(&ocr, nilbit::alpr::OCR_TOKENS, &s.features);
                        nilbit::alpr::infer::head_forward(&ocr, &nf, nilbit::alpr::OCR_TOKENS)
                    };
                    let label: String = s
                        .text
                        .iter()
                        .filter(|&&c| c > 0)
                        .filter_map(|&c| nilbit::alpr::SYMBOLS.get(c as usize - 1))
                        .collect();
                    let g = nilbit::alpr::ctc_decode(&z, frames, out_dim);
                    let (b, _) = nilbit::alpr::ctc_beam_decode_transition(
                        &z,
                        frames,
                        out_dim,
                        &std_beam_cfg,
                    );
                    let (t, _) =
                        nilbit::alpr::ctc_beam_decode_transition(&z, frames, out_dim, &trans_cfg);
                    let has_rep = label.as_bytes().windows(2).any(|w| w[0] == w[1]);
                    (s.group, label, g, b, t, has_rep)
                })
                .collect();
            let stats = |sel: usize| {
                let mut n = 0usize;
                let mut ex = 0usize;
                let mut cer_sum = 0.0f64;
                let mut rep_n = 0usize;
                let mut rep_ex = 0usize;
                let mut rep_cer = 0.0f64;
                for (_, label, g, b, t, has_rep) in &rows {
                    let p = match sel {
                        0 => g,
                        1 => b,
                        _ => t,
                    };
                    let c = nilbit::alpr::cer(p, label) as f64;
                    n += 1;
                    if p == label {
                        ex += 1;
                    }
                    cer_sum += c;
                    if *has_rep {
                        rep_n += 1;
                        if p == label {
                            rep_ex += 1;
                        }
                        rep_cer += c;
                    }
                }
                (
                    n,
                    ex,
                    cer_sum / n.max(1) as f64,
                    rep_n,
                    rep_ex,
                    rep_cer / rep_n.max(1) as f64,
                )
            };
            println!("diag-ocr dataset={path} ocr={ocr_path} n={}", rows.len());
            println!("| Decoder | Exact | CER | Repeat-n | Repeat Exact | Repeat CER |");
            println!("|---|---:|---:|---:|---:|---:|");
            for (i, name) in ["Greedy", "Std Beam (B=12)", "Trans Beam"]
                .iter()
                .enumerate()
            {
                let (n, ex, cer_v, rn, rex, rcer) = stats(i);
                println!(
                    "| {name} | {ex}/{n} ({:.4}) | {cer_v:.4} | {rn} | {rex}/{rn} | {rcer:.4} |",
                    ex as f64 / n.max(1) as f64
                );
            }
        }
        "eval-det" => eval_det(
            &zoom_path,
            &get("--manifest").unwrap_or_else(|| "artifacts/alpr_v5/data/det_test.json".into()),
            get("--dump").as_deref(),
        )?,
        "eval-e2e" => eval_e2e(
            &zoom_path,
            &refine_path,
            &ocr_path,
            &get("--manifest")
                .unwrap_or_else(|| "artifacts/alpr_v5/data_fix2/e2e_test.json".into()),
            E2eOpts {
                no_refine: !use_refine,
                pad,
                two_line,
                deskew,
                errors: get("--errors").map(PathBuf::from),
            },
        )?,
        "eval-oracle" => eval_oracle(
            &ocr_path,
            &get("--manifest")
                .unwrap_or_else(|| "artifacts/alpr_v5/data_fix2/e2e_test.json".into()),
            pad,
            two_line,
            deskew,
            get("--errors").map(PathBuf::from),
        )?,
        "bench" => bench_e2e(
            &zoom_path,
            &refine_path,
            &ocr_path,
            &get("--manifest")
                .unwrap_or_else(|| "artifacts/alpr_v5/data_fix2/e2e_test.json".into()),
            BenchOpts {
                no_refine: !use_refine,
                pad,
                two_line,
                deskew,
                n: get("--n").and_then(|v| v.parse().ok()).unwrap_or(40),
            },
        )?,
        "export-ocr-ckpt" => export_ocr_ckpt(
            &get("--ckpt").ok_or("--ckpt is required")?,
            &get("--export").unwrap_or_else(|| "artifacts/alpr_v5/exports/alpr_ocr_v5.csr".into()),
        )?,
        "export-zoom-ckpt" => export_zoom_ckpt(
            &get("--ckpt").ok_or("--ckpt is required")?,
            &get("--export").unwrap_or_else(|| "artifacts/alpr_v5/exports/alpr_zoom_v5.csr".into()),
            ZoomExportOpts {
                zoom_w: get("--zoom-w").and_then(|v| v.parse().ok()),
                zoom_h: get("--zoom-h").and_then(|v| v.parse().ok()),
                patch: get("--patch").and_then(|v| v.parse().ok()),
                dilate: args.iter().any(|a| a == "--dilate"),
                box_scale_w: get("--box-scale-w").and_then(|v| v.parse().ok()),
                box_scale_h: get("--box-scale-h").and_then(|v| v.parse().ok()),
            },
        )?,
        "info" => info_models(&[&zoom_path, &ocr_path])?,
        other => return Err(format!("unknown command {other}")),
    }
    Ok(())
}

fn norm_plate(raw: &str) -> String {
    raw.chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-')
        .map(|c| c.to_ascii_uppercase())
        .collect()
}

fn load_manifest(path: &str) -> Result<Vec<serde_json::Value>, String> {
    let txt = std::fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
    serde_json::from_str(&txt).map_err(|e| format!("parse {path}: {e}"))
}

fn bbox_of(row: &serde_json::Value) -> [f32; 4] {
    let b = row["bbox"].as_array();
    let mut out = [0.0f32; 4];
    if let Some(b) = b {
        for (i, v) in b.iter().take(4).enumerate() {
            out[i] = v.as_f64().unwrap_or(0.0) as f32;
        }
    }
    out
}

struct DetScore {
    source: String,
    iou: f32,
    w_ratio: f32,
    h_ratio: f32,
    path: String,
    pred: [f32; 4],
    conf: f32,
}

fn eval_det(zoom_path: &str, manifest: &str, dump: Option<&str>) -> Result<(), String> {
    let zoom = CsrBundle::load(std::path::Path::new(zoom_path))?;
    let rows = load_manifest(manifest)?;
    let scored: Vec<DetScore> = rows
        .par_iter()
        .filter_map(|row| {
            let path = row["image"].as_str()?;
            let img = Image::load(path).ok()?;
            let (pred, conf) = run_zoom(&zoom, &img);
            let gt = bbox_of(row);
            let iou = nilbit::alpr::box_iou(pred, gt);
            Some(DetScore {
                source: row["source"].as_str().unwrap_or("?").to_string(),
                iou,
                w_ratio: pred[2] / gt[2].max(1e-3),
                h_ratio: pred[3] / gt[3].max(1e-3),
                path: path.to_string(),
                pred,
                conf,
            })
        })
        .collect();
    report_det(
        "all",
        &scored
            .iter()
            .map(|row| (row.iou, row.w_ratio, row.h_ratio))
            .collect::<Vec<_>>(),
    );
    let mut sources: Vec<String> = scored.iter().map(|row| row.source.clone()).collect();
    sources.sort();
    sources.dedup();
    for source in sources {
        let part: Vec<(f32, f32, f32)> = scored
            .iter()
            .filter(|row| row.source == source)
            .map(|row| (row.iou, row.w_ratio, row.h_ratio))
            .collect();
        report_det(&source, &part);
    }
    if let Some(dump) = dump {
        let dumped: Vec<serde_json::Value> = scored
            .iter()
            .map(|row| {
                serde_json::json!({
                    "source": row.source,
                    "image": row.path,
                    "iou": row.iou,
                    "conf": row.conf,
                    "pred": row.pred,
                })
            })
            .collect();
        std::fs::write(dump, serde_json::to_string_pretty(&dumped).unwrap())
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn report_det(name: &str, rows: &[(f32, f32, f32)]) {
    let n = rows.len().max(1) as f64;
    let recall = rows.iter().filter(|row| row.0 >= 0.5).count() as f64 / n;
    let recall30 = rows.iter().filter(|row| row.0 >= 0.3).count() as f64 / n;
    let miou = rows.iter().map(|row| row.0 as f64).sum::<f64>() / n;
    let mut widths: Vec<f32> = rows.iter().map(|row| row.1).collect();
    let mut heights: Vec<f32> = rows.iter().map(|row| row.2).collect();
    widths.sort_by(|a, b| a.total_cmp(b));
    heights.sort_by(|a, b| a.total_cmp(b));
    let mid = |v: &[f32]| v.get(v.len() / 2).copied().unwrap_or(0.0);
    println!(
        "det {name}: n={} recall@0.5={recall:.4} recall@0.3={recall30:.4} mIoU={miou:.4} median_w_ratio={:.3} median_h_ratio={:.3}",
        rows.len(),
        mid(&widths),
        mid(&heights)
    );
}

struct E2eOpts {
    no_refine: bool,
    pad: f32,
    two_line: bool,
    deskew: bool,
    errors: Option<PathBuf>,
}

fn eval_e2e(
    zoom_path: &str,
    refine_path: &str,
    ocr_path: &str,
    manifest: &str,
    opts: E2eOpts,
) -> Result<(), String> {
    let no_refine = opts.no_refine;
    let pad = opts.pad;
    let two_line = opts.two_line;
    let errors = opts.errors;
    let zoom = CsrBundle::load(std::path::Path::new(zoom_path))?;
    let ocr = CsrBundle::load(std::path::Path::new(ocr_path))?;
    let refine = if no_refine {
        None
    } else {
        Some(CsrBundle::load(std::path::Path::new(refine_path))?)
    };
    let rows = load_manifest(manifest)?;
    let scored: Vec<E2eRow> = rows
        .par_iter()
        .filter_map(|row| {
            let path = row["image"].as_str()?;
            let label = norm_plate(row["text"].as_str().unwrap_or(""));
            let img = Image::load(path).ok()?;
            let gt = bbox_of(row);
            let r = run_pipeline_deskew(
                &zoom,
                refine.as_ref(),
                &ocr,
                &img,
                pad,
                two_line,
                opts.deskew,
            );
            let pred = norm_plate(&r.text);
            let iou = nilbit::alpr::box_iou(r.zoom_bbox, gt);
            // Oracle crop: rectify the ground-truth box with the same padding.
            let crop = nilbit::alpr::infer::padded_crop(gt, &img, pad);
            let crop_img = img.crop(crop.x0, crop.y0, crop.x1, crop.y1);
            let oracle = norm_plate(&run_ocr_plate_ex(&ocr, &crop_img, two_line, opts.deskew));
            Some(E2eRow {
                source: row["source"].as_str().unwrap_or("?").to_string(),
                path: path.to_string(),
                label,
                pred,
                oracle,
                iou,
                cer: 0.0,
            })
        })
        .collect();
    let mut scored = scored;
    for row in &mut scored {
        row.cer = nilbit::alpr::cer(&row.pred, &row.label);
    }
    print_e2e("all", &scored);
    let mut sources: Vec<String> = scored.iter().map(|r| r.source.clone()).collect();
    sources.sort();
    sources.dedup();
    for source in sources {
        let part: Vec<E2eRow> = scored
            .iter()
            .filter(|r| r.source == source)
            .cloned()
            .collect();
        print_e2e(&source, &part);
    }
    let mut shown = 0usize;
    for row in &scored {
        if row.pred != row.label && shown < 12 {
            shown += 1;
            println!(
                "  miss source={} gt={:?} pred={:?} oracle={:?} iou={:.3} {}",
                row.source, row.label, row.pred, row.oracle, row.iou, row.path
            );
        }
    }
    if let Some(path) = errors {
        let misses: Vec<_> = scored
            .iter()
            .filter(|r| r.pred != r.label)
            .map(|r| {
                serde_json::json!({
                    "source": r.source,
                    "image": r.path,
                    "gt": r.label,
                    "pred": r.pred,
                    "oracle": r.oracle,
                    "iou": r.iou,
                })
            })
            .collect();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        std::fs::write(&path, serde_json::to_string_pretty(&misses).unwrap())
            .map_err(|e| e.to_string())?;
        println!("wrote {} misses to {}", misses.len(), path.display());
    }
    Ok(())
}

#[derive(Clone)]
struct E2eRow {
    source: String,
    path: String,
    label: String,
    pred: String,
    oracle: String,
    iou: f32,
    cer: f32,
}

fn print_e2e(name: &str, rows: &[E2eRow]) {
    let n = rows.len().max(1) as f64;
    let exact = rows.iter().filter(|r| r.pred == r.label).count();
    let oracle = rows.iter().filter(|r| r.oracle == r.label).count();
    let alnum = |s: &str| -> String {
        s.chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .map(|c| c.to_ascii_uppercase())
            .collect()
    };
    let alnum_exact = rows
        .iter()
        .filter(|r| alnum(&r.pred) == alnum(&r.label))
        .count();
    let alnum_oracle = rows
        .iter()
        .filter(|r| alnum(&r.oracle) == alnum(&r.label))
        .count();
    let recall = rows.iter().filter(|r| r.iou >= 0.5).count();
    let miou = rows.iter().map(|r| r.iou as f64).sum::<f64>() / n;
    let cer = rows.iter().map(|r| r.cer as f64).sum::<f64>() / n;
    let alnum_cer = rows
        .iter()
        .map(|r| nilbit::alpr::cer(&alnum(&r.pred), &alnum(&r.label)) as f64)
        .sum::<f64>()
        / n;
    let ocer = rows
        .iter()
        .map(|r| nilbit::alpr::cer(&r.oracle, &r.label) as f64)
        .sum::<f64>()
        / n;
    println!(
        "e2e {name}: n={} exact={exact}/{} ({:.4}) cer={cer:.4} alnum_exact={alnum_exact}/{} ({:.4}) alnum_cer={alnum_cer:.4} oracle_exact={oracle}/{} ({:.4}) oracle_alnum={alnum_oracle}/{} ({:.4}) oracle_cer={ocer:.4} recall@0.5={:.4} mIoU={miou:.4}",
        rows.len(),
        rows.len(),
        exact as f64 / n,
        rows.len(),
        alnum_exact as f64 / n,
        rows.len(),
        oracle as f64 / n,
        rows.len(),
        alnum_oracle as f64 / n,
        recall as f64 / n,
    );
}

fn eval_oracle(
    ocr_path: &str,
    manifest: &str,
    pad: f32,
    two_line: bool,
    deskew: bool,
    errors: Option<PathBuf>,
) -> Result<(), String> {
    let ocr = CsrBundle::load(std::path::Path::new(ocr_path))?;
    let rows = load_manifest(manifest)?;
    let scored: Vec<(String, String, String, String)> = rows
        .par_iter()
        .filter_map(|row| {
            let path = row["image"].as_str()?;
            let label = norm_plate(row["text"].as_str().unwrap_or(""));
            let img = Image::load(path).ok()?;
            let crop = nilbit::alpr::infer::padded_crop(bbox_of(row), &img, pad);
            let crop_img = img.crop(crop.x0, crop.y0, crop.x1, crop.y1);
            let pred = norm_plate(&run_ocr_plate_ex(&ocr, &crop_img, two_line, deskew));
            Some((
                row["source"].as_str().unwrap_or("?").to_string(),
                path.to_string(),
                label,
                pred,
            ))
        })
        .collect();
    let compact: Vec<(String, String, String)> = scored
        .iter()
        .map(|(s, _, gt, pred)| (s.clone(), gt.clone(), pred.clone()))
        .collect();
    report_oracle("all", &compact);
    let mut sources: Vec<String> = scored.iter().map(|(s, _, _, _)| s.clone()).collect();
    sources.sort();
    sources.dedup();
    for source in sources {
        let part: Vec<(String, String, String)> = compact
            .iter()
            .filter(|(s, _, _)| *s == source)
            .cloned()
            .collect();
        report_oracle(&source, &part);
    }
    let mut shown = 0usize;
    for (source, path, label, pred) in &scored {
        if pred != label && shown < 12 {
            shown += 1;
            println!("  miss source={source} gt={label:?} pred={pred:?} {path}");
        }
    }
    if let Some(path) = errors {
        let misses: Vec<_> = scored
            .iter()
            .filter(|(_, _, gt, pred)| gt != pred)
            .map(|(source, image, gt, pred)| {
                serde_json::json!({
                    "source": source,
                    "image": image,
                    "gt": gt,
                    "pred": pred,
                })
            })
            .collect();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        std::fs::write(&path, serde_json::to_string_pretty(&misses).unwrap())
            .map_err(|e| e.to_string())?;
        println!("wrote {} misses to {}", misses.len(), path.display());
    }
    Ok(())
}

fn report_oracle(name: &str, rows: &[(String, String, String)]) {
    let n = rows.len().max(1) as f64;
    let exact = rows.iter().filter(|(_, gt, pred)| gt == pred).count();
    let cer = rows
        .iter()
        .map(|(_, gt, pred)| nilbit::alpr::cer(pred, gt) as f64)
        .sum::<f64>()
        / n;
    println!(
        "oracle {name}: n={} exact={exact}/{} ({:.4}) cer={cer:.4}",
        rows.len(),
        rows.len(),
        exact as f64 / n
    );
}

struct BenchOpts {
    no_refine: bool,
    pad: f32,
    two_line: bool,
    deskew: bool,
    n: usize,
}

fn bench_e2e(
    zoom_path: &str,
    refine_path: &str,
    ocr_path: &str,
    manifest: &str,
    opts: BenchOpts,
) -> Result<(), String> {
    let no_refine = opts.no_refine;
    let pad = opts.pad;
    let two_line = opts.two_line;
    let n = opts.n;
    let zoom = CsrBundle::load(std::path::Path::new(zoom_path))?;
    let ocr = CsrBundle::load(std::path::Path::new(ocr_path))?;
    let refine = if no_refine {
        None
    } else {
        Some(CsrBundle::load(std::path::Path::new(refine_path))?)
    };
    let rows = load_manifest(manifest)?;
    let mut images = Vec::new();
    for row in rows.iter().take(n.max(1)) {
        if let Some(path) = row["image"].as_str()
            && let Ok(img) = Image::load(path)
        {
            images.push(img);
        }
    }
    if images.is_empty() {
        return Err("bench: no images".into());
    }
    // Warmup.
    let _ = run_pipeline_deskew(
        &zoom,
        refine.as_ref(),
        &ocr,
        &images[0],
        pad,
        two_line,
        opts.deskew,
    );
    let t0 = std::time::Instant::now();
    for img in &images {
        let _ = run_pipeline_deskew(
            &zoom,
            refine.as_ref(),
            &ocr,
            img,
            pad,
            two_line,
            opts.deskew,
        );
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / images.len() as f64;
    println!(
        "bench: n={} threads={} {:.2} ms/frame rss_kb={}",
        images.len(),
        rayon::current_num_threads(),
        ms,
        rss_kb()
    );
    Ok(())
}

fn info_models(paths: &[&str]) -> Result<(), String> {
    let mut total_dense = 0usize;
    let mut total_kept = 0usize;
    let mut total_bytes = 0u64;
    for path in paths {
        let bundle = CsrBundle::load(std::path::Path::new(path))?;
        let disk = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        let mut dense = 0usize;
        let mut kept = 0usize;
        for m in &bundle.matrices {
            dense += m.rows * m.cols;
            // Each CSR entry is one row segment of BLOCK weights, not a full
            // BLOCK x BLOCK tile. A kept 32x32 tile contributes 32 entries.
            kept += m.block_ids.len() * nilbit::html_extract::BLOCK;
        }
        let sparsity = 1.0 - kept as f64 / dense.max(1) as f64;
        // One sign bit per kept weight, plus CSR index/alpha overhead already in `disk`.
        let bits = disk as f64 * 8.0 / dense.max(1) as f64;
        println!(
            "info {path}: H={} FF={} L={} matrices={} dense_w={} kept_w={} sparsity={:.4} disk_bytes={} effective_bits_per_weight={:.4}",
            bundle.hidden,
            bundle.ff,
            bundle.layers,
            bundle.matrices.len(),
            dense,
            kept,
            sparsity,
            disk,
            bits
        );
        total_dense += dense;
        total_kept += kept;
        total_bytes += disk;
    }
    println!(
        "info overall: dense_w={} kept_w={} sparsity={:.4} disk_bytes={} effective_bits_per_weight={:.4} rss_kb={}",
        total_dense,
        total_kept,
        1.0 - total_kept as f64 / total_dense.max(1) as f64,
        total_bytes,
        total_bytes as f64 * 8.0 / total_dense.max(1) as f64,
        rss_kb()
    );
    Ok(())
}

struct ZoomExportOpts {
    zoom_w: Option<usize>,
    zoom_h: Option<usize>,
    patch: Option<usize>,
    dilate: bool,
    box_scale_w: Option<f32>,
    box_scale_h: Option<f32>,
}

/// CPU export of a stage-1 ALQ1 checkpoint. Alpha is recomputed from the
/// latent weights and the stored mask, matching the trainer export.
fn export_zoom_ckpt(ckpt: &str, export: &str, opts: ZoomExportOpts) -> Result<(), String> {
    let zoom_w = opts.zoom_w;
    let zoom_h = opts.zoom_h;
    let patch = opts.patch;
    let dilate = opts.dilate;
    let box_scale_w = opts.box_scale_w;
    let box_scale_h = opts.box_scale_h;
    let data = std::fs::read(ckpt).map_err(|e| format!("read {ckpt}: {e}"))?;
    if data.len() < 56 {
        return Err("checkpoint too small".into());
    }
    let u32_at = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
    if u32_at(0) != 0x414C_5131 {
        return Err("not an ALQ1 zoomer checkpoint".into());
    }
    let stage = u32_at(4);
    let hidden = u32_at(8) as usize;
    let ff = u32_at(12) as usize;
    let layers = u32_at(16) as usize;
    let tokens = u32_at(20) as usize;
    let out = u32_at(24) as usize;
    let step = u32_at(28);
    let total = u32_at(32) as usize;
    let mask_words = u32_at(36) as usize;
    let alpha_total = u32_at(40) as usize;
    if stage != 1 {
        return Err(format!("checkpoint stage {stage} is not a zoomer"));
    }
    let mut at = 56usize; // 11 u32 + rng u64 + best f32
    let take_f32 = |at: &mut usize, n: usize| -> Result<Vec<f32>, String> {
        let end = *at + n * 4;
        if end > data.len() {
            return Err("checkpoint truncated".into());
        }
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let o = *at + i * 4;
            v.push(f32::from_le_bytes(data[o..o + 4].try_into().unwrap()));
        }
        *at = end;
        Ok(v)
    };
    let w = take_f32(&mut at, total)?;
    let _m = take_f32(&mut at, total)?;
    let _v = take_f32(&mut at, total)?;
    let mask_end = at + mask_words * 4;
    if mask_end > data.len() {
        return Err("checkpoint mask truncated".into());
    }
    let mut mask = Vec::with_capacity(mask_words);
    for i in 0..mask_words {
        let o = at + i * 4;
        mask.push(u32::from_le_bytes(data[o..o + 4].try_into().unwrap()));
    }
    at = mask_end + alpha_total * 4;
    if at != data.len() {
        return Err(format!(
            "checkpoint size mismatch: parsed {at} of {}",
            data.len()
        ));
    }

    let feat = nilbit::alpr::FEAT_DIM;
    let mut mats = Vec::new();
    let mut w_off = 0usize;
    let mut mask_off = 0usize;
    let mut push = |rows: usize, cols: usize| {
        let nb = cols / BLOCK;
        mats.push((rows, cols, nb, w_off, mask_off));
        w_off += rows * cols;
        mask_off += (rows * nb).div_ceil(32);
    };
    push(hidden, feat);
    for _ in 0..layers {
        push(hidden, hidden);
        push(ff, hidden);
        push(hidden, ff);
    }
    if w_off > total || mask_off != mask_words {
        return Err(format!(
            "layout mismatch: weights {w_off}/{total} mask {mask_off}/{mask_words}"
        ));
    }
    let head = w_off;
    let head_bias = head + out * hidden;
    let gains = head_bias + out;
    let gain_final = gains + layers * hidden;
    if gain_final + hidden != total {
        return Err(format!(
            "dense layout ends at {}, checkpoint total {total}",
            gain_final + hidden
        ));
    }

    let kept = |base: usize, row: usize, block: usize, nb: usize| {
        let idx = row * nb + block;
        mask[base + idx / 32] & (1u32 << (idx % 32)) != 0
    };
    let mut matrices = Vec::new();
    for (mi, &(rows, cols, nb, wbase, mbase)) in mats.iter().enumerate() {
        let (layer, matrix) = if mi == 0 {
            (0, 0)
        } else {
            (1 + (mi - 1) / 3, (mi - 1) % 3)
        };
        let mut row_offsets = vec![0u32];
        let mut block_ids = Vec::new();
        let mut signs = Vec::new();
        let mut alpha = vec![0.0f32; rows];
        for r in 0..rows {
            let mut sum = 0.0f32;
            let mut n = 0usize;
            for b in 0..nb {
                if !kept(mbase, r, b, nb) {
                    continue;
                }
                block_ids.push(b as u16);
                let mut word = 0u32;
                for j in 0..BLOCK {
                    let v = w[wbase + r * cols + b * BLOCK + j];
                    sum += v.abs();
                    n += 1;
                    if v >= 0.0 {
                        word |= 1u32 << j;
                    }
                }
                signs.push(word);
            }
            alpha[r] = if n > 0 { sum / n as f32 } else { 0.0 };
            row_offsets.push(block_ids.len() as u32);
        }
        matrices.push(CsrMatrix {
            layer,
            matrix,
            rows,
            cols,
            row_offsets,
            block_ids,
            signs,
            alpha,
        });
    }

    let grid_w = nilbit::alpr::zoom_grid_w(tokens, 0);
    let patch = patch.unwrap_or(8);
    let (zoom_w, zoom_h) = match (zoom_w, zoom_h) {
        (Some(w), Some(h)) => (w, h),
        _ if tokens == 2700 => (480, 360),
        _ if tokens == 1200 => (320, 240),
        _ => (grid_w * patch, (tokens / grid_w.max(1)) * patch),
    };
    let mut dense = vec![
        ("stage".into(), vec![1.0]),
        ("grid_w".into(), vec![grid_w as f32]),
        ("tokens".into(), vec![tokens as f32]),
        ("zoom_w".into(), vec![zoom_w as f32]),
        ("zoom_h".into(), vec![zoom_h as f32]),
        ("patch".into(), vec![patch as f32]),
        ("wbf".into(), vec![1.0]),
    ];
    if dilate {
        dense.push((
            "mix_dilate".into(),
            (0..layers)
                .map(|li| nilbit::alpr::mix_dilation(li, true) as f32)
                .collect(),
        ));
    }
    if let Some(scale) = box_scale_w {
        dense.push(("box_scale_w".into(), vec![scale]));
    }
    if let Some(scale) = box_scale_h {
        dense.push(("box_scale_h".into(), vec![scale]));
    }
    dense.extend([
        ("out_dim".into(), vec![out as f32]),
        ("head".into(), w[head..head + out * hidden].to_vec()),
        ("bias".into(), w[head_bias..head_bias + out].to_vec()),
        (
            "norm_final".into(),
            w[gain_final..gain_final + hidden].to_vec(),
        ),
    ]);
    for li in 0..layers {
        dense.push((
            format!("L{li}.norm"),
            w[gains + li * hidden..gains + (li + 1) * hidden].to_vec(),
        ));
    }
    let bundle = CsrBundle {
        hidden,
        ff,
        layers,
        ctx: tokens,
        feature_dim: feat,
        dense,
        matrices,
    };
    let bytes = bundle.save(std::path::Path::new(export))?;
    println!(
        "exported {export} from {ckpt} step={step} bytes={bytes} zoom={zoom_w}x{zoom_h} grid={grid_w}"
    );
    Ok(())
}

/// CPU export of an OCR v5 checkpoint (`ALV4` magic, arch stored by the v5 trainer).
/// Alpha is the mean absolute latent weight over kept blocks, matching the trainer.
fn export_ocr_ckpt(ckpt: &str, export: &str) -> Result<(), String> {
    let data = std::fs::read(ckpt).map_err(|e| format!("read {ckpt}: {e}"))?;
    if data.len() < 52 {
        return Err("checkpoint too small".into());
    }
    let u32_at = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
    if u32_at(0) != 0x414C_5634 {
        return Err("not an ALV4 OCR checkpoint".into());
    }
    let hidden = u32_at(4) as usize;
    let ff = u32_at(8) as usize;
    let layers = u32_at(12) as usize;
    let out = u32_at(16) as usize;
    let step = u32_at(20);
    let total = u32_at(28) as usize;
    let mask_words = u32_at(32) as usize;
    let alpha_total = u32_at(36) as usize;
    let mut at = 52usize; // 10 u32 + rng u64 + best f32
    let take_f32 = |at: &mut usize, n: usize| -> Result<Vec<f32>, String> {
        let end = *at + n * 4;
        if end > data.len() {
            return Err("checkpoint truncated".into());
        }
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let o = *at + i * 4;
            v.push(f32::from_le_bytes(data[o..o + 4].try_into().unwrap()));
        }
        *at = end;
        Ok(v)
    };
    let w = take_f32(&mut at, total)?;
    let _m = take_f32(&mut at, total)?;
    let _v = take_f32(&mut at, total)?;
    let mask_end = at + mask_words * 4;
    if mask_end > data.len() {
        return Err("checkpoint mask truncated".into());
    }
    let mut mask = Vec::with_capacity(mask_words);
    for i in 0..mask_words {
        let o = at + i * 4;
        mask.push(u32::from_le_bytes(data[o..o + 4].try_into().unwrap()));
    }
    at = mask_end;
    let _alpha_saved = take_f32(&mut at, alpha_total)?;
    if at != data.len() {
        return Err(format!(
            "checkpoint size mismatch: parsed {at} of {}",
            data.len()
        ));
    }

    let feat = nilbit::alpr::OCR_V5_FEAT_DIM;
    let grid_h = nilbit::alpr::OCR_V5_GRID_H;
    let mut mats = Vec::new();
    let mut w_off = 0usize;
    let mut mask_off = 0usize;
    let mut push = |rows: usize, cols: usize| {
        let nb = cols / BLOCK;
        mats.push((rows, cols, nb, w_off, mask_off));
        w_off += rows * cols;
        mask_off += (rows * nb).div_ceil(32);
    };
    push(hidden, feat);
    for _ in 0..layers {
        push(hidden, hidden);
        push(ff, hidden);
        push(hidden, ff);
    }
    push(2 * hidden, grid_h * hidden);
    if w_off > total || mask_off != mask_words {
        return Err(format!(
            "layout mismatch: weights {w_off}/{total} mask {mask_off}/{mask_words}"
        ));
    }
    let mut cursor = w_off;
    let mut gains1 = Vec::new();
    let mut gains2 = Vec::new();
    let mut dw = Vec::new();
    for _ in 0..layers {
        gains1.push(cursor);
        cursor += hidden;
        gains2.push(cursor);
        cursor += hidden;
        dw.push(cursor);
        cursor += 8 * hidden;
    }
    let gain_final = cursor;
    cursor += hidden;
    let gain_seq = cursor;
    cursor += hidden;
    let head = cursor;
    cursor += out * hidden;
    let head_bias = cursor;
    cursor += out;
    if cursor != total {
        return Err(format!(
            "dense layout ends at {cursor}, checkpoint total {total}"
        ));
    }

    let kept = |base: usize, row: usize, block: usize, nb: usize| {
        let idx = row * nb + block;
        mask[base + idx / 32] & (1u32 << (idx % 32)) != 0
    };
    let mut matrices = Vec::new();
    for (mi, &(rows, cols, nb, wbase, mbase)) in mats.iter().enumerate() {
        let (layer, matrix) = if mi == 0 {
            (0, 0)
        } else if mi + 1 == mats.len() {
            (layers + 1, 0)
        } else {
            (1 + (mi - 1) / 3, (mi - 1) % 3)
        };
        let mut row_offsets = vec![0u32];
        let mut block_ids = Vec::new();
        let mut signs = Vec::new();
        let mut alpha = vec![0.0f32; rows];
        for r in 0..rows {
            let mut sum = 0.0f32;
            let mut n = 0usize;
            for b in 0..nb {
                if !kept(mbase, r, b, nb) {
                    continue;
                }
                block_ids.push(b as u16);
                let mut word = 0u32;
                for j in 0..BLOCK {
                    let v = w[wbase + r * cols + b * BLOCK + j];
                    sum += v.abs();
                    n += 1;
                    if v >= 0.0 {
                        word |= 1u32 << j;
                    }
                }
                signs.push(word);
            }
            alpha[r] = if n > 0 { sum / n as f32 } else { 0.0 };
            row_offsets.push(block_ids.len() as u32);
        }
        matrices.push(CsrMatrix {
            layer,
            matrix,
            rows,
            cols,
            row_offsets,
            block_ids,
            signs,
            alpha,
        });
    }
    let mut dense = vec![
        ("arch_ver".into(), vec![5.0]),
        ("stage".into(), vec![3.0]),
        ("grid_w".into(), vec![nilbit::alpr::OCR_V5_GRID_W as f32]),
        ("grid_h".into(), vec![grid_h as f32]),
        ("tokens".into(), vec![nilbit::alpr::OCR_V5_TOKENS as f32]),
        (
            "ctc_frames".into(),
            vec![nilbit::alpr::OCR_V5_FRAMES as f32],
        ),
        ("strip_w".into(), vec![nilbit::alpr::OCR_V5_W as f32]),
        ("strip_h".into(), vec![nilbit::alpr::OCR_V5_H as f32]),
        ("out_dim".into(), vec![out as f32]),
        ("head".into(), w[head..head + out * hidden].to_vec()),
        ("bias".into(), w[head_bias..head_bias + out].to_vec()),
        (
            "norm_final".into(),
            w[gain_final..gain_final + hidden].to_vec(),
        ),
        ("norm_seq".into(), w[gain_seq..gain_seq + hidden].to_vec()),
    ];
    for li in 0..layers {
        dense.push((
            format!("L{li}.norm"),
            w[gains1[li]..gains1[li] + hidden].to_vec(),
        ));
        dense.push((
            format!("L{li}.norm2"),
            w[gains2[li]..gains2[li] + hidden].to_vec(),
        ));
        dense.push((format!("L{li}.dw"), w[dw[li]..dw[li] + 8 * hidden].to_vec()));
    }
    let bundle = CsrBundle {
        hidden,
        ff,
        layers,
        ctx: nilbit::alpr::OCR_V5_TOKENS,
        feature_dim: feat,
        dense,
        matrices,
    };
    let bytes = bundle.save(std::path::Path::new(export))?;
    println!("exported {export} from {ckpt} step={step} bytes={bytes}");
    Ok(())
}

fn rss_kb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines().find_map(|line| {
                line.strip_prefix("VmRSS:")
                    .and_then(|rest| rest.split_whitespace().next())
                    .and_then(|n| n.parse().ok())
            })
        })
        .unwrap_or(0)
}
