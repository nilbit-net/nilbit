#![recursion_limit = "256"]
//! Production HTML article extractor: CLI and optional HTTP/OpenAPI server.
//!
//! ```text
//! html_extract --file page.html --format markdown
//! curl -s https://example.com | html_extract
//! html_extract serve --host 127.0.0.1 --port 8080 --model models/html_extract_v5.csr
//! ```

use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

use nilbit::html_extract::{
    CsrBundle, Dataset, Document, aggregate_window_logits, make_windows, parse_document,
    parse_document_profiled, sigmoid,
};

#[cfg(feature = "gpu")]
use nilbit::html_extract_gpu::GpuRunner;

const DEFAULT_MODEL: &str = "models/html_extract_v5.csr";
const DEFAULT_THRESHOLD: f32 = 0.5;
const DEFAULT_WINDOW: usize = 256;
const DEFAULT_STRIDE: usize = 128;
const DEFAULT_MAX_ROWS: usize = 131_072;

struct ParsedPage {
    doc: Document,
    parse_ms: f64,
    feature_ms: f64,
}

fn parse_one(html: &str) -> Result<ParsedPage, String> {
    let (doc, profile) = parse_document_profiled(html, "page")?;
    Ok(ParsedPage {
        doc,
        parse_ms: profile.parse_ms,
        feature_ms: profile.feature_ms,
    })
}

#[derive(serde::Deserialize)]
struct BenchItem {
    html: String,
}

#[derive(serde::Deserialize)]
struct BenchReq {
    items: Vec<BenchItem>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Format {
    Text,
    Markdown,
    Json,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BackendArg {
    Auto,
    Gpu,
    Cpu,
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
enum BackendKind {
    Cpu,
    Gpu,
}

impl BackendKind {
    fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
        }
    }
}

struct Cli {
    file: Option<PathBuf>,
    dir: Option<PathBuf>,
    model: PathBuf,
    threshold: f32,
    format: Format,
    backend: BackendArg,
    verbose: bool,
    window: usize,
    stride: usize,
    max_rows: usize,
    help: bool,
}

fn parse_cli(args: &[String]) -> Result<Cli, String> {
    let mut cli = Cli {
        file: None,
        dir: None,
        model: PathBuf::from(DEFAULT_MODEL),
        threshold: DEFAULT_THRESHOLD,
        format: Format::Text,
        backend: BackendArg::Auto,
        verbose: false,
        window: DEFAULT_WINDOW,
        stride: DEFAULT_STRIDE,
        max_rows: DEFAULT_MAX_ROWS,
        help: false,
    };
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let mut value = || -> Result<String, String> {
            i += 1;
            args.get(i)
                .cloned()
                .ok_or_else(|| format!("{a} needs a value"))
        };
        match a {
            "--file" => cli.file = Some(PathBuf::from(value()?)),
            "--dir" => cli.dir = Some(PathBuf::from(value()?)),
            "--model" => cli.model = PathBuf::from(value()?),
            "--threshold" => {
                cli.threshold = value()?
                    .parse()
                    .map_err(|_| "--threshold must be a number".to_string())?
            }
            "--format" => {
                cli.format = match value()?.as_str() {
                    "text" => Format::Text,
                    "markdown" | "md" => Format::Markdown,
                    "json" => Format::Json,
                    other => return Err(format!("unknown format {other}")),
                }
            }
            "--backend" => {
                cli.backend = match value()?.as_str() {
                    "auto" => BackendArg::Auto,
                    "gpu" => BackendArg::Gpu,
                    "cpu" => BackendArg::Cpu,
                    other => return Err(format!("unknown backend {other}")),
                }
            }
            "--window" => cli.window = value()?.parse().map_err(|_| "bad --window".to_string())?,
            "--stride" => cli.stride = value()?.parse().map_err(|_| "bad --stride".to_string())?,
            "--max-rows" => {
                cli.max_rows = value()?.parse().map_err(|_| "bad --max-rows".to_string())?
            }
            "--verbose" | "-v" => cli.verbose = true,
            "--help" | "-h" => cli.help = true,
            other => return Err(format!("unknown argument {other} (try --help)")),
        }
        i += 1;
    }
    if cli.file.is_some() && cli.dir.is_some() {
        return Err("--file and --dir are mutually exclusive".into());
    }
    Ok(cli)
}

fn usage() -> &'static str {
    "html_extract [OPTIONS]\n\
     \n\
     Extract the main article text from HTML.\n\
     \n\
     Input (default: stdin):\n\
       --file <PATH>        read one HTML file\n\
       --dir <PATH>         batch-process a directory recursively\n\
     \n\
     Options:\n\
       --model <PATH>       CSR bundle (default: models/html_extract_v5.csr)\n\
       --threshold <F32>    classification threshold (default: 0.5)\n\
       --format <FMT>       text | markdown | json (default: text)\n\
       --backend <B>        auto | gpu | cpu (default: auto)\n\
       --window <N>         sliding window blocks (default: 256)\n\
       --stride <N>         sliding stride (default: 128)\n\
       --max-rows <N>       GPU packed-row budget (default: 131072)\n\
       --verbose, -v        include per-block probabilities in JSON\n\
     \n\
     Server (requires --features serve):\n\
       html_extract serve --host 127.0.0.1 --port 8080 [--model PATH] [--backend auto|gpu|cpu]"
}

#[derive(Clone)]
struct BlockOut {
    tag: String,
    text: String,
    prob: f32,
    kept: bool,
}

struct ExtractResult {
    title: String,
    blocks_total: usize,
    blocks_kept: usize,
    windows: usize,
    parse_ms: f64,
    infer_ms: f64,
    total_ms: f64,
    backend: BackendKind,
    text: String,
    blocks: Vec<BlockOut>,
}

impl ExtractResult {
    fn json(&self, verbose: bool) -> serde_json::Value {
        let blocks: Vec<serde_json::Value> = self
            .blocks
            .iter()
            .map(|b| {
                let mut o = serde_json::json!({
                    "tag": b.tag,
                    "text": b.text,
                    "kept": b.kept,
                });
                if verbose {
                    o["prob"] = serde_json::json!(b.prob);
                }
                o
            })
            .collect();
        serde_json::json!({
            "title": self.title,
            "blocks_total": self.blocks_total,
            "blocks_kept": self.blocks_kept,
            "windows": self.windows,
            "parse_ms": self.parse_ms,
            "infer_ms": self.infer_ms,
            "latency_ms": self.total_ms,
            "backend": self.backend.name(),
            "text": self.text,
            "markdown": self.markdown(),
            "blocks": blocks,
        })
    }
}

struct Extractor {
    bundle: CsrBundle,
    model_name: String,
    model_size_kb: f64,
    backend: BackendKind,
    window: usize,
    stride: usize,
    #[cfg(feature = "gpu")]
    gpu: Option<GpuRunner>,
}

impl Extractor {
    fn new(
        model: &Path,
        backend: BackendArg,
        window: usize,
        stride: usize,
        max_rows: usize,
    ) -> Result<Self, String> {
        let bundle = CsrBundle::load(model)?;
        let model_name = model
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| model.display().to_string());
        let model_size_kb = std::fs::metadata(model)
            .map(|m| m.len() as f64 / 1024.0)
            .unwrap_or(0.0);
        #[cfg(feature = "gpu")]
        let mut gpu = None;
        #[cfg(not(feature = "gpu"))]
        let _ = max_rows;
        #[allow(unused_mut)]
        let mut backend_kind = BackendKind::Cpu;
        match backend {
            BackendArg::Cpu => {}
            BackendArg::Gpu => {
                #[cfg(feature = "gpu")]
                {
                    gpu = Some(GpuRunner::new(&bundle, max_rows)?);
                    backend_kind = BackendKind::Gpu;
                }
                #[cfg(not(feature = "gpu"))]
                return Err("this build has no GPU support; rebuild with --features gpu".into());
            }
            BackendArg::Auto =>
            {
                #[cfg(feature = "gpu")]
                match GpuRunner::new(&bundle, max_rows) {
                    Ok(g) => {
                        gpu = Some(g);
                        backend_kind = BackendKind::Gpu;
                    }
                    Err(e) => eprintln!("GPU unavailable ({e}); falling back to CPU"),
                }
            }
        }
        Ok(Self {
            bundle,
            model_name,
            model_size_kb,
            backend: backend_kind,
            window,
            stride,
            #[cfg(feature = "gpu")]
            gpu,
        })
    }

    fn infer_windows(
        &mut self,
        windows: &[(usize, usize, Document)],
    ) -> Result<Vec<Vec<f32>>, String> {
        match self.backend {
            BackendKind::Cpu => windows
                .iter()
                .map(|(_, _, d)| self.bundle.predict(d))
                .collect(),
            BackendKind::Gpu => {
                #[cfg(feature = "gpu")]
                {
                    self.gpu
                        .as_mut()
                        .ok_or("GPU backend selected but not initialized")?
                        .infer(windows)
                }
                #[cfg(not(feature = "gpu"))]
                Err("GPU backend not built".into())
            }
        }
    }

    /// Parse/featurize pages. Batches are independent, so they run on scoped
    /// threads while keeping the original order; one page stays single-threaded.
    fn parse_pages(&self, htmls: &[&str]) -> Result<Vec<ParsedPage>, String> {
        if htmls.len() < 4 {
            return htmls.iter().map(|h| parse_one(h)).collect();
        }
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(htmls.len());
        // Dynamic queue: pages have very uneven sizes, so static chunks leave
        // one thread doing most of the work.
        let next = std::sync::atomic::AtomicUsize::new(0);
        let collected: std::sync::Mutex<Vec<(usize, Result<ParsedPage, String>)>> =
            std::sync::Mutex::new(Vec::with_capacity(htmls.len()));
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= htmls.len() {
                            break;
                        }
                        let r = parse_one(htmls[i]);
                        collected.lock().unwrap().push((i, r));
                    }
                });
            }
        });
        let mut done = collected.into_inner().unwrap();
        done.sort_by_key(|(i, _)| *i);
        let mut out = Vec::with_capacity(done.len());
        for (_, r) in done {
            out.push(r?);
        }
        Ok(out)
    }

    fn extract_many(
        &mut self,
        htmls: &[&str],
        threshold: f32,
    ) -> Result<Vec<ExtractResult>, String> {
        let parsed = self.parse_pages(htmls)?;
        let per_doc: Vec<Vec<(usize, usize, Document)>> = parsed
            .iter()
            .map(|p| make_windows(&p.doc, self.window, self.stride))
            .collect::<Result<_, _>>()?;
        let flat: Vec<(usize, usize, Document)> =
            per_doc.iter().flat_map(|w| w.iter().cloned()).collect();
        let total_windows = flat.len().max(1);
        let t = Instant::now();
        let logits = self.infer_windows(&flat)?;
        let infer_ms = t.elapsed().as_secs_f64() * 1000.0;
        let mut out = Vec::with_capacity(parsed.len());
        let mut cursor = 0usize;
        for (p, wins) in parsed.iter().zip(&per_doc) {
            let n = wins.len();
            let window_logits = &logits[cursor..cursor + n];
            cursor += n;
            let agg = aggregate_window_logits(wins, window_logits, p.doc.blocks.len())?;
            let share = infer_ms * n as f64 / total_windows as f64;
            out.push(self.build_result(&p.doc, &agg, threshold, p.parse_ms, share, n));
        }
        Ok(out)
    }

    fn extract_one(&mut self, html: &str, threshold: f32) -> Result<ExtractResult, String> {
        self.extract_many(&[html], threshold)?
            .into_iter()
            .next()
            .ok_or_else(|| "no extraction result".to_string())
    }

    /// Stage-by-stage profile of the batch HTTP pipeline on a saved request.
    fn bench_host(&mut self, json_path: &str) -> Result<(), String> {
        let raw =
            std::fs::read_to_string(json_path).map_err(|e| format!("read {json_path}: {e}"))?;
        let t = Instant::now();
        let req: BenchReq =
            serde_json::from_str(&raw).map_err(|e| format!("parse batch json: {e}"))?;
        let json_ms = t.elapsed().as_secs_f64() * 1000.0;
        let n = req.items.len();

        let htmls: Vec<&str> = req.items.iter().map(|i| i.html.as_str()).collect();
        let t = Instant::now();
        let parsed = self.parse_pages(&htmls)?;
        let parse_wall = t.elapsed().as_secs_f64() * 1000.0;
        let parse_ms: f64 = parsed.iter().map(|p| p.parse_ms).sum();
        let feature_ms: f64 = parsed.iter().map(|p| p.feature_ms).sum();

        let t = Instant::now();
        let per_doc: Vec<Vec<(usize, usize, Document)>> = parsed
            .iter()
            .map(|p| make_windows(&p.doc, self.window, self.stride))
            .collect::<Result<_, _>>()?;
        let windows_ms = t.elapsed().as_secs_f64() * 1000.0;

        let flat: Vec<(usize, usize, Document)> =
            per_doc.iter().flat_map(|w| w.iter().cloned()).collect();
        let t = Instant::now();
        let logits = self.infer_windows(&flat)?;
        let gpu_ms = t.elapsed().as_secs_f64() * 1000.0;

        let t = Instant::now();
        let mut cursor = 0usize;
        let mut bytes = 0usize;
        for (p, wins) in parsed.iter().zip(&per_doc) {
            let d = &p.doc;
            let k = wins.len();
            let agg = aggregate_window_logits(wins, &logits[cursor..cursor + k], d.blocks.len())?;
            cursor += k;
            let r = self.build_result(d, &agg, DEFAULT_THRESHOLD, 0.0, 0.0, k);
            let item = serde_json::json!({
                "text": r.text,
                "blocks_total": r.blocks_total,
                "blocks_kept": r.blocks_kept,
                "windows": k,
            });
            bytes += serde_json::to_string(&item)
                .map_err(|e| e.to_string())?
                .len();
        }
        let agg_ms = t.elapsed().as_secs_f64() * 1000.0;

        println!(
            "# host pipeline profile: {json_path} ({n} pages, {} windows)",
            flat.len()
        );
        println!();
        println!("| Stage | total ms | ms/page | % of total |");
        println!("|---|---:|---:|---:|");
        let stages = [
            ("JSON request deserialize", json_ms),
            ("Parse + 128 features (parallel wall)", parse_wall),
            ("Window packing", windows_ms),
            ("GPU forward (RADV)", gpu_ms),
            ("Aggregate + format + JSON serialize", agg_ms),
        ];
        let total = json_ms + parse_wall + windows_ms + gpu_ms + agg_ms;
        for (name, ms) in stages {
            println!(
                "| {name} | {ms:.2} | {:.4} | {:.1}% |",
                ms / n as f64,
                100.0 * ms / total.max(1e-9)
            );
        }
        println!(
            "| **Total end-to-end** | **{total:.2}** | **{:.4}** | **100%** |",
            total / n as f64
        );
        println!();
        println!(
            "parse/feature CPU work: parse={parse_ms:.2} ms ({:.4} ms/page), features={feature_ms:.2} ms ({:.4} ms/page), parallel efficiency={:.2}x",
            parse_ms / n as f64,
            feature_ms / n as f64,
            (parse_ms + feature_ms) / parse_wall.max(1e-9)
        );
        println!("response JSON bytes={bytes} windows={}", flat.len());
        Ok(())
    }

    fn build_result(
        &self,
        doc: &Document,
        logits: &[f32],
        threshold: f32,
        parse_ms: f64,
        infer_ms: f64,
        windows: usize,
    ) -> ExtractResult {
        let mut blocks = Vec::with_capacity(doc.blocks.len());
        let capacity: usize = doc
            .blocks
            .iter()
            .zip(logits)
            .filter(|&(_, &z)| sigmoid(z) >= threshold)
            .map(|(b, _)| b.text.len() + 2)
            .sum();
        let mut text = String::with_capacity(capacity);
        for (b, &z) in doc.blocks.iter().zip(logits) {
            let prob = sigmoid(z);
            let kept = prob >= threshold;
            if kept {
                if !text.is_empty() {
                    text.push_str("\n\n");
                }
                text.push_str(&b.text);
            }
            blocks.push(BlockOut {
                tag: b.tag.clone(),
                text: b.text.clone(),
                prob,
                kept,
            });
        }
        let title = blocks
            .iter()
            .find(|b| b.kept && matches!(b.tag.as_str(), "h1" | "h2" | "h3"))
            .map(|b| b.text.clone())
            .unwrap_or_default();
        ExtractResult {
            title,
            blocks_total: blocks.len(),
            blocks_kept: blocks.iter().filter(|b| b.kept).count(),
            windows,
            parse_ms,
            infer_ms,
            total_ms: parse_ms + infer_ms,
            backend: self.backend,
            text,
            blocks,
        }
    }
}

impl ExtractResult {
    /// Render markdown on demand (text/JSON requests never pay for it).
    fn markdown(&self) -> String {
        let mut out = String::new();
        for b in self.blocks.iter().filter(|b| b.kept) {
            out.push_str(&render_block(&b.tag, &b.text));
        }
        out
    }
}

fn render_block(tag: &str, text: &str) -> String {
    match tag {
        "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
            let level = tag[1..].parse::<usize>().unwrap_or(1);
            format!("{} {text}\n\n", "#".repeat(level))
        }
        "blockquote" => format!("> {}\n\n", text.replace('\n', "\n> ")),
        "li" => format!("- {text}\n"),
        _ => format!("{text}\n\n"),
    }
}

/// Reparse every page in `html_dir` and compare the result bitwise with a
/// previously built dataset (the unoptimized baseline).
fn verify_features(
    dataset: &Path,
    html_dir: &Path,
    window: usize,
    stride: usize,
) -> Result<(), String> {
    let ds = Dataset::load(dataset)?;
    let mut pages: std::collections::BTreeMap<String, Vec<&Document>> =
        std::collections::BTreeMap::new();
    for doc in &ds.docs {
        let page = doc.name.split('|').next().unwrap_or(&doc.name).to_string();
        pages.entry(page).or_default().push(doc);
    }
    let (mut compared, mut feat_bad, mut label_bad, mut text_bad, mut missing) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut max_abs = 0.0f32;
    for (page, stored) in &pages {
        let id = page.strip_prefix("wcxb_").unwrap_or(page);
        let path = html_dir.join(format!("{id}.html"));
        let Ok(html) = std::fs::read_to_string(&path) else {
            missing += stored.len();
            continue;
        };
        let doc = parse_document(&html, page.clone())?;
        let fresh = make_windows(&doc, window, stride)?;
        let map: std::collections::HashMap<&str, &Document> =
            fresh.iter().map(|(_, _, d)| (d.name.as_str(), d)).collect();
        for old in stored {
            let Some(new) = map.get(old.name.as_str()) else {
                missing += 1;
                continue;
            };
            for (a, b) in old.blocks.iter().zip(&new.blocks) {
                compared += 1;
                if b.label.is_some() && a.label != b.label {
                    label_bad += 1;
                }
                if a.text != b.text {
                    text_bad += 1;
                }
                for (x, y) in a.features.iter().zip(&b.features) {
                    let d = (x - y).abs();
                    max_abs = max_abs.max(d);
                    if x.to_bits() != y.to_bits() {
                        feat_bad += 1;
                    }
                }
            }
            if old.blocks.len() != new.blocks.len() {
                missing += 1;
            }
        }
    }
    println!(
        "verify-features: pages={} compared_blocks={compared} feature_bit_mismatches={feat_bad} max_abs={max_abs:.3e} label_mismatches={label_bad} text_mismatches={text_bad} missing_windows={missing}",
        pages.len()
    );
    if feat_bad != 0 || label_bad != 0 || text_bad != 0 || missing != 0 {
        return Err("parser/feature parity check failed".into());
    }
    Ok(())
}

fn collect_html(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = std::fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
    for entry in entries {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.is_dir() {
            collect_html(&path, out)?;
        } else if path.extension().is_some_and(|e| e == "html" || e == "htm") {
            out.push(path);
        }
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("verify-features") {
        let get = |flag: &str| -> Option<String> {
            args.iter()
                .position(|a| a == flag)
                .and_then(|i| args.get(i + 1))
                .cloned()
        };
        let dataset =
            PathBuf::from(get("--dataset").ok_or("verify-features needs --dataset PATH")?);
        let html_dir =
            PathBuf::from(get("--html-dir").ok_or("verify-features needs --html-dir DIR")?);
        let window = get("--window")
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_WINDOW);
        let stride = get("--stride")
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_STRIDE);
        return verify_features(&dataset, &html_dir, window, stride);
    }
    if args.first().map(String::as_str) == Some("bench-host") {
        let get = |flag: &str| -> Option<String> {
            args.iter()
                .position(|a| a == flag)
                .and_then(|i| args.get(i + 1))
                .cloned()
        };
        let json = get("--batch-json").ok_or("bench-host needs --batch-json PATH")?;
        let model = PathBuf::from(get("--model").unwrap_or_else(|| DEFAULT_MODEL.to_string()));
        let backend = match get("--backend").as_deref().unwrap_or("auto") {
            "gpu" => BackendArg::Gpu,
            "cpu" => BackendArg::Cpu,
            _ => BackendArg::Auto,
        };
        let max_rows = get("--max-rows")
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_MAX_ROWS);
        let mut ex = Extractor::new(&model, backend, DEFAULT_WINDOW, DEFAULT_STRIDE, max_rows)?;
        return ex.bench_host(&json);
    }
    if args.first().map(String::as_str) == Some("serve") {
        #[cfg(feature = "serve")]
        {
            return serve::run(&args[1..]);
        }
        #[cfg(not(feature = "serve"))]
        return Err("serve mode requires building with --features serve".into());
    }
    let cli = parse_cli(&args)?;
    if cli.help {
        println!("{}", usage());
        return Ok(());
    }
    let mut ex = Extractor::new(
        &cli.model,
        cli.backend,
        cli.window,
        cli.stride,
        cli.max_rows,
    )?;
    eprintln!(
        "html_extract: model={} ({:.2} KB) backend={} threshold={:.2}",
        ex.model_name,
        ex.model_size_kb,
        ex.backend.name(),
        cli.threshold
    );

    let print_result =
        |r: &ExtractResult, name: Option<&str>, verbose: bool| -> Result<(), String> {
            match cli.format {
                Format::Text => {
                    if let Some(n) = name {
                        println!("### {n}");
                    }
                    println!("{}", r.text);
                }
                Format::Markdown => {
                    if let Some(n) = name {
                        println!("## {n}\n");
                    }
                    print!("{}", r.markdown());
                }
                Format::Json => {
                    let mut v = r.json(verbose);
                    if let Some(n) = name {
                        v["file"] = serde_json::json!(n);
                    }
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&v).map_err(|e| e.to_string())?
                    );
                }
            }
            Ok(())
        };

    if let Some(dir) = &cli.dir {
        let mut files = Vec::new();
        collect_html(dir, &mut files)?;
        files.sort();
        if files.is_empty() {
            return Err(format!("no .html files under {}", dir.display()));
        }
        for path in files {
            let html = std::fs::read_to_string(&path)
                .map_err(|e| format!("read {}: {e}", path.display()))?;
            let r = ex.extract_one(&html, cli.threshold)?;
            print_result(&r, Some(&path.display().to_string()), cli.verbose)?;
        }
        return Ok(());
    }
    let html = if let Some(path) = &cli.file {
        std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?
    } else {
        let mut s = String::new();
        std::io::stdin()
            .read_to_string(&mut s)
            .map_err(|e| format!("read stdin: {e}"))?;
        s
    };
    let r = ex.extract_one(&html, cli.threshold)?;
    print_result(&r, None, cli.verbose)
}

// ---------------------------------------------------------------------------
// HTTP + OpenAPI server (feature = "serve")
// ---------------------------------------------------------------------------

#[cfg(feature = "serve")]
mod serve {
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex};
    use std::time::Instant;

    use axum::extract::{DefaultBodyLimit, State};
    use axum::http::StatusCode;
    use axum::response::{Html, IntoResponse, Response};
    use axum::routing::{get, post};
    use axum::{Json, Router};
    use serde::{Deserialize, Serialize};
    use utoipa::{OpenApi, ToSchema};

    use super::{BackendArg, Extractor};

    const MAX_BATCH: usize = 256;
    const MAX_BODY: usize = 64 * 1024 * 1024;

    struct ServeCfg {
        host: String,
        port: u16,
        model: PathBuf,
        backend: BackendArg,
        threshold: f32,
        window: usize,
        stride: usize,
        max_rows: usize,
    }

    fn parse(args: &[String]) -> Result<ServeCfg, String> {
        let mut cfg = ServeCfg {
            host: "127.0.0.1".into(),
            port: 8080,
            model: PathBuf::from(super::DEFAULT_MODEL),
            backend: BackendArg::Auto,
            threshold: super::DEFAULT_THRESHOLD,
            window: super::DEFAULT_WINDOW,
            stride: super::DEFAULT_STRIDE,
            max_rows: super::DEFAULT_MAX_ROWS,
        };
        let mut i = 0;
        while i < args.len() {
            let a = args[i].as_str();
            let mut value = || -> Result<String, String> {
                i += 1;
                args.get(i)
                    .cloned()
                    .ok_or_else(|| format!("{a} needs a value"))
            };
            match a {
                "--host" => cfg.host = value()?,
                "--port" => cfg.port = value()?.parse().map_err(|_| "bad --port")?,
                "--model" => cfg.model = PathBuf::from(value()?),
                "--threshold" => cfg.threshold = value()?.parse().map_err(|_| "bad --threshold")?,
                "--backend" => {
                    cfg.backend = match value()?.as_str() {
                        "auto" => BackendArg::Auto,
                        "gpu" => BackendArg::Gpu,
                        "cpu" => BackendArg::Cpu,
                        other => return Err(format!("unknown backend {other}")),
                    }
                }
                "--window" => cfg.window = value()?.parse().map_err(|_| "bad --window")?,
                "--stride" => cfg.stride = value()?.parse().map_err(|_| "bad --stride")?,
                "--max-rows" => cfg.max_rows = value()?.parse().map_err(|_| "bad --max-rows")?,
                "--help" | "-h" => {
                    println!(
                        "html_extract serve [--host H] [--port N] [--model PATH] [--backend auto|gpu|cpu] [--threshold F] [--window N] [--stride N] [--max-rows N]"
                    );
                    std::process::exit(0);
                }
                other => return Err(format!("unknown serve argument {other}")),
            }
            i += 1;
        }
        Ok(cfg)
    }

    #[derive(Clone)]
    struct AppState {
        ex: Arc<Mutex<Extractor>>,
        model_name: String,
        model_size_kb: f64,
        backend: String,
        threshold: f32,
    }

    #[derive(Serialize, ToSchema)]
    struct HealthResponse {
        status: String,
        model: String,
        size_kb: f64,
        backend: String,
        threshold: f32,
    }

    #[derive(Deserialize, ToSchema)]
    struct ExtractRequest {
        html: String,
        threshold: Option<f32>,
        format: Option<String>,
        include_blocks: Option<bool>,
    }

    #[derive(Serialize, ToSchema)]
    struct BlockJson {
        tag: String,
        text: String,
        prob: f32,
        kept: bool,
    }

    #[derive(Serialize, ToSchema)]
    struct ExtractResponse {
        text: String,
        blocks_total: usize,
        blocks_kept: usize,
        windows: usize,
        parse_ms: f64,
        infer_ms: f64,
        total_ms: f64,
        backend: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        blocks: Option<Vec<BlockJson>>,
    }

    #[derive(Deserialize, ToSchema)]
    struct BatchItem {
        id: Option<String>,
        html: String,
    }

    #[derive(Deserialize, ToSchema)]
    struct BatchRequest {
        items: Vec<BatchItem>,
        threshold: Option<f32>,
        format: Option<String>,
    }

    #[derive(Serialize, ToSchema)]
    struct BatchItemResponse {
        id: Option<String>,
        text: String,
        blocks_total: usize,
        blocks_kept: usize,
        windows: usize,
        #[serde(skip_serializing_if = "Option::is_none")]
        blocks: Option<Vec<BlockJson>>,
    }

    #[derive(Serialize, ToSchema)]
    struct BatchResponse {
        items: Vec<BatchItemResponse>,
        total_ms: f64,
        ms_per_page: f64,
        windows: usize,
        backend: String,
    }

    #[derive(Serialize, ToSchema)]
    struct ErrorResponse {
        error: String,
    }

    struct ApiError {
        status: StatusCode,
        message: String,
    }

    impl ApiError {
        fn bad(message: impl Into<String>) -> Self {
            Self {
                status: StatusCode::BAD_REQUEST,
                message: message.into(),
            }
        }
        fn internal(message: impl Into<String>) -> Self {
            Self {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                message: message.into(),
            }
        }
    }

    impl IntoResponse for ApiError {
        fn into_response(self) -> Response {
            (
                self.status,
                Json(ErrorResponse {
                    error: self.message,
                }),
            )
                .into_response()
        }
    }

    fn check_threshold(v: f32) -> Result<f32, ApiError> {
        if (0.0..=1.0).contains(&v) {
            Ok(v)
        } else {
            Err(ApiError::bad("threshold must be in [0, 1]"))
        }
    }

    fn block_json(r: &super::ExtractResult) -> Vec<BlockJson> {
        r.blocks
            .iter()
            .map(|b| BlockJson {
                tag: b.tag.clone(),
                text: b.text.clone(),
                prob: b.prob,
                kept: b.kept,
            })
            .collect()
    }

    fn response_for(
        r: &super::ExtractResult,
        format: &str,
        include_blocks: bool,
    ) -> Result<ExtractResponse, ApiError> {
        let text = match format {
            "text" => r.text.clone(),
            "markdown" | "md" => r.markdown(),
            "blocks" => String::new(),
            other => return Err(ApiError::bad(format!("unknown format {other}"))),
        };
        Ok(ExtractResponse {
            text,
            blocks_total: r.blocks_total,
            blocks_kept: r.blocks_kept,
            windows: r.windows,
            parse_ms: r.parse_ms,
            infer_ms: r.infer_ms,
            total_ms: r.total_ms,
            backend: r.backend.name().to_string(),
            blocks: (include_blocks || format == "blocks").then(|| block_json(r)),
        })
    }

    #[utoipa::path(
        get,
        path = "/health",
        responses((status = 200, description = "Service health", body = HealthResponse))
    )]
    async fn health(State(st): State<AppState>) -> Json<HealthResponse> {
        Json(HealthResponse {
            status: "ok".into(),
            model: st.model_name.clone(),
            size_kb: st.model_size_kb,
            backend: st.backend.clone(),
            threshold: st.threshold,
        })
    }

    async fn openapi() -> Json<utoipa::openapi::OpenApi> {
        Json(ApiDoc::openapi())
    }

    const DOCS_HTML: &str = r##"<!doctype html>
<html><head><meta charset="utf-8"><title>HTML Extract API</title>
<link rel="stylesheet" href="https://unpkg.com/swagger-ui-dist@5/swagger-ui.css"></head>
<body><div id="swagger-ui"></div>
<script src="https://unpkg.com/swagger-ui-dist@5/swagger-ui-bundle.js"></script>
<script>SwaggerUIBundle({url:"/openapi.json",dom_id:"#swagger-ui"});</script>
</body></html>"##;

    async fn docs() -> Html<&'static str> {
        Html(DOCS_HTML)
    }

    #[utoipa::path(
        post,
        path = "/v1/extract",
        request_body = ExtractRequest,
        responses(
            (status = 200, description = "Extraction result", body = ExtractResponse),
            (status = 400, description = "Bad request", body = ErrorResponse)
        )
    )]
    async fn extract(
        State(st): State<AppState>,
        Json(req): Json<ExtractRequest>,
    ) -> Result<Json<ExtractResponse>, ApiError> {
        let threshold = check_threshold(req.threshold.unwrap_or(st.threshold))?;
        let format = req.format.unwrap_or_else(|| "text".into());
        let r = {
            let mut ex = st
                .ex
                .lock()
                .map_err(|_| ApiError::internal("extractor lock poisoned"))?;
            ex.extract_one(&req.html, threshold)
                .map_err(ApiError::bad)?
        };
        Ok(Json(response_for(
            &r,
            &format,
            req.include_blocks.unwrap_or(false),
        )?))
    }

    #[utoipa::path(
        post,
        path = "/v1/extract/batch",
        request_body = BatchRequest,
        responses(
            (status = 200, description = "Batch extraction result", body = BatchResponse),
            (status = 400, description = "Bad request", body = ErrorResponse)
        )
    )]
    async fn extract_batch(
        State(st): State<AppState>,
        Json(req): Json<BatchRequest>,
    ) -> Result<Json<BatchResponse>, ApiError> {
        if req.items.is_empty() {
            return Err(ApiError::bad("items must not be empty"));
        }
        if req.items.len() > MAX_BATCH {
            return Err(ApiError::bad(format!(
                "batch has {} items; the maximum is {MAX_BATCH}",
                req.items.len()
            )));
        }
        let threshold = check_threshold(req.threshold.unwrap_or(st.threshold))?;
        let format = req.format.unwrap_or_else(|| "text".into());
        let htmls: Vec<&str> = req.items.iter().map(|i| i.html.as_str()).collect();
        let t0 = Instant::now();
        let results = {
            let mut ex = st
                .ex
                .lock()
                .map_err(|_| ApiError::internal("extractor lock poisoned"))?;
            ex.extract_many(&htmls, threshold).map_err(ApiError::bad)?
        };
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut items = Vec::with_capacity(results.len());
        let mut windows = 0usize;
        for (item, r) in req.items.iter().zip(&results) {
            windows += r.windows;
            let resp = response_for(r, &format, format == "blocks")?;
            items.push(BatchItemResponse {
                id: item.id.clone(),
                text: resp.text,
                blocks_total: resp.blocks_total,
                blocks_kept: resp.blocks_kept,
                windows: resp.windows,
                blocks: resp.blocks,
            });
        }
        let backend = results
            .first()
            .map(|r| r.backend.name().to_string())
            .unwrap_or_else(|| st.backend.clone());
        Ok(Json(BatchResponse {
            items,
            total_ms,
            ms_per_page: total_ms / results.len().max(1) as f64,
            windows,
            backend,
        }))
    }

    #[derive(OpenApi)]
    #[openapi(
        paths(health, extract, extract_batch),
        components(schemas(
            HealthResponse,
            ExtractRequest,
            ExtractResponse,
            BlockJson,
            BatchItem,
            BatchRequest,
            BatchItemResponse,
            BatchResponse,
            ErrorResponse
        )),
        info(
            title = "HTML Article Extractor API",
            version = "1.0.0",
            description = "Deterministic DOM-block article/boilerplate classification over a compact 1-bit CSR model."
        )
    )]
    struct ApiDoc;

    /// Replace axum's plain-text body-limit rejection with a JSON error.
    async fn json_rejection(resp: Response) -> Response {
        if resp.status() == StatusCode::PAYLOAD_TOO_LARGE {
            (
                StatusCode::PAYLOAD_TOO_LARGE,
                Json(ErrorResponse {
                    error: format!("request body exceeds the {MAX_BODY}-byte limit"),
                }),
            )
                .into_response()
        } else {
            resp
        }
    }

    fn router(state: AppState) -> Router {
        Router::new()
            .route("/health", get(health))
            .route("/openapi.json", get(openapi))
            .route("/docs", get(docs))
            .route("/v1/extract", post(extract))
            .route("/v1/extract/batch", post(extract_batch))
            .layer(DefaultBodyLimit::max(MAX_BODY))
            .layer(axum::middleware::map_response(json_rejection))
            .with_state(state)
    }

    async fn shutdown_signal() {
        let ctrl_c = async {
            let _ = tokio::signal::ctrl_c().await;
        };
        #[cfg(unix)]
        let terminate = async {
            if let Ok(mut s) =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            {
                s.recv().await;
            }
        };
        #[cfg(not(unix))]
        let terminate = std::future::pending::<()>();
        tokio::select! {
            _ = ctrl_c => {},
            _ = terminate => {},
        }
        eprintln!("html_extract serve: shutting down");
    }

    pub fn run(args: &[String]) -> Result<(), String> {
        let cfg = parse(args)?;
        let ex = Extractor::new(
            &cfg.model,
            cfg.backend,
            cfg.window,
            cfg.stride,
            cfg.max_rows,
        )?;
        let state = AppState {
            model_name: ex.model_name.clone(),
            model_size_kb: ex.model_size_kb,
            backend: ex.backend.name().to_string(),
            threshold: cfg.threshold,
            ex: Arc::new(Mutex::new(ex)),
        };
        let app = router(state);
        let host = cfg.host.clone();
        let port = cfg.port;
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .map_err(|e| format!("tokio runtime: {e}"))?;
        runtime.block_on(async move {
            let listener = tokio::net::TcpListener::bind((host.as_str(), port))
                .await
                .map_err(|e| format!("bind {host}:{port}: {e}"))?;
            eprintln!(
                "html_extract serve: http://{host}:{port}  (Swagger UI at /docs, OpenAPI at /openapi.json)"
            );
            axum::serve(listener, app)
                .with_graceful_shutdown(shutdown_signal())
                .await
                .map_err(|e| format!("server: {e}"))
        })
    }
}
