//! Embedding facade for the NILBIT inference engine.
//!
//! Two ready-to-use pipelines over the exported CSR bundles:
//!
//! - [`HtmlExtractor`] — article-text extraction from HTML (CPU, or GPU with
//!   the `gpu` feature).
//! - [`AlprPipeline`] — license-plate recognition (zoomer → refiner → OCR).
//!
//! ```no_run
//! use nilbit::HtmlExtractor;
//!
//! let mut ex = HtmlExtractor::load("models/html_extract_v5.csr")?;
//! let out = ex.extract_text("<html>…</html>")?;
//! # Ok::<(), String>(())
//! ```
//!
//! Cross-compiling for edge devices (e.g. ARM Linux) only needs the CPU
//! path — the default feature set — see the README.

use std::path::Path;

use crate::alpr::Image;
use crate::alpr::infer::run_pipeline_deskew;
use crate::html_extract::{
    CsrBundle, aggregate_window_logits, make_windows, parse_document, sigmoid,
};

/// Default classification threshold for the shipped HTML bundles.
pub const DEFAULT_THRESHOLD: f32 = 0.5;
/// Default sliding-window size (blocks) for HTML extraction.
pub const DEFAULT_WINDOW: usize = 256;
/// Default sliding-window stride (blocks) for HTML extraction.
pub const DEFAULT_STRIDE: usize = 128;

/// One classified HTML block.
#[derive(Debug, Clone)]
pub struct Block {
    pub tag: String,
    pub text: String,
    pub prob: f32,
    pub kept: bool,
}

/// Extraction result for one HTML document.
#[derive(Debug, Clone)]
pub struct Extraction {
    pub title: String,
    pub text: String,
    pub blocks: Vec<Block>,
}

/// HTML article extractor over an exported CSR bundle.
pub struct HtmlExtractor {
    bundle: CsrBundle,
    threshold: f32,
    window: usize,
    stride: usize,
    #[cfg(feature = "gpu")]
    gpu: Option<crate::html_extract_gpu::GpuRunner>,
}

impl HtmlExtractor {
    /// Load a bundle for CPU inference.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        Ok(Self {
            bundle: CsrBundle::load(path.as_ref())?,
            threshold: DEFAULT_THRESHOLD,
            window: DEFAULT_WINDOW,
            stride: DEFAULT_STRIDE,
            #[cfg(feature = "gpu")]
            gpu: None,
        })
    }

    /// Load a bundle for GPU inference (requires the `gpu` feature).
    #[cfg(feature = "gpu")]
    pub fn load_gpu(path: impl AsRef<Path>) -> Result<Self, String> {
        let bundle = CsrBundle::load(path.as_ref())?;
        let gpu = crate::html_extract_gpu::GpuRunner::new(&bundle, 131_072)?;
        Ok(Self {
            bundle,
            threshold: DEFAULT_THRESHOLD,
            window: DEFAULT_WINDOW,
            stride: DEFAULT_STRIDE,
            gpu: Some(gpu),
        })
    }

    pub fn with_threshold(mut self, threshold: f32) -> Self {
        self.threshold = threshold;
        self
    }

    pub fn with_window(mut self, window: usize, stride: usize) -> Self {
        self.window = window;
        self.stride = stride;
        self
    }

    /// Classify every block of one HTML document.
    pub fn extract(&mut self, html: &str) -> Result<Extraction, String> {
        let doc = parse_document(html, "")?;
        let wins = make_windows(&doc, self.window, self.stride)?;
        let logits: Vec<Vec<f32>> = {
            #[cfg(feature = "gpu")]
            {
                if let Some(gpu) = self.gpu.as_mut() {
                    gpu.infer(&wins)?
                } else {
                    wins.iter()
                        .map(|(_, _, d)| self.bundle.predict(d))
                        .collect::<Result<_, _>>()?
                }
            }
            #[cfg(not(feature = "gpu"))]
            {
                wins.iter()
                    .map(|(_, _, d)| self.bundle.predict(d))
                    .collect::<Result<_, _>>()?
            }
        };
        let agg = aggregate_window_logits(&wins, &logits, doc.blocks.len())?;

        let mut blocks = Vec::with_capacity(doc.blocks.len());
        let mut text = String::new();
        for (b, &z) in doc.blocks.iter().zip(&agg) {
            let prob = sigmoid(z);
            let kept = prob >= self.threshold;
            if kept {
                if !text.is_empty() {
                    text.push_str("\n\n");
                }
                text.push_str(&b.text);
            }
            blocks.push(Block {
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
        Ok(Extraction {
            title,
            text,
            blocks,
        })
    }

    /// Extract just the article text.
    pub fn extract_text(&mut self, html: &str) -> Result<String, String> {
        Ok(self.extract(html)?.text)
    }
}

/// Plate-recognition result.
#[derive(Debug, Clone)]
pub struct PlateResult {
    pub text: String,
    /// Normalized plate box `[cx, cy, w, h]` in image coordinates.
    pub bbox: [f32; 4],
    pub confidence: f32,
}

/// Three-stage ALPR pipeline (zoomer → refiner → CTC OCR).
pub struct AlprPipeline {
    zoom: CsrBundle,
    refine: Option<CsrBundle>,
    ocr: CsrBundle,
    pad: f32,
    two_line: bool,
    deskew: bool,
}

impl AlprPipeline {
    /// Load stage bundles. `refine` may be `None` to skip corner refinement.
    /// Defaults: +30% crop padding, single-line plates, deskew on.
    pub fn load(
        zoom: impl AsRef<Path>,
        refine: Option<impl AsRef<Path>>,
        ocr: impl AsRef<Path>,
    ) -> Result<Self, String> {
        Ok(Self {
            zoom: CsrBundle::load(zoom.as_ref())?,
            refine: refine.map(|p| CsrBundle::load(p.as_ref())).transpose()?,
            ocr: CsrBundle::load(ocr.as_ref())?,
            pad: 0.3,
            two_line: false,
            deskew: true,
        })
    }

    pub fn with_padding(mut self, pad: f32) -> Self {
        self.pad = pad;
        self
    }

    pub fn with_two_line(mut self, two_line: bool) -> Self {
        self.two_line = two_line;
        self
    }

    pub fn without_deskew(mut self) -> Self {
        self.deskew = false;
        self
    }

    /// Run the pipeline on a grayscale image.
    pub fn run(&self, image: &Image) -> PlateResult {
        let r = run_pipeline_deskew(
            &self.zoom,
            self.refine.as_ref(),
            &self.ocr,
            image,
            self.pad,
            self.two_line,
            self.deskew,
        );
        PlateResult {
            text: r.text,
            bbox: r.zoom_bbox,
            confidence: r.zoom_conf,
        }
    }

    /// Load an image file and run the pipeline on it.
    pub fn run_path(&self, path: impl AsRef<Path>) -> Result<PlateResult, String> {
        Ok(self.run(&Image::load(path)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest_model(name: &str) -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join(name)
    }

    #[test]
    fn html_extractor_loads_and_extracts() {
        let mut ex = HtmlExtractor::load(manifest_model("html_extract_v5.csr")).unwrap();
        let html = "<html><body><nav>Home | About | Contact</nav>\
                    <h1>Real Heading</h1>\
                    <p>This is a substantial paragraph of genuine article prose \
                    with enough words to look like real content here today.</p>\
                    <footer>Copyright nobody</footer></body></html>";
        let out = ex.extract(html).unwrap();
        assert!(!out.blocks.is_empty());
        assert!(out.blocks.iter().all(|b| b.prob.is_finite()));
    }

    #[test]
    fn alpr_pipeline_loads_bundles_and_runs() {
        let pipe = AlprPipeline::load(
            manifest_model("alpr_zoomer_v3.csr"),
            Some(manifest_model("alpr_refiner.csr")),
            manifest_model("alpr_ocr_v3.csr"),
        )
        .unwrap();
        let img = Image::new(320, 240, 200);
        let r = pipe.run(&img);
        assert!(r.confidence.is_finite());
        assert!(r.bbox.iter().all(|v| v.is_finite()));
    }
}
