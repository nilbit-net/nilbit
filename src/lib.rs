//! NILBIT inference: pure-Rust forward passes for 1-bit block-sparse CSR
//! models (HTML article extraction and license-plate recognition).
//!
//! Training code is not part of this crate; only model loading, feature
//! extraction and inference (CPU everywhere, optional `wgpu` GPU for the
//! HTML extractor) live here.

pub mod alpr;
pub mod engine;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod html_extract;
#[cfg(feature = "gpu")]
pub mod html_extract_gpu;

pub use engine::{AlprPipeline, Block, Extraction, HtmlExtractor, PlateResult};
