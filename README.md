# nilbit

Pure-Rust **inference engine** for NILBIT 1-bit block-sparse CSR models.
This repository is the engine: model loading, hand-crafted feature
extraction, and forward passes (CPU by default; optional `wgpu` GPU path
for the HTML extractor). It is designed to be embedded and cross-compiled —
e.g. for ARM edge devices — not just run as a CLI. No Python, no training
code.

- Website: [nilbit.net](https://nilbit.net)
- License: MIT OR Apache-2.0

## Use as a library

```rust
use nilbit::{HtmlExtractor, AlprPipeline};

// HTML article extraction (models/html_extract_v7.csr, 67.6 KB)
let mut ex = HtmlExtractor::load("models/html_extract_v7.csr")?;
let out = ex.extract(html)?;            // Extraction { title, text, blocks }
let text = ex.extract_text(html)?;      // just the article text

// License-plate recognition (zoomer -> refiner -> CTC OCR)
let pipe = AlprPipeline::load(
    "models/alpr_zoomer_v3.csr",
    Some("models/alpr_refiner.csr"),
    "models/alpr_ocr_v3.csr",
)?;
let plate = pipe.run_path("plate.jpg")?; // PlateResult { text, bbox, confidence }
```

Measured on the untouched WCXB test split (502 pages), the HTML model scores
**F1 0.857** (precision 0.870 / recall 0.844) at threshold 0.5. GPU forward:
0.67 ms/page at batch 1, 0.16 ms/page at batch 64 (CPU: 12.7 ms/page).

Or depend on it from git:

```toml
[dependencies]
nilbit = { git = "https://github.com/nilbit-net/nilbit" }
```

## Cross-compile for edge devices

The default feature set is CPU-only and builds for any target Rust supports:

```bash
rustup target add aarch64-unknown-linux-gnu        # ARM64 (Pi 4/5,64-bit)
rustup target add armv7-unknown-linux-gnueabihf    # ARMv7 (Pi 2/3, 32-bit)
sudo apt-get install gcc-aarch64-linux-gnu gcc-arm-linux-gnueabihf

CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc \
  cargo build --release --target aarch64-unknown-linux-gnu
```

Prebuilt engine binaries for these targets are attached to each
[GitHub release](https://github.com/nilbit-net/nilbit/releases)
(`linux-aarch64`, `linux-armv7`, plus x86_64 desktop builds), each packaging
the CLIs with the bundled `models/`:

```bash
tar xzf nilbit-0.3.0-linux-aarch64.tar.gz
./html_extract --file page.html
./alpr run --image plate.jpg
```

macOS note: release binaries are unsigned; run
`xattr -dr com.apple.quarantine .` after download if Gatekeeper blocks them.

## Models (`models/`)

| File | Size | Description |
|---|---:|---|
| `html_extract_v7.csr` | 67.6 KB | HTML extractor, H=256, page-pooled head (default) |
| `html_extract_v6.csr` | 65.6 KB | HTML extractor, H=256 (previous) |
| `html_extract_v5.csr` | 65.6 KB | HTML extractor, H=256 (previous) |
| `html_extract_v4.csr` | 44.9 KB | HTML extractor, H=192 (fallback) |
| `alpr_zoomer_v3.csr` | 38 KB | Stage-1 plate zoomer |
| `alpr_refiner.csr` | 40 KB | Stage-2 corner refiner (frozen) |
| `alpr_ocr_v3.csr` | 176 KB | Stage-3 CTC OCR |
| `alpr_ocr_v3b.csr` | 176 KB | Stage-3 CTC OCR, alternate checkpoint |

All models are exported `BQCSR001` bundles: 1-bit quantized weights stored as
CSR bitmasks with per-row scales, plus dense tensors (norms, biases, heads).

## Build

```bash
cargo build --release                # CPU-only engine (edge default)
cargo build --release --features gpu # + GPU HTML inference (wgpu)
cargo test --features gpu
```

The `html_extract` / `alpr` command-line binaries (and the `html_extract`
HTTP/OpenAPI server, `serve` feature) are built from the same engine in CI
and distributed via [releases](https://github.com/nilbit-net/nilbit/releases);
their sources are product tooling around the engine and are kept private.
