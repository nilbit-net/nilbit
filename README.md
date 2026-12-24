# nilbit

Pure-Rust inference for NILBIT 1-bit block-sparse CSR models. No Python, no
training code — this repository contains only model loading, hand-crafted
feature extraction, and the forward passes (CPU everywhere; optional `wgpu`
GPU path for the HTML extractor).

- Website: [nilbit.net](https://nilbit.net)
- License: MIT OR Apache-2.0

## Binaries

### `html_extract` — web article extraction

Extracts the main article text from an HTML page with a 90% block-sparse
1-bit model over 128 hand-crafted block features (256-block sliding windows,
stride 128). Default bundle: `models/html_extract_v5.csr` (65.6 KB,
H=256/FF=512/L=4), threshold 0.5.

Measured on the untouched WCXB test split (502 pages): **F1 0.851**,
precision 0.852 / recall 0.850. GPU forward: 0.67 ms/page at batch 1,
0.16 ms/page at batch 64 (CPU: 12.7 ms/page).

```bash
cargo build --release --features gpu,serve --bin html_extract

./target/release/html_extract --file page.html                  # text (auto backend)
./target/release/html_extract --file page.html --format json --verbose
curl -s https://example.com | ./target/release/html_extract --format markdown

./target/release/html_extract serve --host 127.0.0.1 --port 8080 --backend gpu
# GET /health, /openapi.json, /docs;  POST /v1/extract, /v1/extract/batch
```

### `alpr` — license-plate recognition (CPU)

Three-stage pipeline: zoomer (plate localization, WBF box fusion) → corner
refiner → CTC OCR, all over exported CSR bundles. Default bundles:
`models/alpr_zoomer_v3.csr`, `models/alpr_refiner.csr`,
`models/alpr_ocr_v3.csr` (or `alpr_ocr_v3b.csr`; override with
`--zoom/--refine/--ocr`).

```bash
cargo build --release --bin alpr
./target/release/alpr run --image plate.jpg
```

## Models (`models/`)

| File | Size | Description |
|---|---:|---|
| `html_extract_v5.csr` | 65.6 KB | HTML extractor, H=256 (default) |
| `html_extract_v4.csr` | 44.9 KB | HTML extractor, H=192 (fallback) |
| `alpr_zoomer_v3.csr` | 38 KB | Stage-1 plate zoomer |
| `alpr_refiner.csr` | 40 KB | Stage-2 corner refiner (frozen) |
| `alpr_ocr_v3.csr` | 176 KB | Stage-3 CTC OCR |
| `alpr_ocr_v3b.csr` | 176 KB | Stage-3 CTC OCR, alternate checkpoint |

## Build

```bash
cargo build --release                                   # CPU binaries
cargo build --release --features gpu                    # + GPU HTML inference
cargo build --release --features gpu,serve              # + HTTP/OpenAPI server
cargo test --features gpu
```

All models are exported `BQCSR001` bundles: 1-bit quantized weights stored as
CSR bitmasks with per-row scales, plus dense tensors (norms, biases, heads).
The same bundle format is used by both binaries and is loaded directly from
`models/` (paths are configurable via `--model` / `--zoom` / `--refine` /
`--ocr`).
