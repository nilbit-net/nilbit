//! ALPR data pipeline: image utilities, geometry, token features, the CTC
//! alphabet and the on-disk dataset format shared by the prep tool and the
//! trainer.
//!
//! Everything here is pure Rust; images are decoded with the pure-Rust
//! `image` crate and every geometric operation is implemented locally.

pub mod boxcrop;
pub mod infer;

use std::io::Read;
use std::path::Path;

// ---------------------------------------------------------------------------
// Global shapes
// ---------------------------------------------------------------------------

/// Hand-crafted feature dimension per token.
pub const FEAT_DIM: usize = 96;
/// Maximum number of characters in a plate label.
pub const MAX_TEXT: usize = 16;
/// Dataset container magic.
pub const DS_MAGIC: &[u8; 8] = b"ALPRDS01";

/// Stage 1 input resolution.
pub const ZOOM_W: usize = 160;
pub const ZOOM_H: usize = 120;
/// Stage 2 crop resolution.
pub const REFINE_W: usize = 128;
pub const REFINE_H: usize = 64;
/// Stage 3 rectified strip resolution (v1-v3).
pub const OCR_W: usize = 128;
pub const OCR_H: usize = 32;

/// Stage 3 v4 strip resolution & 2-D patch-grid tokenization.
pub const OCR_V4_W: usize = 160;
pub const OCR_V4_H: usize = 48;
pub const OCR_V4_GRID_W: usize = 40;
pub const OCR_V4_GRID_H: usize = 3;
pub const OCR_V4_TOKENS: usize = OCR_V4_GRID_W * OCR_V4_GRID_H; // 120 (40 x 3)
pub const OCR_V4_FRAMES: usize = OCR_V4_GRID_W * 2; // 80 (40 primary + 40 secondary)
pub const OCR_V4_FEAT_DIM: usize = 128; // exact multiple of BLOCK=32 (nb=4)

/// Stage 3 v5 strip: wider and taller 4x16 cells, still within the CTC
/// kernel limit of 96 frames (`grid_w * 2`).
pub const OCR_V5_W: usize = 192;
pub const OCR_V5_H: usize = 64;
pub const OCR_V5_GRID_W: usize = 48;
pub const OCR_V5_GRID_H: usize = 4;
pub const OCR_V5_TOKENS: usize = OCR_V5_GRID_W * OCR_V5_GRID_H; // 192
pub const OCR_V5_FRAMES: usize = OCR_V5_GRID_W * 2; // 96
pub const OCR_V5_FEAT_DIM: usize = 128;

/// Neighbourhood radius for detector layer `layer` when dilated mixing is on.
/// Layer 0 stays local; later layers double the radius, capped at 16 cells.
pub fn mix_dilation(layer: usize, dilated: bool) -> usize {
    if dilated {
        (1usize << layer).min(16)
    } else {
        1
    }
}

/// Stage 1 v5 detector view. 8x8 patches -> 40 x 30 = 1200 tokens.
pub const ZOOM_V5_W: usize = 320;
pub const ZOOM_V5_H: usize = 240;
pub const ZOOM_V5_PATCH: usize = 8;

/// Tokens per sample for each stage (patch grid / strip columns).
pub const ZOOM_TOKENS: usize = (ZOOM_W / 8) * (ZOOM_H / 8); // 20 x 15 = 300
pub const REFINE_TOKENS: usize = (REFINE_W / 8) * (REFINE_H / 8); // 16 x 8 = 128
pub const OCR_TOKENS: usize = OCR_W / 4; // 32 column bands
/// Raw pixels per OCR token (4 x 32).
pub const OCR_RAW_DIM: usize = 4 * OCR_H;

/// Stage-1 grid width for a token count. v1/v3 use 300 tokens on a 20-wide
/// grid; v5 uses 1200 tokens on a 40-wide grid. `override_w > 0` wins.
pub fn zoom_grid_w(tokens: usize, override_w: usize) -> usize {
    if override_w > 0 {
        return override_w;
    }
    if tokens == (ZOOM_V5_W / ZOOM_V5_PATCH) * (ZOOM_V5_H / ZOOM_V5_PATCH) {
        ZOOM_V5_W / ZOOM_V5_PATCH
    } else {
        // 4:3 detector views with square patches: grid_w^2 = tokens * 4/3.
        let scaled = tokens.saturating_mul(4) / 3;
        let width = (scaled as f32).sqrt().round() as usize;
        if width > 0 && width * (width * 3 / 4) == tokens {
            width
        } else {
            ZOOM_W / 8
        }
    }
}

/// Grid width for the 2-D neighbourhood mixer.
pub fn grid_width(stage: u8) -> usize {
    match stage {
        1 => ZOOM_W / 8,
        2 => REFINE_W / 8,
        _ => OCR_TOKENS,
    }
}

pub fn stage_tokens(stage: u8) -> usize {
    match stage {
        1 => ZOOM_TOKENS,
        2 => REFINE_TOKENS,
        _ => OCR_TOKENS,
    }
}

// ---------------------------------------------------------------------------
// CTC alphabet
// ---------------------------------------------------------------------------

fn read_f32s(reader: &mut impl Read, n: usize) -> Result<Vec<f32>, String> {
    let mut raw = vec![0u8; n * 4];
    reader
        .read_exact(&mut raw)
        .map_err(|e| format!("read dataset floats: {e}"))?;
    let mut out = Vec::with_capacity(n);
    for chunk in raw.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(*chunk));
    }
    Ok(out)
}

/// Character table for v1. Index 0 is the CTC blank; characters start at 1.
/// Adding a script in v2 means appending to this table (and bumping
/// `ALPHABET_VERSION`); the trainer only reads `num_classes()`.
pub const SYMBOLS: &[char] = &[
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S',
    'T', 'U', 'V', 'W', 'X', 'Y', 'Z', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '-',
];
pub const ALPHABET_VERSION: u32 = 1;
/// Number of CTC classes including the blank.
pub fn num_classes() -> usize {
    SYMBOLS.len() + 1
}

/// Map a character to its class index (1-based), ignoring unknown ones.
pub fn char_class(c: char) -> Option<u8> {
    let up = c.to_ascii_uppercase();
    SYMBOLS.iter().position(|&s| s == up).map(|i| (i + 1) as u8)
}

/// Encode plate text as CTC class indices, preserving adjacent repeated
/// characters (CTC models repeats via an intervening blank) and dropping
/// unsupported characters.
pub fn ctc_encode(text: &str) -> Vec<u8> {
    text.chars().filter_map(char_class).take(MAX_TEXT).collect()
}

/// Greedy CTC decode: best class per time step, collapse repeats, drop blank.
pub fn ctc_decode(logits: &[f32], t: usize, c: usize) -> String {
    let mut out = String::new();
    let mut last = 0usize;
    for ti in 0..t {
        let row = &logits[ti * c..(ti + 1) * c];
        let mut best = 0usize;
        for k in 1..c {
            if row[k] > row[best] {
                best = k;
            }
        }
        if best != 0
            && best != last
            && let Some(&ch) = SYMBOLS.get(best - 1)
        {
            out.push(ch);
        }
        last = best;
    }
    out
}

/// Reference CTC forward loss (negative log likelihood) in log space.
/// Returns `None` if the label cannot fit in `t` frames.
pub fn ctc_loss(probs: &[f32], t: usize, c: usize, labels: &[u8]) -> Option<f32> {
    let l = labels.len();
    if l == 0 || l > t {
        return None;
    }
    let s = 2 * l + 1;
    let neg_inf = f32::NEG_INFINITY;
    let mut alpha = vec![neg_inf; s];
    let mut next = vec![neg_inf; s];
    alpha[0] = ln(probs[0]);
    if s > 1 {
        alpha[1] = ln(probs[labels[0] as usize]);
    }
    for ti in 1..t {
        next.iter_mut().for_each(|v| *v = neg_inf);
        for si in 0..s {
            if alpha[si] == neg_inf {
                continue;
            }
            let cls = if si % 2 == 0 {
                0
            } else {
                labels[si / 2] as usize
            };
            let p = ln(probs[ti * c + cls]);
            next[si] = logsumexp(next[si], alpha[si] + p);
            if si + 1 < s {
                let cls1 = if (si + 1) % 2 == 0 {
                    0
                } else {
                    labels[si.div_ceil(2)] as usize
                };
                next[si + 1] = logsumexp(next[si + 1], alpha[si] + ln(probs[ti * c + cls1]));
            }
            if si + 2 < s && labels.get(si / 2) != labels.get(si / 2 + 1) && (si + 2) % 2 == 1 {
                next[si + 2] = logsumexp(
                    next[si + 2],
                    alpha[si] + ln(probs[ti * c + labels[(si + 2) / 2] as usize]),
                );
            }
        }
        std::mem::swap(&mut alpha, &mut next);
    }
    let p = logsumexp(alpha[s - 1], if s > 1 { alpha[s - 2] } else { neg_inf });
    Some(-p)
}

fn ln(v: f32) -> f32 {
    if v > 0.0 { v.ln() } else { f32::NEG_INFINITY }
}

fn logsumexp(a: f32, b: f32) -> f32 {
    if a == f32::NEG_INFINITY {
        return b;
    }
    if b == f32::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// Reference CTC loss and gradient w.r.t. logits (log-softmax applied here).
/// Returns `(loss, dlogits)` with `dlogits[t*c + k] = softmax - gamma`.
pub fn ctc_loss_grad(logits: &[f32], t: usize, c: usize, labels: &[u8]) -> Option<(f32, Vec<f32>)> {
    let l = labels.len();
    if l == 0 || l > t {
        return None;
    }
    let s = 2 * l + 1;
    // log-softmax
    let mut lp = vec![0.0f32; t * c];
    for ti in 0..t {
        let row = &logits[ti * c..(ti + 1) * c];
        let m = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let z: f32 = row.iter().map(|&v| (v - m).exp()).sum();
        let lz = m + z.ln();
        for k in 0..c {
            lp[ti * c + k] = logits[ti * c + k] - lz;
        }
    }
    let cls = |st: usize| -> usize {
        if st.is_multiple_of(2) {
            0
        } else {
            labels[st / 2] as usize
        }
    };
    let mut alpha = vec![f32::NEG_INFINITY; t * s];
    alpha[0] = lp[cls(0)];
    if s > 1 {
        alpha[1] = lp[cls(1)];
    }
    for ti in 1..t {
        for st in 0..s {
            let mut a = alpha[(ti - 1) * s + st];
            if st >= 1 {
                a = logsumexp(a, alpha[(ti - 1) * s + st - 1]);
            }
            if st >= 2 && st % 2 == 1 && labels[(st - 1) / 2] != labels[(st - 3) / 2] {
                a = logsumexp(a, alpha[(ti - 1) * s + st - 2]);
            }
            alpha[ti * s + st] = a + lp[ti * c + cls(st)];
        }
    }
    let loglik = logsumexp(alpha[(t - 1) * s + s - 1], alpha[(t - 1) * s + s - 2]);
    if !loglik.is_finite() {
        return None;
    }
    let mut beta = vec![f32::NEG_INFINITY; t * s];
    beta[(t - 1) * s + s - 1] = 0.0;
    if s > 1 {
        beta[(t - 1) * s + s - 2] = 0.0;
    }
    for ti in (0..t - 1).rev() {
        for st in 0..s {
            let mut b = beta[(ti + 1) * s + st] + lp[(ti + 1) * c + cls(st)];
            if st + 1 < s {
                b = logsumexp(
                    b,
                    beta[(ti + 1) * s + st + 1] + lp[(ti + 1) * c + cls(st + 1)],
                );
            }
            if st + 2 < s && (st + 2) % 2 == 1 && labels[st.div_ceil(2)] != labels[(st - 1) / 2] {
                b = logsumexp(
                    b,
                    beta[(ti + 1) * s + st + 2] + lp[(ti + 1) * c + cls(st + 2)],
                );
            }
            beta[ti * s + st] = b;
        }
    }
    let mut dlogits = vec![0.0f32; t * c];
    for ti in 0..t {
        for k in 0..c {
            let mut gamma = 0.0f32;
            for st in 0..s {
                if cls(st) == k {
                    gamma += (alpha[ti * s + st] + beta[ti * s + st] - loglik).exp();
                }
            }
            dlogits[ti * c + k] = lp[ti * c + k].exp() - gamma;
        }
    }
    Some((-loglik, dlogits))
}

// ---------------------------------------------------------------------------
// Deterministic RNG
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct Rng(pub u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }
    pub fn pick(&mut self, n: usize) -> usize {
        (self.next_u64() % n.max(1) as u64) as usize
    }
    pub fn normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

// ---------------------------------------------------------------------------
// Grayscale images
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Image {
    pub w: usize,
    pub h: usize,
    pub gray: Vec<u8>,
}

impl Image {
    pub fn new(w: usize, h: usize, fill: u8) -> Self {
        Self {
            w,
            h,
            gray: vec![fill; w * h],
        }
    }

    pub fn from_gray(w: usize, h: usize, gray: Vec<u8>) -> Self {
        Self { w, h, gray }
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        // Sniff the container from the bytes. Some plate files are JPEG even
        // when the extension says `.png`, and `image::open` trusts the suffix.
        let bytes = std::fs::read(path.as_ref())
            .map_err(|e| format!("read {}: {e}", path.as_ref().display()))?;
        Self::decode(&bytes).map_err(|e| format!("decode {}: {e}", path.as_ref().display()))
    }

    /// Decode an encoded image (JPEG/PNG/...) from memory.
    ///
    /// Phone JPEGs often store pixels sideways and record the upright
    /// orientation in EXIF. Plate boxes are annotated on the upright view,
    /// so the decoder applies that orientation before returning pixels.
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        let cursor = std::io::Cursor::new(bytes);
        let mut decoder = image::ImageReader::new(cursor)
            .with_guessed_format()
            .map_err(|e| format!("decode image: {e}"))?
            .into_decoder()
            .map_err(|e| format!("decode image: {e}"))?;
        let orientation = image::ImageDecoder::orientation(&mut decoder)
            .unwrap_or(image::metadata::Orientation::NoTransforms);
        let mut img =
            image::DynamicImage::from_decoder(decoder).map_err(|e| format!("decode image: {e}"))?;
        img.apply_orientation(orientation);
        let luma = img.to_luma8();
        let (w, h) = luma.dimensions();
        Ok(Self {
            w: w as usize,
            h: h as usize,
            gray: luma.into_raw(),
        })
    }

    pub fn save_ppm(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let mut out = format!("P5\n{} {}\n255\n", self.w, self.h).into_bytes();
        out.extend_from_slice(&self.gray);
        std::fs::write(path.as_ref(), out).map_err(|e| format!("write ppm: {e}"))
    }

    /// Save as PNG via the `image` crate.
    pub fn save_png(&self, path: impl AsRef<Path>) -> Result<(), String> {
        image::save_buffer(
            path.as_ref(),
            &self.gray,
            self.w as u32,
            self.h as u32,
            image::ColorType::L8,
        )
        .map_err(|e| format!("write png: {e}"))
    }

    #[inline]
    pub fn at(&self, x: i64, y: i64) -> u8 {
        let x = x.clamp(0, self.w as i64 - 1) as usize;
        let y = y.clamp(0, self.h as i64 - 1) as usize;
        self.gray[y * self.w + x]
    }

    #[inline]
    pub fn atf(&self, x: f32, y: f32) -> f32 {
        let x = x.clamp(0.0, self.w as f32 - 1.0);
        let y = y.clamp(0.0, self.h as f32 - 1.0);
        let x0 = x.floor() as usize;
        let y0 = y.floor() as usize;
        let x1 = (x0 + 1).min(self.w - 1);
        let y1 = (y0 + 1).min(self.h - 1);
        let fx = x - x0 as f32;
        let fy = y - y0 as f32;
        let g = |xx: usize, yy: usize| self.gray[yy * self.w + xx] as f32;
        let top = g(x0, y0) * (1.0 - fx) + g(x1, y0) * fx;
        let bot = g(x0, y1) * (1.0 - fx) + g(x1, y1) * fx;
        top * (1.0 - fy) + bot * fy
    }

    /// Bilinear resize.
    pub fn resize(&self, w: usize, h: usize) -> Image {
        let mut out = vec![0u8; w * h];
        let sx = if w > 1 {
            (self.w - 1) as f32 / (w - 1) as f32
        } else {
            0.0
        };
        let sy = if h > 1 {
            (self.h - 1) as f32 / (h - 1) as f32
        } else {
            0.0
        };
        for y in 0..h {
            for x in 0..w {
                out[y * w + x] = self
                    .atf(x as f32 * sx, y as f32 * sy)
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
        }
        Image { w, h, gray: out }
    }

    /// Rotate around the image centre and expand the canvas so no pixel is lost.
    /// Empty corners are filled with `fill`.
    pub fn rotate_expand(&self, deg: f32, fill: u8) -> Image {
        if deg.abs() < 0.05 {
            return self.clone();
        }
        let rad = deg.to_radians();
        let (sin, cos) = (rad.sin(), rad.cos());
        let cx = (self.w as f32 - 1.0) * 0.5;
        let cy = (self.h as f32 - 1.0) * 0.5;
        let corners = [
            (0.0, 0.0),
            (self.w as f32 - 1.0, 0.0),
            (0.0, self.h as f32 - 1.0),
            (self.w as f32 - 1.0, self.h as f32 - 1.0),
        ];
        let mut min_x = f32::MAX;
        let mut min_y = f32::MAX;
        let mut max_x = f32::MIN;
        let mut max_y = f32::MIN;
        for (x, y) in corners {
            let dx = x - cx;
            let dy = y - cy;
            let rx = dx * cos - dy * sin;
            let ry = dx * sin + dy * cos;
            min_x = min_x.min(rx);
            min_y = min_y.min(ry);
            max_x = max_x.max(rx);
            max_y = max_y.max(ry);
        }
        let out_w = (max_x - min_x).ceil().max(1.0) as usize + 1;
        let out_h = (max_y - min_y).ceil().max(1.0) as usize + 1;
        let ocx = (out_w as f32 - 1.0) * 0.5;
        let ocy = (out_h as f32 - 1.0) * 0.5;
        let mut gray = vec![fill; out_w * out_h];
        for y in 0..out_h {
            for x in 0..out_w {
                let dx = x as f32 - ocx;
                let dy = y as f32 - ocy;
                // Inverse rotation back into the source frame.
                let sx = dx * cos + dy * sin + cx;
                let sy = -dx * sin + dy * cos + cy;
                if sx >= 0.0 && sy >= 0.0 && sx <= (self.w - 1) as f32 && sy <= (self.h - 1) as f32
                {
                    gray[y * out_w + x] = self.atf(sx, sy).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        Image {
            w: out_w,
            h: out_h,
            gray,
        }
    }

    /// Crop with clamping; `x0..x1`, `y0..y1` in pixel coordinates.
    pub fn crop(&self, x0: f32, y0: f32, x1: f32, y1: f32) -> Image {
        let x0 = x0.floor().max(0.0) as i64;
        let y0 = y0.floor().max(0.0) as i64;
        let x1 = x1.ceil().min(self.w as f32) as i64;
        let y1 = y1.ceil().min(self.h as f32) as i64;
        let cw = (x1 - x0).max(1) as usize;
        let ch = (y1 - y0).max(1) as usize;
        let mut out = vec![0u8; cw * ch];
        for y in 0..ch {
            for x in 0..cw {
                out[y * cw + x] = self.at(x0 + x as i64, y0 + y as i64);
            }
        }
        Image {
            w: cw,
            h: ch,
            gray: out,
        }
    }

    pub fn sub(&self, x0: usize, y0: usize, w: usize, h: usize) -> Image {
        let x1 = (x0 + w).min(self.w);
        let y1 = (y0 + h).min(self.h);
        self.crop(x0 as f32, y0 as f32, x1 as f32, y1 as f32)
    }

    /// Paste `src` at (x, y) with alpha blending (`alpha` in 0..=1).
    pub fn paste(&mut self, src: &Image, x: i64, y: i64, alpha: f32) {
        for sy in 0..src.h {
            let dy = y + sy as i64;
            if dy < 0 || dy >= self.h as i64 {
                continue;
            }
            for sx in 0..src.w {
                let dx = x + sx as i64;
                if dx < 0 || dx >= self.w as i64 {
                    continue;
                }
                let d = &mut self.gray[dy as usize * self.w + dx as usize];
                let s = src.gray[sy * src.w + sx] as f32;
                *d = ((*d as f32) * (1.0 - alpha) + s * alpha)
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
        }
    }

    pub fn invert(&mut self) {
        for v in &mut self.gray {
            *v = 255 - *v;
        }
    }

    pub fn contrast(&mut self, gain: f32, bias: f32) {
        for v in &mut self.gray {
            *v = ((*v as f32 - 128.0) * gain + 128.0 + bias)
                .round()
                .clamp(0.0, 255.0) as u8;
        }
    }

    pub fn add_noise(&mut self, rng: &mut Rng, sigma: f32) {
        for v in &mut self.gray {
            *v = (*v as f32 + rng.normal() * sigma).round().clamp(0.0, 255.0) as u8;
        }
    }

    /// Simple horizontal box motion blur of the given pixel length.
    pub fn motion_blur(&mut self, len: usize) {
        if len <= 1 {
            return;
        }
        let src = self.gray.clone();
        let half = len as i64 / 2;
        for y in 0..self.h {
            for x in 0..self.w {
                let mut sum = 0f32;
                for k in -half..=half {
                    let xx = (x as i64 + k).clamp(0, self.w as i64 - 1) as usize;
                    sum += src[y * self.w + xx] as f32;
                }
                self.gray[y * self.w + x] = (sum / len as f32).round() as u8;
            }
        }
    }

    /// Downscale by an integer factor using box averaging.
    pub fn box_down(&self, factor: usize) -> Image {
        if factor <= 1 {
            return self.clone();
        }
        let w = (self.w / factor).max(1);
        let h = (self.h / factor).max(1);
        let mut out = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut sum = 0u32;
                let mut n = 0u32;
                for dy in 0..factor {
                    for dx in 0..factor {
                        let xx = x * factor + dx;
                        let yy = y * factor + dy;
                        if xx < self.w && yy < self.h {
                            sum += self.gray[yy * self.w + xx] as u32;
                            n += 1;
                        }
                    }
                }
                out[y * w + x] = (sum / n.max(1)) as u8;
            }
        }
        Image { w, h, gray: out }
    }
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

pub type Pt = (f32, f32);

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BBox {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

impl BBox {
    pub fn new(x0: f32, y0: f32, x1: f32, y1: f32) -> Self {
        Self {
            x0: x0.min(x1),
            y0: y0.min(y1),
            x1: x0.max(x1),
            y1: y0.max(y1),
        }
    }
    pub fn cx(&self) -> f32 {
        (self.x0 + self.x1) * 0.5
    }
    pub fn cy(&self) -> f32 {
        (self.y0 + self.y1) * 0.5
    }
    pub fn w(&self) -> f32 {
        (self.x1 - self.x0).max(0.0)
    }
    pub fn h(&self) -> f32 {
        (self.y1 - self.y0).max(0.0)
    }
    pub fn area(&self) -> f32 {
        self.w() * self.h()
    }
    pub fn pad(&self, frac: f32) -> BBox {
        let dx = self.w() * frac;
        let dy = self.h() * frac;
        BBox::new(self.x0 - dx, self.y0 - dy, self.x1 + dx, self.y1 + dy)
    }
    pub fn iou(&self, o: &BBox) -> f32 {
        let ix0 = self.x0.max(o.x0);
        let iy0 = self.y0.max(o.y0);
        let ix1 = self.x1.min(o.x1);
        let iy1 = self.y1.min(o.y1);
        let inter = (ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0);
        let union = self.area() + o.area() - inter;
        if union <= 0.0 { 0.0 } else { inter / union }
    }
}

/// Four corners in order TL, TR, BR, BL.
pub type Quad = [Pt; 4];

pub fn quad_from_bbox(b: &BBox) -> Quad {
    [(b.x0, b.y0), (b.x1, b.y0), (b.x1, b.y1), (b.x0, b.y1)]
}

pub fn quad_bbox(q: &Quad) -> BBox {
    BBox::new(
        q.iter().map(|p| p.0).fold(f32::INFINITY, f32::min),
        q.iter().map(|p| p.1).fold(f32::INFINITY, f32::min),
        q.iter().map(|p| p.0).fold(f32::NEG_INFINITY, f32::max),
        q.iter().map(|p| p.1).fold(f32::NEG_INFINITY, f32::max),
    )
}

/// Normalize a quad by image width/height.
pub fn quad_norm(q: &Quad, w: f32, h: f32) -> Quad {
    let mut out = [(0.0, 0.0); 4];
    for i in 0..4 {
        out[i] = (q[i].0 / w, q[i].1 / h);
    }
    out
}

/// Solve the 8x8 system for the homography mapping `from` -> `to`.
pub fn homography(from: &Quad, to: &Quad) -> Option<[[f32; 3]; 3]> {
    let mut a = [[0f64; 9]; 8];
    for i in 0..4 {
        let (x, y) = (from[i].0 as f64, from[i].1 as f64);
        let (u, v) = (to[i].0 as f64, to[i].1 as f64);
        let r0 = 2 * i;
        let r1 = 2 * i + 1;
        a[r0][0] = x;
        a[r0][1] = y;
        a[r0][2] = 1.0;
        a[r0][6] = -u * x;
        a[r0][7] = -u * y;
        a[r0][8] = u;
        a[r1][3] = x;
        a[r1][4] = y;
        a[r1][5] = 1.0;
        a[r1][6] = -v * x;
        a[r1][7] = -v * y;
        a[r1][8] = v;
    }
    // Gaussian elimination with partial pivoting.
    for col in 0..8 {
        let mut piv = col;
        for r in col + 1..8 {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        if a[piv][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, piv);
        let d = a[col][col];
        for v in &mut a[col][col..9] {
            *v /= d;
        }
        for r in 0..8 {
            if r == col {
                continue;
            }
            let f = a[r][col];
            if f != 0.0 {
                for k in col..9 {
                    a[r][k] -= f * a[col][k];
                }
            }
        }
    }
    let mut m = [[0f32; 3]; 3];
    m[2][2] = 1.0;
    for i in 0..8 {
        m[i / 3][i % 3] = a[i][8] as f32;
    }
    Some(m)
}

pub fn invert3(m: &[[f32; 3]; 3]) -> Option<[[f32; 3]; 3]> {
    let a = m[0][0];
    let b = m[0][1];
    let c = m[0][2];
    let d = m[1][0];
    let e = m[1][1];
    let f = m[1][2];
    let g = m[2][0];
    let h = m[2][1];
    let i = m[2][2];
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if det.abs() < 1e-12 {
        return None;
    }
    let id = 1.0 / det;
    Some([
        [
            (e * i - f * h) * id,
            (c * h - b * i) * id,
            (b * f - c * e) * id,
        ],
        [
            (f * g - d * i) * id,
            (a * i - c * g) * id,
            (c * d - a * f) * id,
        ],
        [
            (d * h - e * g) * id,
            (b * g - a * h) * id,
            (a * e - b * d) * id,
        ],
    ])
}

pub fn apply_h(m: &[[f32; 3]; 3], p: Pt) -> Pt {
    let x = m[0][0] * p.0 + m[0][1] * p.1 + m[0][2];
    let y = m[1][0] * p.0 + m[1][1] * p.1 + m[1][2];
    let z = m[2][0] * p.0 + m[2][1] * p.1 + m[2][2];
    if z.abs() < 1e-9 {
        (x, y)
    } else {
        (x / z, y / z)
    }
}

/// Warp `img` into an `out_w x out_h` strip using `src_quad` (image pixels)
/// mapped onto the full output rectangle. Bilinear sampling.
pub fn warp_quad(img: &Image, src_quad: &Quad, out_w: usize, out_h: usize) -> Image {
    let dst: Quad = [
        (0.0, 0.0),
        (out_w as f32 - 1.0, 0.0),
        (out_w as f32 - 1.0, out_h as f32 - 1.0),
        (0.0, out_h as f32 - 1.0),
    ];
    let Some(h) = homography(&dst, src_quad) else {
        return Image::new(out_w, out_h, 0);
    };
    let mut out = vec![0u8; out_w * out_h];
    for y in 0..out_h {
        for x in 0..out_w {
            let p = apply_h(&h, (x as f32, y as f32));
            out[y * out_w + x] = img.atf(p.0, p.1).round().clamp(0.0, 255.0) as u8;
        }
    }
    Image {
        w: out_w,
        h: out_h,
        gray: out,
    }
}

/// Warp with the exact inverse mapping (used when the strip is produced from a
/// known plate quad and must stay comparable to ground truth).
pub fn rectify_plate(img: &Image, quad: &Quad, out_w: usize, out_h: usize) -> Image {
    warp_quad(img, quad, out_w, out_h)
}

fn polygon_area(p: &[Pt]) -> f32 {
    let mut a = 0.0;
    for i in 0..p.len() {
        let j = (i + 1) % p.len();
        a += p[i].0 * p[j].1 - p[j].0 * p[i].1;
    }
    a.abs() * 0.5
}

fn clip_poly(subject: &[Pt], clip: &[Pt]) -> Vec<Pt> {
    let mut output = subject.to_vec();
    for i in 0..clip.len() {
        let a = clip[i];
        let b = clip[(i + 1) % clip.len()];
        let inside = |p: Pt| (b.0 - a.0) * (p.1 - a.1) - (b.1 - a.1) * (p.0 - a.0) >= -1e-9;
        let input = output;
        output = Vec::new();
        if input.is_empty() {
            break;
        }
        let mut s = *input.last().unwrap();
        for e in input {
            if inside(e) {
                if !inside(s)
                    && let Some(x) = line_intersect(s, e, a, b)
                {
                    output.push(x);
                }
                output.push(e);
            } else if inside(s)
                && let Some(x) = line_intersect(s, e, a, b)
            {
                output.push(x);
            }
            s = e;
        }
    }
    output
}

fn line_intersect(p1: Pt, p2: Pt, p3: Pt, p4: Pt) -> Option<Pt> {
    let d = (p1.0 - p2.0) * (p3.1 - p4.1) - (p1.1 - p2.1) * (p3.0 - p4.0);
    if d.abs() < 1e-12 {
        return None;
    }
    let a = p1.0 * p2.1 - p1.1 * p2.0;
    let b = p3.0 * p4.1 - p3.1 * p4.0;
    Some((
        (a * (p3.0 - p4.0) - (p1.0 - p2.0) * b) / d,
        (a * (p3.1 - p4.1) - (p1.1 - p2.1) * b) / d,
    ))
}

/// Intersection-over-union of two convex quads.
pub fn quad_iou(a: &Quad, b: &Quad) -> f32 {
    let inter = clip_poly(a, b);
    let ia = polygon_area(&inter);
    let ua = polygon_area(a) + polygon_area(b) - ia;
    if ua <= 1e-9 { 0.0 } else { ia / ua }
}

/// Normalized mean corner error between two normalized quads.
pub fn corner_nme(pred: &Quad, gt: &Quad) -> f32 {
    let mut sum = 0.0;
    for i in 0..4 {
        let dx = pred[i].0 - gt[i].0;
        let dy = pred[i].1 - gt[i].1;
        sum += (dx * dx + dy * dy).sqrt();
    }
    sum / 4.0
}

/// Order four arbitrary points as TL, TR, BR, BL.
pub fn order_quad(p: &[Pt; 4]) -> Quad {
    // TL has smallest x+y, BR largest; TR smallest y-x, BL largest.
    let mut idx = [0usize, 1, 2, 3];
    idx.sort_by(|&i, &j| (p[i].0 + p[i].1).total_cmp(&(p[j].0 + p[j].1)));
    let tl = idx[0];
    let br = idx[3];
    let rest: Vec<usize> = idx[1..3].to_vec();
    let tr = if p[rest[0]].1 < p[rest[1]].1 {
        rest[0]
    } else {
        rest[1]
    };
    let bl = if tr == rest[0] { rest[1] } else { rest[0] };
    [p[tl], p[tr], p[br], p[bl]]
}

// ---------------------------------------------------------------------------
// Token features
// ---------------------------------------------------------------------------

/// 64 bounded features for one image cell, computed in a single pass.
pub fn cell_features(img: &Image, x0: usize, y0: usize, cw: usize, ch: usize) -> [f32; FEAT_DIM] {
    let mut f = [0.0f32; FEAT_DIM];
    let n = (cw * ch).max(1) as f32;
    let mut sum = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut mn = 255.0f32;
    let mut mx = 0.0f32;
    let mut dark = 0.0f32;
    let mut bright = 0.0f32;
    let mut hist = [0.0f32; 8];
    let mut gx = 0.0f32;
    let mut gy = 0.0f32;
    let mut gm = 0.0f32;
    let mut gmx = 0.0f32;
    let mut ori = [0.0f32; 8];
    let mut lap = 0.0f32;
    let mut g2 = 0.0f32;
    let mut vprof = [0.0f32; 8];
    let mut hprof = [0.0f32; 8];
    let mut vcnt = [0.0f32; 8];
    let mut hcnt = [0.0f32; 8];
    let mut quad = [0.0f32; 4];
    let mut qcnt = [0.0f32; 4];
    let mut ink_w = 0.0f32;
    let mut cx_acc = 0.0f32;
    let mut cy_acc = 0.0f32;
    let mut edge_px = 0.0f32;
    let mut prof32 = [0.0f32; 32];
    let mut pcnt32 = [0.0f32; 32];
    let mut sy_prof = [0.0f32; 8];
    let mut sx_prof = [0.0f32; 8];
    let mut strong_edge = 0.0f32;
    let mut lc = 0.0f32;
    let mut hf = 0.0f32;
    let mut sum_dx = 0.0f32;
    let mut sum_dy = 0.0f32;
    for y in 0..ch {
        let vb = (y * 8 / ch).min(7);
        let pb = (y * 32 / ch).min(31);
        for x in 0..cw {
            let v = img.at((x0 + x) as i64, (y0 + y) as i64) as f32;
            sum += v;
            sum2 += v * v;
            mn = mn.min(v);
            mx = mx.max(v);
            let vn = v / 255.0;
            if vn < 0.35 {
                dark += 1.0;
            }
            if vn > 0.65 {
                bright += 1.0;
            }
            hist[((vn * 8.0) as usize).min(7)] += 1.0;
            let hb = (x * 8 / cw).min(7);
            vprof[vb] += v;
            vcnt[vb] += 1.0;
            hprof[hb] += v;
            hcnt[hb] += 1.0;
            prof32[pb] += v;
            pcnt32[pb] += 1.0;
            let qi = usize::from(y >= ch / 2) * 2 + usize::from(x >= cw / 2);
            quad[qi] += v;
            qcnt[qi] += 1.0;
            let ink = 1.0 - vn;
            ink_w += ink;
            cx_acc += ink * (x as f32 + 0.5) / cw.max(1) as f32;
            cy_acc += ink * (y as f32 + 0.5) / ch.max(1) as f32;
            let l = img.at((x0 + x) as i64 - 1, (y0 + y) as i64) as f32;
            let r = img.at((x0 + x) as i64 + 1, (y0 + y) as i64) as f32;
            let u = img.at((x0 + x) as i64, (y0 + y) as i64 - 1) as f32;
            let d = img.at((x0 + x) as i64, (y0 + y) as i64 + 1) as f32;
            let dx = (r - l) * 0.5;
            let dy = (d - u) * 0.5;
            gx += dx.abs();
            gy += dy.abs();
            let mag = (dx * dx + dy * dy).sqrt();
            gm += mag;
            gmx = gmx.max(mag);
            g2 += mag * mag;
            if mag > 32.0 {
                edge_px += 1.0;
            }
            if mag > 96.0 {
                strong_edge += 1.0;
            }
            sy_prof[vb] += dy.abs();
            sx_prof[hb] += dx.abs();
            let avg4 = (l + r + u + d) * 0.25;
            lc += (v - avg4).abs();
            hf += (v - avg4) * (v - avg4);
            sum_dx += dx;
            sum_dy += dy;
            lap += (4.0 * v - l - r - u - d).abs();
            let ang = dy.atan2(dx);
            let bin =
                (((ang + std::f32::consts::PI) / (2.0 * std::f32::consts::PI)) * 8.0) as usize % 8;
            ori[bin] += mag;
        }
    }
    let mean = sum / n;
    let var = (sum2 / n - mean * mean).max(0.0);
    let std = var.sqrt();
    let ori_sum: f32 = ori.iter().sum::<f32>().max(1e-6);
    // center vs ring
    let cx0 = x0 + cw / 4;
    let cy0 = y0 + ch / 4;
    let cw2 = (cw / 2).max(1);
    let ch2 = (ch / 2).max(1);
    let mut center = 0.0f32;
    let mut cn = 0.0f32;
    for y in 0..ch2 {
        for x in 0..cw2 {
            center += img.at((cx0 + x) as i64, (cy0 + y) as i64) as f32;
            cn += 1.0;
        }
    }
    let center = center / cn.max(1.0);
    let half = cw / 2;
    let mut left = 0.0;
    let mut right = 0.0;
    for y in 0..ch {
        for x in 0..half {
            left += img.at((x0 + x) as i64, (y0 + y) as i64) as f32;
            right += img.at((x0 + cw - 1 - x) as i64, (y0 + y) as i64) as f32;
        }
    }
    let lr = (left - right) / (half * ch).max(1) as f32 / 255.0;
    let mut top = 0.0;
    let mut bot = 0.0;
    let vhalf = ch / 2;
    for y in 0..vhalf {
        for x in 0..cw {
            top += img.at((x0 + x) as i64, (y0 + y) as i64) as f32;
            bot += img.at((x0 + x) as i64, (y0 + ch - 1 - y) as i64) as f32;
        }
    }
    let tb = (top - bot) / (vhalf * cw).max(1) as f32 / 255.0;

    let scale = |v: f32| (v / 255.0).clamp(0.0, 1.0);
    f[0] = mean / 127.5 - 1.0;
    f[1] = (std / 128.0).clamp(0.0, 1.0);
    f[2] = mn / 127.5 - 1.0;
    f[3] = mx / 127.5 - 1.0;
    f[4] = dark / n;
    f[5] = bright / n;
    f[6] = scale(gx / n) * 2.0 - 1.0;
    f[7] = scale(gy / n) * 2.0 - 1.0;
    f[8] = scale(gm / n) * 2.0 - 1.0;
    f[9] = scale(gmx) * 2.0 - 1.0;
    for k in 0..8 {
        f[10 + k] = (ori[k] / ori_sum) * 2.0 - 0.5;
    }
    for k in 0..8 {
        f[18 + k] = hist[k] / n;
    }
    f[26] = scale(lap / n);
    f[27] = (g2 / n / (255.0 * 255.0)).sqrt().clamp(0.0, 1.0);
    f[28] = (center / 127.5 - 1.0).clamp(-1.0, 1.0);
    f[29] = tb;
    // 30/31 are absolute grid position, filled by `grid_tokens`.
    f[30] = 0.0;
    f[31] = 0.0;
    // Raw vertical profile: the shape signal that CTC needs.
    for k in 0..32 {
        f[32 + k] = (prof32[k] / pcnt32[k].max(1.0)) / 127.5 - 1.0;
    }
    // Horizontal profile and directional Sobel energy profiles.
    for k in 0..8 {
        f[64 + k] = (hprof[k] / hcnt[k].max(1.0)) / 127.5 - 1.0;
        f[72 + k] = (sy_prof[k] / 255.0).min(1.0);
        f[80 + k] = (sx_prof[k] / 255.0).min(1.0);
    }
    // Edge density, local contrast and gradient descriptors.
    f[88] = edge_px / n;
    f[89] = strong_edge / n;
    f[90] = (lc / n) / 255.0;
    f[91] = (hf / n).sqrt() / 255.0;
    f[92] = (sum_dx * sum_dx + sum_dy * sum_dy).sqrt() / (gx + gy + 1e-6);
    f[93] = (gm / n / 255.0).min(1.0);
    f[94] = (gmx / 255.0).min(1.0);
    f[95] = ori.iter().fold(0.0f32, |a, &b| a.max(b)) / ori_sum;
    let _ = (lr, quad, qcnt, cx_acc, cy_acc, ink_w, vprof, vcnt);
    f
}

/// Tokenize an image into a row-major grid of `pw x ph` cells.
pub fn grid_tokens(img: &Image, pw: usize, ph: usize) -> Vec<f32> {
    let gw = img.w / pw;
    let gh = img.h / ph;
    let mut out = Vec::with_capacity(gw * gh * FEAT_DIM);
    for gy in 0..gh {
        for gx in 0..gw {
            let mut f = cell_features(img, gx * pw, gy * ph, pw, ph);
            // Absolute position in the token grid: essential for sequence
            // alignment (CTC) and for regressing absolute coordinates.
            f[FEAT_DIM - 34] = if gw > 1 {
                gx as f32 / (gw - 1) as f32 * 2.0 - 1.0
            } else {
                0.0
            };
            f[FEAT_DIM - 33] = if gh > 1 {
                gy as f32 / (gh - 1) as f32 * 2.0 - 1.0
            } else {
                0.0
            };
            out.extend_from_slice(&f);
        }
    }
    out
}

/// Stage 1 tokens: 8x8 patches of the 160x120 view.
pub fn zoom_features(img: &Image) -> Vec<f32> {
    grid_tokens(img, 8, 8)
}

/// Stage 1 tokens at an arbitrary patch size (used to keep v1 bundles
/// runnable: v1 used 8x8 -> 300 tokens).
pub fn zoom_features_at(img: &Image, patch: usize) -> Vec<f32> {
    grid_tokens(img, patch, patch)
}

/// Stage 2 tokens: 8x8 patches of the 128x64 crop.
pub fn refine_features(img: &Image) -> Vec<f32> {
    grid_tokens(img, 8, 8)
}

/// Stage 3 tokens: 32 column bands of 4x32 pixels.
pub fn ocr_features(img: &Image) -> Vec<f32> {
    grid_tokens(img, 4, OCR_H)
}

/// Stage 3 v2 tokens: the raw `4x32` grayscale column bands, normalized to
/// [-1, 1], for the learned dense patch-embedding stem.
pub fn ocr_raw_features(img: &Image) -> Vec<f32> {
    let mut out = Vec::with_capacity(OCR_TOKENS * OCR_RAW_DIM);
    for t in 0..OCR_TOKENS {
        let x0 = t * 4;
        for y in 0..OCR_H {
            for x in 0..4 {
                out.push(img.at((x0 + x) as i64, y as i64) as f32 / 127.5 - 1.0);
            }
        }
    }
    out
}

/// Stage 3 v4 tokens: `160x48` strip -> `40x3 = 120` 2-D cells (`4x16` px each),
/// `128` bounded features per cell (exact multiple of `BLOCK=32`).
///
/// Includes robust percentile contrast stretching, integral-image `9x9` local
/// contrast normalization (LCN), polarity-invariant unsigned stroke energy,
/// signed directional gradients, wider `12x24` context descriptors, and 2-D
/// Fourier positional encoding.
pub fn ocr_grid_features(
    img: &Image,
    strip_w: usize,
    strip_h: usize,
    grid_w: usize,
    grid_h: usize,
) -> Vec<f32> {
    let view = if img.w == strip_w && img.h == strip_h {
        img.clone()
    } else {
        img.resize(strip_w, strip_h)
    };
    let w = strip_w;
    let h = strip_h;
    assert_eq!(strip_w / grid_w, 4, "OCR cell width must be 4");
    assert_eq!(strip_h / grid_h, 16, "OCR cell height must be 16");
    let n_px = w * h;

    // 1. Robust percentile contrast stretch (p05..p95) + median polarity cue.
    let mut hist = [0u32; 256];
    for &v in &view.gray {
        hist[v as usize] += 1;
    }
    let pct = |frac: f32| -> f32 {
        let target = (frac * (n_px - 1) as f32).round() as u32;
        let mut acc = 0u32;
        for (bin, &cnt) in hist.iter().enumerate() {
            acc += cnt;
            if acc > target {
                return bin as f32;
            }
        }
        255.0
    };
    let p05 = pct(0.05);
    let p50 = pct(0.50);
    let p95 = pct(0.95);
    let span = (p95 - p05).max(16.0);
    let mut s = vec![0.0f32; n_px];
    for (i, &v) in view.gray.iter().enumerate() {
        s[i] = ((v as f32 - p05) / span).clamp(0.0, 1.0) * 255.0;
    }

    let sat = |x: i64, y: i64| -> f32 {
        let xx = x.clamp(0, w as i64 - 1) as usize;
        let yy = y.clamp(0, h as i64 - 1) as usize;
        s[yy * w + xx]
    };

    // 2. Integral images for O(1) 9x9 local mean and std.
    let iw = w + 1;
    let mut int1 = vec![0.0f64; (h + 1) * iw];
    let mut int2 = vec![0.0f64; (h + 1) * iw];
    for y in 0..h {
        let mut r1 = 0.0f64;
        let mut r2 = 0.0f64;
        for x in 0..w {
            let v = s[y * w + x] as f64;
            r1 += v;
            r2 += v * v;
            let idx = (y + 1) * iw + (x + 1);
            int1[idx] = int1[idx - iw] + r1;
            int2[idx] = int2[idx - iw] + r2;
        }
    }
    let rect_stats = |x0: i64, y0: i64, x1: i64, y1: i64| -> (f32, f32) {
        let ax = x0.clamp(0, w as i64) as usize;
        let ay = y0.clamp(0, h as i64) as usize;
        let bx = x1.clamp(0, w as i64) as usize;
        let by = y1.clamp(0, h as i64) as usize;
        let area = ((bx - ax) * (by - ay)).max(1) as f64;
        let s1 = int1[by * iw + bx] - int1[ay * iw + bx] - int1[by * iw + ax] + int1[ay * iw + ax];
        let s2 = int2[by * iw + bx] - int2[ay * iw + bx] - int2[by * iw + ax] + int2[ay * iw + ax];
        let mu = s1 / area;
        let var = (s2 / area - mu * mu).max(0.0);
        (mu as f32, var.sqrt() as f32)
    };

    // 3. Extract 128 features per 4x16 cell in row-major order (gy in 0..3, gx in 0..40).
    let mut out = vec![0.0f32; (grid_w * grid_h) * OCR_V4_FEAT_DIM];
    let strip_contrast = ((p95 - p05) / 255.0 * 2.0 - 1.0).clamp(-1.0, 1.0);
    let strip_median = (p50 / 127.5 - 1.0).clamp(-1.0, 1.0);

    for gy in 0..grid_h {
        let cell_h = strip_h / grid_h;
        let y0 = gy * cell_h;
        for gx in 0..grid_w {
            let cell_w = strip_w / grid_w;
            let x0 = gx * cell_w;
            let xu = gx as f32 / (grid_w - 1) as f32 * 2.0 - 1.0;
            let base = (gy * grid_w + gx) * OCR_V4_FEAT_DIM;
            let f = &mut out[base..base + OCR_V4_FEAT_DIM];

            // 0..64: locally contrast-normalized 4x16 pixels.
            // 64..80: polarity-invariant unsigned stroke energy (2x8 sub-cells).
            // 80..88: signed dx (2x4 sub-cells).
            // 88..96: signed dy (2x4 sub-cells).
            let mut e_acc = [0.0f32; 16];
            let mut dx_acc = [0.0f32; 8];
            let mut dy_acc = [0.0f32; 8];
            for ly in 0..16 {
                let y = (y0 + ly) as i64;
                for lx in 0..4 {
                    let x = (x0 + lx) as i64;
                    let v = sat(x, y);
                    let (mu, sd) = rect_stats(x - 4, y - 4, x + 5, y + 5);
                    let norm = (v - mu) / (sd + 12.0);
                    f[ly * 4 + lx] = norm.clamp(-2.5, 2.5) * 0.4;

                    let ei = (ly / 2) * 2 + (lx / 2);
                    e_acc[ei] += norm.abs().min(2.0) * 0.5;

                    let gx_v = (sat(x + 1, y) - sat(x - 1, y)) * 0.5;
                    let gy_v = (sat(x, y + 1) - sat(x, y - 1)) * 0.5;
                    let gi = (ly / 4) * 2 + (lx / 2);
                    dx_acc[gi] += (gx_v / 128.0).clamp(-1.0, 1.0);
                    dy_acc[gi] += (gy_v / 128.0).clamp(-1.0, 1.0);
                }
            }
            for k in 0..16 {
                f[64 + k] = e_acc[k] / 4.0;
            }
            for k in 0..8 {
                f[80 + k] = dx_acc[k] / 8.0;
                f[88 + k] = dy_acc[k] / 8.0;
            }

            // 96..112: wider 12x24 context window around the cell center.
            let wx0 = x0 as i64 - 4;
            let wy0 = y0 as i64 - 4;
            let mut w_min = 255.0f32;
            let mut w_max = 0.0f32;
            let mut w_dx = [0.0f32; 4];
            let mut w_dy = [0.0f32; 4];
            let mut w_ori = [0.0f32; 4];
            let (w_mu, w_sd) = rect_stats(wx0, wy0, wx0 + 12, wy0 + 24);
            for wy in 0..24i64 {
                let y = wy0 + wy;
                let vb = (wy as usize * 4 / 24).min(3);
                for wx in 0..12i64 {
                    let x = wx0 + wx;
                    let hb = (wx as usize * 4 / 12).min(3);
                    let v = sat(x, y);
                    w_min = w_min.min(v);
                    w_max = w_max.max(v);
                    let dx = (sat(x + 1, y) - sat(x - 1, y)) * 0.5;
                    let dy = (sat(x, y + 1) - sat(x, y - 1)) * 0.5;
                    let adx = dx.abs();
                    let ady = dy.abs();
                    w_dx[hb] += adx;
                    w_dy[vb] += ady;
                    let mag = (dx * dx + dy * dy).sqrt();
                    let ang = dy.atan2(dx);
                    let ang_pi = if ang < 0.0 {
                        ang + std::f32::consts::PI
                    } else {
                        ang
                    };
                    let ob = ((ang_pi / std::f32::consts::PI) * 4.0) as usize % 4;
                    w_ori[ob] += mag;
                }
            }
            f[96] = (w_mu / 127.5 - 1.0).clamp(-1.0, 1.0);
            f[97] = (w_sd / 128.0).clamp(0.0, 1.0);
            f[98] = (w_min / 127.5 - 1.0).clamp(-1.0, 1.0);
            f[99] = (w_max / 127.5 - 1.0).clamp(-1.0, 1.0);
            for k in 0..4 {
                f[100 + k] = (w_dx[k] / (72.0 * 128.0)).min(1.0);
                f[104 + k] = (w_dy[k] / (72.0 * 128.0)).min(1.0);
            }
            let ori_sum = w_ori.iter().sum::<f32>().max(1e-6);
            for k in 0..4 {
                f[108 + k] = (w_ori[k] / ori_sum).clamp(0.0, 1.0);
            }

            // 112..128: 2-D positional & global strip metadata.
            // v4 (3 rows) keeps the historical one-hots and `gy - 1` cue.
            // v5 (4 rows) maps row index onto [-1, 1] and marks top/bottom/middle.
            let yu = if grid_h == 3 {
                gy as f32 - 1.0
            } else if grid_h <= 1 {
                0.0
            } else {
                gy as f32 / (grid_h - 1) as f32 * 2.0 - 1.0
            };
            f[112] = xu;
            f[113] = yu;
            if grid_h == 3 {
                f[114] = if gy == 0 { 1.0 } else { 0.0 };
                f[115] = if gy == 1 { 1.0 } else { 0.0 };
                f[116] = if gy == 2 { 1.0 } else { 0.0 };
            } else {
                f[114] = if gy == 0 { 1.0 } else { 0.0 };
                f[115] = if gy + 1 == grid_h { 1.0 } else { 0.0 };
                f[116] = if gy > 0 && gy + 1 < grid_h { 1.0 } else { 0.0 };
            }
            let pi = std::f32::consts::PI;
            f[117] = (pi * xu).sin();
            f[118] = (pi * xu).cos();
            f[119] = (2.0 * pi * xu).sin();
            f[120] = (2.0 * pi * xu).cos();
            f[121] = (4.0 * pi * xu).sin();
            f[122] = (4.0 * pi * xu).cos();
            f[123] = (8.0 * pi * xu).sin();
            f[124] = (8.0 * pi * xu).cos();
            f[125] = strip_contrast;
            f[126] = strip_median;
            f[127] = 1.0;
        }
    }
    out
}

/// Stage-3 v4 features (`160x48` -> `40x3` cells).
pub fn ocr_v4_features(img: &Image) -> Vec<f32> {
    ocr_grid_features(img, OCR_V4_W, OCR_V4_H, OCR_V4_GRID_W, OCR_V4_GRID_H)
}

/// Stage-3 features for a CSR bundle, using its stored strip and grid.
pub fn ocr_features_for_bundle(
    img: &Image,
    strip_w: usize,
    strip_h: usize,
    grid_w: usize,
    grid_h: usize,
) -> Vec<f32> {
    ocr_grid_features(img, strip_w, strip_h, grid_w, grid_h)
}

/// Expand a plate bbox into per-token stage-1 targets `[dx, dy, w, h, conf]`.
/// A token is positive when its cell centre lies inside the plate box; `dx/dy`
/// are offsets from the cell centre to the plate centre, so the head needs no
/// positional encoding. Negative tokens get an all-zero target.
pub fn zoom_targets(base: &[f32], tokens: usize, grid_w: usize) -> Vec<f32> {
    let grid_h = (tokens / grid_w).max(1);
    let mut out = vec![0.0f32; tokens * 5];
    if base.len() < 5 || base[4] <= 0.5 {
        return out;
    }
    let (cx, cy, w, h) = (base[0], base[1], base[2], base[3]);
    let (x0, y0, x1, y1) = (cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5);
    let mut positives = 0usize;
    let mut nearest = 0usize;
    let mut nearest_d = f32::MAX;
    for k in 0..tokens {
        let gx = k % grid_w;
        let gy = k / grid_w;
        let ccx = (gx as f32 + 0.5) / grid_w as f32;
        let ccy = (gy as f32 + 0.5) / grid_h as f32;
        let dist = (ccx - cx) * (ccx - cx) + (ccy - cy) * (ccy - cy);
        if dist < nearest_d {
            nearest_d = dist;
            nearest = k;
        }
        if ccx >= x0 && ccx <= x1 && ccy >= y0 && ccy <= y1 {
            out[k * 5..k * 5 + 5].copy_from_slice(&[cx - ccx, cy - ccy, w, h, 1.0]);
            positives += 1;
        }
    }
    // A plate smaller than one cell can miss every cell center. Keep the
    // nearest cell positive so the detector still sees a training target.
    if positives == 0 && tokens > 0 {
        let gx = nearest % grid_w;
        let gy = nearest / grid_w;
        let ccx = (gx as f32 + 0.5) / grid_w as f32;
        let ccy = (gy as f32 + 0.5) / grid_h as f32;
        out[nearest * 5..nearest * 5 + 5].copy_from_slice(&[cx - ccx, cy - ccy, w, h, 1.0]);
    }
    out
}

/// Every stage-1 cell as `(bbox, confidence)`, confidence in `(0, 1)`.
pub fn zoom_cells(logits: &[f32], tokens: usize, grid_w: usize) -> Vec<([f32; 4], f32)> {
    let grid_h = (tokens / grid_w).max(1);
    let mut out = Vec::with_capacity(tokens);
    for k in 0..tokens {
        let gx = k % grid_w;
        let gy = k / grid_w;
        let ccx = (gx as f32 + 0.5) / grid_w as f32;
        let ccy = (gy as f32 + 0.5) / grid_h as f32;
        let conf = 1.0 / (1.0 + (-logits[k * 5 + 4]).exp());
        out.push((
            [
                logits[k * 5] + ccx,
                logits[k * 5 + 1] + ccy,
                logits[k * 5 + 2],
                logits[k * 5 + 3],
            ],
            conf,
        ));
    }
    out
}

/// Weighted box fusion of confident zoomer cells. Nearby cells that agree
/// are averaged, which cancels per-cell jitter (the v3.1 finding).
pub fn zoom_wbf(
    logits: &[f32],
    tokens: usize,
    grid_w: usize,
    conf_thr: f32,
    iou_thr: f32,
) -> ([f32; 4], f32) {
    let mut cells: Vec<([f32; 4], f32)> = zoom_cells(logits, tokens, grid_w)
        .into_iter()
        .filter(|(_, c)| *c >= conf_thr)
        .collect();
    if cells.is_empty() {
        return zoom_decode(logits, tokens, grid_w);
    }
    cells.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let seed = cells[0];
    let mut acc = [0.0f32; 4];
    let mut wsum = 0.0f32;
    let mut csum = 0.0f32;
    let mut n = 0.0f32;
    for (bbox, conf) in cells {
        if box_iou(seed.0, bbox) < iou_thr {
            continue;
        }
        for i in 0..4 {
            acc[i] += bbox[i] * conf;
        }
        wsum += conf;
        csum += conf;
        n += 1.0;
    }
    if wsum <= 0.0 {
        return seed;
    }
    (
        [acc[0] / wsum, acc[1] / wsum, acc[2] / wsum, acc[3] / wsum],
        (csum / n).clamp(0.0, 1.0),
    )
}

pub fn box_iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let ax0 = a[0] - a[2] * 0.5;
    let ay0 = a[1] - a[3] * 0.5;
    let ax1 = a[0] + a[2] * 0.5;
    let ay1 = a[1] + a[3] * 0.5;
    let bx0 = b[0] - b[2] * 0.5;
    let by0 = b[1] - b[3] * 0.5;
    let bx1 = b[0] + b[2] * 0.5;
    let by1 = b[1] + b[3] * 0.5;
    let ix0 = ax0.max(bx0);
    let iy0 = ay0.max(by0);
    let ix1 = ax1.min(bx1);
    let iy1 = ay1.min(by1);
    let iw = (ix1 - ix0).max(0.0);
    let ih = (iy1 - iy0).max(0.0);
    let inter = iw * ih;
    let uni = (a[2] * a[3] + b[2] * b[3] - inter).max(1e-6);
    inter / uni
}

/// Decode the best stage-1 token into a normalized `[cx, cy, w, h]` box.
pub fn zoom_decode(logits: &[f32], tokens: usize, grid_w: usize) -> ([f32; 4], f32) {
    let grid_h = (tokens / grid_w).max(1);
    let mut best = 0usize;
    let mut best_conf = f32::NEG_INFINITY;
    for k in 0..tokens {
        let c = logits[k * 5 + 4];
        if c > best_conf {
            best_conf = c;
            best = k;
        }
    }
    let gx = best % grid_w;
    let gy = best / grid_w;
    let ccx = (gx as f32 + 0.5) / grid_w as f32;
    let ccy = (gy as f32 + 0.5) / grid_h as f32;
    (
        [
            logits[best * 5] + ccx,
            logits[best * 5 + 1] + ccy,
            logits[best * 5 + 2],
            logits[best * 5 + 3],
        ],
        1.0 / (1.0 + (-best_conf).exp()),
    )
}

/// Levenshtein-normalized character error rate helper.
pub fn cer(pred: &str, label: &str) -> f32 {
    let a: Vec<char> = pred.chars().collect();
    let b: Vec<char> = label.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for i in 1..=a.len() {
        cur[0] = i;
        for j in 1..=b.len() {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()] as f32 / b.len().max(1) as f32
}

/// Prefix beam search CTC decode (standard algorithm, pure Rust).
pub fn ctc_beam_decode(probs: &[f32], t: usize, c: usize, beam: usize) -> String {
    ctc_beam_decode_scored(probs, t, c, beam).0
}

/// Prefix beam search returning the decoded string and the log probability
/// of the best prefix.
pub fn ctc_beam_decode_scored(probs: &[f32], t: usize, c: usize, beam: usize) -> (String, f32) {
    use std::collections::HashMap;
    // (prefix, p_blank, p_non_blank)
    let mut beams: Vec<(Vec<u8>, f32, f32)> = vec![(Vec::new(), 1.0, 0.0)];
    for ti in 0..t {
        let mut next: HashMap<Vec<u8>, (f32, f32)> = HashMap::new();
        for (prefix, pb, pnb) in &beams {
            let p_tot = pb + pnb;
            let e = next.entry(prefix.clone()).or_insert((0.0, 0.0));
            e.0 += p_tot * probs[ti * c];
            for k in 1..c {
                let p = probs[ti * c + k];
                if p < 1e-8 {
                    continue;
                }
                let ku = k as u8;
                if prefix.last() == Some(&ku) {
                    let e = next.entry(prefix.clone()).or_insert((0.0, 0.0));
                    e.1 += pnb * p;
                    let mut np = prefix.clone();
                    np.push(ku);
                    let e = next.entry(np).or_insert((0.0, 0.0));
                    e.1 += pb * p;
                } else {
                    let mut np = prefix.clone();
                    np.push(ku);
                    let e = next.entry(np).or_insert((0.0, 0.0));
                    e.1 += p_tot * p;
                }
            }
        }
        let mut v: Vec<(Vec<u8>, f32, f32)> =
            next.into_iter().map(|(k, (a, b))| (k, a, b)).collect();
        v.sort_by(|a, b| (b.1 + b.2).total_cmp(&(a.1 + a.2)));
        v.truncate(beam);
        beams = v;
    }
    let best = beams
        .into_iter()
        .max_by(|a, b| (a.1 + a.2).total_cmp(&(b.1 + b.2)));
    match best {
        Some((p, pb, pnb)) => (
            p.iter()
                .filter_map(|&k| SYMBOLS.get(k as usize - 1))
                .collect(),
            (pb + pnb).max(1e-30).ln(),
        ),
        None => (String::new(), f32::NEG_INFINITY),
    }
}

/// Hyperparameters for log-domain CTC prefix beam search with lightweight
/// domain-general plate character-transition scoring.
#[derive(Clone, Copy, Debug)]
pub struct BeamCfg {
    pub beam: usize,
    pub temp: f32,
    pub char_bonus: f32,
    pub trans_weight: f32,
}

impl BeamCfg {
    pub fn legacy() -> Self {
        Self {
            beam: 8,
            temp: 1.0,
            char_bonus: 0.0,
            trans_weight: 0.0,
        }
    }

    pub fn plate_default() -> Self {
        Self {
            beam: 12,
            temp: 1.0,
            char_bonus: 0.12,
            trans_weight: 0.35,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SymKind {
    Letter,
    Digit,
    Dash,
}

fn sym_kind(k: u8) -> SymKind {
    match k {
        1..=26 => SymKind::Letter,
        27..=36 => SymKind::Digit,
        _ => SymKind::Dash,
    }
}

/// Lightweight, country-agnostic license plate character-class transition score.
/// Rewards contiguous letter/digit blocks (1-3 letters, 1-4 digits) and penalizes
/// rapid single-character class oscillations and spurious dashes.
pub fn plate_transition_delta(prefix: &[u8], next_k: u8) -> f32 {
    let nk = sym_kind(next_k);
    if prefix.is_empty() {
        return match nk {
            SymKind::Letter => 0.15,
            SymKind::Digit => 0.0,
            SymKind::Dash => -1.5,
        };
    }
    if nk == SymKind::Dash {
        return if prefix.last().copied().map(sym_kind) == Some(SymKind::Dash) {
            -2.0
        } else {
            -0.35
        };
    }
    // Find trailing non-dash run type, length, and prior run length.
    let mut i = prefix.len();
    while i > 0 && sym_kind(prefix[i - 1]) == SymKind::Dash {
        i -= 1;
    }
    if i == 0 {
        return 0.0;
    }
    let cur = sym_kind(prefix[i - 1]);
    let mut rlen = 0usize;
    while i > 0 && sym_kind(prefix[i - 1]) == cur {
        rlen += 1;
        i -= 1;
    }
    let mut prev_rlen = 0usize;
    if i > 0 && sym_kind(prefix[i - 1]) != SymKind::Dash {
        let pk = sym_kind(prefix[i - 1]);
        while i > 0 && sym_kind(prefix[i - 1]) == pk {
            prev_rlen += 1;
            i -= 1;
        }
    }
    if nk == cur {
        match nk {
            SymKind::Letter => match rlen {
                1 => 0.20,
                2 => 0.05,
                3 => -0.25,
                _ => -0.60,
            },
            SymKind::Digit => match rlen {
                1..=3 => 0.22,
                4 => -0.20,
                _ => -0.60,
            },
            SymKind::Dash => -2.0,
        }
    } else if rlen == 1 {
        if prev_rlen >= 2 && cur == SymKind::Letter && nk == SymKind::Digit {
            // Common pattern: e.g. KL 53 E 964 / TN 42 R 2697
            0.05
        } else if prev_rlen == 1 {
            // Rapid L-D-L or D-L-D oscillation
            -0.55
        } else if prev_rlen == 0 && cur == SymKind::Letter && nk == SymKind::Digit {
            // Single leading letter followed by digits (e.g. A129XY196 / X753AT174)
            0.10
        } else {
            -0.20
        }
    } else {
        // Clean block boundary (e.g. OD->02, 02->AW, AW->9835, ABC->123)
        0.18
    }
}

/// Log-domain CTC prefix beam search with optional temperature scaling,
/// per-character insertion bonus, and lightweight character-transition prior.
pub fn ctc_beam_decode_transition(
    logits: &[f32],
    t: usize,
    c: usize,
    cfg: &BeamCfg,
) -> (String, f32) {
    use std::collections::HashMap;
    let inv_t = 1.0 / cfg.temp.max(0.1);
    let mut lp = vec![0.0f32; t * c];
    for ti in 0..t {
        let row = &logits[ti * c..(ti + 1) * c];
        let m = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b * inv_t));
        let z: f32 = row.iter().map(|&v| (v * inv_t - m).exp()).sum();
        let lz = m + z.ln();
        for k in 0..c {
            lp[ti * c + k] = row[k] * inv_t - lz;
        }
    }

    let neg_inf = f32::NEG_INFINITY;
    // (prefix, log_pb, log_pnb, prior_score)
    let mut beams: Vec<(Vec<u8>, f32, f32, f32)> = vec![(Vec::new(), 0.0, neg_inf, 0.0)];
    let beam_w = cfg.beam.max(1);
    for ti in 0..t {
        let mut next: HashMap<Vec<u8>, (f32, f32, f32)> = HashMap::new();
        let lp_blank = lp[ti * c];
        for (prefix, lpb, lpnb, prior) in &beams {
            let lptot = logsumexp(*lpb, *lpnb);
            let e = next
                .entry(prefix.clone())
                .or_insert((neg_inf, neg_inf, *prior));
            e.0 = logsumexp(e.0, lptot + lp_blank);

            for k in 1..c {
                let lpk = lp[ti * c + k];
                if lpk < -18.0 {
                    continue;
                }
                let ku = k as u8;
                if prefix.last() == Some(&ku) {
                    let e = next
                        .entry(prefix.clone())
                        .or_insert((neg_inf, neg_inf, *prior));
                    e.1 = logsumexp(e.1, *lpnb + lpk);
                    let np_prior = *prior
                        + cfg.char_bonus
                        + cfg.trans_weight * plate_transition_delta(prefix, ku);
                    let mut np = prefix.clone();
                    np.push(ku);
                    let e = next.entry(np).or_insert((neg_inf, neg_inf, np_prior));
                    e.1 = logsumexp(e.1, *lpb + lpk);
                } else {
                    let np_prior = *prior
                        + cfg.char_bonus
                        + cfg.trans_weight * plate_transition_delta(prefix, ku);
                    let mut np = prefix.clone();
                    np.push(ku);
                    let e = next.entry(np).or_insert((neg_inf, neg_inf, np_prior));
                    e.1 = logsumexp(e.1, lptot + lpk);
                }
            }
        }
        let mut v: Vec<(Vec<u8>, f32, f32, f32)> = next
            .into_iter()
            .map(|(p, (a, b, pr))| (p, a, b, pr))
            .collect();
        v.sort_by(|a, b| {
            let sa = logsumexp(a.1, a.2) + a.3;
            let sb = logsumexp(b.1, b.2) + b.3;
            sb.total_cmp(&sa)
        });
        v.truncate(beam_w);
        beams = v;
    }

    let best = beams.into_iter().max_by(|a, b| {
        let ta = if a.0.last().copied().map(sym_kind) == Some(SymKind::Dash) {
            -cfg.trans_weight
        } else {
            0.0
        };
        let tb = if b.0.last().copied().map(sym_kind) == Some(SymKind::Dash) {
            -cfg.trans_weight
        } else {
            0.0
        };
        (logsumexp(a.1, a.2) + a.3 + ta).total_cmp(&(logsumexp(b.1, b.2) + b.3 + tb))
    });
    match best {
        Some((p, lpb, lpnb, _)) => (
            p.iter()
                .filter_map(|&k| SYMBOLS.get(k as usize - 1))
                .collect(),
            logsumexp(lpb, lpnb),
        ),
        None => (String::new(), neg_inf),
    }
}

// ---------------------------------------------------------------------------
// Dataset container
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Sample {
    /// Flattened token features: `tokens * feat_dim`.
    pub features: Vec<f32>,
    /// Stage-specific regression target (bbox+conf / corners / none).
    pub target: Vec<f32>,
    /// CTC label for stage 3.
    pub text: Vec<u8>,
    /// Group id used to keep splits disjoint (source image / vehicle hash).
    pub group: u32,
}

#[derive(Clone, Debug)]
pub struct AlprDataset {
    pub stage: u8,
    pub feat_dim: u32,
    pub tokens: u32,
    pub target_dim: u32,
    pub samples: Vec<Sample>,
}

impl AlprDataset {
    pub fn new(stage: u8, tokens: usize, target_dim: usize) -> Self {
        Self {
            stage,
            feat_dim: FEAT_DIM as u32,
            tokens: tokens as u32,
            target_dim: target_dim as u32,
            samples: Vec::new(),
        }
    }

    pub fn new_with_feat_dim(stage: u8, tokens: usize, feat_dim: usize, target_dim: usize) -> Self {
        Self {
            stage,
            feat_dim: feat_dim as u32,
            tokens: tokens as u32,
            target_dim: target_dim as u32,
            samples: Vec::new(),
        }
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let mut out = Vec::new();
        out.extend_from_slice(DS_MAGIC);
        out.extend_from_slice(&(self.stage as u32).to_le_bytes());
        out.extend_from_slice(&self.feat_dim.to_le_bytes());
        out.extend_from_slice(&self.tokens.to_le_bytes());
        out.extend_from_slice(&self.target_dim.to_le_bytes());
        out.extend_from_slice(&(self.samples.len() as u32).to_le_bytes());
        for s in &self.samples {
            for v in &s.features {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for v in &s.target {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out.extend_from_slice(&(s.text.len() as u32).to_le_bytes());
            out.extend_from_slice(&s.text);
            out.extend_from_slice(&s.group.to_le_bytes());
        }
        if let Some(parent) = path.as_ref().parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("mkdir: {e}"))?;
        }
        std::fs::write(path.as_ref(), out).map_err(|e| format!("write dataset: {e}"))
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        // Stream the file. The 480x360 detector corpus is about 17 GiB, and
        // reading it into a byte buffer before decoding would double peak RAM.
        let file = std::fs::File::open(path.as_ref()).map_err(|e| format!("read dataset: {e}"))?;
        let mut reader = std::io::BufReader::new(file);
        Self::from_reader(&mut reader)
    }

    fn from_reader(reader: &mut impl std::io::Read) -> Result<Self, String> {
        let mut header = [0u8; 28];
        reader
            .read_exact(&mut header)
            .map_err(|e| format!("read dataset header: {e}"))?;
        if &header[0..8] != DS_MAGIC {
            return Err("bad ALPR dataset magic".into());
        }
        let u = |at: usize| u32::from_le_bytes(header[at..at + 4].try_into().unwrap()) as usize;
        let stage = u(8) as u8;
        let feat_dim = u(12);
        let tokens = u(16);
        let target_dim = u(20);
        let count = u(24);
        let mut samples = Vec::with_capacity(count);
        for _ in 0..count {
            let features = read_f32s(reader, tokens * feat_dim)?;
            let target = read_f32s(reader, target_dim)?;
            let mut len_buf = [0u8; 4];
            reader
                .read_exact(&mut len_buf)
                .map_err(|e| format!("read dataset text length: {e}"))?;
            let tl = u32::from_le_bytes(len_buf) as usize;
            let mut text = vec![0u8; tl];
            reader
                .read_exact(&mut text)
                .map_err(|e| format!("read dataset text: {e}"))?;
            reader
                .read_exact(&mut len_buf)
                .map_err(|e| format!("read dataset group: {e}"))?;
            let group = u32::from_le_bytes(len_buf);
            samples.push(Sample {
                features,
                target,
                text,
                group,
            });
        }
        Ok(Self {
            stage,
            feat_dim: feat_dim as u32,
            tokens: tokens as u32,
            target_dim: target_dim as u32,
            samples,
        })
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 32 || &data[0..8] != DS_MAGIC {
            return Err("bad ALPR dataset magic".into());
        }
        let u = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize;
        let stage = u(8) as u8;
        let feat_dim = u(12);
        let tokens = u(16);
        let target_dim = u(20);
        let count = u(24);
        let mut at = 28usize;
        let mut samples = Vec::with_capacity(count);
        for _ in 0..count {
            let mut features = Vec::with_capacity(tokens * feat_dim);
            for _ in 0..tokens * feat_dim {
                features.push(f32::from_le_bytes(data[at..at + 4].try_into().unwrap()));
                at += 4;
            }
            let mut target = Vec::with_capacity(target_dim);
            for _ in 0..target_dim {
                target.push(f32::from_le_bytes(data[at..at + 4].try_into().unwrap()));
                at += 4;
            }
            let tl = u(at);
            at += 4;
            let text = data[at..at + tl].to_vec();
            at += tl;
            let group = u(at) as u32;
            at += 4;
            samples.push(Sample {
                features,
                target,
                text,
                group,
            });
        }
        Ok(Self {
            stage,
            feat_dim: feat_dim as u32,
            tokens: tokens as u32,
            target_dim: target_dim as u32,
            samples,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn homography_roundtrip() {
        let src: Quad = [(10.0, 20.0), (110.0, 15.0), (120.0, 70.0), (8.0, 66.0)];
        let dst: Quad = [(0.0, 0.0), (127.0, 0.0), (127.0, 31.0), (0.0, 31.0)];
        let h = homography(&dst, &src).unwrap();
        let inv = invert3(&h).unwrap();
        for p in src {
            let q = apply_h(&h, p);
            let back = apply_h(&inv, q);
            assert!((back.0 - p.0).abs() < 1e-3 && (back.1 - p.1).abs() < 1e-3);
        }
    }

    #[test]
    fn zoom_grid_width_follows_token_count() {
        assert_eq!(zoom_grid_w(300, 0), 20);
        assert_eq!(zoom_grid_w(1200, 0), 40);
        assert_eq!(zoom_grid_w(2700, 0), 60);
        assert_eq!(zoom_grid_w(2700, 48), 48);
    }

    #[test]
    fn quad_iou_identity() {
        let q: Quad = [(0.0, 0.0), (10.0, 0.0), (10.0, 5.0), (0.0, 5.0)];
        assert!((quad_iou(&q, &q) - 1.0).abs() < 1e-5);
        let o: Quad = [(5.0, 0.0), (15.0, 0.0), (15.0, 5.0), (5.0, 5.0)];
        let iou = quad_iou(&q, &o);
        assert!((iou - (25.0 / 75.0)).abs() < 1e-4, "{iou}");
    }

    #[test]
    fn ctc_encode_preserves_repeats_and_blank_alignment() {
        assert_eq!(ctc_encode("AA"), vec![1, 1]);
        assert_eq!(ctc_encode("11"), vec![28, 28]);
        assert_eq!(ctc_encode("A11B"), vec![1, 28, 28, 2]);
        assert_eq!(ctc_encode("AA-11"), vec![1, 1, 37, 28, 28]);
        assert_eq!(ctc_encode("AB12"), vec![1, 2, 28, 29]);
        assert_eq!(ctc_encode("a b"), vec![1, 2]);

        // Verify CTC loss and greedy/beam decoding handle blank-separated repeats.
        let c = num_classes();
        let t = 5;
        let mut logits = vec![-6.0f32; t * c];
        let set = |l: &mut [f32], ti: usize, cls: usize, v: f32| l[ti * c + cls] = v;
        set(&mut logits, 0, char_class('A').unwrap() as usize, 6.0);
        set(&mut logits, 1, char_class('1').unwrap() as usize, 6.0);
        set(&mut logits, 2, 0, 6.0); // blank separator
        set(&mut logits, 3, char_class('1').unwrap() as usize, 6.0);
        set(&mut logits, 4, char_class('B').unwrap() as usize, 6.0);
        let target = ctc_encode("A11B");
        let (loss_blank, _) = ctc_loss_grad(&logits, t, c, &target).unwrap();
        assert!(
            loss_blank.is_finite() && loss_blank < 0.05,
            "loss={loss_blank}"
        );
        assert_eq!(ctc_decode(&logits, t, c), "A11B");
        assert_eq!(
            ctc_beam_decode_transition(&logits, t, c, &BeamCfg::legacy()).0,
            "A11B"
        );
        // Without blank between repeated '1', loss must be much higher.
        set(&mut logits, 2, 0, -6.0);
        set(&mut logits, 2, char_class('1').unwrap() as usize, 6.0);
        let (loss_noblank, _) = ctc_loss_grad(&logits, t, c, &target).unwrap();
        assert!(loss_noblank > loss_blank + 5.0);
    }

    #[test]
    fn ctc_loss_is_finite() {
        let t = 8;
        let c = num_classes();
        let probs: Vec<f32> = (0..t * c).map(|i| 0.5 + (i % 7) as f32 * 0.05).collect();
        let l = ctc_loss(&probs, t, c, &[1, 2]).unwrap();
        assert!(l.is_finite());
    }

    #[test]
    fn ctc_grad_matches_finite_difference() {
        let t = 6;
        let c = num_classes();
        let logits: Vec<f32> = (0..t * c).map(|i| ((i % 13) as f32 - 6.0) * 0.21).collect();
        let labels = vec![1u8, 2, 3];
        let (_, dl) = ctc_loss_grad(&logits, t, c, &labels).unwrap();
        let eps = 1e-3;
        for k in 0..t * c {
            let mut lp = logits.clone();
            lp[k] += eps;
            let mut lm = logits.clone();
            lm[k] -= eps;
            let l1 = ctc_loss_grad(&lp, t, c, &labels).unwrap().0;
            let l2 = ctc_loss_grad(&lm, t, c, &labels).unwrap().0;
            let fd = (l1 - l2) / (2.0 * eps);
            assert!((fd - dl[k]).abs() < 2e-2, "k={k} fd={fd} dl={}", dl[k]);
        }
    }

    #[test]
    fn two_line_unwrap_places_rows_left_to_right() {
        let mut img = Image::new(20, 10, 255);
        for x in 0..20 {
            img.gray[x] = 10;
            img.gray[9 * 20 + x] = 40;
        }
        let wide = infer::unwrap_two_line(&img);
        assert!(wide.w > img.w);
        assert!(wide.h >= 1);
        assert_eq!(wide.gray[0], 10);
        let last = wide.gray[(wide.h - 1) * wide.w + wide.w - 1];
        assert_eq!(last, 40);
    }

    #[test]
    fn rotate_expand_keeps_a_dark_bar() {
        let mut img = Image::new(40, 16, 255);
        for y in 6..10 {
            for x in 4..36 {
                img.gray[y * 40 + x] = 0;
            }
        }
        let rot = img.rotate_expand(0.0, 255);
        assert_eq!((rot.w, rot.h), (40, 16));
        let rot = img.rotate_expand(90.0, 255);
        assert!(rot.h > rot.w);
        let darkest = rot.gray.iter().copied().min().unwrap_or(255);
        assert!(darkest < 20, "darkest={darkest} size={}x{}", rot.w, rot.h);
    }

    #[test]
    fn image_resize_roundtrip_dimensions() {
        let img = Image::new(31, 17, 100);
        let r = img.resize(8, 6);
        assert_eq!((r.w, r.h), (8, 6));
        assert!(r.gray.iter().all(|&v| v == 100));
    }

    #[test]
    fn jpeg_exif_orientation_is_applied() {
        let path =
            "artifacts/alpr_v5/data_fix/e2e/datacluster/dc_license_plates_7K9NEIDD2KK46L6F.jpg";
        if !std::path::Path::new(path).exists() {
            return;
        }
        let img = Image::load(path).expect("oriented jpeg");
        // Raw pixels are 4032x3024; EXIF orientation 6 makes the upright view 3024x4032.
        assert_eq!((img.w, img.h), (3024, 4032));
    }

    #[test]
    fn alphabet_table_is_clean() {
        let mut seen = std::collections::HashSet::new();
        for &c in SYMBOLS {
            assert!(seen.insert(c), "duplicate symbol {c}");
            assert!(c.is_ascii(), "v1 alphabet must be ASCII");
            assert_ne!(c, ' ', "space is not a class");
        }
        assert_eq!(num_classes(), SYMBOLS.len() + 1);
        assert_eq!(char_class('a'), char_class('A'));
        assert!(char_class(' ').is_none());
    }

    #[test]
    fn dataset_roundtrip() {
        let mut ds = AlprDataset::new(3, 4, 0);
        ds.samples.push(Sample {
            features: (0..4 * FEAT_DIM)
                .map(|i| (i % 7) as f32 * 0.1 - 0.3)
                .collect(),
            target: vec![],
            text: vec![1, 2, 3],
            group: 42,
        });
        let path = std::env::temp_dir().join("alpr_ds_roundtrip.bin");
        ds.save(&path).unwrap();
        let back = AlprDataset::load(&path).unwrap();
        assert_eq!(back.stage, 3);
        assert_eq!(back.samples.len(), 1);
        assert_eq!(back.samples[0].text, vec![1, 2, 3]);
        assert_eq!(back.samples[0].group, 42);
        assert_eq!(back.samples[0].features, ds.samples[0].features);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn zoom_targets_and_decode() {
        let base = [0.5f32, 0.5, 0.2, 0.1, 1.0];
        let zt = zoom_targets(&base, 300, 20);
        let positives = zt.chunks(5).filter(|c| c[4] > 0.5).count();
        assert!(positives >= 1, "no positive token");
        // Feed the exact targets back as logits: decode must recover the box.
        let (box4, conf) = zoom_decode(&zt, 300, 20);
        assert!(conf > 0.5);
        assert!((box4[0] - base[0]).abs() < 1e-3, "{box4:?}");
        assert!((box4[1] - base[1]).abs() < 1e-3);
        assert!((box4[2] - base[2]).abs() < 1e-3);

        // Smaller than one 40x30 cell: no center falls inside, but the
        // nearest cell must still carry the box.
        let tiny = [0.501f32, 0.501, 0.01, 0.01, 1.0];
        let zt = zoom_targets(&tiny, 1200, 40);
        let positives = zt.chunks(5).filter(|c| c[4] > 0.5).count();
        assert_eq!(positives, 1, "tiny plate lost its only positive cell");
        let (box4, conf) = zoom_decode(&zt, 1200, 40);
        assert!(conf > 0.5);
        assert!((box4[0] - tiny[0]).abs() < 1e-3, "{box4:?}");
        assert!((box4[1] - tiny[1]).abs() < 1e-3);
    }

    #[test]
    fn cer_matches_levenshtein() {
        assert_eq!(cer("ABC", "ABC"), 0.0);
        assert!((cer("ABD", "ABC") - 1.0 / 3.0).abs() < 1e-6);
        assert!((cer("", "AB") - 1.0).abs() < 1e-6);
    }

    #[test]
    fn ctc_beam_transition_prefers_plate_runs() {
        // Construct 6 frames: clear 'O', 'D', ambiguous '0'/'O', '2', 'A', 'W'
        let c = num_classes();
        let t = 6;
        let mut logits = vec![-6.0f32; t * c];
        let set = |l: &mut [f32], ti: usize, ch: char, v: f32| {
            let k = char_class(ch).unwrap() as usize;
            l[ti * c + k] = v;
        };
        set(&mut logits, 0, 'O', 5.0);
        set(&mut logits, 1, 'D', 5.0);
        set(&mut logits, 2, 'O', 2.02); // slightly higher O vs 0
        set(&mut logits, 2, '0', 2.00);
        set(&mut logits, 3, '2', 5.0);
        set(&mut logits, 4, 'A', 5.0);
        set(&mut logits, 5, 'W', 5.0);

        let (plain, _) = ctc_beam_decode_transition(&logits, t, c, &BeamCfg::legacy());
        assert_eq!(plain, "ODO2AW");

        let (scored, _) = ctc_beam_decode_transition(&logits, t, c, &BeamCfg::plate_default());
        assert_eq!(scored, "OD02AW");
    }
}
