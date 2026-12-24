// bool_infer.wgsl — inference forward kernels for the HTML extractor CSR bundle.
// Inference-only subset: forward entry points extracted verbatim;
// all non-entry definitions (structs, bindings, helpers) retained.

// GPU QAT training kernels: 1-bit STE weights + block masks + AdamW.
//
// One generic uniform `P` (80 B) is addressed per dispatch, so all dispatches
// of a step share a single bind-group layout.
// Parameter tensors live in flat pools addressed by offsets in `P`:
//   W     : latent f32 weights (and f32 norms / embeddings / head)
//   G     : gradients, same layout
//   WQ    : materialized `w_q = mask * alpha * sign(W)` (for check/export/legacy)
//   MASK  : one bit per (row, 32-weight block)
//   ALPHA : per-row scale
//   SP    : packed 1-bit sign words (`WSIGN`) + active CSR/CSC/tile indices
//
// STE forward/backward contract:
//   y  = alpha * sum_j sign(w_j) x_j            (masked blocks only)
//   dx = alpha * sum_j sign(w_j) dy_j           = w_q^T dy
//   dw = mask * sum_r dy_r x_r                  (alpha detached)

struct P {
    rows: u32,
    cols: u32,
    t: u32,
    stride: u32,
    nb: u32,
    off0: u32,
    off1: u32,
    off2: u32,
    off3: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    s0: f32,
    s1: f32,
    i0: u32,
    i1: u32,
    i2: u32,
    i3: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<uniform> PP: P;
@group(0) @binding(1) var<storage, read_write> W: array<f32>;
@group(0) @binding(2) var<storage, read_write> G: array<f32>;
@group(0) @binding(3) var<storage, read_write> WQ: array<f32>;
@group(0) @binding(4) var<storage, read> MASK: array<u32>;
@group(0) @binding(5) var<storage, read_write> ALPHA: array<f32>;
@group(0) @binding(6) var<storage, read_write> IN: array<f32>;
@group(0) @binding(7) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(8) var<storage, read_write> IN2: array<f32>;
@group(0) @binding(9) var<storage, read_write> OUT2: array<f32>;
@group(0) @binding(10) var<storage, read_write> AUX: array<f32>;
@group(0) @binding(11) var<storage, read_write> IN3: array<f32>;
@group(0) @binding(12) var<storage, read_write> IDX: array<u32>;
@group(0) @binding(13) var<storage, read_write> AM: array<f32>;
@group(0) @binding(14) var<storage, read_write> AV: array<f32>;
@group(0) @binding(15) var<storage, read_write> SP: array<u32>;

fn kept(o: u32, b: u32) -> bool {
    let idx = o * PP.nb + b;
    return (MASK[PP.off1 + idx / 32u] & (1u << (idx % 32u))) != 0u;
}

var<workgroup> red: array<f32, 256>;
var<workgroup> mred: array<f32, 256>;
var<workgroup> sh_f: array<f32, 1056>;
var<workgroup> sh_u: array<u32, 1056>;

fn reduce(width: u32, lid: u32, v: f32) -> f32 {
    red[lid] = v;
    workgroupBarrier();
    var stride = width >> 1u;
    while (stride > 0u) {
        if (lid < stride) {
            red[lid] = red[lid] + red[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    return red[0];
}

fn reduce_max(width: u32, lid: u32, v: f32) -> f32 {
    mred[lid] = v;
    workgroupBarrier();
    var stride = width >> 1u;
    while (stride > 0u) {
        if (lid < stride) {
            mred[lid] = max(mred[lid], mred[lid + stride]);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    return mred[0];
}

// ---------------------------------------------------------------------------
// Embedding
// ---------------------------------------------------------------------------

// x[r, i] = emb[tok[r], i] + pos[(r % t), i].  P: cols = h, t = ctx,
// off0 = emb, off1 = pos.


// demb[v, i] += sum_{r: tok[r] == v} dx[r, i].  P: cols = h, off0 = emb.

// Cooperative 128-token-chunk LDS scan (no serial unrolled compaction loop).

// dpos[t, i] += sum_b dx[b * ctx + t, i].  P: cols = h, t = ctx, off0 = pos.


// ---------------------------------------------------------------------------
// RMSNorm
// ---------------------------------------------------------------------------

// y[r, i] = x[r, i] * rsqrt(mean(x[r]^2) + eps) * g[i]; AUX[r] = rstd.
// P: cols = dim, off0 = gain, s0 = eps.


// dx += dout * g * rstd - x * dot, dot = sum(dout * g * x) * rstd^3 / dim.
// P: cols = dim, off0 = gain, i2 = overwrite flag (1 = `=`, 0 = `+=`).
// IN = dout, IN2 = x, AUX = rstd, OUT = dx.


// dg[i] += sum_r dout[r, i] * x[r, i] * rstd[r].  P: cols = dim.

// 16-way parallel Split-K over `r`, 16 columns per workgroup (`wg.x * 16`).

// ---------------------------------------------------------------------------
// 1-bit masked matvec / GEMM (legacy + Phase 49 CSR/CSC kernels)
// ---------------------------------------------------------------------------

@compute @workgroup_size(32)
fn bm_fwd(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o = wg.x;
    let r = wg.y * 32u + lid.x;
    if (r >= PP.t) {
        return;
    }
    var acc = 0.0;
    for (var b = 0u; b < PP.nb; b = b + 1u) {
        if (!kept(o, b)) {
            continue;
        }
        for (var j = 0u; j < 32u; j = j + 1u) {
            acc += WQ[PP.off0 + o * PP.cols + b * 32u + j] * IN[r * PP.cols + b * 32u + j];
        }
    }
    OUT[r * PP.stride + PP.i0 + o] = acc;
}



const RT: u32 = 8u;
const NW: u32 = 1u;
var<workgroup> wq_sh: array<f32, 32 * 32 * NW>;
var<workgroup> dy_sh: array<f32, 32 * RT>;





// Materialize wq = mask ? alpha[o] * sign(w) : 0.  P: rows, cols, off0 = wq,
// off1 = mask, off2 = alpha, off3 = w.

// alpha[o] = mean |w| over kept blocks.  P: rows, cols, off0 = alpha, off1 =
// mask, off3 = w.

// ---------------------------------------------------------------------------
// Phase 49: Active-block CSR/CSC + packed 1-bit sign kernels
// ---------------------------------------------------------------------------

// 4-warp (4 rows/workgroup) active-block `alpha[o]` + packed 32-bit `WSIGN[o, b]` writer.
// Visits ONLY kept blocks via `CSR_ROW` / `CSR_BLK` in `SP`.
// P: rows, cols, nb, off0 = alpha_base, off1 = csr_row_off, off2 = csr_blk_off,
// off3 = w_base, q_off = wsign_base, i1 = max_row_len (uniform barrier bound).

// Coalesced active-block CSR forward with 8x token-row reuse and fused epilogues.
// 4 warps per workgroup -> 4 output rows `o = wg.x * 4 + wid`, 8 token rows `r0 = wg.y * 8`.
// P: rows, cols, t = BT, stride, nb, off0 = alpha_base, off1 = csr_row_off,
// off2 = csr_blk_off, q_off = wsign_base, i0 = y_off,
// i1 = epilogue (0: plain, 1: OUT = IN2 + tot, 2: OUT = tot & OUT2 = IN2 + tot, 3: OUT = tot & OUT2 = silu(tot)).

// Active-row CSC tiled GEMM for `dX = dY @ W_q`.
// 4 warps share 1 column block `blk = wg.x` (`32` columns) across `32` token rows `r_base = wg.y * 32`.
// P: rows, cols, t = BT, stride, nb, off0 = wsign_base, off1 = csc_col_off,
// off2 = csc_row_off, off3 = alpha_base, q_off = csc_col_base, i0 = dy_col_off,
// i2 = epilogue (0: overwrite, 1: accumulate, 2: fused silu_bwd with IN3 = raw).

// Active-tile 4-warp Split-K GEMM for `dW = mask * dY^T @ X`.
// Each workgroup executes one compacted `BwdWTile` (`blk` + up to 8 active rows).
// P: cols, t = BT, stride, off0 = g_base, off2 = tile_base_in_SP, i0 = dy_col_off, i1 = num_tiles.
// IN = x, IN2 = dy.

// ---------------------------------------------------------------------------
// Attention (full causal window, batched)
// ---------------------------------------------------------------------------

const MAXT: u32 = 512u;
var<workgroup> aprob: array<f32, MAXT>;
var<workgroup> ads: array<f32, MAXT>;


// 4-warp 16-key-chunk causal attention forward (`Q` in 4 VGPRs, `MAXT = 128` 1-thread/token
// softmax, `tid = d` 512B-coalesced zero-barrier `P @ V` accumulation).


// 4-warp 16-key-chunk attention score backward (`dctx` in 4 VGPRs, `tid = d` zero-barrier `dS @ K`).


// 4-warp (`tid = d`) coalesced `dK`/`dV` backward (`1` barrier total per workgroup).

// ---------------------------------------------------------------------------
// Elementwise ops
// ---------------------------------------------------------------------------

// Rotary position embedding (adjacent-pair convention) over one buffer region
// in place.  P: cols = head dim, t = ctx, i1 = row stride, off0 = region base,
// s0 = +1 forward / -1 backward.  Grid: (tokens, heads).



@compute @workgroup_size(64)
fn silu(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = ((wg.y * 65535u + wg.x) * 64u + lid.x);
    if (i < PP.rows) {
        let v = IN[i];
        OUT[i] = v / (1.0 + exp(-v));
    }
}


@compute @workgroup_size(64)
fn add_inplace(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = ((wg.y * 65535u + wg.x) * 64u + lid.x);
    if (i < PP.rows) {
        OUT[i] = OUT[i] + IN[i];
    }
}







// ---------------------------------------------------------------------------
// Head + cross-entropy
// ---------------------------------------------------------------------------

@compute @workgroup_size(32)
fn head_fwd(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let v = wg.x;
    let r = wg.y * 32u + lid.x;
    if (r >= PP.t) {
        return;
    }
    var acc = 0.0;
    for (var i = 0u; i < PP.cols; i = i + 1u) {
        acc += W[PP.off0 + v * PP.cols + i] * IN[r * PP.cols + i];
    }
    OUT[r * PP.rows + v] = acc;
}

// Coalesced 4-warp x 8-row GEMM for `logits[BT, V] = xf[BT, H] @ head^T[V, H]`.
// Grid: (V / 4, ceil(BT / 8), 1).



// Shared-memory tiled GEMM for `dxf[BT, H] = dlogits[BT, V] @ head[V, H]`.
// Grid: (H / 32, ceil(BT / 32), 1). Overwrites OUT directly (no zero_n needed).


// 4-warp Split-K tiled GEMM for `dhead[V, H] = dlogits^T[V, BT] @ xf[BT, H]`.
// Grid: (V / 8, H / 32, 1). IN = xf, IN2 = dlogits.

// ---------------------------------------------------------------------------
// Optimizer
// ---------------------------------------------------------------------------

// AdamW over the flat parameter pool.  The gradient is clamped per element
// (no global norm: one huge element must not rescale every other update).
// P: rows = n, s0 = step, s1 = lr, i0 = weight-decay bits, i1 = clamp bits.

// 256-thread AdamW with host-precomputed `bc1 = bitcast<f32>(PP.q_off)` and
// `bc2 = bitcast<f32>(PP.k_off)` (eliminates 2 transcendental `pow` calls per parameter).

// ---------------------------------------------------------------------------
// Phase 49 Wave-2: Dedicated SRV (`read`) + Transposed `XT`/`DYT` BM Kernels
// (`@group(1)`: 3 pure read-only DX12 SRVs + 1 single read-write UAV)
// ---------------------------------------------------------------------------

@group(1) @binding(0) var<uniform> FP: P;
@group(1) @binding(1) var<storage, read> F_SP: array<u32>;
@group(1) @binding(2) var<storage, read> F_RO1: array<f32>;
@group(1) @binding(3) var<storage, read> F_RO2: array<f32>;
@group(1) @binding(4) var<storage, read_write> F_OUT: array<f32>;

// 32x32 shared-memory tiled transpose: `F_OUT[c * bt_pad + r] = F_RO1[off0 + r * cols + c]`
// (pads `r >= t` with `0.0` up to `stride = bt_pad` multiple of 32; `FP.i1 == 1` fuses `relu_mask_bwd`!).

// Zero-barrier active-block CSR forward on transposed `X_T[cols, bt_pad]` (`F_RO2`).
// 4 warps = 4 output rows `o = wg.x * 4 + wid`; each lane owns 2 token chunks (`64` token rows = 256 B L0 sweet spot!).
// Grid: (rows / 4, ceil(bt_pad / 64), 1).

// Zero-inner-barrier CSC outer-product GEMM for `dX = dY @ W_q` on transposed `dY_T[rows, bt_pad]` (`F_RO2`).
// One workgroup computes `64 token_rows x 32 cols` (`2` 32x32 tiles sharing `SP`/`ALPHA` loads!).
// Grid: (nb, ceil(bt_pad / 64), 1).

// 4-warp Split-K active-tile GEMM for `dW = mask * dY^T @ X` with 32-row full-wave
// coalesced `dY_T` staging (`2x` fewer barriers, 128-byte coalesced SRV reads!).
