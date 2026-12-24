// html_infer.wgsl — inference forward kernels for the HTML extractor.
// Inference-only subset: forward entry points extracted verbatim;
// all non-entry definitions (structs, bindings, helpers) retained.

// HTML node-classifier kernels layered on the bool_qat training engine.
//
// The bind group is byte-for-byte the same 16-binding layout as
// `bool_qat_train.wgsl`, so these entry points share bind groups and the `P`
// uniform with the existing norm / block-sparse matmul / STE / AdamW kernels.
// Only the three operations not present in the generative engine live here:
//   * hx_mix_fwd  : bidirectional previous/current/next block context
//   * hx_mix_bwd  : exact transpose of that context average
//   * hx_bce_dlogits : BCE-with-logits loss + dlogits + head bias gradient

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
@group(0) @binding(13) var<storage, read_write> SP: array<u32>;
@group(0) @binding(14) var<storage, read_write> AM: array<f32>;
@group(0) @binding(15) var<storage, read_write> AV: array<f32>;

const PAD: u32 = 0xffffffffu;

fn same_doc(a: u32, b: u32) -> bool {
    return a == b;
}

fn neighbor_count(r: u32, doc: u32) -> f32 {
    var cnt = 1.0;
    if (r > 0u && same_doc(IDX[r - 1u], doc)) {
        cnt += 1.0;
    }
    if (r + 1u < PP.t && same_doc(IDX[r + 1u], doc)) {
        cnt += 1.0;
    }
    return cnt;
}

// Bidirectional block context: OUT[r, i] = mean of IN over neighbors of r that
// belong to the same document (previous, current, next).  P: t, cols.
@compute @workgroup_size(64)
fn hx_mix_fwd(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let r = wg.y * 65535u + wg.x;
    let i = wg.z * 64u + lid.x;
    if (r >= PP.t || i >= PP.cols) {
        return;
    }
    let doc = IDX[r];
    if (doc == PAD) {
        OUT[r * PP.cols + i] = 0.0;
        return;
    }
    var acc = IN[r * PP.cols + i];
    var cnt = 1.0;
    if (r > 0u && same_doc(IDX[r - 1u], doc)) {
        acc += IN[(r - 1u) * PP.cols + i];
        cnt += 1.0;
    }
    if (r + 1u < PP.t && same_doc(IDX[r + 1u], doc)) {
        acc += IN[(r + 1u) * PP.cols + i];
        cnt += 1.0;
    }
    OUT[r * PP.cols + i] = acc / cnt;
}

// Exact transpose of hx_mix_fwd.  P: t, cols.

// Concatenate IN [t, i0] and IN2 [t, cols - i0] into OUT [t, cols].
@compute @workgroup_size(64)
fn hx_concat(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let r = wg.y * 65535u + wg.x;
    let i = wg.z * 64u + lid.x;
    if (r >= PP.t || i >= PP.cols) {
        return;
    }
    if (i < PP.i0) {
        OUT[r * PP.cols + i] = IN[r * PP.i0 + i];
    } else {
        OUT[r * PP.cols + i] = IN2[r * (PP.cols - PP.i0) + (i - PP.i0)];
    }
}

// Extract the first PP.cols columns of IN [t, i0] into OUT [t, cols].

var<workgroup> hx_red: array<f32, 256>;

fn hx_reduce_width(lid: u32, v: f32, width: u32) -> f32 {
    hx_red[lid] = v;
    workgroupBarrier();
    var stride = width >> 1u;
    loop {
        if (stride == 0u) { break; }
        if (lid < stride) {
            hx_red[lid] = hx_red[lid] + hx_red[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    return hx_red[0];
}

fn hx_reduce256(lid: u32, v: f32) -> f32 {
    return hx_reduce_width(lid, v, 256u);
}

// RMSNorm forward with a 2D row grid (supports > 65,535 packed rows).
// P: cols = dim, t = rows, off0 = gain, s0 = eps.
@compute @workgroup_size(128)
fn hx_norm_fwd(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let r = wg.y * 65535u + wg.x;
    if (r >= PP.t) {
        return;
    }
    let dim = PP.cols;
    var ss = 0.0;
    for (var i = lid.x; i < dim; i = i + 128u) {
        let v = IN[r * dim + i];
        ss += v * v;
    }
    let s = hx_reduce_width(lid.x, ss, 128u);
    let inv = inverseSqrt(s / f32(dim) + PP.s0);
    if (lid.x == 0u) {
        AUX[r] = inv;
    }
    for (var i = lid.x; i < dim; i = i + 128u) {
        OUT[r * dim + i] = IN[r * dim + i] * inv * W[PP.off0 + i];
    }
}

// z[r] = IN[r] + W[off1]; OUT[r] = (sigmoid(z) - label) * weight / valid_count;
// AUX[0] = weighted mean BCE; G[off1] += weighted mean(sigmoid(z) - label).
// IDX[r] holds the label, or PAD for a padding row.
// P: t, off1 = bias, i0 = valid, s0 = pos_weight (1.0 preserves the old loss).

// Per-document mean+max pooling broadcast: OUT [t, 2*cols] holds, per row, the
// segment mean (first cols) and segment max (second cols) of IN over the
// contiguous same-document segment in IDX. P: t, cols.
@compute @workgroup_size(64)
fn hx_pagepool_fwd(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let r = wg.y * 65535u + wg.x;
    let i = wg.z * 64u + lid.x;
    if (r >= PP.t || i >= PP.cols) {
        return;
    }
    let doc = IDX[r];
    if (doc == PAD) {
        OUT[r * 2u * PP.cols + i] = 0.0;
        OUT[r * 2u * PP.cols + PP.cols + i] = 0.0;
        return;
    }
    var lo = r;
    while (lo > 0u && same_doc(IDX[lo - 1u], doc)) {
        lo -= 1u;
    }
    var hi = r;
    while (hi + 1u < PP.t && same_doc(IDX[hi + 1u], doc)) {
        hi += 1u;
    }
    var sum = 0.0;
    var mx = IN[lo * PP.cols + i];
    var rr = lo;
    loop {
        let v = IN[rr * PP.cols + i];
        sum += v;
        mx = max(mx, v);
        if (rr >= hi) {
            break;
        }
        rr += 1u;
    }
    OUT[r * 2u * PP.cols + i] = sum / f32(hi - lo + 1u);
    OUT[r * 2u * PP.cols + PP.cols + i] = mx;
}

// Concatenate IN [t, i0], IN2 [t, i1-i0] and IN3 [t, cols-i1] into
// OUT [t, cols]. P: t, cols, i0, i1.
@compute @workgroup_size(64)
fn hx_concat3(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let r = wg.y * 65535u + wg.x;
    let i = wg.z * 64u + lid.x;
    if (r >= PP.t || i >= PP.cols) {
        return;
    }
    if (i < PP.i0) {
        OUT[r * PP.cols + i] = IN[r * PP.i0 + i];
    } else if (i < PP.i1) {
        OUT[r * PP.cols + i] = IN2[r * (PP.i1 - PP.i0) + (i - PP.i0)];
    } else {
        OUT[r * PP.cols + i] = IN3[r * (PP.cols - PP.i1) + (i - PP.i1)];
    }
}
