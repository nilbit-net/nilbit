//! Warm GPU inference for the exported HTML-extraction CSR bundle.
//!
//! Reuses the bool_qat forward kernels (`bm_fwd`, `silu`, `add_inplace`,
//! `head_fwd`) and the HTML-specific `hx_norm_fwd` / `hx_mix_fwd` /
//! `hx_concat` entry points. The model and CSR buffers are uploaded once at
//! startup; forward graphs are cached by packed row count so requests avoid
//! pipeline and bind-group cold starts.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};

use crate::gpu::GpuContext;
use crate::html_extract::{BLOCK, CsrBundle, Document, FEATURE_DIM};

const UNIF_STRIDE: u64 = 256;
const UNIF_SLOTS: usize = 4096;
const SLOTS_PER_GRAPH: usize = 64;
const KEEP_EPS: f32 = 1e-5;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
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
}

#[derive(Clone, Copy, Default)]
struct Roles {
    in0: u32,
    out: u32,
    in2: u32,
    in3: u32,
    aux: u32,
}

#[derive(Clone)]
struct Disp {
    pipe: usize,
    bg: wgpu::BindGroup,
    wg: (u32, u32, u32),
}

#[derive(Clone)]
struct CachedGraph {
    disps: Vec<Disp>,
    unif: Vec<P>,
    slot_base: usize,
}

struct GpuMat {
    rows: usize,
    cols: usize,
    nb: usize,
    wq: usize,
    mask: usize,
}

struct DenseLayout {
    gains: Vec<usize>,
    gain_final: usize,
    head: usize,
    bias: usize,
}

#[derive(Clone, Copy)]
struct FwdActs {
    feat: u32,
    x: u32,
    nrm: u32,
    mix: u32,
    ctxm: u32,
    proj: u32,
    hid: u32,
    rstd: u32,
    nf: u32,
    pool: u32,
    hcat: u32,
    logits: u32,
    total: usize,
}

impl FwdActs {
    fn new(hidden: usize, ff: usize, t: usize, head_cols: usize, pooled: bool) -> Self {
        let mut next = 0usize;
        let mut take = |n: usize| -> u32 {
            let o = next.div_ceil(64) * 64;
            next = o + n;
            o as u32
        };
        let feat = take(t * FEATURE_DIM);
        let x = take(t * hidden);
        let nrm = take(t * hidden);
        let mix = take(t * hidden);
        let ctxm = take(t * hidden);
        let proj = take(t * ff);
        let hid = take(t * ff);
        let rstd = take(t);
        let nf = take(t * hidden);
        let pool = take(if pooled { t * 2 * hidden } else { 0 });
        let hcat = take(t * head_cols);
        let logits = take(t);
        Self {
            feat,
            x,
            nrm,
            mix,
            ctxm,
            proj,
            hid,
            rstd,
            nf,
            pool,
            hcat,
            logits,
            total: next,
        }
    }
}

/// Warm GPU context plus model buffers and cached forward graphs.
pub struct GpuRunner {
    ctx: GpuContext,
    bgl: wgpu::BindGroupLayout,
    pipes: Vec<wgpu::ComputePipeline>,
    w_dense: wgpu::Buffer,
    wq: wgpu::Buffer,
    mask: wgpu::Buffer,
    dummy: wgpu::Buffer,
    act: wgpu::Buffer,
    tokens: wgpu::Buffer,
    unif: wgpu::Buffer,
    mats: Vec<GpuMat>,
    index: HashMap<(usize, usize), usize>,
    dense: DenseLayout,
    hidden: usize,
    ff: usize,
    head_cols: usize,
    pooled: bool,
    bias: f32,
    max_rows: usize,
    graphs: HashMap<usize, CachedGraph>,
    next_slot: usize,
}

const K_BM_FWD: usize = 0;
const K_SILU: usize = 1;
const K_ADD: usize = 2;
const K_HEAD_FWD: usize = 3;
const K_MIX_FWD: usize = 4;
const K_NORM_FWD: usize = 5;
const K_CONCAT: usize = 6;
const K_POOL_FWD: usize = 7;
const K_CONCAT3: usize = 8;

impl GpuRunner {
    pub fn new(bundle: &CsrBundle, max_rows: usize) -> Result<Self, String> {
        if bundle.feature_dim != FEATURE_DIM {
            return Err("CSR feature dimension does not match this build".into());
        }
        let ctx = GpuContext::new().ok_or("no wgpu GPU adapter found")?;
        let device = ctx.device();
        let queue = ctx.queue();
        let hidden = bundle.hidden;
        let ff = bundle.ff;
        let layers = bundle.layers;

        let mut mats = Vec::new();
        let mut index = HashMap::new();
        let (mut wq_total, mut mask_words) = (0usize, 0usize);
        for (mi, m) in bundle.matrices.iter().enumerate() {
            let words = (m.rows * (m.cols / BLOCK)).div_ceil(32);
            index.insert((m.layer, m.matrix), mi);
            mats.push(GpuMat {
                rows: m.rows,
                cols: m.cols,
                nb: m.cols / BLOCK,
                wq: wq_total,
                mask: mask_words,
            });
            wq_total += m.rows * m.cols;
            mask_words += words;
        }
        let mut dense_w = Vec::new();
        let mut gains = Vec::new();
        for li in 0..layers {
            let v = bundle.tensor(&format!("L{li}.norm"))?;
            gains.push(dense_w.len());
            dense_w.extend_from_slice(v);
        }
        let gain_final = dense_w.len();
        dense_w.extend_from_slice(bundle.tensor("norm_final")?);
        let head = dense_w.len();
        dense_w.extend_from_slice(bundle.tensor("head")?);
        let bias = dense_w.len();
        dense_w.push(bundle.tensor("bias")?[0]);
        let dense = DenseLayout {
            gains,
            gain_final,
            head,
            bias,
        };

        let mut wq = vec![0.0f32; wq_total];
        let mut mask = vec![0u32; mask_words];
        for (mi, m) in bundle.matrices.iter().enumerate() {
            let gm = &mats[mi];
            for r in 0..m.rows {
                for pin in m.row_offsets[r] as usize..m.row_offsets[r + 1] as usize {
                    let blk = m.block_ids[pin] as usize;
                    let word = m.signs[pin];
                    let a = m.alpha[r];
                    let bit = r * gm.nb + blk;
                    mask[gm.mask + bit / 32] |= 1u32 << (bit % 32);
                    for j in 0..BLOCK {
                        wq[gm.wq + r * m.cols + blk * BLOCK + j] =
                            if word & (1u32 << j) != 0 { a } else { -a };
                    }
                }
            }
        }

        let w_dense = mk_buf(device, "hx.w_dense", (dense_w.len() * 4) as u64, ALL);
        let wq_buf = mk_buf(device, "hx.wq", (wq.len() * 4) as u64, ALL);
        let mask_buf = mk_buf(device, "hx.mask", (mask.len() * 4) as u64, ALL);
        let dummy = mk_buf(device, "hx.dummy", 16, ALL);
        let head_cols = bundle.tensor("head")?.len();
        let pooled = head_cols == 3 * hidden + FEATURE_DIM;
        if !pooled && head_cols != hidden + FEATURE_DIM {
            return Err(format!(
                "unexpected head width {head_cols} for hidden {hidden}"
            ));
        }
        let max_acts = FwdActs::new(hidden, ff, max_rows, head_cols, pooled);
        let act = mk_buf(device, "hx.act", (max_acts.total * 4) as u64, ALL);
        let tokens = mk_buf(device, "hx.tokens", (max_rows * 2 * 4) as u64, ALL);
        let unif = mk_buf(
            device,
            "hx.unif",
            UNIF_SLOTS as u64 * UNIF_STRIDE,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        queue.write_buffer(&w_dense, 0, bytemuck::cast_slice(&dense_w));
        queue.write_buffer(&wq_buf, 0, bytemuck::cast_slice(&wq));
        queue.write_buffer(&mask_buf, 0, bytemuck::cast_slice(&mask));

        let shader_train = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hx.bool_qat_train"),
            source: wgpu::ShaderSource::Wgsl(include_str!("gpu/shaders/bool_infer.wgsl").into()),
        });
        let shader_html = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hx.html_extract_train"),
            source: wgpu::ShaderSource::Wgsl(include_str!("gpu/shaders/html_infer.wgsl").into()),
        });
        let bgl = shared_layout(device);
        let pll = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hx.pll"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let pipes = vec![
            pipeline(device, &shader_train, "bm_fwd", &pll),
            pipeline(device, &shader_train, "silu", &pll),
            pipeline(device, &shader_train, "add_inplace", &pll),
            pipeline(device, &shader_train, "head_fwd", &pll),
            pipeline(device, &shader_html, "hx_mix_fwd", &pll),
            pipeline(device, &shader_html, "hx_norm_fwd", &pll),
            pipeline(device, &shader_html, "hx_concat", &pll),
            pipeline(device, &shader_html, "hx_pagepool_fwd", &pll),
            pipeline(device, &shader_html, "hx_concat3", &pll),
        ];
        let bias_value = dense_w[dense.bias];
        Ok(Self {
            ctx,
            bgl,
            pipes,
            w_dense,
            wq: wq_buf,
            mask: mask_buf,
            dummy,
            act,
            tokens,
            unif,
            mats,
            index,
            dense,
            hidden,
            ff,
            head_cols,
            pooled,
            bias: bias_value,
            max_rows,
            graphs: HashMap::new(),
            next_slot: 0,
        })
    }

    pub fn backend_name(&self) -> String {
        format!(
            "gpu ({} / {})",
            self.ctx.adapter_name(),
            self.ctx.backend_name()
        )
    }

    pub fn bias(&self) -> f32 {
        self.bias
    }

    pub fn max_rows(&self) -> usize {
        self.max_rows
    }

    /// Run every window in one submission. Returns post-bias logits per window.
    pub fn infer(&mut self, windows: &[(usize, usize, Document)]) -> Result<Vec<Vec<f32>>, String> {
        if windows.is_empty() {
            return Ok(Vec::new());
        }
        let rows_req: usize = windows.iter().map(|(_, _, d)| d.blocks.len()).sum();
        if rows_req > self.max_rows {
            return Err(format!(
                "request needs {rows_req} rows, GPU runner is configured for {}",
                self.max_rows
            ));
        }
        let t = rows_req.div_ceil(128).max(1) * 128;
        let acts = FwdActs::new(self.hidden, self.ff, t, self.head_cols, self.pooled);
        let graph = self.graph_for(t, acts)?;

        let mut feat = vec![0.0f32; t * FEATURE_DIM];
        let mut doc_ids = vec![u32::MAX; t];
        let mut row = 0usize;
        for (wi, (_, _, doc)) in windows.iter().enumerate() {
            for block in &doc.blocks {
                feat[row * FEATURE_DIM..(row + 1) * FEATURE_DIM].copy_from_slice(&block.features);
                doc_ids[row] = wi as u32;
                row += 1;
            }
        }
        let device = self.ctx.device();
        let queue = self.ctx.queue();
        queue.write_buffer(&self.act, acts.feat as u64 * 4, bytemuck::cast_slice(&feat));
        queue.write_buffer(&self.tokens, 0, bytemuck::cast_slice(&doc_ids));
        write_uniforms(queue, &self.unif, &graph);
        self.submit(device, queue, &graph);

        let logits: Vec<f32> = readback(device, queue, &self.act, acts.logits as u64 * 4, t);
        let mut out = Vec::with_capacity(windows.len());
        let mut at = 0usize;
        for (_, _, doc) in windows {
            let n = doc.blocks.len();
            out.push(
                logits[at..at + n]
                    .iter()
                    .map(|z| z + self.bias)
                    .collect::<Vec<_>>(),
            );
            at += n;
        }
        Ok(out)
    }

    fn graph_for(&mut self, t: usize, acts: FwdActs) -> Result<CachedGraph, String> {
        if let Some(g) = self.graphs.get(&t) {
            return Ok(g.clone());
        }
        if self.next_slot + SLOTS_PER_GRAPH > UNIF_SLOTS {
            return Err("GPU uniform graph cache exhausted".into());
        }
        let slot_base = self.next_slot;
        self.next_slot += SLOTS_PER_GRAPH;
        let graph = self.build_graph(t, acts, slot_base)?;
        self.graphs.insert(t, graph.clone());
        Ok(graph)
    }

    fn build_graph(
        &self,
        t: usize,
        acts: FwdActs,
        slot_base: usize,
    ) -> Result<CachedGraph, String> {
        let device = self.ctx.device();
        let mut disps = Vec::new();
        let mut unif = Vec::new();
        let mut push = |pipe: usize, p: P, roles: Roles, wg: (u32, u32, u32)| {
            let slot = slot_base + unif.len();
            unif.push(p);
            disps.push(Disp {
                pipe,
                bg: self.make_bg(device, slot, roles),
                wg,
            });
        };
        let h = self.hidden;
        let ff = self.ff;
        let mat = |layer: usize, matrix: usize| -> &GpuMat {
            &self.mats[*self.index.get(&(layer, matrix)).unwrap()]
        };
        let bm_fwd = |push: &mut dyn FnMut(usize, P, Roles, (u32, u32, u32)),
                      m: &GpuMat,
                      x: u32,
                      y: u32,
                      stride: usize| {
            push(
                K_BM_FWD,
                P {
                    rows: m.rows as u32,
                    cols: m.cols as u32,
                    t: t as u32,
                    stride: stride as u32,
                    nb: m.nb as u32,
                    off0: m.wq as u32,
                    off1: m.mask as u32,
                    ..P::default()
                },
                Roles {
                    in0: x,
                    out: y,
                    ..Roles::default()
                },
                (m.rows as u32, (t as u32).div_ceil(32), 1),
            );
        };

        bm_fwd(&mut push, mat(0, 0), acts.feat, acts.x, h);
        for (li, &gain) in self.dense.gains.iter().enumerate() {
            push(
                K_NORM_FWD,
                P {
                    cols: h as u32,
                    t: t as u32,
                    off0: gain as u32,
                    s0: KEEP_EPS,
                    ..P::default()
                },
                Roles {
                    in0: acts.x,
                    out: acts.nrm,
                    aux: acts.rstd,
                    ..Roles::default()
                },
                (t.min(65535) as u32, t.div_ceil(65535) as u32, 1),
            );
            push(
                K_MIX_FWD,
                P {
                    t: t as u32,
                    cols: h as u32,
                    ..P::default()
                },
                Roles {
                    in0: acts.nrm,
                    out: acts.mix,
                    ..Roles::default()
                },
                (
                    t.min(65535) as u32,
                    t.div_ceil(65535) as u32,
                    h.div_ceil(64) as u32,
                ),
            );
            bm_fwd(&mut push, mat(li + 1, 0), acts.mix, acts.ctxm, h);
            bm_fwd(&mut push, mat(li + 1, 1), acts.ctxm, acts.proj, ff);
            push(
                K_SILU,
                P {
                    rows: (t * ff) as u32,
                    ..P::default()
                },
                Roles {
                    in0: acts.proj,
                    out: acts.hid,
                    ..Roles::default()
                },
                elem_grid(t * ff),
            );
            bm_fwd(&mut push, mat(li + 1, 2), acts.hid, acts.ctxm, h);
            push(
                K_ADD,
                P {
                    rows: (t * h) as u32,
                    ..P::default()
                },
                Roles {
                    in0: acts.ctxm,
                    out: acts.x,
                    ..Roles::default()
                },
                elem_grid(t * h),
            );
        }
        push(
            K_NORM_FWD,
            P {
                cols: h as u32,
                t: t as u32,
                off0: self.dense.gain_final as u32,
                s0: KEEP_EPS,
                ..P::default()
            },
            Roles {
                in0: acts.x,
                out: acts.nf,
                aux: acts.rstd,
                ..Roles::default()
            },
            (t.min(65535) as u32, t.div_ceil(65535) as u32, 1),
        );
        let head_cols = self.head_cols;
        if self.pooled {
            push(
                K_POOL_FWD,
                P {
                    t: t as u32,
                    cols: h as u32,
                    ..P::default()
                },
                Roles {
                    in0: acts.nf,
                    out: acts.pool,
                    ..Roles::default()
                },
                (
                    t.min(65535) as u32,
                    t.div_ceil(65535) as u32,
                    h.div_ceil(64) as u32,
                ),
            );
            push(
                K_CONCAT3,
                P {
                    t: t as u32,
                    cols: head_cols as u32,
                    i0: h as u32,
                    i1: (h + FEATURE_DIM) as u32,
                    ..P::default()
                },
                Roles {
                    in0: acts.nf,
                    in2: acts.feat,
                    in3: acts.pool,
                    out: acts.hcat,
                    ..Roles::default()
                },
                (
                    t.min(65535) as u32,
                    t.div_ceil(65535) as u32,
                    head_cols.div_ceil(64) as u32,
                ),
            );
        } else {
            push(
                K_CONCAT,
                P {
                    t: t as u32,
                    cols: head_cols as u32,
                    i0: h as u32,
                    ..P::default()
                },
                Roles {
                    in0: acts.nf,
                    in2: acts.feat,
                    out: acts.hcat,
                    ..Roles::default()
                },
                (
                    t.min(65535) as u32,
                    t.div_ceil(65535) as u32,
                    head_cols.div_ceil(64) as u32,
                ),
            );
        }
        push(
            K_HEAD_FWD,
            P {
                rows: 1,
                cols: head_cols as u32,
                t: t as u32,
                off0: self.dense.head as u32,
                ..P::default()
            },
            Roles {
                in0: acts.hcat,
                out: acts.logits,
                ..Roles::default()
            },
            (1, (t as u32).div_ceil(32), 1),
        );
        Ok(CachedGraph {
            disps,
            unif,
            slot_base,
        })
    }

    fn make_bg(&self, device: &wgpu::Device, slot: usize, roles: Roles) -> wgpu::BindGroup {
        let heap = |off: u32| {
            wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &self.act,
                offset: off as u64 * 4,
                size: None,
            })
        };
        let entries = [
            (
                0,
                wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &self.unif,
                    offset: slot as u64 * UNIF_STRIDE,
                    size: wgpu::BufferSize::new(std::mem::size_of::<P>() as u64),
                }),
            ),
            (1, self.w_dense.as_entire_binding()),
            (2, self.dummy.as_entire_binding()),
            (3, self.wq.as_entire_binding()),
            (4, self.mask.as_entire_binding()),
            (5, self.dummy.as_entire_binding()),
            (6, heap(roles.in0)),
            (7, heap(roles.out)),
            (8, heap(roles.in2)),
            (9, heap(roles.out)),
            (10, heap(roles.aux)),
            (11, heap(if roles.in3 != 0 { roles.in3 } else { roles.in0 })),
            (12, self.tokens.as_entire_binding()),
            (13, self.dummy.as_entire_binding()),
            (14, self.dummy.as_entire_binding()),
            (15, self.dummy.as_entire_binding()),
        ];
        let bgs: Vec<wgpu::BindGroupEntry> = entries
            .into_iter()
            .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
            .collect();
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.bgl,
            entries: &bgs,
        })
    }

    fn submit(&self, device: &wgpu::Device, queue: &wgpu::Queue, graph: &CachedGraph) {
        let mut enc =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hx.infer"),
                timestamp_writes: None,
            });
            let mut last = usize::MAX;
            for d in &graph.disps {
                if d.pipe != last {
                    pass.set_pipeline(&self.pipes[d.pipe]);
                    last = d.pipe;
                }
                pass.set_bind_group(0, &d.bg, &[]);
                pass.dispatch_workgroups(d.wg.0, d.wg.1, d.wg.2);
            }
        }
        queue.submit(Some(enc.finish()));
        device.poll(wgpu::Maintain::Wait);
    }
}

fn elem_grid(n: usize) -> (u32, u32, u32) {
    let w = n.div_ceil(64) as u32;
    (w.min(65535), w.div_ceil(65535), 1)
}

fn write_uniforms(queue: &wgpu::Queue, dst: &wgpu::Buffer, graph: &CachedGraph) {
    let mut padded = vec![0u8; graph.unif.len() * UNIF_STRIDE as usize];
    for (i, p) in graph.unif.iter().enumerate() {
        let at = i * UNIF_STRIDE as usize;
        padded[at..at + std::mem::size_of::<P>()].copy_from_slice(bytemuck::bytes_of(p));
    }
    queue.write_buffer(dst, graph.slot_base as u64 * UNIF_STRIDE, &padded);
}

fn mk_buf(
    device: &wgpu::Device,
    label: &str,
    bytes: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.max(4),
        usage,
        mapped_at_creation: false,
    })
}

const ALL: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_DST)
    .union(wgpu::BufferUsages::COPY_SRC);

fn readback<T: Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
    off: u64,
    n: usize,
) -> Vec<T> {
    let bytes = (n * std::mem::size_of::<T>()) as u64;
    let staging = mk_buf(
        device,
        "hx.rb",
        bytes,
        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
    );
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    enc.copy_buffer_to_buffer(src, off, &staging, 0, bytes);
    queue.submit(Some(enc.finish()));
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let data = slice.get_mapped_range();
    let out: Vec<T> = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    staging.unmap();
    out
}

fn pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    entry: &str,
    pll: &wgpu::PipelineLayout,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(pll),
        module: shader,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

/// Same 16-binding layout as the bool_qat trainer: uniform + 15 storage.
fn shared_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    use wgpu::BufferBindingType as T;
    let ro = T::Storage { read_only: true };
    let rw = T::Storage { read_only: false };
    let mut entries = vec![wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: T::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }];
    for (b, ty) in [
        (1, rw),
        (2, rw),
        (3, rw),
        (4, ro),
        (5, rw),
        (6, rw),
        (7, rw),
        (8, rw),
        (9, rw),
        (10, rw),
        (11, rw),
        (12, rw),
        (13, rw),
        (14, rw),
        (15, rw),
    ] {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
    }
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("hx.shared"),
        entries: &entries,
    })
}
