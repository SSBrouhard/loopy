//! Metal weights, KV/RNN state, and drafter kernels for Inkling 2 DSpark (`general.architecture = "dflash"`).

use std::any::Any;
use std::path::Path;
use std::sync::Arc;

use loopy_core::{DSparkConfig, DSparkDraft};
use loopy_gguf::{quantize_row_q4_0, quantize_row_q8_0, GgmlType, GgufFile, TensorInfo};
use loopy_metal::inkling2_dspark::{
    dspark_attn_partial_floats, Inkling2DSparkKernels, DSPARK_SPLIT_KEYS, DSPARK_VOCAB_ROWS_PER_TG,
};
use loopy_metal::inkling2_ops::Inkling2OpsKernels;
use loopy_metal::inkling2_quant::{Ink2ScaleView, Inkling2QuantKernels};
use loopy_metal::{
    BufferView, CommandBatch, MetalBuffer, MetalDevice, PipelineCache, PipelineKey, QuantType,
    ResidencySet, ShaderSuite,
};

use crate::error::{EngineError, Result};
use crate::inkling2::INKLING2_METAL_MAX_WINDOW;
use crate::inkling2_weights::{Chunk, Inkling2Mat, Inkling2Weights};

const DSPARK_F_RNN_CAP: usize = 256;

#[derive(Clone, Debug)]
pub struct DSparkLayerWeights {
    pub attn_norm: BufferView,
    pub wq: Inkling2Mat,
    pub wk: Inkling2Mat,
    pub wv: Inkling2Mat,
    pub wo: Inkling2Mat,
    pub q_norm: BufferView,
    pub k_norm: BufferView,
    pub ctx_mix: BufferView,
    pub ctx_norm: BufferView,
    pub wk_ctx: Inkling2Mat,
    pub wv_ctx: Inkling2Mat,
    pub k_ctx_norm: BufferView,
    pub ffn_norm: BufferView,
    pub gate: Inkling2Mat,
    pub up: Inkling2Mat,
    pub down: Inkling2Mat,
}

/// GPU-resident / zero-copy mmap weights for the Inkling 2 DSpark drafter.
pub struct DSparkWeights {
    gguf: Arc<GgufFile>,
    config: DSparkConfig,
    device: MetalDevice,
    pipelines: Arc<PipelineCache>,
    residency: Option<ResidencySet>,
    chunks: Vec<Chunk>,
    extra_buffers: Vec<Arc<MetalBuffer>>,
    gpu_bytes: usize,
    pub token_embd_norm: BufferView,
    pub output_norm: BufferView,
    pub mask_embd: BufferView,
    pub markov_ctx_mix: BufferView,
    pub markov_ctx_norm: BufferView,
    pub markov_w1: Inkling2Mat,
    pub markov_w2: Inkling2Mat,
    pub markov_w2_b: Option<BufferView>,
    pub joint_proj: Inkling2Mat,
    pub joint_b: BufferView,
    pub layers: Vec<DSparkLayerWeights>,
}

fn w2_quant_override() -> Option<QuantType> {
    match std::env::var("LOOPY_DSPARK_W2_QUANT")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "q8_0" => Some(QuantType::Q8_0),
        "q4_0" => Some(QuantType::Q4_0),
        _ => None,
    }
}

impl DSparkWeights {
    pub fn load_from_gguf(
        device: MetalDevice,
        path: impl AsRef<Path>,
        target: &Inkling2Weights,
    ) -> Result<Self> {
        let gguf = Arc::new(GgufFile::open(path)?);
        Self::load_from_gguf_file(device, gguf, target)
    }

    pub fn load_from_gguf_file(
        device: MetalDevice,
        gguf: Arc<GgufFile>,
        target: &Inkling2Weights,
    ) -> Result<Self> {
        if gguf.is_split() {
            return Err(EngineError::Unsupported(
                "split GGUF files are not supported by DSpark Metal weights".into(),
            ));
        }
        let config = DSparkConfig::from_gguf(&gguf)?;
        config.check_target(target.config())?;

        let data_off = gguf.data_offset();
        let w2_override = w2_quant_override()
            .filter(|_| config.markov_rank.is_multiple_of(32));
        let spans: Vec<(usize, usize)> = gguf
            .tensors()
            .iter()
            .filter(|t| {
                t.ggml_type != GgmlType::F8_E4M3
                    && !(w2_override.is_some() && t.name == "markov_w2.weight")
            })
            .map(|t| {
                let s = data_off + t.byte_offset as usize;
                (s, s + t.byte_size)
            })
            .collect();
        let owner: Arc<dyn Any + Send + Sync> = gguf.clone();
        let (chunks, mut gpu_bytes) = Inkling2Weights::map_raw_ranges(
            &device,
            gguf.raw_bytes(),
            owner,
            spans,
            "ink2_dspark_weights",
        )?;

        let mut extra_buffers = Vec::new();
        let mut l = DSparkLoader {
            device: &device,
            gguf: &gguf,
            chunks: &chunks,
            extra_buffers: &mut extra_buffers,
            extra_bytes: 0,
        };

        let d = config.hidden_size;
        let hd = config.head_dim;
        let nf = config.n_feats();
        let r = config.markov_rank;
        let v = config.vocab_size;

        let token_embd_norm = l.f32_view("token_embd_norm.weight", d)?;
        let output_norm = l.f32_view("output_norm.weight", d)?;

        let mask_info = l.info("mask_embd.weight")?.clone();
        if mask_info.dims[0] as usize != d || (mask_info.dims[1] as usize) < config.max_draft() {
            return Err(EngineError::TensorError {
                name: "mask_embd.weight".into(),
                reason: format!("expected [{d}, >= {}], got {:?}", config.max_draft(), mask_info.dims),
            });
        }
        let need_mask_elems = config.max_draft() * d;
        let mask_embd = if mask_info.ggml_type == GgmlType::F32 {
            let full = l.view_of(&mask_info)?;
            full.slice(0, need_mask_elems * 4)
        } else {
            let mut vals = gguf.dequantize_tensor("mask_embd.weight")?;
            vals.truncate(need_mask_elems);
            l.alloc_f32("mask_embd.weight", &vals)?
        };

        let markov_ctx_mix = l.f32_view("markov_ctx_mix.weight", nf)?;
        let markov_ctx_norm = l.f32_view("markov_ctx_norm.weight", d)?;
        let markov_w1 = l.mat("markov_w1", r, v)?;
        if !matches!(
            markov_w1.ty,
            QuantType::F32 | QuantType::F16 | QuantType::BF16 | QuantType::Q8_0
        ) {
            return Err(EngineError::TensorError {
                name: "markov_w1.weight".into(),
                reason: format!("unsupported markov_w1 type {:?}", markov_w1.ty),
            });
        }

        let markov_w2 = if let Some(q_ty) = w2_override {
            l.requantize_w2("markov_w2.weight", r, v, q_ty)?
        } else {
            let m = l.mat("markov_w2", r, v)?;
            if !matches!(
                m.ty,
                QuantType::F32 | QuantType::F16 | QuantType::BF16 | QuantType::Q8_0 | QuantType::Q4_0
            ) {
                return Err(EngineError::TensorError {
                    name: "markov_w2.weight".into(),
                    reason: format!("unsupported markov_w2 type {:?}", m.ty),
                });
            }
            m
        };

        let markov_w2_b = if gguf.tensor("markov_w2.bias").is_some() {
            Some(l.f32_view("markov_w2.bias", v)?)
        } else {
            None
        };

        let joint_proj = l.mat("joint_proj", config.joint_dim(), 3 * r)?;
        let joint_b = l.f32_view("joint_proj.bias", 3 * r)?;

        let mut layers = Vec::with_capacity(config.n_layers);
        for il in 0..config.n_layers {
            let p = |s: &str| format!("blk.{il}.{s}");
            let q_dim = config.q_dim();
            let kv_dim = config.kv_dim();
            let ff = config.ff_dim;
            layers.push(DSparkLayerWeights {
                attn_norm: l.f32_view(&p("attn_norm.weight"), d)?,
                wq: l.mat(&p("attn_q"), d, q_dim)?,
                wk: l.mat(&p("attn_k"), d, kv_dim)?,
                wv: l.mat(&p("attn_v"), d, kv_dim)?,
                wo: l.mat(&p("attn_output"), q_dim, d)?,
                q_norm: l.f32_view(&p("attn_q_norm.weight"), hd)?,
                k_norm: l.f32_view(&p("attn_k_norm.weight"), hd)?,
                ctx_mix: l.f32_view(&p("ctx_mix.weight"), nf)?,
                ctx_norm: l.f32_view(&p("ctx_norm.weight"), d)?,
                wk_ctx: l.mat(&p("attn_k_ctx"), d, kv_dim)?,
                wv_ctx: l.mat(&p("attn_v_ctx"), d, kv_dim)?,
                k_ctx_norm: l.f32_view(&p("attn_k_ctx_norm.weight"), hd)?,
                ffn_norm: l.f32_view(&p("ffn_norm.weight"), d)?,
                gate: l.mat(&p("ffn_gate"), d, ff)?,
                up: l.mat(&p("ffn_up"), d, ff)?,
                down: l.mat(&p("ffn_down"), ff, d)?,
            });
        }

        gpu_bytes += l.extra_bytes;

        let residency = if std::env::var("LOOPY_INKLING2_RESIDENCY").map_or(true, |v| v != "0") {
            let cap = (chunks.len() + extra_buffers.len()).max(1);
            match device.new_residency_set(cap, Some("inkling2_dspark_weights")) {
                Ok(rs) => {
                    rs.add_buffers(
                        chunks
                            .iter()
                            .map(|c| c.buffer.as_ref())
                            .chain(extra_buffers.iter().map(|b| b.as_ref())),
                    );
                    rs.commit();
                    rs.request_residency();
                    Some(rs)
                }
                Err(_) => None,
            }
        } else {
            None
        };

        let pipelines = target.pipelines().clone();

        Ok(Self {
            gguf,
            config,
            device,
            pipelines,
            residency,
            chunks,
            extra_buffers,
            gpu_bytes,
            token_embd_norm,
            output_norm,
            mask_embd,
            markov_ctx_mix,
            markov_ctx_norm,
            markov_w1,
            markov_w2,
            markov_w2_b,
            joint_proj,
            joint_b,
            layers,
        })
    }

    pub fn config(&self) -> &DSparkConfig {
        &self.config
    }

    pub fn gguf(&self) -> &Arc<GgufFile> {
        &self.gguf
    }

    pub fn device(&self) -> &MetalDevice {
        &self.device
    }

    pub fn pipelines(&self) -> &Arc<PipelineCache> {
        &self.pipelines
    }

    pub fn residency_set(&self) -> Option<&ResidencySet> {
        self.residency.as_ref()
    }

    pub fn gpu_bytes(&self) -> usize {
        self.gpu_bytes
    }

    pub fn buffer_count(&self) -> usize {
        self.chunks.len() + self.extra_buffers.len()
    }
}

struct DSparkLoader<'a> {
    device: &'a MetalDevice,
    gguf: &'a Arc<GgufFile>,
    chunks: &'a [Chunk],
    extra_buffers: &'a mut Vec<Arc<MetalBuffer>>,
    extra_bytes: usize,
}

impl DSparkLoader<'_> {
    fn info(&self, name: &str) -> Result<&TensorInfo> {
        Ok(self.gguf.require_tensor(name)?)
    }

    fn view_range(&self, s: usize, byte_size: usize, name: &str) -> Result<BufferView> {
        let e = s + byte_size;
        let c = self
            .chunks
            .iter()
            .find(|c| c.start <= s && e <= c.end)
            .ok_or_else(|| EngineError::TensorError {
                name: name.to_string(),
                reason: "dspark tensor not inside a GPU weight chunk".into(),
            })?;
        Ok(c.buffer.view(s - c.start, byte_size))
    }

    fn view_of(&self, info: &TensorInfo) -> Result<BufferView> {
        let s = self.gguf.data_offset() + info.byte_offset as usize;
        self.view_range(s, info.byte_size, &info.name)
    }

    fn alloc_f32(&mut self, name: &str, vals: &[f32]) -> Result<BufferView> {
        let buf = self.device.alloc_shared_init(vals, Some(name))?;
        self.extra_bytes += buf.len();
        let view = buf.full_view();
        self.extra_buffers.push(buf);
        Ok(view)
    }

    fn quant_ty(name: &str, ggml_type: GgmlType) -> Result<QuantType> {
        QuantType::try_from(ggml_type).map_err(|e| EngineError::TensorError {
            name: name.to_string(),
            reason: format!("{e}"),
        })
    }

    fn f32_view(&mut self, name: &str, expected_elems: usize) -> Result<BufferView> {
        let info = self.info(name)?;
        if info.n_elements() != expected_elems {
            return Err(EngineError::TensorError {
                name: name.into(),
                reason: format!("expected {expected_elems} elements, got {}", info.n_elements()),
            });
        }
        if info.ggml_type == GgmlType::F32 {
            return self.view_of(info);
        }
        let vals = self.gguf.dequantize_tensor(name)?;
        self.alloc_f32(name, &vals)
    }

    fn mat(&mut self, base: &str, cols: usize, rows: usize) -> Result<Inkling2Mat> {
        let name = format!("{base}.weight");
        let info = self.info(&name)?.clone();
        if info.dims[0] as usize != cols || info.dims[1] as usize != rows || info.dims[2] > 1 || info.dims[3] > 1 {
            return Err(EngineError::TensorError {
                name,
                reason: format!("expected [{cols}, {rows}], got {:?}", info.dims),
            });
        }
        let (view, ty) = if info.ggml_type == GgmlType::F8_E4M3 {
            let vals = self.gguf.dequantize_tensor(&name)?;
            (self.alloc_f32(&name, &vals)?, QuantType::F32)
        } else {
            let ty = Self::quant_ty(&name, info.ggml_type)?;
            (self.view_of(&info)?, ty)
        };
        Ok(Inkling2Mat {
            view,
            ty,
            rows: rows as u32,
            cols: cols as u32,
            scale: Ink2ScaleView::none(),
            transposed: false,
        })
    }

    fn requantize_w2(
        &mut self,
        name: &str,
        cols: usize,
        rows: usize,
        dst_ty: QuantType,
    ) -> Result<Inkling2Mat> {
        let info = self.info(name)?.clone();
        if info.dims[0] as usize != cols || info.dims[1] as usize != rows || info.dims[2] > 1 || info.dims[3] > 1 {
            return Err(EngineError::TensorError {
                name: name.to_string(),
                reason: format!("expected [{cols}, {rows}], got {:?}", info.dims),
            });
        }
        let src_vals = self.gguf.dequantize_tensor(name)?;
        let dst_rb = dst_ty.row_bytes(cols);
        let mut dst_bytes = vec![0u8; rows * dst_rb];
        let n_threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(12));
        let chunk_rows = rows.div_ceil(n_threads).max(1);
        std::thread::scope(|s| -> Result<()> {
            let mut handles = Vec::new();
            for (ci, out_chunk) in dst_bytes.chunks_mut(chunk_rows * dst_rb).enumerate() {
                let r0 = ci * chunk_rows;
                let r1 = (r0 + chunk_rows).min(rows);
                let src_slice = &src_vals[r0 * cols..r1 * cols];
                handles.push(s.spawn(move || -> Result<()> {
                    for lr in 0..(r1 - r0) {
                        let row_f = &src_slice[lr * cols..(lr + 1) * cols];
                        let q = match dst_ty {
                            QuantType::Q8_0 => quantize_row_q8_0(row_f)?,
                            QuantType::Q4_0 => quantize_row_q4_0(row_f)?,
                            _ => unreachable!(),
                        };
                        out_chunk[lr * dst_rb..(lr + 1) * dst_rb].copy_from_slice(&q);
                    }
                    Ok(())
                }));
            }
            for h in handles {
                h.join().map_err(|_| EngineError::InvalidArgument("w2 quant thread panicked".into()))??;
            }
            Ok(())
        })?;
        let buf = self.device.alloc_shared_init(&dst_bytes, Some("dspark_w2_quant"))?;
        self.extra_bytes += buf.len();
        let view = buf.full_view();
        self.extra_buffers.push(buf);
        Ok(Inkling2Mat {
            view,
            ty: dst_ty,
            rows: rows as u32,
            cols: cols as u32,
            scale: Ink2ScaleView::none(),
            transposed: false,
        })
    }
}

fn shared(dev: &MetalDevice, bytes: usize, label: &str) -> Result<Arc<MetalBuffer>> {
    Ok(dev.alloc_shared_zeroed(bytes.max(16), Some(label))?)
}

fn dspark_swa_kv_cap(positions: usize, window: usize, prefill_chunk: usize) -> usize {
    if window == 0 || positions <= window {
        positions.max(64).next_multiple_of(64)
    } else {
        let slack = prefill_chunk.max(INKLING2_METAL_MAX_WINDOW * 2);
        (window + slack)
            .min(positions.max(window + INKLING2_METAL_MAX_WINDOW * 2))
            .next_multiple_of(64)
    }
}

/// GPU DSpark drafter runtime with context KV cache and reusable draft scratch.
pub struct MetalDSparkDrafter {
    weights: Arc<DSparkWeights>,
    device: MetalDevice,
    q: Inkling2QuantKernels,
    o: Inkling2OpsKernels,
    ds: Inkling2DSparkKernels,
    kv_cap_full: usize,
    kv_cap_swa: usize,
    f_rnn_cap: usize,
    inject_cap: usize,
    n_ctx: usize,
    ctx_k: Vec<BufferView>,
    ctx_v: Vec<BufferView>,
    f_rnn: BufferView,
    _kv_owned: Vec<Arc<MetalBuffer>>,
    inj_c: BufferView,
    inj_k: BufferView,
    inj_v: BufferView,
    x_buf: BufferView,
    normed: BufferView,
    q_buf: BufferView,
    k_buf: BufferView,
    v_buf: BufferView,
    attn_out: BufferView,
    attn_proj: BufferView,
    max_attn_splits: usize,
    attn_part: BufferView,
    ffn_gate: BufferView,
    ffn_up: BufferView,
    ffn_inter: BufferView,
    ffn_down: BufferView,
    hid: BufferView,
    base_logits: BufferView,
    s_buf: BufferView,
    joint_buf: BufferView,
    j_raw: BufferView,
    m_buf: BufferView,
    markov_part: BufferView,
    anchor_buf: BufferView,
    prev_tok: BufferView,
    draft_toks: BufferView,
    draft_conf: BufferView,
    debug_logits: Option<Arc<MetalBuffer>>,
    _scratch_owned: Vec<Arc<MetalBuffer>>,
}

impl MetalDSparkDrafter {
    pub fn new(
        weights: Arc<DSparkWeights>,
        positions: usize,
        inject_cap: usize,
    ) -> Result<Self> {
        let cfg = weights.config();
        let dev = weights.device().clone();
        let pipelines = weights.pipelines().clone();
        let q = Inkling2QuantKernels::new(pipelines.clone())?;
        let o = Inkling2OpsKernels::new(pipelines.clone())?;
        let ds = Inkling2DSparkKernels::new(pipelines)?;

        let inject_cap = inject_cap.max(INKLING2_METAL_MAX_WINDOW);
        let max_len = cfg.block_size.max(2);
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let ff = cfg.ff_dim;
        let r = cfg.markov_rank;
        let v = cfg.vocab_size;

        let kv_cap_full = positions.max(64).next_multiple_of(64);
        let kv_cap_swa = dspark_swa_kv_cap(kv_cap_full, cfg.sliding_window, inject_cap);
        let f_rnn_cap = DSPARK_F_RNN_CAP.max(INKLING2_METAL_MAX_WINDOW * 2);

        let (ctx_k, ctx_v, f_rnn, kv_owned) =
            Self::alloc_kv(&dev, cfg, kv_cap_full, kv_cap_swa, f_rnn_cap)?;

        let mut owned = Vec::new();
        let mut mk = |bytes: usize, label: &str| -> Result<BufferView> {
            let b = shared(&dev, bytes, label)?;
            let vw = b.full_view();
            owned.push(b);
            Ok(vw)
        };

        let inj_c = mk(inject_cap * d * 4, "dspark_inj_c")?;
        let inj_k = mk(inject_cap * kv_dim * 4, "dspark_inj_k")?;
        let inj_v = mk(inject_cap * kv_dim * 4, "dspark_inj_v")?;

        let x_buf = mk(max_len * d * 4, "dspark_x")?;
        let normed = mk(max_len * d * 4, "dspark_normed")?;
        let q_buf = mk(max_len * q_dim * 4, "dspark_q")?;
        let k_buf = mk(max_len * kv_dim * 4, "dspark_k")?;
        let v_buf = mk(max_len * kv_dim * 4, "dspark_v")?;
        let attn_out = mk(max_len * q_dim * 4, "dspark_attn_out")?;
        let attn_proj = mk(max_len * d * 4, "dspark_attn_proj")?;

        let max_attn_splits = (kv_cap_full + max_len).div_ceil(DSPARK_SPLIT_KEYS as usize).max(1);
        let attn_part = mk(
            dspark_attn_partial_floats(max_len, max_attn_splits, cfg.n_heads, cfg.head_dim) * 4,
            "dspark_attn_part",
        )?;

        let ffn_gate = mk(max_len * ff * 4, "dspark_ffn_gate")?;
        let ffn_up = mk(max_len * ff * 4, "dspark_ffn_up")?;
        let ffn_inter = mk(max_len * ff * 4, "dspark_ffn_inter")?;
        let ffn_down = mk(max_len * d * 4, "dspark_ffn_down")?;
        let hid = mk(max_len * d * 4, "dspark_hid")?;

        let base_logits = mk(cfg.max_draft() * v * 4, "dspark_base_logits")?;
        let s_buf = mk(r * 4, "dspark_markov_s")?;
        let joint_buf = mk(cfg.joint_dim() * 4, "dspark_joint")?;
        let j_raw = mk(3 * r * 4, "dspark_jraw")?;
        let m_buf = mk(r * 4, "dspark_m")?;
        let n_tg = v.div_ceil(DSPARK_VOCAB_ROWS_PER_TG as usize).max(1);
        let markov_part = mk(n_tg * 3 * 4, "dspark_markov_part")?;

        let anchor_buf = mk(16, "dspark_anchor")?;
        let prev_tok = mk(16, "dspark_prev_tok")?;
        let draft_toks = mk(cfg.max_draft().max(4) * 4, "dspark_draft_toks")?;
        let draft_conf = mk(cfg.max_draft().max(4) * 4, "dspark_draft_conf")?;

        Ok(Self {
            weights,
            device: dev,
            q,
            o,
            ds,
            kv_cap_full,
            kv_cap_swa,
            f_rnn_cap,
            inject_cap,
            n_ctx: 0,
            ctx_k,
            ctx_v,
            f_rnn,
            _kv_owned: kv_owned,
            inj_c,
            inj_k,
            inj_v,
            x_buf,
            normed,
            q_buf,
            k_buf,
            v_buf,
            attn_out,
            attn_proj,
            max_attn_splits,
            attn_part,
            ffn_gate,
            ffn_up,
            ffn_inter,
            ffn_down,
            hid,
            base_logits,
            s_buf,
            joint_buf,
            j_raw,
            m_buf,
            markov_part,
            anchor_buf,
            prev_tok,
            draft_toks,
            draft_conf,
            debug_logits: None,
            _scratch_owned: owned,
        })
    }

    #[allow(clippy::type_complexity)]
    fn alloc_kv(
        dev: &MetalDevice,
        cfg: &DSparkConfig,
        kv_cap_full: usize,
        kv_cap_swa: usize,
        f_rnn_cap: usize,
    ) -> Result<(
        Vec<BufferView>,
        Vec<BufferView>,
        BufferView,
        Vec<Arc<MetalBuffer>>,
    )> {
        let kv_dim = cfg.kv_dim();
        let d = cfg.hidden_size;
        let mut owned = Vec::new();
        let mut ctx_k = Vec::with_capacity(cfg.n_layers);
        let mut ctx_v = Vec::with_capacity(cfg.n_layers);
        for (il, &is_swa) in cfg.layer_is_swa.iter().enumerate() {
            let cap = if is_swa { kv_cap_swa } else { kv_cap_full };
            let bytes = cap * kv_dim * 2;
            let kb = shared(dev, bytes, &format!("dspark_ctx_k_{il}"))?;
            let vb = shared(dev, bytes, &format!("dspark_ctx_v_{il}"))?;
            ctx_k.push(kb.full_view());
            ctx_v.push(vb.full_view());
            owned.push(kb);
            owned.push(vb);
        }
        let fb = shared(dev, f_rnn_cap * d * 4, "dspark_f_rnn")?;
        let f_rnn = fb.full_view();
        owned.push(fb);
        Ok((ctx_k, ctx_v, f_rnn, owned))
    }

    #[inline]
    pub fn config(&self) -> &DSparkConfig {
        self.weights.config()
    }

    #[inline]
    pub fn weights(&self) -> &Arc<DSparkWeights> {
        &self.weights
    }

    #[inline]
    pub fn kernels(&self) -> &Inkling2DSparkKernels {
        &self.ds
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.n_ctx
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n_ctx == 0
    }

    pub fn reset(&mut self) {
        self.n_ctx = 0;
    }

    pub fn truncate(&mut self, n: usize) -> Result<()> {
        if n >= self.n_ctx {
            return Ok(());
        }
        if n > 0 && self.n_ctx - n > self.f_rnn_cap {
            return Err(EngineError::InvalidArgument(format!(
                "dspark truncate back by {} exceeds f_rnn ring capacity {}",
                self.n_ctx - n,
                self.f_rnn_cap
            )));
        }
        self.n_ctx = n;
        Ok(())
    }

    pub fn ensure_capacity(&mut self, positions: usize, inject_cap: usize) -> Result<()> {
        let cfg = self.weights.config();
        let need_swa = dspark_swa_kv_cap(positions, cfg.sliding_window, inject_cap);
        if self.kv_cap_full >= positions && self.kv_cap_swa >= need_swa && self.inject_cap >= inject_cap {
            return Ok(());
        }
        if self.n_ctx > 0 && (self.kv_cap_full < positions || self.kv_cap_swa < need_swa) {
            return Err(EngineError::InvalidArgument(
                "cannot resize active DSpark KV cache mid-sequence".into(),
            ));
        }
        if self.kv_cap_full < positions || self.kv_cap_swa < need_swa {
            let new_full = positions.max(self.kv_cap_full).max(64).next_multiple_of(64);
            let new_swa = dspark_swa_kv_cap(new_full, cfg.sliding_window, inject_cap);
            let (ck, cv, fr, owned) =
                Self::alloc_kv(&self.device, cfg, new_full, new_swa, self.f_rnn_cap)?;
            self.ctx_k = ck;
            self.ctx_v = cv;
            self.f_rnn = fr;
            self._kv_owned = owned;
            self.kv_cap_full = new_full;
            self.kv_cap_swa = new_swa;

            let max_len = cfg.block_size.max(2);
            let need_splits = (new_full + max_len).div_ceil(DSPARK_SPLIT_KEYS as usize).max(1);
            if need_splits > self.max_attn_splits {
                let bytes = dspark_attn_partial_floats(
                    max_len,
                    need_splits,
                    cfg.n_heads,
                    cfg.head_dim,
                ) * 4;
                let buf = shared(&self.device, bytes, "dspark_attn_part")?;
                self.attn_part = buf.full_view();
                self._scratch_owned.push(buf);
                self.max_attn_splits = need_splits;
            }
        }
        if self.inject_cap < inject_cap {
            let d = cfg.hidden_size;
            let kv_dim = cfg.kv_dim();
            self.inject_cap = inject_cap;
            let bc = shared(&self.device, inject_cap * d * 4, "dspark_inj_c")?;
            let bk = shared(&self.device, inject_cap * kv_dim * 4, "dspark_inj_k")?;
            let bv = shared(&self.device, inject_cap * kv_dim * 4, "dspark_inj_v")?;
            self.inj_c = bc.full_view();
            self.inj_k = bk.full_view();
            self.inj_v = bv.full_view();
            self._scratch_owned.extend([bc, bk, bv]);
        }
        Ok(())
    }

    pub fn warmup(&self, target: &Inkling2Weights) -> Result<()> {
        let cache = self.weights.pipelines();
        let cfg = self.weights.config();
        for name in [
            "dspark_copy_f32",
            "dspark_ctx_mix_norm",
            "dspark_head_norm_rope",
            "dspark_fill_mask_scale",
            "dspark_add_rms_norm",
            "dspark_silu_mul",
            "dspark_add_inplace",
            "dspark_block_attn_split",
            "dspark_block_attn_merge",
            "dspark_markov_init",
            "dspark_markov_gru_step",
            "dspark_markov_vocab_s2",
        ] {
            let _ = cache.get_pipeline(PipelineKey::simple(ShaderSuite::Inkling2DSpark, name))?;
        }
        let _ = cache.get_pipeline(PipelineKey::with_quant(
            ShaderSuite::Inkling2DSpark,
            "dspark_markov_joint_prep",
            self.weights.markov_w1.ty,
        ))?;
        let _ = cache.get_pipeline(PipelineKey::with_quant(
            ShaderSuite::Inkling2DSpark,
            "dspark_markov_vocab_s1",
            self.weights.markov_w2.ty,
        ))?;
        let _ = cache.get_pipeline(PipelineKey::simple(ShaderSuite::Inkling2Ops, "ink2_rms_norm"))?;

        let mut linear_tys = Vec::new();
        for lw in &self.weights.layers {
            for ty in [
                lw.wq.ty,
                lw.wk.ty,
                lw.wv.ty,
                lw.wo.ty,
                lw.wk_ctx.ty,
                lw.wv_ctx.ty,
                lw.gate.ty,
                lw.up.ty,
                lw.down.ty,
            ] {
                if !linear_tys.contains(&ty) {
                    linear_tys.push(ty);
                }
            }
        }
        if !linear_tys.contains(&self.weights.joint_proj.ty) {
            linear_tys.push(self.weights.joint_proj.ty);
        }
        for ty in linear_tys {
            for nt in [1u32, 2, 4, 8] {
                let _ = cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Inkling2Quant,
                    fn_name: "ink2_gemv_typed",
                    quant_type: ty,
                    n_tok: nt,
                    ..Default::default()
                })?;
            }
            for nt in [1u32, 2] {
                let _ = cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Inkling2Quant,
                    fn_name: "ink2_gemm_prefill",
                    quant_type: ty,
                    n_tok: nt,
                    ..Default::default()
                })?;
            }
        }
        let _ = cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::Inkling2Quant,
            fn_name: "ink2_embed_norm",
            quant_type: target.token_embd.ty,
            n_tok: 1,
            ..Default::default()
        })?;
        for nt in [1u32, 2, 4, 8] {
            if nt as usize <= cfg.max_draft() || nt <= 4 {
                let _ = cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Inkling2Quant,
                    fn_name: "ink2_lm_head_logits",
                    quant_type: target.output.ty,
                    n_tok: nt,
                    ..Default::default()
                })?;
            }
        }
        Ok(())
    }

    fn kv_cap_for_layer(&self, il: usize) -> usize {
        if self.weights.config().layer_is_swa[il] {
            self.kv_cap_swa
        } else {
            self.kv_cap_full
        }
    }

    /// Encodes context K/V and Markov `f_rnn` injection for `n_tok` committed positions starting
    /// at `pos0 == self.n_ctx` reading from `tap_buf` (`[n_feats, tap_feat_stride]`) at row `tok_off`.
    #[allow(clippy::too_many_arguments)]
    pub fn enc_inject<S>(
        &mut self,
        cmd: &mut CommandBatch<'_>,
        tap_buf: &BufferView,
        tap_feat_stride: u32,
        pos0: usize,
        n_tok: usize,
        tok_off: usize,
        mut on_step: S,
    ) -> Result<()>
    where
        S: FnMut(&mut CommandBatch<'_>, u32, &str) -> Result<()>,
    {
        if n_tok == 0 {
            return Ok(());
        }
        if pos0 != self.n_ctx {
            return Err(EngineError::InvalidArgument(format!(
                "dspark inject expects pos0 == n_ctx ({}), got {pos0}",
                self.n_ctx
            )));
        }
        if n_tok > self.inject_cap {
            return Err(EngineError::InvalidArgument(format!(
                "dspark inject n_tok={n_tok} > inject_cap={}",
                self.inject_cap
            )));
        }
        let cfg = self.weights.config();
        let d = cfg.hidden_size;
        let nf = cfg.n_feats() as u32;
        let eps = cfg.rms_norm_eps;
        let kv_dim = cfg.kv_dim() as u32;
        let nkv = cfg.n_kv_heads as u32;
        let hd = cfg.head_dim as u32;
        let rope_dim = cfg.rope_dim as u32;
        let theta = cfg.rope_theta;

        for (il, lw) in self.weights.layers.iter().enumerate() {
            self.ds.ctx_mix_norm(
                cmd,
                tap_buf,
                &lw.ctx_mix,
                &lw.ctx_norm,
                &self.inj_c,
                n_tok as u32,
                d as u32,
                nf,
                tap_feat_stride,
                tok_off as u32,
                d as u32,
                pos0 as u32,
                0,
                eps,
            )?;
            on_step(cmd, 1, "ds_ctx_mix")?;

            let mk = lw.wk_ctx.to_ink2_mat(self.inj_k.clone(), kv_dim);
            let mv = lw.wv_ctx.to_ink2_mat(self.inj_v.clone(), kv_dim);
            if n_tok <= INKLING2_METAL_MAX_WINDOW {
                if mk.ty == mv.ty {
                    self.q.gemv_multi(cmd, &[mk, mv], &self.inj_c, d as u32, n_tok as u32)?;
                    on_step(cmd, 1, "ds_ctx_kv")?;
                } else {
                    self.q.gemv_multi(cmd, &[mk], &self.inj_c, d as u32, n_tok as u32)?;
                    self.q.gemv_multi(cmd, &[mv], &self.inj_c, d as u32, n_tok as u32)?;
                    on_step(cmd, 2, "ds_ctx_kv")?;
                }
            } else {
                self.q.gemm_prefill(cmd, &mk, &self.inj_c, d as u32, n_tok as u32, 0.0)?;
                self.q.gemm_prefill(cmd, &mv, &self.inj_c, d as u32, n_tok as u32, 0.0)?;
                on_step(cmd, 2, "ds_ctx_kv")?;
            }

            let kv_cap = self.kv_cap_for_layer(il) as u32;
            self.ds.head_norm_rope(
                cmd,
                &self.inj_k,
                Some(&self.inj_v),
                &lw.k_ctx_norm,
                &self.ctx_k[il],
                Some(&self.ctx_v[il]),
                n_tok as u32,
                nkv,
                hd,
                rope_dim,
                pos0 as u32,
                kv_dim,
                kv_dim,
                kv_dim,
                kv_cap,
                true,
                theta,
                eps,
            )?;
            on_step(cmd, 1, "ds_ctx_rope")?;
        }

        self.ds.ctx_mix_norm(
            cmd,
            tap_buf,
            &self.weights.markov_ctx_mix,
            &self.weights.markov_ctx_norm,
            &self.f_rnn,
            n_tok as u32,
            d as u32,
            nf,
            tap_feat_stride,
            tok_off as u32,
            d as u32,
            pos0 as u32,
            self.f_rnn_cap as u32,
            eps,
        )?;
        on_step(cmd, 1, "ds_markov_mix")?;

        self.n_ctx += n_tok;
        Ok(())
    }

    /// Encodes block drafting of `n_draft` tokens given `anchor` (all into one `CommandBatch`).
    pub fn enc_draft<S>(
        &mut self,
        cmd: &mut CommandBatch<'_>,
        target: &Inkling2Weights,
        anchor: u32,
        n_draft: usize,
        write_debug_logits: bool,
        mut on_step: S,
    ) -> Result<()>
    where
        S: FnMut(&mut CommandBatch<'_>, u32, &str) -> Result<()>,
    {
        if write_debug_logits {
            self.ensure_debug_logits()?;
        }
        let cfg = self.weights.config();
        let tcfg = target.config();
        if self.n_ctx == 0 {
            return Err(EngineError::InvalidArgument(
                "dspark draft requires n_ctx > 0".into(),
            ));
        }
        if n_draft == 0 || n_draft > cfg.max_draft() {
            return Err(EngineError::InvalidArgument(format!(
                "dspark draft length {n_draft} outside 1..={}",
                cfg.max_draft()
            )));
        }
        let len = (n_draft + 1) as u32;
        let d = cfg.hidden_size as u32;
        let q_dim = cfg.q_dim() as u32;
        let kv_dim = cfg.kv_dim() as u32;
        let ff = cfg.ff_dim as u32;
        let nh = cfg.n_heads as u32;
        let nkv = cfg.n_kv_heads as u32;
        let hd = cfg.head_dim as u32;
        let r = cfg.markov_rank as u32;
        let eps = cfg.rms_norm_eps;
        let theta = cfg.rope_theta;
        let rope_dim = cfg.rope_dim as u32;
        let vocab = cfg.vocab_size as u32;

        self.anchor_buf.buffer.write_slice(self.anchor_buf.offset, &[anchor]);
        let anchor_id = self.anchor_buf.slice(0, 4);

        self.q.embed_norm(
            cmd,
            target.token_embd.ty,
            &target.token_embd.view,
            Some(&self.weights.token_embd_norm),
            &anchor_id,
            &self.x_buf,
            1,
            d,
            d,
            tcfg.vocab_size as u32,
            eps,
        )?;
        on_step(cmd, 1, "ds_embed")?;

        self.ds.fill_mask_scale(
            cmd,
            &self.weights.mask_embd,
            &self.x_buf,
            len,
            d,
            cfg.embedding_scale,
        )?;
        on_step(cmd, 1, "ds_mask_scale")?;

        self.o.rms_norm(
            cmd,
            &self.x_buf,
            Some(&self.weights.layers[0].attn_norm),
            &self.normed,
            d,
            len,
            d,
            d,
            eps,
        )?;
        on_step(cmd, 1, "ds_attn_norm")?;

        let n_layers = self.weights.layers.len();
        for (il, lw) in self.weights.layers.iter().enumerate() {
            let mq = lw.wq.to_ink2_mat(self.q_buf.clone(), q_dim);
            let mk = lw.wk.to_ink2_mat(self.k_buf.clone(), kv_dim);
            let mv = lw.wv.to_ink2_mat(self.v_buf.clone(), kv_dim);
            if mq.ty == mk.ty && mk.ty == mv.ty {
                self.q.gemv_multi(cmd, &[mq, mk, mv], &self.normed, d, len)?;
                on_step(cmd, 1, "ds_qkv")?;
            } else {
                self.q.gemv_multi(cmd, &[mq], &self.normed, d, len)?;
                self.q.gemv_multi(cmd, &[mk], &self.normed, d, len)?;
                self.q.gemv_multi(cmd, &[mv], &self.normed, d, len)?;
                on_step(cmd, 3, "ds_qkv")?;
            }

            self.ds.head_norm_rope(
                cmd,
                &self.q_buf,
                None,
                &lw.q_norm,
                &self.q_buf,
                None,
                len,
                nh,
                hd,
                rope_dim,
                self.n_ctx as u32,
                q_dim,
                0,
                q_dim,
                0,
                false,
                theta,
                eps,
            )?;
            self.ds.head_norm_rope(
                cmd,
                &self.k_buf,
                None,
                &lw.k_norm,
                &self.k_buf,
                None,
                len,
                nkv,
                hd,
                rope_dim,
                self.n_ctx as u32,
                kv_dim,
                0,
                kv_dim,
                0,
                false,
                theta,
                eps,
            )?;
            on_step(cmd, 2, "ds_qk_rope")?;

            let kv_cap = self.kv_cap_for_layer(il) as u32;
            self.ds.block_attn(
                cmd,
                &self.q_buf,
                &self.ctx_k[il],
                &self.ctx_v[il],
                &self.k_buf,
                &self.v_buf,
                &self.attn_part,
                &self.attn_out,
                self.n_ctx as u32,
                len,
                nh,
                nkv,
                hd,
                cfg.sliding_window as u32,
                cfg.layer_is_swa[il],
                kv_cap,
                cfg.attn_scale,
            )?;
            on_step(cmd, 2, "ds_block_attn")?;

            let mo = lw.wo.to_ink2_mat(self.attn_proj.clone(), d);
            self.q.gemv_multi(cmd, &[mo], &self.attn_out, q_dim, len)?;
            on_step(cmd, 1, "ds_wo")?;

            self.ds.add_rms_norm(
                cmd,
                &self.x_buf,
                &self.attn_proj,
                &lw.ffn_norm,
                &self.normed,
                len,
                d,
                d,
                d,
                d,
                eps,
            )?;
            on_step(cmd, 1, "ds_ffn_norm")?;

            let mg = lw.gate.to_ink2_mat(self.ffn_gate.clone(), ff);
            let mu = lw.up.to_ink2_mat(self.ffn_up.clone(), ff);
            if mg.ty == mu.ty {
                self.q.gemv_multi(cmd, &[mg, mu], &self.normed, d, len)?;
                on_step(cmd, 1, "ds_ffn_gu")?;
            } else {
                self.q.gemv_multi(cmd, &[mg], &self.normed, d, len)?;
                self.q.gemv_multi(cmd, &[mu], &self.normed, d, len)?;
                on_step(cmd, 2, "ds_ffn_gu")?;
            }

            self.ds
                .silu_mul(cmd, &self.ffn_gate, &self.ffn_up, &self.ffn_inter, len * ff)?;
            on_step(cmd, 1, "ds_ffn_silu")?;

            let md = lw.down.to_ink2_mat(self.ffn_down.clone(), d);
            self.q.gemv_multi(cmd, &[md], &self.ffn_inter, ff, len)?;
            on_step(cmd, 1, "ds_ffn_dn")?;

            if il + 1 < n_layers {
                self.ds.add_rms_norm(
                    cmd,
                    &self.x_buf,
                    &self.ffn_down,
                    &self.weights.layers[il + 1].attn_norm,
                    &self.normed,
                    len,
                    d,
                    d,
                    d,
                    d,
                    eps,
                )?;
                on_step(cmd, 1, "ds_attn_norm")?;
            } else {
                self.ds.add_rms_norm(
                    cmd,
                    &self.x_buf,
                    &self.ffn_down,
                    &self.weights.output_norm,
                    &self.hid,
                    len,
                    d,
                    d,
                    d,
                    d,
                    eps,
                )?;
                on_step(cmd, 1, "ds_out_norm")?;
            }
        }

        let hid_draft = self.hid.slice(d as usize * 4, n_draft * d as usize * 4);
        self.q.lm_head_logits(
            cmd,
            target.output.ty,
            &target.output.view,
            &target.output.scale,
            &hid_draft,
            &self.base_logits,
            n_draft as u32,
            vocab,
            d,
            d,
            vocab,
            0.0,
        )?;
        self.ds
            .markov_init(cmd, &self.s_buf, &self.prev_tok, r, anchor)?;
        on_step(cmd, 2, "ds_base_logits")?;

        let f_rnn_row = ((self.n_ctx - 1) % self.f_rnn_cap) as u32;
        let joint_dim = cfg.joint_dim() as u32;
        let dbg_view = write_debug_logits
            .then(|| self.debug_logits.as_ref().unwrap().full_view());

        for j in 0..n_draft {
            self.ds.markov_joint_prep(
                cmd,
                self.weights.markov_w1.ty,
                &self.s_buf,
                &self.weights.markov_w1.view,
                &self.prev_tok,
                &self.hid,
                &self.f_rnn,
                &self.joint_buf,
                r,
                d,
                j as u32,
                f_rnn_row,
            )?;
            on_step(cmd, 1, "ds_markov_prep")?;

            let mjp = self.weights.joint_proj.to_ink2_mat(self.j_raw.clone(), 3 * r);
            self.q.gemv_multi(cmd, &[mjp], &self.joint_buf, joint_dim, 1)?;
            on_step(cmd, 1, "ds_markov_proj")?;

            self.ds.markov_gru_step(
                cmd,
                &self.s_buf,
                &self.j_raw,
                &self.weights.joint_b,
                &self.m_buf,
                r,
            )?;
            on_step(cmd, 1, "ds_markov_gru")?;

            self.ds.markov_vocab_step(
                cmd,
                self.weights.markov_w2.ty,
                &self.weights.markov_w2.view,
                self.weights.markov_w2_b.as_ref(),
                &self.base_logits,
                &self.m_buf,
                &self.markov_part,
                dbg_view.as_ref(),
                &self.draft_toks,
                &self.draft_conf,
                &self.prev_tok,
                r,
                vocab,
                j as u32,
                cfg.final_logit_softcap,
            )?;
            on_step(cmd, 2, "ds_markov_vocab")?;
        }
        Ok(())
    }

    fn ensure_debug_logits(&mut self) -> Result<()> {
        if self.debug_logits.is_some() {
            return Ok(());
        }
        let cfg = self.weights.config();
        let buf = shared(
            &self.device,
            cfg.max_draft() * cfg.vocab_size * 4,
            "dspark_debug_logits",
        )?;
        self.debug_logits = Some(buf);
        Ok(())
    }

    pub(crate) fn read_draft_toks_and_conf(&self, n_draft: usize) -> (Vec<u32>, Vec<f32>) {
        let toks = unsafe {
            std::slice::from_raw_parts(
                self.draft_toks.buffer.contents_ptr().add(self.draft_toks.offset).cast::<u32>(),
                n_draft,
            )
            .to_vec()
        };
        let conf = unsafe {
            std::slice::from_raw_parts(
                self.draft_conf.buffer.contents_ptr().add(self.draft_conf.offset).cast::<f32>(),
                n_draft,
            )
            .to_vec()
        };
        (toks, conf)
    }

    /// Host convenience: inject 1 position of target feature vectors (used by parity tests).
    pub fn inject_host(&mut self, pos: usize, feats: &[&[f32]]) -> Result<()> {
        let cfg = self.weights.config();
        let d = cfg.hidden_size;
        let nf = cfg.n_feats();
        if pos != self.n_ctx {
            return Err(EngineError::InvalidArgument(format!(
                "dspark inject expects pos == n_ctx ({}), got {pos}",
                self.n_ctx
            )));
        }
        if feats.len() != nf || feats.iter().any(|f| f.len() != d) {
            return Err(EngineError::InvalidArgument(format!(
                "expected {nf} feature slices of len {d}"
            )));
        }
        let mut flat = Vec::with_capacity(nf * d);
        for f in feats {
            flat.extend_from_slice(f);
        }
        let tap_buf = self.device.alloc_shared_init(&flat, Some("dspark_host_taps"))?.full_view();
        let dev = self.device.clone();
        let rs = self.weights.residency_set().cloned();
        let mut cmd = CommandBatch::begin_concurrent(
            &dev,
            rs.as_ref(),
            Some("dspark_inject_host"),
        )?;
        self.enc_inject(&mut cmd, &tap_buf, d as u32, pos, 1, 0, |c, _, _| {
            c.memory_barrier_buffers();
            Ok(())
        })?;
        cmd.commit_and_wait()?;
        Ok(())
    }

    /// Host convenience: runs full draft including hidden states and logits (for parity tests).
    pub fn draft_full(
        &mut self,
        target: &Inkling2Weights,
        anchor: u32,
        n_draft: usize,
    ) -> Result<DSparkDraft> {
        self.ensure_debug_logits()?;
        let dev = self.device.clone();
        let rs = self.weights.residency_set().cloned();
        let mut cmd = CommandBatch::begin_concurrent(
            &dev,
            rs.as_ref(),
            Some("dspark_draft_full"),
        )?;
        if let Some(trs) = target.residency_set() {
            cmd.add_residency_set(trs);
        }
        self.enc_draft(&mut cmd, target, anchor, n_draft, true, |c, _, _| {
            c.memory_barrier_buffers();
            Ok(())
        })?;
        cmd.commit_and_wait()?;

        let cfg = self.weights.config();
        let d = cfg.hidden_size;
        let v = cfg.vocab_size;
        let (tokens, confidence) = self.read_draft_toks_and_conf(n_draft);
        let hid_flat = unsafe {
            std::slice::from_raw_parts(
                self.hid.buffer.contents_ptr().add(self.hid.offset).cast::<f32>(),
                (n_draft + 1) * d,
            )
        };
        let hidden = (0..=n_draft)
            .map(|j| hid_flat[j * d..(j + 1) * d].to_vec())
            .collect();
        let dbg_buf = self.debug_logits.as_ref().unwrap();
        let logits_flat = unsafe {
            std::slice::from_raw_parts(dbg_buf.contents_ptr().cast::<f32>(), n_draft * v)
        };
        let logits = (0..n_draft)
            .map(|j| logits_flat[j * v..(j + 1) * v].to_vec())
            .collect();
        Ok(DSparkDraft {
            tokens,
            confidence,
            hidden,
            logits,
        })
    }
}
