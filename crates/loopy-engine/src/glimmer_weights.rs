//! Muse Glimmer 1.5 target and DFlash-2 drafter weights on Metal: zero-copy multi-span mmap views.
//!
//! Splits the GGUF mmap into page-aligned chunks that fit below `device.max_buffer_length()`
//! (e.g. 8 GiB on virtualized Apple Silicon / M6) and falls back cleanly when `MTLResidencySet`
//! is unavailable. Supports all quant types handled by `Qwen4Quant`, `Inkling2Quant`, and
//! `LoopyKernels`.

use std::any::Any;
use std::path::Path;
use std::sync::Arc;

use loopy_core::{DFlash2Config, GlimmerConfig, ParamStats};
use loopy_gguf::{dequantize_row, dequantize_tensor_to_f32, GgmlType, GgufFile, TensorInfo};
use loopy_metal::inkling2_quant::{Ink2Mat, Ink2ScaleView};
use loopy_metal::qwen4_quant::{Q4Mat, Q4Weight};
use loopy_metal::{
    align_down, align_up, BufferView, MetalBuffer, MetalDevice, PipelineCache, QuantType,
    ResidencySet,
};

use crate::error::{EngineError, Result};

const CHUNK_GAP_SPLIT: usize = 64 << 20;
const MAX_CHUNK: usize = 7 << 30;

/// One 2D quantized or float weight matrix `[cols, rows]` backed by a Metal buffer view.
#[derive(Clone, Debug)]
pub struct GlimmerMat {
    pub view: BufferView,
    pub ty: QuantType,
    pub ggml_type: GgmlType,
    pub rows: u32,
    pub cols: u32,
    pub byte_offset: usize,
    pub byte_size: usize,
}

impl GlimmerMat {
    #[inline]
    pub fn to_q4_mat(&self, out: BufferView, out_stride: u32) -> Q4Mat {
        Q4Mat {
            w: self.view.clone(),
            ty: self.ty,
            rows: self.rows,
            cols: self.cols,
            out,
            out_stride,
            ilv: false,
        }
    }

    #[inline]
    pub fn to_ink2_mat(&self, out: BufferView, out_stride: u32) -> Ink2Mat {
        Ink2Mat {
            w: self.view.clone(),
            ty: self.ty,
            rows: self.rows,
            cols: self.cols,
            out,
            out_stride,
            scale: Ink2ScaleView::none(),
        }
    }

    #[inline]
    pub fn to_q4_weight(&self) -> Q4Weight {
        Q4Weight {
            view: self.view.clone(),
            ty: self.ty,
            packed: false,
        }
    }

    /// Dequantizes row `r` directly from the host GGUF mmap into `dst` (length `cols`).
    pub fn dequant_row_host(&self, gguf: &GgufFile, r: usize, dst: &mut [f32]) -> Result<()> {
        let row_bytes = self.ggml_type.row_byte_size(self.cols as u64)?;
        let base = self.byte_offset + r * row_bytes;
        let slice = &gguf.gguf_data_slice()[base..base + row_bytes];
        dequantize_row(self.ggml_type, slice, dst)?;
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct GlimmerLayerWeights {
    pub attn_norm: BufferView,
    pub wq: GlimmerMat,
    pub wk: GlimmerMat,
    pub wv: GlimmerMat,
    pub w_gate: GlimmerMat,
    pub q_norm: BufferView,
    pub k_norm: BufferView,
    pub wo: GlimmerMat,
    pub post_attn_norm: BufferView,
    pub ffn_norm: BufferView,
    pub ffn_gate: GlimmerMat,
    pub ffn_up: GlimmerMat,
    pub ffn_down: GlimmerMat,
    pub post_ffw_norm: BufferView,
}

#[derive(Debug)]
struct Chunk {
    start: usize,
    end: usize,
    buffer: Arc<MetalBuffer>,
}

pub struct GlimmerWeights {
    gguf: Arc<GgufFile>,
    config: GlimmerConfig,
    param_stats: ParamStats,
    device: MetalDevice,
    pipelines: Arc<PipelineCache>,
    _residency: Option<ResidencySet>,
    _chunks: Vec<Chunk>,
    _extra_buffers: Vec<Arc<MetalBuffer>>,
    gpu_bytes: usize,
    pub token_embd: GlimmerMat,
    pub output: GlimmerMat,
    pub output_norm: BufferView,
    pub layers: Vec<GlimmerLayerWeights>,
}

#[derive(Clone, Debug)]
pub struct DFlash2LayerWeights {
    pub attn_norm: BufferView,
    pub ffn_norm: BufferView,
    pub q_norm: BufferView,
    pub k_norm: BufferView,
    pub wq: GlimmerMat,
    pub wk: GlimmerMat,
    pub wv: GlimmerMat,
    pub wo: GlimmerMat,
    pub gate: GlimmerMat,
    pub up: GlimmerMat,
    pub down: GlimmerMat,
    pub attn_conv_base: BufferView,
    pub attn_conv_proj: GlimmerMat,
    pub ffn_conv_base: BufferView,
    pub ffn_conv_proj: GlimmerMat,
}

pub struct DFlash2Weights {
    gguf: Arc<GgufFile>,
    config: DFlash2Config,
    device: MetalDevice,
    _residency: Option<ResidencySet>,
    _chunks: Vec<Chunk>,
    _extra_buffers: Vec<Arc<MetalBuffer>>,
    gpu_bytes: usize,
    pub fc: GlimmerMat,
    pub enc_norm: BufferView,
    pub output_norm: BufferView,
    pub selector_hidden: GlimmerMat,
    pub selector_prev: GlimmerMat,
    pub selector_next: GlimmerMat,
    pub layers: Vec<DFlash2LayerWeights>,
}

fn map_gguf_chunks(
    device: &MetalDevice,
    gguf: &Arc<GgufFile>,
    label_prefix: &str,
) -> Result<(Vec<Chunk>, usize)> {
    let raw = gguf.gguf_data_slice();
    let page = device.page_size().max(16384);
    let max_len = align_down(
        device.max_buffer_length().min(device.max_weight_buffer(MAX_CHUNK)),
        page,
    )
    .saturating_sub(page);

    let mut spans: Vec<(usize, usize)> = gguf
        .tensors()
        .iter()
        .filter(|t| t.byte_size > 0)
        .map(|t| (t.byte_offset as usize, t.byte_offset as usize + t.byte_size))
        .collect();
    spans.sort_by_key(|&(s, _)| s);

    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let mut gpu_bytes = 0usize;
    for (s, e) in spans {
        gpu_bytes += e - s;
        match ranges.last_mut() {
            Some((cs, ce))
                if s <= *ce + CHUNK_GAP_SPLIT
                    && align_up(e, page) - align_down(*cs, page) <= max_len =>
            {
                *ce = (*ce).max(e);
            }
            _ => ranges.push((s, e)),
        }
    }

    let owner: Arc<dyn Any + Send + Sync> = gguf.clone();
    let base_aligned = (raw.as_ptr() as usize).is_multiple_of(page);
    let mut chunks = Vec::with_capacity(ranges.len());
    for (i, (s, e)) in ranges.into_iter().enumerate() {
        if base_aligned {
            let start = align_down(s, page);
            let end = align_up(e, page).min(align_up(raw.len(), page));
            // Safety: GGUF mmap is immutable and kept alive by `owner`.
            let buffer = unsafe {
                device.wrap_bytes_nocopy_raw(
                    raw.as_ptr().add(start),
                    end - start,
                    Some(owner.clone()),
                    Some(&format!("{label_prefix}_{i}")),
                )?
            };
            chunks.push(Chunk { start, end, buffer });
        } else {
            let start = s;
            let end = e.min(raw.len());
            let buffer = device.alloc_shared_init(&raw[start..end], Some(&format!("{label_prefix}_{i}")))?;
            chunks.push(Chunk { start, end, buffer });
        }
    }
    Ok((chunks, gpu_bytes))
}

fn make_residency(device: &MetalDevice, chunks: &[Chunk], label: &str) -> Option<ResidencySet> {
    if std::env::var("LOOPY_GLIMMER_RESIDENCY").is_ok_and(|v| v.trim() == "0") {
        return None;
    }
    match device.new_residency_set(chunks.len().max(1), Some(label)) {
        Ok(rs) => {
            rs.add_buffers(chunks.iter().map(|c| c.buffer.as_ref()));
            rs.commit();
            rs.request_residency();
            Some(rs)
        }
        Err(_) => None,
    }
}

struct ChunkLookup<'a> {
    device: &'a MetalDevice,
    gguf: &'a GgufFile,
    chunks: &'a [Chunk],
    extra: Vec<Arc<MetalBuffer>>,
}

impl<'a> ChunkLookup<'a> {
    fn view_for(&self, info: &TensorInfo) -> Result<BufferView> {
        let start = info.byte_offset as usize;
        let end = start + info.byte_size;
        for c in self.chunks {
            if start >= c.start && end <= c.end {
                return Ok(BufferView {
                    buffer: c.buffer.clone(),
                    offset: start - c.start,
                    len: info.byte_size,
                });
            }
        }
        Err(EngineError::TensorError {
            name: info.name.clone(),
            reason: format!("offset {start:#x}..{end:#x} outside mapped Metal chunks"),
        })
    }

    fn mat(&self, name: &str, cols: usize, rows: usize) -> Result<GlimmerMat> {
        let info = self.gguf.require_tensor(name)?;
        if info.dims[0] as usize != cols || info.n_elements() != cols * rows {
            return Err(EngineError::TensorError {
                name: name.to_string(),
                reason: format!("expected [{cols}, {rows}], got {:?}", info.dims),
            });
        }
        let ty = QuantType::try_from(info.ggml_type).map_err(|e| EngineError::TensorError {
            name: name.to_string(),
            reason: format!("unsupported Metal quant {:?}: {e}", info.ggml_type),
        })?;
        let view = self.view_for(info)?;
        Ok(GlimmerMat {
            view,
            ty,
            ggml_type: info.ggml_type,
            rows: rows as u32,
            cols: cols as u32,
            byte_offset: info.byte_offset as usize,
            byte_size: info.byte_size,
        })
    }

    fn f32_vec(&mut self, name: &str, len: usize) -> Result<BufferView> {
        let info = self.gguf.require_tensor(name)?;
        if info.n_elements() != len {
            return Err(EngineError::TensorError {
                name: name.to_string(),
                reason: format!("expected [{len}], got {:?}", info.dims),
            });
        }
        if info.ggml_type == GgmlType::F32 {
            return self.view_for(info);
        }
        let data = dequantize_tensor_to_f32(info.ggml_type, self.gguf.tensor_data(info), len)?;
        let buf = self.device.alloc_shared_init(&data, Some(name))?;
        let bytes = buf.len();
        self.extra.push(buf.clone());
        Ok(BufferView { buffer: buf, offset: 0, len: bytes })
    }
}

impl GlimmerWeights {
    pub fn load_from_gguf(device: MetalDevice, path: impl AsRef<Path>) -> Result<Self> {
        let gguf = Arc::new(GgufFile::open(path)?);
        Self::load_from_gguf_file(device, gguf)
    }

    pub fn load_from_gguf_file(device: MetalDevice, gguf: Arc<GgufFile>) -> Result<Self> {
        let config = GlimmerConfig::from_gguf(&gguf)?;
        let param_stats = config.estimate_params(&gguf);
        let (chunks, gpu_bytes) = map_gguf_chunks(&device, &gguf, "glimmer_weights")?;
        let residency = make_residency(&device, &chunks, "glimmer_weights");
        let pipelines = Arc::new(PipelineCache::new(device.clone()));

        let d = config.hidden_size;
        let hd = config.head_dim;
        let q_dim = config.q_dim();
        let kv_dim = config.kv_dim();
        let ff = config.ff_dim;
        let vocab = config.vocab_size;

        let mut l = ChunkLookup {
            device: &device,
            gguf: &gguf,
            chunks: &chunks,
            extra: Vec::new(),
        };

        let token_embd = l.mat("token_embd.weight", d, vocab)?;
        let output = if gguf.tensor("output.weight").is_some() {
            l.mat("output.weight", d, vocab)?
        } else {
            token_embd.clone()
        };
        let output_norm = l.f32_vec("output_norm.weight", d)?;

        let mut layers = Vec::with_capacity(config.n_layers);
        for il in 0..config.n_layers {
            let n = |s: &str| format!("blk.{il}.{s}.weight");
            layers.push(GlimmerLayerWeights {
                attn_norm: l.f32_vec(&n("attn_norm"), d)?,
                wq: l.mat(&n("attn_q"), d, q_dim)?,
                wk: l.mat(&n("attn_k"), d, kv_dim)?,
                wv: l.mat(&n("attn_v"), d, kv_dim)?,
                w_gate: l.mat(&n("attn_gate"), d, q_dim)?,
                q_norm: l.f32_vec(&n("attn_q_norm"), hd)?,
                k_norm: l.f32_vec(&n("attn_k_norm"), hd)?,
                wo: l.mat(&n("attn_output"), q_dim, d)?,
                post_attn_norm: l.f32_vec(&n("post_attention_norm"), d)?,
                ffn_norm: l.f32_vec(&n("ffn_norm"), d)?,
                ffn_gate: l.mat(&n("ffn_gate"), d, ff)?,
                ffn_up: l.mat(&n("ffn_up"), d, ff)?,
                ffn_down: l.mat(&n("ffn_down"), ff, d)?,
                post_ffw_norm: l.f32_vec(&n("post_ffw_norm"), d)?,
            });
        }
        let extra_buffers = l.extra;

        Ok(Self {
            gguf,
            config,
            param_stats,
            device,
            pipelines,
            _residency: residency,
            _chunks: chunks,
            _extra_buffers: extra_buffers,
            gpu_bytes,
            token_embd,
            output,
            output_norm,
            layers,
        })
    }

    pub fn config(&self) -> &GlimmerConfig {
        &self.config
    }

    pub fn gguf(&self) -> &Arc<GgufFile> {
        &self.gguf
    }

    pub fn param_stats(&self) -> &ParamStats {
        &self.param_stats
    }

    pub fn device(&self) -> &MetalDevice {
        &self.device
    }

    pub fn pipelines(&self) -> &Arc<PipelineCache> {
        &self.pipelines
    }

    pub fn gpu_bytes(&self) -> usize {
        self.gpu_bytes
    }

    pub fn residency(&self) -> Option<&ResidencySet> {
        self._residency.as_ref()
    }
}

impl DFlash2Weights {
    pub fn load_from_gguf(device: MetalDevice, path: impl AsRef<Path>, vocab: usize) -> Result<Self> {
        let gguf = Arc::new(GgufFile::open(path)?);
        Self::load_from_gguf_file(device, gguf, vocab)
    }

    pub fn load_from_gguf_file(
        device: MetalDevice,
        gguf: Arc<GgufFile>,
        vocab: usize,
    ) -> Result<Self> {
        let config = DFlash2Config::from_gguf(&gguf)?;
        let (chunks, gpu_bytes) = map_gguf_chunks(&device, &gguf, "glimmer_dflash2")?;
        let residency = make_residency(&device, &chunks, "glimmer_dflash2");

        let d = config.hidden_size;
        let hd = config.head_dim;
        let q_dim = config.q_dim();
        let kv_dim = config.kv_dim();
        let ff = config.ff_dim;
        let rank = config.selector_rank;
        let conv_base_len = d * config.conv_kernel * 2;
        let conv_proj_dim = config.conv_proj_dim();

        let mut l = ChunkLookup {
            device: &device,
            gguf: &gguf,
            chunks: &chunks,
            extra: Vec::new(),
        };

        let fc = l.mat("fc.weight", config.fc_in(), d)?;
        let enc_norm = l.f32_vec("enc.output_norm.weight", d)?;
        let output_norm = l.f32_vec("output_norm.weight", d)?;
        let selector_hidden = l.mat("selector_hidden.weight", d, rank)?;
        let selector_prev = l.mat("selector_predecessor.weight", rank, vocab)?;
        let selector_next = l.mat("selector_successor.weight", rank, vocab)?;

        let mut layers = Vec::with_capacity(config.n_layers);
        for il in 0..config.n_layers {
            let n = |s: &str| format!("blk.{il}.{s}.weight");
            layers.push(DFlash2LayerWeights {
                attn_norm: l.f32_vec(&n("attn_norm"), d)?,
                ffn_norm: l.f32_vec(&n("ffn_norm"), d)?,
                q_norm: l.f32_vec(&n("attn_q_norm"), hd)?,
                k_norm: l.f32_vec(&n("attn_k_norm"), hd)?,
                wq: l.mat(&n("attn_q"), d, q_dim)?,
                wk: l.mat(&n("attn_k"), d, kv_dim)?,
                wv: l.mat(&n("attn_v"), d, kv_dim)?,
                wo: l.mat(&n("attn_output"), q_dim, d)?,
                gate: l.mat(&n("ffn_gate"), d, ff)?,
                up: l.mat(&n("ffn_up"), d, ff)?,
                down: l.mat(&n("ffn_down"), ff, d)?,
                attn_conv_base: l.f32_vec(&format!("blk.{il}.attn_conv_base"), conv_base_len)?,
                attn_conv_proj: l.mat(&n("attn_conv_proj"), d, conv_proj_dim)?,
                ffn_conv_base: l.f32_vec(&format!("blk.{il}.ffn_conv_base"), conv_base_len)?,
                ffn_conv_proj: l.mat(&n("ffn_conv_proj"), d, conv_proj_dim)?,
            });
        }
        let extra_buffers = l.extra;

        Ok(Self {
            gguf,
            config,
            device,
            _residency: residency,
            _chunks: chunks,
            _extra_buffers: extra_buffers,
            gpu_bytes,
            fc,
            enc_norm,
            output_norm,
            selector_hidden,
            selector_prev,
            selector_next,
            layers,
        })
    }

    pub fn config(&self) -> &DFlash2Config {
        &self.config
    }

    pub fn gguf(&self) -> &Arc<GgufFile> {
        &self.gguf
    }

    pub fn device(&self) -> &MetalDevice {
        &self.device
    }

    pub fn gpu_bytes(&self) -> usize {
        self.gpu_bytes
    }

    pub fn residency(&self) -> Option<&ResidencySet> {
        self._residency.as_ref()
    }
}
