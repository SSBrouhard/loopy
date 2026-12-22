//! Inkling 2 (`inkling2`, `inkling2_loop`) weights on Metal: zero-copy views of GGUF or `.loopy-pack`.
//!
//! When a matching `.loopy-pack` cache file exists (or `LOOPY_PACK_AUTO_BUILD=1`), GPU tensors
//! map from the `.loopy-pack` mmap while GGUF serves metadata and any fallback dequantizations
//! (e.g. `F8_E4M3` weights or non-F32 norms/scales). `LOOPY_NO_PACK=1` forces raw GGUF on GPU.

use std::any::Any;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use loopy_core::{
    Inkling2Config, Inkling2Visit, ParamStats, INKLING2_CTRL_COUNT, INKLING2_CTRL_NAMES,
};
use loopy_gguf::{GgmlType, GgufFile, LoopyPack, PackedLayout, TensorInfo};
use loopy_metal::inkling2_quant::{Ink2Mat, Ink2ScaleView, ScaleMode};
use loopy_metal::{
    align_down, align_up, BufferView, MetalBuffer, MetalDevice, PipelineCache, QuantType,
    ResidencySet,
};

use crate::error::{EngineError, Result};

const CHUNK_GAP_SPLIT: usize = 64 << 20;
const MAX_CHUNK: usize = 8 << 30;

/// One raw or packed 2D matrix weight on the GPU.
#[derive(Clone, Debug)]
pub struct Inkling2Mat {
    pub view: BufferView,
    pub ty: QuantType,
    pub rows: u32,
    pub cols: u32,
    pub scale: Ink2ScaleView,
    /// `true` when packed `BF16` rows are stored column-major (`[cols, rows]`).
    pub transposed: bool,
}

impl Inkling2Mat {
    #[inline]
    pub fn to_ink2_mat(&self, out: BufferView, out_stride: u32) -> Ink2Mat {
        Ink2Mat {
            w: self.view.clone(),
            ty: self.ty,
            rows: self.rows,
            cols: self.cols,
            out,
            out_stride,
            scale: self.scale.clone(),
        }
    }
}

/// Stacked per-expert gate+up or down weight buffer on the GPU.
#[derive(Clone, Debug)]
pub struct Inkling2ExpertMat {
    pub view: BufferView,
    pub ty: QuantType,
    pub packed: bool,
    pub expert_stride: u32,
    pub d_plane_stride: u32,
    pub scale: Ink2ScaleView,
}

#[derive(Clone, Debug)]
pub struct Inkling2LayerWeights {
    pub is_swa: bool,
    pub rel_extent: u32,
    pub wq: Inkling2Mat,
    pub wk: Inkling2Mat,
    pub wv: Inkling2Mat,
    pub wo: Inkling2Mat,
    pub w_gate: Inkling2Mat,
    pub sink_proj: Inkling2Mat,
    pub rel: Inkling2Mat,
    pub q_clip: BufferView,
    pub rel_clip: BufferView,
    pub rel_bias: BufferView,
    pub k_conv: BufferView,
    pub v_conv: BufferView,
    pub attn_post_conv: BufferView,
    pub ffn_post_conv: BufferView,
    pub attn_norm: Option<BufferView>,
    /// Contiguous `[3 * d]` F32 buffer packing `[q_inp_norm, k_inp_norm, v_inp_norm]` on full layers.
    pub qkv_inp_norm_packed: Option<BufferView>,
    pub k_conv_proj: Option<Inkling2Mat>,
    pub v_conv_proj: Option<Inkling2Mat>,
    pub attn_res_query: Option<BufferView>,
    pub ffn_res_query: BufferView,
    pub ffn_norm: BufferView,
    pub router: Inkling2Mat,
    pub exp_probs_b: Option<BufferView>,
    pub gate_up: Inkling2ExpertMat,
    pub down: Inkling2ExpertMat,
}

#[derive(Clone, Debug)]
pub struct Inkling2LoopWeights {
    pub msg_query: BufferView,
    pub ctrl_down: [Inkling2Mat; INKLING2_CTRL_COUNT],
    pub ctrl_gain: [Inkling2Mat; INKLING2_CTRL_COUNT],
    pub ctrl_forget: [Inkling2Mat; INKLING2_CTRL_COUNT],
}

#[derive(Debug)]
pub(crate) struct Chunk {
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) buffer: Arc<MetalBuffer>,
}

pub struct Inkling2Weights {
    gguf: Arc<GgufFile>,
    pack: Option<Arc<LoopyPack>>,
    config: Inkling2Config,
    schedule: Vec<Inkling2Visit>,
    param_stats: ParamStats,
    device: MetalDevice,
    pipelines: Arc<PipelineCache>,
    residency: Option<ResidencySet>,
    chunks: Vec<Chunk>,
    extra_buffers: Vec<Arc<MetalBuffer>>,
    gpu_bytes: usize,
    pub token_embd: Inkling2Mat,
    pub token_norm: BufferView,
    pub output: Inkling2Mat,
    pub output_norm: BufferView,
    pub output_res_query: BufferView,
    pub layers: Vec<Inkling2LayerWeights>,
    pub loops: Vec<Inkling2LoopWeights>,
}

fn is_ignored_tensor(name: &str) -> bool {
    name.ends_with(".input_scale")
}

fn resolve_pack(gguf: &GgufFile) -> Option<Arc<LoopyPack>> {
    if std::env::var("LOOPY_NO_PACK")
        .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "TRUE"))
    {
        return None;
    }
    let pack_path: PathBuf = match std::env::var_os("LOOPY_PACK_PATH").filter(|s| !s.is_empty()) {
        Some(path) => PathBuf::from(path),
        None => match LoopyPack::default_cache_path(gguf) {
            Ok(path) => path,
            Err(e) => {
                if std::env::var_os("LOOPY_VERBOSE").is_some() {
                    eprintln!("[loopy] inkling2: {e}; using raw GGUF");
                }
                return None;
            }
        },
    };
    let expected_fp = LoopyPack::fingerprint_gguf(gguf);

    if pack_path.exists() {
        match LoopyPack::open(&pack_path) {
            Ok(pack) if pack.source_fingerprint() == expected_fp => {
                if std::env::var_os("LOOPY_VERBOSE").is_some() {
                    eprintln!("[loopy] inkling2: using pack {}", pack_path.display());
                }
                return Some(Arc::new(pack));
            }
            Ok(_) => {
                if std::env::var_os("LOOPY_VERBOSE").is_some() {
                    eprintln!(
                        "[loopy] inkling2: pack {} fingerprint mismatch, ignoring",
                        pack_path.display()
                    );
                }
            }
            Err(e) => {
                if std::env::var_os("LOOPY_VERBOSE").is_some() {
                    eprintln!(
                        "[loopy] inkling2: failed to open pack {}: {e}",
                        pack_path.display()
                    );
                }
            }
        }
    }

    if std::env::var("LOOPY_PACK_AUTO_BUILD").is_ok_and(|v| v.trim() == "1") {
        match LoopyPack::build_to_path(gguf, &pack_path).and_then(|()| LoopyPack::open(&pack_path)) {
            Ok(pack) => {
                if std::env::var_os("LOOPY_VERBOSE").is_some() {
                    eprintln!("[loopy] inkling2: built pack {}", pack_path.display());
                }
                return Some(Arc::new(pack));
            }
            Err(e) => {
                eprintln!(
                    "[loopy] inkling2: failed to build pack {}: {e}; using raw GGUF",
                    pack_path.display()
                );
            }
        }
    }

    None
}

impl Inkling2Weights {
    pub fn load_from_gguf(device: MetalDevice, path: impl AsRef<Path>) -> Result<Self> {
        let gguf = Arc::new(GgufFile::open(path)?);
        Self::load_from_gguf_file(device, gguf)
    }

    pub fn load_from_gguf_file(device: MetalDevice, gguf: Arc<GgufFile>) -> Result<Self> {
        let pack = resolve_pack(&gguf);
        Self::load_from_gguf_with_pack(device, gguf, pack)
    }

    pub fn load_from_gguf_with_pack(
        device: MetalDevice,
        gguf: Arc<GgufFile>,
        pack: Option<Arc<LoopyPack>>,
    ) -> Result<Self> {
        if gguf.is_split() {
            return Err(EngineError::Unsupported(
                "split GGUF files are not supported by Inkling2 Metal weights".into(),
            ));
        }
        let config = Inkling2Config::from_gguf(&gguf)?;
        if gguf.metadata().keys().any(|k| k.starts_with("prism.hadamard.")) {
            return Err(EngineError::Unsupported(
                "inkling2: Hadamard-folded weights (prism.hadamard.*) are not supported".into(),
            ));
        }
        let schedule = config.visit_schedule();
        let param_stats = config.estimate_params(&gguf);
        let (chunks, mut gpu_bytes) = if let Some(ref p) = pack {
            Self::map_pack_chunks(&device, p)?
        } else {
            Self::map_chunks(&device, &gguf)?
        };

        let pipelines = Arc::new(PipelineCache::new(device.clone()));
        let mut extra_buffers = Vec::new();
        let mut l = Loader {
            device: &device,
            gguf: &gguf,
            pack: pack.as_ref(),
            chunks: &chunks,
            config: &config,
            extra_buffers: &mut extra_buffers,
            extra_bytes: 0,
        };

        let d = config.hidden_size;
        let token_embd = l.mat("token_embd", d, config.vocab_size)?;
        if token_embd.transposed || token_embd.scale.mode != ScaleMode::None {
            return Err(EngineError::TensorError {
                name: "token_embd.weight".into(),
                reason: "token_embd must be untransposed with no .scale tensor".into(),
            });
        }
        let token_norm = l.f32_view("token_embd_norm.weight", d)?;
        let output = match gguf.tensor("output.weight") {
            Some(_) => l.mat("output", d, config.vocab_size)?,
            None => token_embd.clone(),
        };
        if output.transposed {
            return Err(EngineError::TensorError {
                name: "output.weight".into(),
                reason: "output weight must not be transposed".into(),
            });
        }
        let output_norm = l.f32_view("output_norm.weight", d)?;
        let output_res_query = l.f32_view("output_res_query.weight", d)?;

        let mut layers = Vec::with_capacity(config.n_phys_layers);
        for il in 0..config.n_phys_layers {
            layers.push(l.layer(il)?);
        }

        let mut loops = Vec::new();
        if config.has_loop() {
            for il in config.loop_start..config.loop_end {
                loops.push(l.loop_layer(il)?);
            }
        }
        gpu_bytes += l.extra_bytes;

        let residency = if std::env::var("LOOPY_INKLING2_RESIDENCY").map_or(true, |v| v != "0") {
            let cap = (chunks.len() + extra_buffers.len()).max(1);
            match device.new_residency_set(cap, Some("inkling2_weights")) {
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
                Err(e) => {
                    if std::env::var_os("LOOPY_VERBOSE").is_some() {
                        eprintln!(
                            "[loopy] inkling2: residency set unavailable ({e}), running without"
                        );
                    }
                    None
                }
            }
        } else {
            None
        };

        Ok(Self {
            gguf,
            pack,
            config,
            schedule,
            param_stats,
            device,
            pipelines,
            residency,
            chunks,
            extra_buffers,
            gpu_bytes,
            token_embd,
            token_norm,
            output,
            output_norm,
            output_res_query,
            layers,
            loops,
        })
    }

    pub(crate) fn map_raw_ranges(
        device: &MetalDevice,
        raw: &[u8],
        owner: Arc<dyn Any + Send + Sync>,
        mut spans: Vec<(usize, usize)>,
        label_prefix: &str,
    ) -> Result<(Vec<Chunk>, usize)> {
        let page = device.page_size().max(16384);
        let max_len = align_down(device.max_buffer_length().min(device.max_weight_buffer(MAX_CHUNK)), page) - page;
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
        let mut chunks = Vec::with_capacity(ranges.len());
        for (i, (s, e)) in ranges.into_iter().enumerate() {
            let start = align_down(s, page);
            let end = align_up(e, page).min(align_up(raw.len(), page));
            // Safety: GGUF / .loopy-pack backing is immutable mmap retained by `owner`.
            let buffer = unsafe {
                device.wrap_bytes_nocopy_raw(
                    raw.as_ptr().add(start),
                    end - start,
                    Some(owner.clone()),
                    Some(&format!("{label_prefix}_{i}")),
                )?
            };
            chunks.push(Chunk { start, end, buffer });
        }
        Ok((chunks, gpu_bytes))
    }

    fn map_pack_chunks(device: &MetalDevice, pack: &Arc<LoopyPack>) -> Result<(Vec<Chunk>, usize)> {
        let data_off = pack.data_offset();
        let spans: Vec<(usize, usize)> = pack
            .entries()
            .iter()
            .filter(|e| !is_ignored_tensor(&e.name))
            .map(|e| {
                let s = data_off + e.layout.base_offset();
                (s, s + e.layout.total_bytes())
            })
            .collect();
        let owner: Arc<dyn Any + Send + Sync> = pack.clone();
        Self::map_raw_ranges(device, pack.raw_bytes(), owner, spans, "ink2_pack")
    }

    fn map_chunks(device: &MetalDevice, gguf: &Arc<GgufFile>) -> Result<(Vec<Chunk>, usize)> {
        let data_off = gguf.data_offset();
        let spans: Vec<(usize, usize)> = gguf
            .tensors()
            .iter()
            .filter(|t| !is_ignored_tensor(&t.name) && t.ggml_type != GgmlType::F8_E4M3)
            .map(|t| {
                let s = data_off + t.byte_offset as usize;
                (s, s + t.byte_size)
            })
            .collect();
        let owner: Arc<dyn Any + Send + Sync> = gguf.clone();
        Self::map_raw_ranges(device, gguf.raw_bytes(), owner, spans, "ink2_weights")
    }

    pub fn is_packed(&self) -> bool {
        self.pack.is_some()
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

    pub fn gguf(&self) -> &Arc<GgufFile> {
        &self.gguf
    }

    pub fn config(&self) -> &Inkling2Config {
        &self.config
    }

    pub fn schedule(&self) -> &[Inkling2Visit] {
        &self.schedule
    }

    pub fn param_stats(&self) -> &ParamStats {
        &self.param_stats
    }

    pub fn gpu_bytes(&self) -> usize {
        self.gpu_bytes
    }

    pub fn active_bytes_per_token(&self) -> usize {
        self.param_stats.active_bytes_per_token
    }

    pub fn buffer_count(&self) -> usize {
        self.chunks.len() + self.extra_buffers.len()
    }
}

struct Loader<'a> {
    device: &'a MetalDevice,
    gguf: &'a Arc<GgufFile>,
    pack: Option<&'a Arc<LoopyPack>>,
    chunks: &'a [Chunk],
    config: &'a Inkling2Config,
    extra_buffers: &'a mut Vec<Arc<MetalBuffer>>,
    extra_bytes: usize,
}

impl Loader<'_> {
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
                reason: "tensor is not inside a GPU weight chunk".into(),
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
            if let Some(pack) = self.pack {
                if let Some(entry) = pack.entry(name) {
                    if let PackedLayout::Raw {
                        ggml_type: GgmlType::F32,
                        offset,
                        byte_size,
                        ..
                    } = entry.layout
                    {
                        return self.view_range(pack.data_offset() + offset, byte_size, name);
                    }
                }
            } else {
                return self.view_of(info);
            }
        }
        let vals = self.gguf.dequantize_tensor(name)?;
        self.alloc_f32(name, &vals)
    }

    fn scale_view_2d(&mut self, base: &str, rows: usize) -> Result<Ink2ScaleView> {
        let scale_name = format!("{base}.scale");
        let Some(info) = self.gguf.tensor(&scale_name) else {
            return Ok(Ink2ScaleView::none());
        };
        let n = info.n_elements();
        let mode = if n == 1 {
            ScaleMode::PerTensor
        } else if n == rows {
            ScaleMode::PerRow
        } else {
            return Err(EngineError::TensorError {
                name: scale_name,
                reason: format!("expected [1] or [{rows}], got {:?}", info.dims),
            });
        };
        let view = self.f32_view(&scale_name, n)?;
        Ok(Ink2ScaleView { view: Some(view), mode })
    }

    fn mat(&mut self, base: &str, cols: usize, rows: usize) -> Result<Inkling2Mat> {
        let name = format!("{base}.weight");
        let (view, ty, transposed) = if let Some(pack) = self.pack {
            let entry = pack.entry(&name).ok_or_else(|| EngineError::TensorError {
                name: name.clone(),
                reason: "missing tensor in .loopy-pack".into(),
            })?;
            let data_off = pack.data_offset();
            match entry.layout {
                PackedLayout::Inkling2Bf16Mat {
                    n_rows,
                    n_cols,
                    transposed,
                    offset,
                    byte_size,
                } => {
                    if n_rows != rows || n_cols != cols {
                        return Err(EngineError::TensorError {
                            name,
                            reason: format!(
                                "pack shape mismatch: expected [{cols}, {rows}], got [{n_cols}, {n_rows}]"
                            ),
                        });
                    }
                    (self.view_range(data_off + offset, byte_size, &name)?, QuantType::BF16, transposed)
                }
                PackedLayout::Raw {
                    ggml_type,
                    dims,
                    offset,
                    byte_size,
                    ..
                } => {
                    let n_el = dims[0] as usize * dims[1].max(1) as usize;
                    if dims[0] as usize != cols || n_el != cols * rows {
                        return Err(EngineError::TensorError {
                            name,
                            reason: format!("expected [{cols}, {rows}], got {dims:?}"),
                        });
                    }
                    if ggml_type == GgmlType::F8_E4M3 {
                        let vals = self.gguf.dequantize_tensor(&name)?;
                        (self.alloc_f32(&name, &vals)?, QuantType::F32, false)
                    } else {
                        (
                            self.view_range(data_off + offset, byte_size, &name)?,
                            Self::quant_ty(&name, ggml_type)?,
                            false,
                        )
                    }
                }
                _ => {
                    return Err(EngineError::TensorError {
                        name,
                        reason: "unexpected packed layout for Inkling 2 matrix".into(),
                    });
                }
            }
        } else {
            let info = self.info(&name)?.clone();
            if info.dims[0] as usize != cols || info.n_elements() != cols * rows {
                return Err(EngineError::TensorError {
                    name,
                    reason: format!("expected [{cols}, {rows}], got {:?}", info.dims),
                });
            }
            if info.ggml_type == GgmlType::F8_E4M3 {
                let vals = self.gguf.dequantize_tensor(&name)?;
                (self.alloc_f32(&name, &vals)?, QuantType::F32, false)
            } else {
                let ty = Self::quant_ty(&name, info.ggml_type)?;
                (self.view_of(&info)?, ty, false)
            }
        };
        let scale = self.scale_view_2d(base, rows)?;
        Ok(Inkling2Mat {
            view,
            ty,
            rows: rows as u32,
            cols: cols as u32,
            scale,
            transposed,
        })
    }

    fn raw_or_pack_view(&self, name: &str) -> Result<(BufferView, QuantType)> {
        if let Some(pack) = self.pack {
            let entry = pack.entry(name).ok_or_else(|| EngineError::TensorError {
                name: name.to_string(),
                reason: "missing tensor in .loopy-pack".into(),
            })?;
            let PackedLayout::Raw {
                ggml_type,
                offset,
                byte_size,
                ..
            } = entry.layout
            else {
                return Err(EngineError::TensorError {
                    name: name.to_string(),
                    reason: "expected Raw layout in .loopy-pack".into(),
                });
            };
            Ok((
                self.view_range(pack.data_offset() + offset, byte_size, name)?,
                Self::quant_ty(name, ggml_type)?,
            ))
        } else {
            let info = self.info(name)?;
            Ok((self.view_of(info)?, Self::quant_ty(name, info.ggml_type)?))
        }
    }

    fn expert_scale_view(&mut self, base: &str, rows: usize, n_exp: usize) -> Result<Ink2ScaleView> {
        let scale_name = format!("{base}.scale");
        let Some(s) = self.gguf.tensor(&scale_name).cloned() else {
            return Ok(Ink2ScaleView::none());
        };
        let n = s.n_elements();
        let mode = if n == 1 {
            ScaleMode::PerTensor
        } else if s.dims[0] as usize == rows && s.dims[1] as usize == n_exp {
            ScaleMode::PerRowExpert
        } else if n == n_exp {
            // `ink2_exp_scale_val` mode 2 indexes `s[exp_id]`; `ScaleMode::PerRow` carries discriminant 2.
            ScaleMode::PerRow
        } else {
            return Err(EngineError::TensorError {
                name: scale_name,
                reason: format!("expected [1], [{n_exp}], or [{rows}, {n_exp}], got {:?}", s.dims),
            });
        };
        let view = self.f32_view(&scale_name, n)?;
        Ok(Ink2ScaleView { view: Some(view), mode })
    }

    fn expert_gate_up(&mut self, il: usize, d: usize, ff: usize, n_exp: usize) -> Result<Inkling2ExpertMat> {
        let base = format!("blk.{il}.ffn_gate_up_exps");
        let raw_name = format!("{base}.weight");
        let info = self.info(&raw_name)?;
        if info.dims[0] as usize != d || info.dims[1] as usize != 2 * ff || info.dims[2] as usize != n_exp {
            return Err(EngineError::TensorError {
                name: raw_name,
                reason: format!("expected [{d}, {}, {n_exp}], got {:?}", 2 * ff, info.dims),
            });
        }
        let packed_entry = self.pack.and_then(|pack| {
            let pname = format!("blk.{il}.moe_gu_packed");
            pack.entry(&pname).map(|e| (pack.data_offset(), pname, e.layout.clone()))
        });
        let (view, ty, packed, expert_stride, d_plane_stride) = match packed_entry {
            Some((data_off, pname, layout)) => {
                let PackedLayout::Inkling2MoeGateUpPair {
                    ggml_type,
                    n_experts,
                    hidden_size,
                    moe_ff,
                    d_plane_stride,
                    expert_stride,
                    base_offset,
                    ..
                } = layout
                else {
                    return Err(EngineError::TensorError {
                        name: pname,
                        reason: "unexpected layout for moe_gu_packed".into(),
                    });
                };
                if n_experts != n_exp || hidden_size != d || moe_ff != ff {
                    return Err(EngineError::TensorError {
                        name: pname,
                        reason: "moe_gu_packed shape mismatch".into(),
                    });
                }
                let view = self.view_range(data_off + base_offset, n_experts * expert_stride, &pname)?;
                (view, Self::quant_ty(&pname, ggml_type)?, true, expert_stride as u32, d_plane_stride as u32)
            }
            None => {
                let (view, ty) = self.raw_or_pack_view(&raw_name)?;
                (view, ty, false, 0, 0)
            }
        };
        let scale = self.expert_scale_view(&base, 2 * ff, n_exp)?;
        Ok(Inkling2ExpertMat {
            view,
            ty,
            packed,
            expert_stride,
            d_plane_stride,
            scale,
        })
    }

    fn expert_down(&mut self, il: usize, d: usize, ff: usize, n_exp: usize) -> Result<Inkling2ExpertMat> {
        let base = format!("blk.{il}.ffn_down_exps");
        let raw_name = format!("{base}.weight");
        let info = self.info(&raw_name)?;
        if info.dims[0] as usize != ff || info.dims[1] as usize != d || info.dims[2] as usize != n_exp {
            return Err(EngineError::TensorError {
                name: raw_name,
                reason: format!("expected [{ff}, {d}, {n_exp}], got {:?}", info.dims),
            });
        }
        let packed_entry = self.pack.and_then(|pack| {
            let pname = format!("blk.{il}.moe_down_packed");
            pack.entry(&pname).map(|e| (pack.data_offset(), pname, e.layout.clone()))
        });
        let (view, ty, packed, expert_stride, d_plane_stride) = match packed_entry {
            Some((data_off, pname, layout)) => match layout {
                PackedLayout::Inkling2MoeDownNvfp4 {
                    n_experts,
                    hidden_size,
                    moe_ff,
                    d_plane_stride,
                    expert_stride,
                    base_offset,
                    ..
                } => {
                    if n_experts != n_exp || hidden_size != d || moe_ff != ff {
                        return Err(EngineError::TensorError {
                            name: pname,
                            reason: "moe_down_packed shape mismatch".into(),
                        });
                    }
                    let view = self.view_range(data_off + base_offset, n_experts * expert_stride, &pname)?;
                    (view, QuantType::NVFP4, true, expert_stride as u32, d_plane_stride as u32)
                }
                PackedLayout::Inkling2MoeDownIq4Nl {
                    n_experts,
                    hidden_size,
                    moe_ff,
                    d_plane_stride,
                    expert_stride,
                    base_offset,
                    ..
                } => {
                    if n_experts != n_exp || hidden_size != d || moe_ff != ff {
                        return Err(EngineError::TensorError {
                            name: pname,
                            reason: "moe_down_packed shape mismatch".into(),
                        });
                    }
                    let view = self.view_range(data_off + base_offset, n_experts * expert_stride, &pname)?;
                    (view, QuantType::IQ4NL, true, expert_stride as u32, d_plane_stride as u32)
                }
                _ => {
                    return Err(EngineError::TensorError {
                        name: pname,
                        reason: "unexpected layout for moe_down_packed".into(),
                    });
                }
            },
            None => {
                let (view, ty) = self.raw_or_pack_view(&raw_name)?;
                (view, ty, false, 0, 0)
            }
        };
        let scale = self.expert_scale_view(&base, d, n_exp)?;
        Ok(Inkling2ExpertMat {
            view,
            ty,
            packed,
            expert_stride,
            d_plane_stride,
            scale,
        })
    }

    fn layer(&mut self, il: usize) -> Result<Inkling2LayerWeights> {
        let cfg = self.config;
        let p = |s: &str| format!("blk.{il}.{s}");
        let is_swa = cfg.layer_is_swa[il];
        let d = cfg.hidden_size;
        let hd = cfg.head_dim;
        let nh = cfg.n_heads;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let nc = cfg.conv_kernel;
        let rd = cfg.rel_dim;
        let rel_extent = cfg.layer_rel_extent(il);
        let n_exp = cfg.n_experts;
        let ff = cfg.expert_ff_dim;

        let (attn_norm, qkv_inp_norm_packed, k_conv_proj, v_conv_proj) = if is_swa {
            (Some(self.f32_view(&p("attn_norm.weight"), d)?), None, None, None)
        } else {
            let mut cat = Vec::with_capacity(3 * d);
            for nm in ["attn_q_inp_norm.weight", "attn_k_inp_norm.weight", "attn_v_inp_norm.weight"] {
                let v = self.gguf.dequantize_tensor(&p(nm))?;
                if v.len() != d {
                    return Err(EngineError::TensorError {
                        name: p(nm),
                        reason: format!("expected {d} elements, got {}", v.len()),
                    });
                }
                cat.extend_from_slice(&v);
            }
            let norm_view = self.alloc_f32(&p("qkv_inp_norm"), &cat)?;
            (
                None,
                Some(norm_view),
                Some(self.mat(&p("attn_k_conv_proj"), d, cfg.conv_proj_dim())?),
                Some(self.mat(&p("attn_v_conv_proj"), d, cfg.conv_proj_dim())?),
            )
        };

        let n_res = cfg.attn_res_queries(il);
        let attn_res_query = if n_res > 0 {
            Some(self.f32_view(&p("attn_res_query.weight"), n_res * d)?)
        } else {
            None
        };
        let exp_b_name = p("exp_probs_b.bias");
        let exp_probs_b = if self.gguf.tensor(&exp_b_name).is_some() {
            Some(self.f32_view(&exp_b_name, n_exp)?)
        } else {
            None
        };

        let router = self.mat(&p("ffn_gate_inp"), d, n_exp)?;
        if router.transposed
            || router.scale.mode != ScaleMode::None
            || !matches!(router.ty, QuantType::F32 | QuantType::BF16)
        {
            return Err(EngineError::TensorError {
                name: p("ffn_gate_inp.weight"),
                reason: format!("router requires untransposed F32/BF16 with no .scale (got {:?})", router.ty),
            });
        }

        let wq = self.mat(&p("attn_q"), d, q_dim)?;
        let wk = self.mat(&p("attn_k"), d, kv_dim)?;
        let wv = self.mat(&p("attn_v"), d, kv_dim)?;
        let wo = self.mat(&p("attn_output"), q_dim, d)?;
        let w_gate = self.mat(&p("attn_gate"), d, q_dim)?;
        let sink_proj = self.mat(&p("attn_sink_proj"), d, nh)?;
        let rel = self.mat(&p("attn_rel"), d, cfg.rel_proj_dim())?;
        for (nm, m) in [
            ("attn_q", &wq),
            ("attn_k", &wk),
            ("attn_v", &wv),
            ("attn_output", &wo),
            ("attn_gate", &w_gate),
            ("attn_sink_proj", &sink_proj),
            ("attn_rel", &rel),
        ] {
            if m.transposed {
                return Err(EngineError::TensorError {
                    name: p(nm),
                    reason: "projection matrix cannot be transposed".into(),
                });
            }
        }

        Ok(Inkling2LayerWeights {
            is_swa,
            rel_extent: rel_extent as u32,
            wq,
            wk,
            wv,
            wo,
            w_gate,
            sink_proj,
            rel,
            q_clip: self.f32_view(&p("attn_q_clip.weight"), nh * hd)?,
            rel_clip: self.f32_view(&p("attn_rel_clip.weight"), nh * rd)?,
            rel_bias: self.f32_view(&p("attn_rel_bias.weight"), rel_extent * rd)?,
            k_conv: self.f32_view(&p("attn_k_conv.weight"), kv_dim * nc)?,
            v_conv: self.f32_view(&p("attn_v_conv.weight"), kv_dim * nc)?,
            attn_post_conv: self.f32_view(&p("attn_post_conv.weight"), d * nc)?,
            ffn_post_conv: self.f32_view(&p("ffn_post_conv.weight"), d * nc)?,
            attn_norm,
            qkv_inp_norm_packed,
            k_conv_proj,
            v_conv_proj,
            attn_res_query,
            ffn_res_query: self.f32_view(&p("ffn_res_query.weight"), d)?,
            ffn_norm: self.f32_view(&p("ffn_norm.weight"), d)?,
            router,
            exp_probs_b,
            gate_up: self.expert_gate_up(il, d, ff, n_exp)?,
            down: self.expert_down(il, d, ff, n_exp)?,
        })
    }

    fn ctrl_mat(&mut self, name: &str, cols: usize, rows: usize, allow_transposed: bool) -> Result<Inkling2Mat> {
        let m = self.mat(name, cols, rows)?;
        if (!allow_transposed && m.transposed)
            || m.scale.mode != ScaleMode::None
            || !matches!(m.ty, QuantType::F32 | QuantType::BF16)
        {
            return Err(EngineError::TensorError {
                name: format!("{name}.weight"),
                reason: format!("invalid loop controller matrix layout {:?}", m.ty),
            });
        }
        Ok(m)
    }

    fn loop_layer(&mut self, il: usize) -> Result<Inkling2LoopWeights> {
        let d = self.config.hidden_size;
        let rank = self.config.loop_gate_rank;
        let p = |s: &str| format!("blk.{il}.{s}");
        let msg_query = self.f32_view(&p("loop_msg_query.weight"), INKLING2_CTRL_COUNT * d)?;
        let mut ctrl_down = Vec::with_capacity(INKLING2_CTRL_COUNT);
        let mut ctrl_gain = Vec::with_capacity(INKLING2_CTRL_COUNT);
        let mut ctrl_forget = Vec::with_capacity(INKLING2_CTRL_COUNT);
        for c in INKLING2_CTRL_NAMES {
            ctrl_down.push(self.ctrl_mat(&p(&format!("loop_{c}_ctrl_down")), 2 * d, rank, false)?);
            ctrl_gain.push(self.ctrl_mat(&p(&format!("loop_{c}_ctrl_gain")), rank, d, true)?);
            ctrl_forget.push(self.ctrl_mat(&p(&format!("loop_{c}_ctrl_forget")), rank, d, true)?);
        }
        Ok(Inkling2LoopWeights {
            msg_query,
            ctrl_down: ctrl_down.try_into().unwrap(),
            ctrl_gain: ctrl_gain.try_into().unwrap(),
            ctrl_forget: ctrl_forget.try_into().unwrap(),
        })
    }
}
