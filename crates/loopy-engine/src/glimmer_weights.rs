//! Muse Glimmer 1.5 target and DFlash-2 drafter weights on Metal: zero-copy multi-span mmap views.
//!
//! Splits the GGUF mmap into page-aligned chunks that fit below `device.max_buffer_length()`
//! (e.g. 8 GiB on virtualized Apple Silicon / M6) and falls back cleanly when `MTLResidencySet`
//! is unavailable. Supports all quant types handled by `Qwen4Quant`, `Inkling2Quant`, and
//! `LoopyKernels`.

use std::any::Any;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use loopy_core::{DFlash2Config, GlimmerConfig, ParamStats};
use loopy_gguf::{
    dequantize_row, dequantize_tensor_to_f32, GgmlType, GgufFile, LoopyPack, PackedLayout,
    TensorInfo,
};
use loopy_metal::inkling2_quant::{Ink2Mat, Ink2ScaleView};
use loopy_metal::qwen4_quant::{Q4Mat, Q4Weight, Qwen4QuantKernels};
use loopy_metal::{
    align_down, align_up, BufferView, MetalBuffer, MetalDevice, PipelineCache, QuantType,
    ResidencySet,
};
use memmap2::Mmap;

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
    /// `true` when backed by 4-row interleaved `PackedLayout::Q4qIlv4` (`FC_ILV`).
    pub ilv: bool,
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
            ilv: self.ilv,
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

/// Shared 1-bit sign coarse LM head buffers (`output.weight` sign bits + per-row L1 mean).
#[derive(Clone, Debug)]
pub struct Head1bWeights {
    pub w_bits: BufferView,
    pub rnorm: BufferView,
    pub n_tg: u32,
    pub k_tg: u32,
    pub bytes: usize,
}

pub struct GlimmerWeights {
    gguf: Arc<GgufFile>,
    _pack: Option<Arc<LoopyPack>>,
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
    pub output_1b: Option<Head1bWeights>,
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
    skip_names: &[&str],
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
        .filter(|t| t.byte_size > 0 && !skip_names.contains(&t.name.as_str()))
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

fn resolve_glimmer_pack(gguf: &GgufFile) -> Option<Arc<LoopyPack>> {
    if std::env::var("LOOPY_NO_PACK")
        .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "TRUE"))
    {
        return None;
    }
    let pack_path: PathBuf = match std::env::var_os("LOOPY_PACK_PATH").filter(|s| !s.is_empty()) {
        Some(path) => PathBuf::from(path),
        None => LoopyPack::default_cache_path(gguf).ok()?,
    };
    let expected_fp = LoopyPack::fingerprint_gguf(gguf);
    if pack_path.exists() {
        if let Ok(pack) = LoopyPack::open(&pack_path) {
            if pack.source_fingerprint() == expected_fp {
                return Some(Arc::new(pack));
            }
        }
    }
    if std::env::var("LOOPY_PACK_AUTO_BUILD").is_ok_and(|v| v.trim() == "1") {
        if LoopyPack::build_to_path(gguf, &pack_path).is_ok() {
            if let Ok(pack) = LoopyPack::open(&pack_path) {
                return Some(Arc::new(pack));
            }
        }
    }
    None
}

fn map_pack_chunks(
    device: &MetalDevice,
    pack: &Arc<LoopyPack>,
    skip_names: &[&str],
    label_prefix: &str,
) -> Result<(Vec<Chunk>, usize)> {
    let raw = pack.data_slice();
    let page = device.page_size().max(16384);
    let max_len = align_down(
        device.max_buffer_length().min(device.max_weight_buffer(MAX_CHUNK)),
        page,
    )
    .saturating_sub(page);

    let mut spans: Vec<(usize, usize)> = pack
        .entries()
        .iter()
        .filter(|e| !skip_names.contains(&e.name.as_str()))
        .filter_map(|e| {
            let sz = e.layout.total_bytes();
            (sz > 0).then(|| {
                let s = e.layout.base_offset();
                (s, s + sz)
            })
        })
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

    let owner: Arc<dyn Any + Send + Sync> = pack.clone();
    let base_aligned = (raw.as_ptr() as usize).is_multiple_of(page);
    let mut chunks = Vec::with_capacity(ranges.len());
    for (i, (s, e)) in ranges.into_iter().enumerate() {
        if base_aligned {
            let start = align_down(s, page);
            let end = align_up(e, page).min(align_up(raw.len(), page));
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

fn make_residency(
    device: &MetalDevice,
    chunks: &[Chunk],
    gpu_bytes: usize,
    label: &str,
) -> Option<ResidencySet> {
    let env = std::env::var("LOOPY_GLIMMER_RESIDENCY").ok();
    match env.as_deref().map(str::trim) {
        Some("0" | "false" | "off") => return None,
        Some("1" | "true" | "on") => {}
        _ => {
            // Avoid pinning past ~96% of the device's recommended working set (allows headless 16 GB
            // Macs with 14 GiB working set to keep 12.6 GiB resident without paging).
            let ws = device.recommended_max_working_set_size();
            if ws > 0 && gpu_bytes.saturating_mul(100) > ws.saturating_mul(96) {
                return None;
            }
        }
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

const HEAD1B_MAGIC: [u8; 4] = *b"H1B2";
const HEAD1B_HDR: usize = 64;

fn build_or_load_head_1b(
    device: &MetalDevice,
    gguf: &GgufFile,
    output: &GlimmerMat,
    extra: &mut Vec<Arc<MetalBuffer>>,
) -> Result<Option<Head1bWeights>> {
    let env = std::env::var("LOOPY_GLIMMER_HEAD_2STAGE").ok();
    let force_on = matches!(env.as_deref().map(str::trim), Some("1" | "true" | "on"));
    let force_off = matches!(env.as_deref().map(str::trim), Some("0" | "false" | "off"));
    let vocab = output.rows as usize;
    let cols = output.cols as usize;
    if force_off
        || !cols.is_multiple_of(256)
        || !Qwen4QuantKernels::supports(output.ty)
        || (!force_on && vocab < 4096)
    {
        return Ok(None);
    }

    let n_steps = cols / 64;
    let vocab_pad = align_up(vocab, 128);
    let rnorm_bytes = align_up(vocab * 4, 64);
    let bits_u32_len = n_steps * vocab_pad * 2;
    let bits_bytes = align_up(bits_u32_len * 4, 64);
    let total_file_bytes = HEAD1B_HDR + rnorm_bytes + bits_bytes;
    let n_tg = (vocab.div_ceil(256) as u32).clamp(1, 128);
    let k_tg = 8u32;

    // Try zero-copy mmap cache when backed by a real GGUF on disk.
    let cache_path: Option<PathBuf> = LoopyPack::default_cache_path(gguf)
        .ok()
        .map(|p| p.with_extension("head1b"));
    let fp = LoopyPack::fingerprint_gguf(gguf);

    if let Some(ref path) = cache_path {
        if path.exists() {
            if let Ok(file) = File::open(path) {
                if let Ok(mmap) = unsafe { Mmap::map(&file) } {
                    let ok = mmap.len() == total_file_bytes
                        && mmap[0..4] == HEAD1B_MAGIC
                        && mmap[4..20] == fp
                        && u32::from_le_bytes(mmap[36..40].try_into().unwrap()) as usize == vocab
                        && u32::from_le_bytes(mmap[40..44].try_into().unwrap()) as usize == cols;
                    if ok {
                        let page = device.page_size().max(16384);
                        if (mmap.as_ptr() as usize).is_multiple_of(page) {
                            let arc_map = Arc::new(mmap);
                            let owner: Arc<dyn Any + Send + Sync> = arc_map.clone();
                            let len_aligned = align_up(arc_map.len(), page);
                            // Safety: read-only file mmap kept alive by `owner`.
                            let buf = unsafe {
                                device.wrap_bytes_nocopy_raw(
                                    arc_map.as_ptr(),
                                    len_aligned,
                                    Some(owner),
                                    Some("glm_head_1b_mmap"),
                                )?
                            };
                            extra.push(buf.clone());
                            return Ok(Some(Head1bWeights {
                                rnorm: BufferView {
                                    buffer: buf.clone(),
                                    offset: HEAD1B_HDR,
                                    len: vocab * 4,
                                },
                                w_bits: BufferView {
                                    buffer: buf,
                                    offset: HEAD1B_HDR + rnorm_bytes,
                                    len: bits_u32_len * 4,
                                },
                                n_tg,
                                k_tg,
                                bytes: rnorm_bytes + bits_bytes,
                            }));
                        }
                    }
                }
            }
        }
    }

    // Parallel CPU pack: dequantize output.weight rows into 1-bit sign words + L1 mean magnitude,
    // then transpose to coalesced block-major layout [g = 0..cols/64][row = 0..vocab_pad] (uint2).
    let mut rnorm = vec![0.0f32; vocab];
    let words_per_row = cols / 32;
    let mut row_bits = vec![0u32; vocab * words_per_row];
    let row_bytes = output.ggml_type.row_byte_size(cols as u64)?;
    let raw_slice = &gguf.gguf_data_slice()[output.byte_offset..output.byte_offset + vocab * row_bytes];
    let ggml_ty = output.ggml_type;
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 16);
    let rows_per_t = vocab.div_ceil(n_threads);
    let inv_cols = 1.0f32 / (cols as f32);

    std::thread::scope(|s| -> Result<()> {
        let mut handles = Vec::with_capacity(n_threads);
        let mut rn_rest = rnorm.as_mut_slice();
        let mut wb_rest = row_bits.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < vocab {
            let cnt = (vocab - r0).min(rows_per_t);
            let (rn_chunk, rn_next) = rn_rest.split_at_mut(cnt);
            let (wb_chunk, wb_next) = wb_rest.split_at_mut(cnt * words_per_row);
            rn_rest = rn_next;
            wb_rest = wb_next;
            let src_chunk = &raw_slice[r0 * row_bytes..(r0 + cnt) * row_bytes];
            handles.push(s.spawn(move || -> Result<()> {
                let mut tmp = vec![0.0f32; cols];
                for r in 0..cnt {
                    dequantize_row(ggml_ty, &src_chunk[r * row_bytes..(r + 1) * row_bytes], &mut tmp)?;
                    let mut abs_sum = 0.0f32;
                    let dst_w = &mut wb_chunk[r * words_per_row..(r + 1) * words_per_row];
                    for w in 0..words_per_row {
                        let base = w * 32;
                        let mut bits = 0u32;
                        for b in 0..32 {
                            let v = tmp[base + b];
                            abs_sum += v.abs();
                            if v >= 0.0 {
                                bits |= 1u32 << b;
                            }
                        }
                        dst_w[w] = bits;
                    }
                    rn_chunk[r] = abs_sum * inv_cols;
                }
                Ok(())
            }));
            r0 += cnt;
        }
        for h in handles {
            h.join().map_err(|_| EngineError::Unsupported("head1b thread panicked".into()))??;
        }
        Ok(())
    })?;

    // Transpose [row][g*2 + 0..2] -> [g][row * 2 + 0..2] with vocab_pad row stride.
    let mut w_bits = vec![0u32; bits_u32_len];
    let steps_per_t = n_steps.div_ceil(n_threads);
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        let mut dst_rest = w_bits.as_mut_slice();
        let rb_ref = row_bits.as_slice();
        let mut g0 = 0usize;
        while g0 < n_steps {
            let cnt = (n_steps - g0).min(steps_per_t);
            let (dst_chunk, dst_next) = dst_rest.split_at_mut(cnt * vocab_pad * 2);
            dst_rest = dst_next;
            handles.push(s.spawn(move || {
                for lg in 0..cnt {
                    let g = g0 + lg;
                    let dst_g = &mut dst_chunk[lg * vocab_pad * 2..(lg + 1) * vocab_pad * 2];
                    for r in 0..vocab {
                        let src_off = r * words_per_row + g * 2;
                        dst_g[r * 2] = rb_ref[src_off];
                        dst_g[r * 2 + 1] = rb_ref[src_off + 1];
                    }
                }
            }));
            g0 += cnt;
        }
        for h in handles {
            let _ = h.join();
        }
    });
    drop(row_bits);

    // Persist sidecar cache for instant zero-copy mmap on subsequent runs.
    if let Some(ref path) = cache_path {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let tmp_path = path.with_extension("head1b.tmp");
        if let Ok(mut f) = File::create(&tmp_path) {
            let mut hdr = [0u8; HEAD1B_HDR];
            hdr[0..4].copy_from_slice(&HEAD1B_MAGIC);
            hdr[4..20].copy_from_slice(&fp);
            hdr[36..40].copy_from_slice(&(vocab as u32).to_le_bytes());
            hdr[40..44].copy_from_slice(&(cols as u32).to_le_bytes());
            let rn_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(rnorm.as_ptr() as *const u8, rnorm.len() * 4)
            };
            let wb_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(w_bits.as_ptr() as *const u8, w_bits.len() * 4)
            };
            let pad_rn = vec![0u8; rnorm_bytes - rn_bytes.len()];
            let pad_wb = vec![0u8; bits_bytes - wb_bytes.len()];
            if f.write_all(&hdr).is_ok()
                && f.write_all(rn_bytes).is_ok()
                && f.write_all(&pad_rn).is_ok()
                && f.write_all(wb_bytes).is_ok()
                && f.write_all(&pad_wb).is_ok()
                && f.sync_all().is_ok()
            {
                let _ = fs::rename(&tmp_path, path);
            } else {
                let _ = fs::remove_file(&tmp_path);
            }
        }
    }

    let rn_buf = device.alloc_shared_init(&rnorm, Some("glm_head_1b_rnorm"))?;
    let wb_buf = device.alloc_shared_init(&w_bits, Some("glm_head_1b_bits"))?;
    let bytes = rn_buf.len() + wb_buf.len();
    extra.push(rn_buf.clone());
    extra.push(wb_buf.clone());
    Ok(Some(Head1bWeights {
        rnorm: BufferView { buffer: rn_buf, offset: 0, len: vocab * 4 },
        w_bits: BufferView { buffer: wb_buf, offset: 0, len: bits_u32_len * 4 },
        n_tg,
        k_tg,
        bytes,
    }))
}

struct ChunkLookup<'a> {
    device: &'a MetalDevice,
    gguf: &'a GgufFile,
    pack: Option<&'a LoopyPack>,
    chunks: &'a [Chunk],
    extra: Vec<Arc<MetalBuffer>>,
}

impl<'a> ChunkLookup<'a> {
    fn view_range(&self, name: &str, start: usize, byte_size: usize) -> Result<BufferView> {
        let end = start + byte_size;
        for c in self.chunks {
            if start >= c.start && end <= c.end {
                return Ok(BufferView {
                    buffer: c.buffer.clone(),
                    offset: start - c.start,
                    len: byte_size,
                });
            }
        }
        Err(EngineError::TensorError {
            name: name.to_string(),
            reason: format!("offset {start:#x}..{end:#x} outside mapped Metal chunks"),
        })
    }

    fn view_for(&self, info: &TensorInfo) -> Result<BufferView> {
        if let Some(pack) = self.pack {
            if let Some(entry) = pack.entry(&info.name) {
                if let PackedLayout::Raw { offset, byte_size, .. } = entry.layout {
                    return self.view_range(&info.name, offset, byte_size);
                }
            }
        }
        self.view_range(&info.name, info.byte_offset as usize, info.byte_size)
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
        if let Some(pack) = self.pack {
            if let Some(entry) = pack.entry(name) {
                match entry.layout {
                    PackedLayout::Q4qIlv4 { offset, byte_size, .. } => {
                        let view = self.view_range(name, offset, byte_size)?;
                        return Ok(GlimmerMat {
                            view,
                            ty,
                            ggml_type: info.ggml_type,
                            rows: rows as u32,
                            cols: cols as u32,
                            byte_offset: info.byte_offset as usize,
                            byte_size,
                            ilv: true,
                        });
                    }
                    PackedLayout::Raw { offset, byte_size, .. } => {
                        let view = self.view_range(name, offset, byte_size)?;
                        return Ok(GlimmerMat {
                            view,
                            ty,
                            ggml_type: info.ggml_type,
                            rows: rows as u32,
                            cols: cols as u32,
                            byte_offset: info.byte_offset as usize,
                            byte_size,
                            ilv: false,
                        });
                    }
                    _ => {}
                }
            }
        }
        let view = self.view_range(name, info.byte_offset as usize, info.byte_size)?;
        Ok(GlimmerMat {
            view,
            ty,
            ggml_type: info.ggml_type,
            rows: rows as u32,
            cols: cols as u32,
            byte_offset: info.byte_offset as usize,
            byte_size: info.byte_size,
            ilv: false,
        })
    }

    fn mat_cpu_only(&mut self, name: &str, cols: usize, rows: usize) -> Result<GlimmerMat> {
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
        let dummy = self.device.alloc_shared_zeroed(16, Some("glm_cpu_only_dummy"))?;
        self.extra.push(dummy.clone());
        Ok(GlimmerMat {
            view: BufferView { buffer: dummy, offset: 0, len: 16 },
            ty,
            ggml_type: info.ggml_type,
            rows: rows as u32,
            cols: cols as u32,
            byte_offset: info.byte_offset as usize,
            byte_size: info.byte_size,
            ilv: false,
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
        if gguf.is_split() {
            return Err(EngineError::Unsupported(
                "split GGUF files are not supported by Glimmer Metal weights".into(),
            ));
        }
        let config = GlimmerConfig::from_gguf(&gguf)?;
        let param_stats = config.estimate_params(&gguf);
        let has_separate_output = gguf.tensor("output.weight").is_some();
        let skip: &[&str] = if has_separate_output { &["token_embd.weight"] } else { &[] };
        let pack = resolve_glimmer_pack(&gguf);
        let (chunks, mut gpu_bytes) = if let Some(ref p) = pack {
            map_pack_chunks(&device, p, skip, "glimmer_pack")?
        } else {
            map_gguf_chunks(&device, &gguf, skip, "glimmer_weights")?
        };
        let residency = make_residency(&device, &chunks, gpu_bytes, "glimmer_weights");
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
            pack: pack.as_deref(),
            chunks: &chunks,
            extra: Vec::new(),
        };

        let token_embd = if has_separate_output {
            l.mat_cpu_only("token_embd.weight", d, vocab)?
        } else {
            l.mat("token_embd.weight", d, vocab)?
        };
        let output = if has_separate_output {
            l.mat("output.weight", d, vocab)?
        } else {
            token_embd.clone()
        };
        let output_1b = build_or_load_head_1b(&device, &gguf, &output, &mut l.extra)?;
        if let Some(ref h1b) = output_1b {
            gpu_bytes += h1b.bytes;
        }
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
            _pack: pack,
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
            output_1b,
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
        if gguf.is_split() {
            return Err(EngineError::Unsupported(
                "split GGUF files are not supported by DFlash2 Metal weights".into(),
            ));
        }
        let config = DFlash2Config::from_gguf(&gguf)?;
        let skip = ["selector_predecessor.weight", "selector_successor.weight"];
        let (chunks, gpu_bytes) = map_gguf_chunks(&device, &gguf, &skip, "glimmer_dflash2")?;
        let residency = make_residency(&device, &chunks, gpu_bytes, "glimmer_dflash2");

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
            pack: None,
            chunks: &chunks,
            extra: Vec::new(),
        };

        let fc = l.mat("fc.weight", config.fc_in(), d)?;
        let enc_norm = l.f32_vec("enc.output_norm.weight", d)?;
        let output_norm = l.f32_vec("output_norm.weight", d)?;
        let selector_hidden = l.mat("selector_hidden.weight", d, rank)?;
        let selector_prev = l.mat_cpu_only("selector_predecessor.weight", rank, vocab)?;
        let selector_next = l.mat_cpu_only("selector_successor.weight", rank, vocab)?;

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
