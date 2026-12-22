use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use loopy_core::{ParamStats, Qwen4Config};
use loopy_cuda::{
    evict_file_cache_outside, evict_uploaded_tensor_pages, is_file_backed_mmap,
    optimize_mmap_for_host_table, total_host_ram_bytes,
    pack_f32_to_f16_bytes, CudaBuffer, CudaBufferView, CudaDevice, CudaKernels, CudaPackedQ4View,
    CudaPackedQ6KView, CudaQuantType, CudaQwen4MoeWeightView, CudaStream, HostRegistration,
    CUDA_Q6K_BLOCK_SIZE, CUDA_Q6K_D_BYTES, CUDA_Q6K_QH_BYTES, CUDA_Q6K_QL_BYTES,
    CUDA_Q6K_SCALES_BYTES,
};
use loopy_gguf::{dequantize_row, GgmlType, GgufFile, TensorInfo};

use crate::cuda::weights::{CudaPackedQ4Parts, CudaPackedQ6KParts};
use crate::error::{EngineError, Result};

const REPACK_CHUNK_BYTES: usize = 32 * 1024 * 1024;

#[derive(Clone)]
pub struct CudaPackedQ8_0Parts {
    pub qs: CudaBufferView,
    pub scales: CudaBufferView,
    pub n_rows: usize,
    pub n_cols: usize,
    pub byte_size: usize,
}

#[derive(Clone)]
pub struct CudaPackedQ4KParts {
    pub qs: CudaBufferView,
    pub scales: CudaBufferView,
    pub dm: CudaBufferView,
    pub n_rows: usize,
    pub n_cols: usize,
    pub byte_size: usize,
}

#[allow(non_camel_case_types)]
#[derive(Clone)]
pub enum Qwen4MatrixWeight {
    Q8_0(CudaPackedQ8_0Parts),
    Q4_K(CudaPackedQ4KParts),
    Q6_K(CudaPackedQ6KParts),
    Q4_0(CudaPackedQ4Parts),
    BF16 {
        view: CudaBufferView,
        n_rows: usize,
        n_cols: usize,
        byte_size: usize,
    },
    F32 {
        view: CudaBufferView,
        n_rows: usize,
        n_cols: usize,
        byte_size: usize,
    },
    Raw {
        qtype: CudaQuantType,
        view: CudaBufferView,
        n_rows: usize,
        n_cols: usize,
        byte_size: usize,
    },
}

impl Qwen4MatrixWeight {
    pub fn n_rows(&self) -> usize {
        match self {
            Self::Q8_0(p) => p.n_rows,
            Self::Q4_K(p) => p.n_rows,
            Self::Q6_K(p) => p.n_rows,
            Self::Q4_0(p) => p.n_rows,
            Self::BF16 { n_rows, .. } | Self::F32 { n_rows, .. } | Self::Raw { n_rows, .. } => {
                *n_rows
            }
        }
    }

    pub fn n_cols(&self) -> usize {
        match self {
            Self::Q8_0(p) => p.n_cols,
            Self::Q4_K(p) => p.n_cols,
            Self::Q6_K(p) => p.n_cols,
            Self::Q4_0(p) => p.n_cols,
            Self::BF16 { n_cols, .. } | Self::F32 { n_cols, .. } | Self::Raw { n_cols, .. } => {
                *n_cols
            }
        }
    }

    pub fn byte_size(&self) -> usize {
        match self {
            Self::Q8_0(p) => p.byte_size,
            Self::Q4_K(p) => p.byte_size,
            Self::Q6_K(p) => p.byte_size,
            Self::Q4_0(p) => p.byte_size,
            Self::BF16 { byte_size, .. }
            | Self::F32 { byte_size, .. }
            | Self::Raw { byte_size, .. } => *byte_size,
        }
    }

    pub fn qtype(&self) -> CudaQuantType {
        match self {
            Self::Q8_0(_) => CudaQuantType::Q8_0,
            Self::Q4_K(_) => CudaQuantType::Q4_K,
            Self::Q6_K(_) => CudaQuantType::Q6_K,
            Self::Q4_0(_) => CudaQuantType::Q4_0,
            Self::BF16 { .. } => CudaQuantType::BF16,
            Self::F32 { .. } => CudaQuantType::F32,
            Self::Raw { qtype, .. } => *qtype,
        }
    }

    pub fn encode_gemm(
        &self,
        kernels: &CudaKernels,
        stream: &CudaStream,
        x: u64,
        n_tok: u32,
        out: u64,
    ) -> Result<()> {
        match self {
            Self::Q8_0(p) => kernels.q8_0_gemm_packed(
                stream,
                p.qs.dev_ptr(),
                p.scales.dev_ptr(),
                p.n_rows as u32,
                p.n_cols as u32,
                x,
                n_tok,
                out,
            )?,
            Self::Q4_K(p) => kernels.q4_k_gemm_packed(
                stream,
                p.qs.dev_ptr(),
                p.scales.dev_ptr(),
                p.dm.dev_ptr(),
                p.n_rows as u32,
                p.n_cols as u32,
                x,
                n_tok,
                out,
            )?,
            Self::Q6_K(p) => kernels.q6_k_gemm_packed(stream, p.as_view(), x, n_tok, out)?,
            Self::Q4_0(p) => {
                if n_tok == 1 {
                    kernels.gemv_q4(stream, p.as_view(), x, out)?;
                } else {
                    kernels.gemm_q4(
                        stream,
                        p.as_view(),
                        x,
                        n_tok,
                        p.n_rows as u32,
                        0,
                        0,
                        false,
                        out,
                        0,
                        0,
                    )?;
                }
            }
            Self::BF16 {
                view,
                n_rows,
                n_cols,
                ..
            } => kernels.bf16_gemm(
                stream,
                view.dev_ptr(),
                *n_rows as u32,
                *n_cols as u32,
                x,
                n_tok,
                out,
            )?,
            Self::F32 {
                view,
                n_rows,
                n_cols,
                ..
            } => kernels.f32_gemm(
                stream,
                view.dev_ptr(),
                *n_rows as u32,
                *n_cols as u32,
                x,
                n_tok,
                out,
            )?,
            Self::Raw {
                qtype,
                view,
                n_rows,
                n_cols,
                ..
            } => {
                if n_tok == 1 {
                    kernels.gemv_raw(
                        stream,
                        *qtype,
                        view.dev_ptr(),
                        *n_rows as u32,
                        *n_cols as u32,
                        x,
                        out,
                    )?;
                } else {
                    kernels.gemm_raw(
                        stream,
                        *qtype,
                        view.dev_ptr(),
                        *n_rows as u32,
                        *n_cols as u32,
                        x,
                        n_tok,
                        *n_rows as u32,
                        0,
                        0,
                        false,
                        out,
                        0,
                        0,
                    )?;
                }
            }
        }
        Ok(())
    }

    pub fn as_moe_view(&self) -> Result<CudaQwen4MoeWeightView> {
        match self {
            Self::Q4_K(p) => Ok(CudaQwen4MoeWeightView {
                qtype: CudaQuantType::Q4_K,
                p0: p.qs.dev_ptr(),
                p1: p.scales.dev_ptr(),
                p2: p.dm.dev_ptr(),
                p3: 0,
            }),
            Self::Q6_K(p) => Ok(CudaQwen4MoeWeightView {
                qtype: CudaQuantType::Q6_K,
                p0: p.ql.dev_ptr(),
                p1: p.qh.dev_ptr(),
                p2: p.scales.dev_ptr(),
                p3: p.d.dev_ptr(),
            }),
            Self::Q8_0(p) => Ok(CudaQwen4MoeWeightView {
                qtype: CudaQuantType::Q8_0,
                p0: p.qs.dev_ptr(),
                p1: p.scales.dev_ptr(),
                p2: 0,
                p3: 0,
            }),
            Self::Q4_0(p) => Ok(CudaQwen4MoeWeightView {
                qtype: CudaQuantType::Q4_0,
                p0: p.qs.dev_ptr(),
                p1: p.scales.dev_ptr(),
                p2: 0,
                p3: 0,
            }),
            other => Err(EngineError::Unsupported(format!(
                "Qwen4 routed MoE experts require Q4_K/Q6_K/Q8_0/Q4_0, got {:?}",
                other.qtype()
            ))),
        }
    }

    pub fn as_shexp_ptrs(&self) -> Option<(CudaQuantType, u64, u64)> {
        match self {
            Self::Q8_0(p) => Some((CudaQuantType::Q8_0, p.qs.dev_ptr(), p.scales.dev_ptr())),
            Self::Q4_0(p) => Some((CudaQuantType::Q4_0, p.qs.dev_ptr(), p.scales.dev_ptr())),
            _ => None,
        }
    }

    pub fn as_q4_view(&self) -> Option<CudaPackedQ4View<'_>> {
        match self {
            Self::Q4_0(p) => Some(p.as_view()),
            _ => None,
        }
    }

    pub fn as_q6k_view(&self) -> Option<CudaPackedQ6KView<'_>> {
        match self {
            Self::Q6_K(p) => Some(p.as_view()),
            _ => None,
        }
    }
}

#[derive(Clone)]
pub enum Qwen4HcDownProj {
    Merged(Qwen4MatrixWeight),
    Split {
        down: Qwen4MatrixWeight,
        inject: Option<Qwen4MatrixWeight>,
    },
}

#[derive(Clone)]
pub struct Qwen4HcWeights {
    pub norm: CudaBufferView,
    pub down_proj: Qwen4HcDownProj,
    pub up: Qwen4MatrixWeight,
}

#[derive(Clone)]
pub struct Qwen4PleWeights {
    pub ple_key: Qwen4MatrixWeight,
    pub ple_value: Qwen4MatrixWeight,
    pub ple_kv: Option<Qwen4MatrixWeight>,
    pub norm_key: CudaBufferView,
    pub norm_query: CudaBufferView,
    pub norm_conv: CudaBufferView,
    /// `[hc_dim, ple_conv_kernel]` stored in FP16 (`__half`).
    pub conv1d_f16: CudaBufferView,
}

#[derive(Clone)]
pub enum Qwen4GdnQkvGate {
    Merged(Qwen4MatrixWeight),
    Split {
        qkv: Qwen4MatrixWeight,
        gate: Qwen4MatrixWeight,
    },
}

#[derive(Clone)]
pub enum Qwen4GdnBetaAlpha {
    Merged(Qwen4MatrixWeight),
    Split {
        beta: Qwen4MatrixWeight,
        alpha: Qwen4MatrixWeight,
    },
}

#[derive(Clone)]
pub struct Qwen4GdnWeights {
    pub qkv_gate: Qwen4GdnQkvGate,
    pub beta_alpha: Qwen4GdnBetaAlpha,
    pub conv1d: CudaBufferView,
    pub dt_bias: CudaBufferView,
    pub ssm_a: CudaBufferView,
    pub ssm_norm: CudaBufferView,
    pub ssm_out: Qwen4MatrixWeight,
}

#[derive(Clone)]
pub struct Qwen4IndexerWeights {
    pub q_proj: Qwen4MatrixWeight,
    pub k_proj: Qwen4MatrixWeight,
    pub q_norm: CudaBufferView,
    pub k_norm: CudaBufferView,
}

#[derive(Clone)]
pub struct Qwen4QsaWeights {
    pub attn_qkv: Option<Qwen4MatrixWeight>,
    pub attn_q: Qwen4MatrixWeight,
    pub attn_k: Qwen4MatrixWeight,
    pub attn_v: Qwen4MatrixWeight,
    pub attn_q_norm: CudaBufferView,
    pub attn_k_norm: CudaBufferView,
    pub attn_output: Qwen4MatrixWeight,
    pub indexer: Option<Qwen4IndexerWeights>,
}

#[allow(clippy::large_enum_variant)]
#[derive(Clone)]
pub enum Qwen4AttentionWeights {
    Gdn(Qwen4GdnWeights),
    Qsa(Qwen4QsaWeights),
}

#[derive(Clone)]
pub struct Qwen4MoeWeights {
    pub router: Qwen4MatrixWeight,
    pub gate_exps: Qwen4MatrixWeight,
    pub up_exps: Qwen4MatrixWeight,
    pub down_exps: Qwen4MatrixWeight,
    pub shexp_gate_inp: CudaBufferView,
    pub shexp_gate: Qwen4MatrixWeight,
    pub shexp_up: Qwen4MatrixWeight,
    pub shexp_down: Qwen4MatrixWeight,
}

#[derive(Clone)]
pub struct Qwen4LayerWeights {
    pub layer_idx: usize,
    pub ple: Option<Qwen4PleWeights>,
    pub hc_attn: Qwen4HcWeights,
    pub attn: Qwen4AttentionWeights,
    pub hc_ffn: Qwen4HcWeights,
    pub moe: Qwen4MoeWeights,
}

#[derive(Clone)]
pub struct Qwen4MtpWeights {
    pub enorm: CudaBufferView,
    pub hnorm: CudaBufferView,
    pub eh_proj: Qwen4MatrixWeight,
    pub layer: Qwen4LayerWeights,
    pub hc_head: Qwen4HcWeights,
}

/// GPU-resident CUDA weights for Qwen4-35B-A3B (`qwen4exp`).
///
/// The giant `per_layer_token_embd.weight` table (13.11 GiB Q5_0) is intentionally kept
/// host-mmap'd via `gguf` and NEVER uploaded to VRAM.
/// Host-resident PLE table, page-locked and mapped so kernels gather rows zero-copy.
pub struct Qwen4PleGpu {
    _regs: Vec<HostRegistration>,
    /// Device alias of the first table byte.
    pub table_dev: u64,
    /// GGML type id of the table rows (F32, F16, Q5_0 or Q8_0).
    pub ggml_type: i32,
    pub row_bytes: u64,
    pub n_rows: u64,
    pub scale: f32,
    /// u64 hash params: `[ngram_size multipliers][n_heads offsets][n_heads vocab sizes]`.
    pub params: CudaBufferView,
}

pub struct Qwen4BitPlane4 {
    pub w_hi: CudaBufferView,
    pub r_norm: CudaBufferView,
}

#[inline]
pub fn lmh_exact_prune_enabled() -> bool {
    std::env::var("LOOPY_QWEN4_LMH_EXACT_PRUNE").map_or(true, |v| v.trim() != "0")
}

pub struct Qwen4Weights {
    device: CudaDevice,
    /// Declared before `gguf` so the pinned registration drops before the mmap goes away.
    ple_gpu: Option<Qwen4PleGpu>,
    gguf: Arc<GgufFile>,
    config: Qwen4Config,
    param_stats: ParamStats,
    owned_bufs: Vec<Arc<CudaBuffer>>,
    vram_bytes: u64,
    pub token_embd: Qwen4MatrixWeight,
    /// Raw GGUF fallback for `token_embd` when not `Q8_0` or `Q6_K`.
    pub token_embd_raw: Option<(CudaQuantType, CudaBufferView)>,
    pub output_weight: Option<Qwen4MatrixWeight>,
    /// Raw GGUF fallback for `output.weight` (or tied `token_embd`) when not `Q8_0` or `Q6_K`.
    pub output_weight_raw: Option<(CudaQuantType, CudaBufferView)>,
    pub lm_head_bp4: Option<Qwen4BitPlane4>,
    pub output_hc: Qwen4HcWeights,
    pub trunk_layers: Vec<Qwen4LayerWeights>,
    pub mtp: Option<Qwen4MtpWeights>,
}

struct Qwen4Uploader {
    device: CudaDevice,
    stream: CudaStream,
    kernels: CudaKernels,
    raw_scratch: Option<Arc<CudaBuffer>>,
    owned_bufs: Vec<Arc<CudaBuffer>>,
    vram_bytes: u64,
    mmap_file_backed: bool,
    ple_range: Option<Range<usize>>,
}

impl Qwen4Uploader {
    fn new(device: CudaDevice, gguf: &GgufFile) -> Result<Self> {
        let stream = CudaStream::new()?;
        let mmap_file_backed = is_file_backed_mmap(gguf.raw_bytes());
        let ple_range = gguf.tensor("per_layer_token_embd.weight").map(|info| {
            let start = info.abs_offset(gguf.data_offset());
            start..start.saturating_add(info.byte_size)
        });
        Ok(Self {
            device,
            stream,
            kernels: CudaKernels::new(),
            raw_scratch: None,
            owned_bufs: Vec::new(),
            vram_bytes: 0,
            mmap_file_backed,
            ple_range,
        })
    }

    fn evict_tensor_pages(&self, gguf: &GgufFile, raw: &[u8]) {
        if self.mmap_file_backed {
            evict_uploaded_tensor_pages(
                gguf.raw_bytes(),
                raw,
                self.ple_range.as_ref(),
                self.mmap_file_backed,
            );
        }
    }

    fn alloc_buf(&mut self, bytes: usize, label: &str) -> Result<Arc<CudaBuffer>> {
        let buf = self.device.alloc_uninit(bytes.max(16), Some(label))?;
        self.vram_bytes += buf.len() as u64;
        self.owned_bufs.push(Arc::clone(&buf));
        Ok(buf)
    }

    fn ensure_scratch(&mut self, needed: usize) -> Result<Arc<CudaBuffer>> {
        let realloc = self.raw_scratch.as_ref().is_none_or(|b| b.len() < needed);
        if realloc {
            self.raw_scratch =
                Some(self.device.alloc_uninit(needed.max(4096), Some("qwen4_repack_tmp"))?);
        }
        Ok(Arc::clone(self.raw_scratch.as_ref().unwrap()))
    }

    fn upload_f32_slice(&mut self, data: &[f32], label: &str) -> Result<CudaBufferView> {
        let bytes = std::mem::size_of_val(data);
        let buf = self.alloc_buf(bytes, label)?;
        if !data.is_empty() {
            let raw = unsafe {
                std::slice::from_raw_parts(data.as_ptr() as *const u8, bytes)
            };
            buf.upload_sync(&self.stream, raw)?;
        }
        Ok(buf.full_view())
    }

    fn upload_bytes(&mut self, data: &[u8], label: &str) -> Result<CudaBufferView> {
        let buf = self.alloc_buf(data.len(), label)?;
        if !data.is_empty() {
            buf.upload_sync(&self.stream, data)?;
        }
        Ok(buf.full_view())
    }

    fn upload_1d_f32(
        &mut self,
        gguf: &GgufFile,
        name: &str,
        expected_len: usize,
    ) -> Result<CudaBufferView> {
        let info = gguf.require_tensor(name)?;
        if info.n_elements() != expected_len {
            return Err(EngineError::InvalidArgument(format!(
                "tensor '{name}' element count {} != expected {expected_len}",
                info.n_elements()
            )));
        }
        let f32s = gguf.dequantize_tensor(name)?;
        self.upload_f32_slice(&f32s, name)
    }

    fn upload_ple_conv1d_f16(
        &mut self,
        gguf: &GgufFile,
        name: &str,
        conv_kernel: usize,
        hc_dim: usize,
    ) -> Result<CudaBufferView> {
        let info = gguf.require_tensor(name)?;
        if info.dims[0] as usize != conv_kernel || info.n_elements() != conv_kernel * hc_dim {
            return Err(EngineError::InvalidArgument(format!(
                "tensor '{name}' dims {:?} != [{conv_kernel}, {hc_dim}]",
                info.dims
            )));
        }
        if info.ggml_type == GgmlType::F16 {
            self.upload_bytes(gguf.tensor_data(info), name)
        } else {
            let f32s = gguf.dequantize_tensor(name)?;
            let f16_bytes = pack_f32_to_f16_bytes(&f32s);
            self.upload_bytes(&f16_bytes, name)
        }
    }

    fn upload_matrix_2d(
        &mut self,
        gguf: &GgufFile,
        name: &str,
        expected_cols: usize,
        expected_rows: usize,
    ) -> Result<Qwen4MatrixWeight> {
        let info = gguf.require_tensor(name)?;
        if info.dims[0] as usize != expected_cols || info.dims[1] as usize != expected_rows {
            return Err(EngineError::InvalidArgument(format!(
                "tensor '{name}' dims {:?} != [{expected_cols}, {expected_rows}]",
                info.dims
            )));
        }
        let raw = gguf.tensor_data(info);
        let mat = self.upload_matrix_rows(info.ggml_type, raw, expected_rows, expected_cols, name)?;
        self.evict_tensor_pages(gguf, raw);
        Ok(mat)
    }

    fn upload_matrix_rows(
        &mut self,
        ggml_type: GgmlType,
        raw: &[u8],
        n_rows: usize,
        n_cols: usize,
        label: &str,
    ) -> Result<Qwen4MatrixWeight> {
        match ggml_type {
            GgmlType::Q8_0 if n_cols % 32 == 0 => {
                let n_blocks = n_cols / 32;
                let row_bytes = n_blocks * 34;
                let qs_bytes = n_rows * n_blocks * 32;
                let sc_bytes = n_rows * n_blocks * 2;
                let qs_buf = self.alloc_buf(qs_bytes, label)?;
                let sc_buf = self.alloc_buf(sc_bytes, label)?;
                self.repack_q8_0_rows(raw, &qs_buf, &sc_buf, n_rows, n_blocks, row_bytes, 0)?;
                Ok(Qwen4MatrixWeight::Q8_0(CudaPackedQ8_0Parts {
                    qs: qs_buf.full_view(),
                    scales: sc_buf.full_view(),
                    n_rows,
                    n_cols,
                    byte_size: qs_bytes + sc_bytes,
                }))
            }
            GgmlType::Q4_K if n_cols % 256 == 0 => {
                let n_blocks = n_cols / 256;
                let row_bytes = n_blocks * 144;
                let qs_bytes = n_rows * n_blocks * 128;
                let sc_dm_bytes = n_rows * n_blocks * 16;
                let qs_buf = self.alloc_buf(qs_bytes, label)?;
                let sc_dm_buf = self.alloc_buf(sc_dm_bytes, label)?;
                self.repack_q4_k_rows(
                    raw, &qs_buf, &sc_dm_buf, &sc_dm_buf, n_rows, n_blocks, row_bytes, 0,
                )?;
                Ok(Qwen4MatrixWeight::Q4_K(CudaPackedQ4KParts {
                    qs: qs_buf.full_view(),
                    scales: sc_dm_buf.full_view(),
                    dm: sc_dm_buf.full_view(),
                    n_rows,
                    n_cols,
                    byte_size: qs_bytes + sc_dm_bytes,
                }))
            }
            GgmlType::Q6_K if n_cols % CUDA_Q6K_BLOCK_SIZE == 0 => {
                let n_blocks = n_cols / CUDA_Q6K_BLOCK_SIZE;
                let row_bytes = n_blocks * 210;
                let ql_bytes = n_rows * n_blocks * CUDA_Q6K_QL_BYTES;
                let qh_bytes = n_rows * n_blocks * CUDA_Q6K_QH_BYTES;
                let sc_bytes = n_rows * n_blocks * CUDA_Q6K_SCALES_BYTES;
                let d_bytes = n_rows * n_blocks * CUDA_Q6K_D_BYTES;
                let ql_buf = self.alloc_buf(ql_bytes, label)?;
                let qh_buf = self.alloc_buf(qh_bytes, label)?;
                let sc_buf = self.alloc_buf(sc_bytes, label)?;
                let d_buf = self.alloc_buf(d_bytes, label)?;
                self.repack_q6_k_rows(
                    raw, &ql_buf, &qh_buf, &sc_buf, &d_buf, n_rows, n_blocks, row_bytes, 0,
                )?;
                Ok(Qwen4MatrixWeight::Q6_K(CudaPackedQ6KParts {
                    ql: ql_buf.full_view(),
                    qh: qh_buf.full_view(),
                    scales: sc_buf.full_view(),
                    d: d_buf.full_view(),
                    n_rows,
                    n_cols,
                    byte_size: ql_bytes + qh_bytes + sc_bytes + d_bytes,
                }))
            }
            GgmlType::Q4_0 if n_cols % 32 == 0 => {
                let n_blocks = n_cols / 32;
                let row_bytes = n_blocks * 18;
                let qs_bytes = n_rows * n_blocks * 16;
                let sc_bytes = n_rows * n_blocks * 2;
                let qs_buf = self.alloc_buf(qs_bytes, label)?;
                let sc_buf = self.alloc_buf(sc_bytes, label)?;
                self.repack_q4_0_rows(raw, &qs_buf, &sc_buf, n_rows, n_blocks, row_bytes, 0)?;
                Ok(Qwen4MatrixWeight::Q4_0(CudaPackedQ4Parts {
                    qs: qs_buf.full_view(),
                    scales: sc_buf.full_view(),
                    n_rows,
                    n_cols,
                    byte_size: qs_bytes + sc_bytes,
                }))
            }
            GgmlType::BF16 => {
                let view = self.upload_bytes(raw, label)?;
                Ok(Qwen4MatrixWeight::BF16 {
                    view,
                    n_rows,
                    n_cols,
                    byte_size: raw.len(),
                })
            }
            GgmlType::F32 => {
                let view = self.upload_bytes(raw, label)?;
                Ok(Qwen4MatrixWeight::F32 {
                    view,
                    n_rows,
                    n_cols,
                    byte_size: raw.len(),
                })
            }
            GgmlType::F16 => {
                let qtype = CudaQuantType::F16;
                let view = self.upload_bytes(raw, label)?;
                Ok(Qwen4MatrixWeight::Raw {
                    qtype,
                    view,
                    n_rows,
                    n_cols,
                    byte_size: raw.len(),
                })
            }
            other => {
                let qtype = CudaQuantType::from_ggml(other)?;
                let view = self.upload_bytes(raw, label)?;
                Ok(Qwen4MatrixWeight::Raw {
                    qtype,
                    view,
                    n_rows,
                    n_cols,
                    byte_size: raw.len(),
                })
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn repack_q8_0_rows(
        &mut self,
        raw: &[u8],
        qs_buf: &CudaBuffer,
        sc_buf: &CudaBuffer,
        n_rows: usize,
        n_blocks: usize,
        row_bytes: usize,
        dst_row_base: usize,
    ) -> Result<()> {
        let rows_per_chunk = (REPACK_CHUNK_BYTES / row_bytes.max(1)).max(1).min(n_rows);
        let mut r = 0usize;
        while r < n_rows {
            let cnt = (n_rows - r).min(rows_per_chunk);
            let chunk_bytes = cnt * row_bytes;
            let scratch = self.ensure_scratch(chunk_bytes)?;
            scratch.upload_sync(&self.stream, &raw[r * row_bytes..(r + cnt) * row_bytes])?;
            self.kernels.repack_q8_0(
                &self.stream,
                scratch.dev_ptr(),
                qs_buf.dev_ptr(),
                sc_buf.dev_ptr(),
                cnt as u32,
                n_blocks as u32,
                (dst_row_base + r) as u32,
            )?;
            self.stream.synchronize()?;
            r += cnt;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn repack_q4_k_rows(
        &mut self,
        raw: &[u8],
        qs_buf: &CudaBuffer,
        sc_buf: &CudaBuffer,
        dm_buf: &CudaBuffer,
        n_rows: usize,
        n_blocks: usize,
        row_bytes: usize,
        dst_row_base: usize,
    ) -> Result<()> {
        let rows_per_chunk = (REPACK_CHUNK_BYTES / row_bytes.max(1)).max(1).min(n_rows);
        let mut r = 0usize;
        while r < n_rows {
            let cnt = (n_rows - r).min(rows_per_chunk);
            let chunk_bytes = cnt * row_bytes;
            let scratch = self.ensure_scratch(chunk_bytes)?;
            scratch.upload_sync(&self.stream, &raw[r * row_bytes..(r + cnt) * row_bytes])?;
            self.kernels.repack_q4_k(
                &self.stream,
                scratch.dev_ptr(),
                qs_buf.dev_ptr(),
                sc_buf.dev_ptr(),
                dm_buf.dev_ptr(),
                cnt as u32,
                n_blocks as u32,
                (dst_row_base + r) as u32,
            )?;
            self.stream.synchronize()?;
            r += cnt;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn repack_q6_k_rows(
        &mut self,
        raw: &[u8],
        ql_buf: &CudaBuffer,
        qh_buf: &CudaBuffer,
        sc_buf: &CudaBuffer,
        d_buf: &CudaBuffer,
        n_rows: usize,
        n_blocks: usize,
        row_bytes: usize,
        dst_row_base: usize,
    ) -> Result<()> {
        let rows_per_chunk = (REPACK_CHUNK_BYTES / row_bytes.max(1)).max(1).min(n_rows);
        let mut r = 0usize;
        while r < n_rows {
            let cnt = (n_rows - r).min(rows_per_chunk);
            let chunk_bytes = cnt * row_bytes;
            let scratch = self.ensure_scratch(chunk_bytes)?;
            scratch.upload_sync(&self.stream, &raw[r * row_bytes..(r + cnt) * row_bytes])?;
            let row_off = dst_row_base + r;
            let ql_ptr = ql_buf.dev_ptr() + (row_off * n_blocks * CUDA_Q6K_QL_BYTES) as u64;
            let qh_ptr = qh_buf.dev_ptr() + (row_off * n_blocks * CUDA_Q6K_QH_BYTES) as u64;
            let sc_ptr = sc_buf.dev_ptr() + (row_off * n_blocks * CUDA_Q6K_SCALES_BYTES) as u64;
            let d_ptr = d_buf.dev_ptr() + (row_off * n_blocks * CUDA_Q6K_D_BYTES) as u64;
            self.kernels.repack_q6_k(
                &self.stream,
                scratch.dev_ptr(),
                ql_ptr,
                qh_ptr,
                sc_ptr,
                d_ptr,
                cnt as u32,
                n_blocks as u32,
            )?;
            self.stream.synchronize()?;
            r += cnt;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn repack_q4_0_rows(
        &mut self,
        raw: &[u8],
        qs_buf: &CudaBuffer,
        sc_buf: &CudaBuffer,
        n_rows: usize,
        n_blocks: usize,
        row_bytes: usize,
        dst_row_base: usize,
    ) -> Result<()> {
        let rows_per_chunk = (REPACK_CHUNK_BYTES / row_bytes.max(1)).max(1).min(n_rows);
        let mut r = 0usize;
        while r < n_rows {
            let cnt = (n_rows - r).min(rows_per_chunk);
            let chunk_bytes = cnt * row_bytes;
            let scratch = self.ensure_scratch(chunk_bytes)?;
            scratch.upload_sync(&self.stream, &raw[r * row_bytes..(r + cnt) * row_bytes])?;
            self.kernels.repack_q4_0(
                &self.stream,
                scratch.dev_ptr(),
                qs_buf.dev_ptr(),
                sc_buf.dev_ptr(),
                cnt as u32,
                n_blocks as u32,
                (dst_row_base + r) as u32,
            )?;
            self.stream.synchronize()?;
            r += cnt;
        }
        Ok(())
    }

    /// Uploads a 3D MoE expert tensor `[d_in, d_out, n_experts]` as a single packed matrix of
    /// `n_experts * d_out` rows of width `d_in`.
    fn upload_moe_3d(
        &mut self,
        gguf: &GgufFile,
        name: &str,
        d_in: usize,
        d_out: usize,
        n_experts: usize,
    ) -> Result<Qwen4MatrixWeight> {
        let info = gguf.require_tensor(name)?;
        if info.dims[0] as usize != d_in
            || info.dims[1] as usize != d_out
            || info.dims[2] as usize != n_experts
        {
            return Err(EngineError::InvalidArgument(format!(
                "tensor '{name}' dims {:?} != [{d_in}, {d_out}, {n_experts}]",
                info.dims
            )));
        }
        let raw = gguf.tensor_data(info);
        let mat = self.upload_matrix_rows(info.ggml_type, raw, n_experts * d_out, d_in, name)?;
        self.evict_tensor_pages(gguf, raw);
        Ok(mat)
    }

    /// Splits a fused `[d, 2 * moe_ff, n_experts]` gate+up MoE tensor into separate packed
    /// `gate_exps` and `up_exps` matrices (`[n_experts * moe_ff, d]` each).
    fn upload_fused_moe_gate_up(
        &mut self,
        gguf: &GgufFile,
        info: &TensorInfo,
        d: usize,
        moe_ff: usize,
        n_experts: usize,
    ) -> Result<(Qwen4MatrixWeight, Qwen4MatrixWeight)> {
        if info.dims[0] as usize != d
            || info.dims[1] as usize != 2 * moe_ff
            || info.dims[2] as usize != n_experts
        {
            return Err(EngineError::InvalidArgument(format!(
                "tensor '{}' dims {:?} != [{d}, {}, {n_experts}]",
                info.name,
                info.dims,
                2 * moe_ff
            )));
        }
        let raw = gguf.tensor_data(info);
        let row_bytes = info.ggml_type.row_byte_size(d as u64)?;
        let half_bytes = moe_ff * row_bytes;
        let exp_bytes = 2 * half_bytes;
        let mut gate_raw = Vec::with_capacity(n_experts * half_bytes);
        let mut up_raw = Vec::with_capacity(n_experts * half_bytes);
        for e in 0..n_experts {
            let base = e * exp_bytes;
            gate_raw.extend_from_slice(&raw[base..base + half_bytes]);
            up_raw.extend_from_slice(&raw[base + half_bytes..base + exp_bytes]);
        }
        let g = self.upload_matrix_rows(
            info.ggml_type,
            &gate_raw,
            n_experts * moe_ff,
            d,
            &format!("{}:gate", info.name),
        )?;
        let u = self.upload_matrix_rows(
            info.ggml_type,
            &up_raw,
            n_experts * moe_ff,
            d,
            &format!("{}:up", info.name),
        )?;
        self.evict_tensor_pages(gguf, raw);
        Ok((g, u))
    }

    #[allow(clippy::too_many_arguments)]
    fn load_hc_weights(
        &mut self,
        gguf: &GgufFile,
        norm_name: &str,
        merged_down_inject_name: Option<&str>,
        split_down_name: &str,
        split_inject_name: Option<&str>,
        up_name: &str,
        hc_dim: usize,
        hc_lr: usize,
        hc: usize,
    ) -> Result<Qwen4HcWeights> {
        let norm = self.upload_1d_f32(gguf, norm_name, hc_dim)?;
        let down_proj = if let Some(merged_name) = merged_down_inject_name {
            if gguf.tensor(merged_name).is_some() {
                let w = self.upload_matrix_2d(gguf, merged_name, hc_dim, hc_lr + hc)?;
                Qwen4HcDownProj::Merged(w)
            } else {
                let down = self.upload_matrix_2d(gguf, split_down_name, hc_dim, hc_lr)?;
                let inject = match split_inject_name {
                    Some(inj_name) => Some(self.upload_matrix_2d(gguf, inj_name, hc_dim, hc)?),
                    None => None,
                };
                Qwen4HcDownProj::Split { down, inject }
            }
        } else {
            let down = self.upload_matrix_2d(gguf, split_down_name, hc_dim, hc_lr)?;
            let inject = match split_inject_name {
                Some(inj_name) => Some(self.upload_matrix_2d(gguf, inj_name, hc_dim, hc)?),
                None => None,
            };
            Qwen4HcDownProj::Split { down, inject }
        };
        let up = self.upload_matrix_2d(gguf, up_name, hc_lr, hc_dim)?;
        Ok(Qwen4HcWeights {
            norm,
            down_proj,
            up,
        })
    }

    fn load_layer(
        &mut self,
        gguf: &GgufFile,
        config: &Qwen4Config,
        layer_idx: usize,
    ) -> Result<Qwen4LayerWeights> {
        let lcfg = &config.layers[layer_idx];
        let d = config.hidden_size;
        let hc = config.hc_count;
        let hc_dim = config.hc_dim();
        let hc_lr = config.hc_low_rank;

        let ple = if lcfg.has_ple {
            let ple_dim = config.ple_dim();
            let ple_k_name = format!("blk.{layer_idx}.ple_key.weight");
            let ple_v_name = format!("blk.{layer_idx}.ple_value.weight");
            let k_info = gguf.require_tensor(&ple_k_name)?;
            let v_info = gguf.require_tensor(&ple_v_name)?;
            if k_info.dims[0] as usize != ple_dim || k_info.dims[1] as usize != hc_dim {
                return Err(EngineError::InvalidArgument(format!(
                    "tensor '{ple_k_name}' dims {:?} != [{ple_dim}, {hc_dim}]",
                    k_info.dims
                )));
            }
            if v_info.dims[0] as usize != ple_dim || v_info.dims[1] as usize != d {
                return Err(EngineError::InvalidArgument(format!(
                    "tensor '{ple_v_name}' dims {:?} != [{ple_dim}, {d}]",
                    v_info.dims
                )));
            }
            let (ple_kv, ple_key, ple_value) = if ple_dim % 32 == 0
                && k_info.ggml_type == GgmlType::Q8_0
                && v_info.ggml_type == GgmlType::Q8_0
            {
                let total_rows = hc_dim + d;
                let n_blocks = ple_dim / 32;
                let row_bytes = n_blocks * 34;
                let label = format!("blk.{layer_idx}.ple_kv");
                let qs_buf = self.alloc_buf(total_rows * n_blocks * 32, &label)?;
                let sc_buf = self.alloc_buf(total_rows * n_blocks * 2, &label)?;
                let k_raw = gguf.tensor_data(k_info);
                let v_raw = gguf.tensor_data(v_info);
                self.repack_q8_0_rows(k_raw, &qs_buf, &sc_buf, hc_dim, n_blocks, row_bytes, 0)?;
                self.repack_q8_0_rows(
                    v_raw,
                    &qs_buf,
                    &sc_buf,
                    d,
                    n_blocks,
                    row_bytes,
                    hc_dim,
                )?;
                self.evict_tensor_pages(gguf, k_raw);
                self.evict_tensor_pages(gguf, v_raw);
                let qs_full = qs_buf.full_view();
                let sc_full = sc_buf.full_view();
                let mk = |row_off: usize, rows: usize| -> Result<Qwen4MatrixWeight> {
                    let qs_bytes = rows * n_blocks * 32;
                    let sc_bytes = rows * n_blocks * 2;
                    Ok(Qwen4MatrixWeight::Q8_0(CudaPackedQ8_0Parts {
                        qs: qs_full.slice(row_off * n_blocks * 32, qs_bytes)?,
                        scales: sc_full.slice(row_off * n_blocks * 2, sc_bytes)?,
                        n_rows: rows,
                        n_cols: ple_dim,
                        byte_size: qs_bytes + sc_bytes,
                    }))
                };
                (
                    Some(mk(0, total_rows)?),
                    mk(0, hc_dim)?,
                    mk(hc_dim, d)?,
                )
            } else if ple_dim % 32 == 0
                && k_info.ggml_type == GgmlType::Q4_0
                && v_info.ggml_type == GgmlType::Q4_0
            {
                let total_rows = hc_dim + d;
                let n_blocks = ple_dim / 32;
                let row_bytes = n_blocks * 18;
                let label = format!("blk.{layer_idx}.ple_kv");
                let qs_buf = self.alloc_buf(total_rows * n_blocks * 16, &label)?;
                let sc_buf = self.alloc_buf(total_rows * n_blocks * 2, &label)?;
                let k_raw = gguf.tensor_data(k_info);
                let v_raw = gguf.tensor_data(v_info);
                self.repack_q4_0_rows(k_raw, &qs_buf, &sc_buf, hc_dim, n_blocks, row_bytes, 0)?;
                self.repack_q4_0_rows(
                    v_raw,
                    &qs_buf,
                    &sc_buf,
                    d,
                    n_blocks,
                    row_bytes,
                    hc_dim,
                )?;
                self.evict_tensor_pages(gguf, k_raw);
                self.evict_tensor_pages(gguf, v_raw);
                let qs_full = qs_buf.full_view();
                let sc_full = sc_buf.full_view();
                let mk = |row_off: usize, rows: usize| -> Result<Qwen4MatrixWeight> {
                    let qs_bytes = rows * n_blocks * 16;
                    let sc_bytes = rows * n_blocks * 2;
                    Ok(Qwen4MatrixWeight::Q4_0(CudaPackedQ4Parts {
                        qs: qs_full.slice(row_off * n_blocks * 16, qs_bytes)?,
                        scales: sc_full.slice(row_off * n_blocks * 2, sc_bytes)?,
                        n_rows: rows,
                        n_cols: ple_dim,
                        byte_size: qs_bytes + sc_bytes,
                    }))
                };
                (
                    Some(mk(0, total_rows)?),
                    mk(0, hc_dim)?,
                    mk(hc_dim, d)?,
                )
            } else {
                let ple_key = self.upload_matrix_2d(gguf, &ple_k_name, ple_dim, hc_dim)?;
                let ple_value = self.upload_matrix_2d(gguf, &ple_v_name, ple_dim, d)?;
                (None, ple_key, ple_value)
            };
            let norm_key =
                self.upload_1d_f32(gguf, &format!("blk.{layer_idx}.ple_norm_key.weight"), hc_dim)?;
            let norm_query = self.upload_1d_f32(
                gguf,
                &format!("blk.{layer_idx}.ple_norm_query.weight"),
                hc_dim,
            )?;
            let norm_conv = self.upload_1d_f32(
                gguf,
                &format!("blk.{layer_idx}.ple_norm_conv.weight"),
                hc_dim,
            )?;
            let conv1d_f16 = self.upload_ple_conv1d_f16(
                gguf,
                &format!("blk.{layer_idx}.ple_conv1d.weight"),
                config.ple_conv_kernel,
                hc_dim,
            )?;
            Some(Qwen4PleWeights {
                ple_key,
                ple_value,
                ple_kv,
                norm_key,
                norm_query,
                norm_conv,
                conv1d_f16,
            })
        } else {
            None
        };

        let hc_attn = self.load_hc_weights(
            gguf,
            &format!("blk.{layer_idx}.hc_attn_norm.weight"),
            Some(&format!("blk.{layer_idx}.hc_attn_down_inject.weight")),
            &format!("blk.{layer_idx}.hc_attn_down.weight"),
            Some(&format!("blk.{layer_idx}.hc_attn_inject.weight")),
            &format!("blk.{layer_idx}.hc_attn_up.weight"),
            hc_dim,
            hc_lr,
            hc,
        )?;

        let attn = if lcfg.is_recurrent {
            let conv_ch = config.ssm_conv_channels();
            let val_dim = config.ssm_value_dim();
            let h_v = config.ssm_time_step_rank;
            let head_dim = config.ssm_state_size;
            let d_conv = config.ssm_conv_kernel;

            let merged_qkvg_name = format!("blk.{layer_idx}.attn_qkv_gate.weight");
            let qkv_gate = if gguf.tensor(&merged_qkvg_name).is_some() {
                Qwen4GdnQkvGate::Merged(self.upload_matrix_2d(
                    gguf,
                    &merged_qkvg_name,
                    d,
                    conv_ch + val_dim,
                )?)
            } else {
                let qkv = self.upload_matrix_2d(
                    gguf,
                    &format!("blk.{layer_idx}.attn_qkv.weight"),
                    d,
                    conv_ch,
                )?;
                let gate = self.upload_matrix_2d(
                    gguf,
                    &format!("blk.{layer_idx}.attn_gate.weight"),
                    d,
                    val_dim,
                )?;
                Qwen4GdnQkvGate::Split { qkv, gate }
            };

            let merged_ba_name = format!("blk.{layer_idx}.ssm_beta_alpha.weight");
            let beta_alpha = if gguf.tensor(&merged_ba_name).is_some() {
                Qwen4GdnBetaAlpha::Merged(self.upload_matrix_2d(
                    gguf,
                    &merged_ba_name,
                    d,
                    2 * h_v,
                )?)
            } else {
                let beta = self.upload_matrix_2d(
                    gguf,
                    &format!("blk.{layer_idx}.ssm_beta.weight"),
                    d,
                    h_v,
                )?;
                let alpha = self.upload_matrix_2d(
                    gguf,
                    &format!("blk.{layer_idx}.ssm_alpha.weight"),
                    d,
                    h_v,
                )?;
                Qwen4GdnBetaAlpha::Split { beta, alpha }
            };

            let conv_name = format!("blk.{layer_idx}.ssm_conv1d.weight");
            let conv_info = gguf.require_tensor(&conv_name)?;
            if conv_info.dims[0] as usize != d_conv || conv_info.n_elements() != d_conv * conv_ch {
                return Err(EngineError::InvalidArgument(format!(
                    "tensor '{conv_name}' dims {:?} != [{d_conv}, {conv_ch}]",
                    conv_info.dims
                )));
            }
            let conv_f32 = gguf.dequantize_tensor(&conv_name)?;
            let conv1d = self.upload_f32_slice(&conv_f32, &conv_name)?;

            let dt_bias =
                self.upload_1d_f32(gguf, &format!("blk.{layer_idx}.ssm_dt.bias"), h_v)?;
            let ssm_a = self.upload_1d_f32(gguf, &format!("blk.{layer_idx}.ssm_a"), h_v)?;
            let ssm_norm =
                self.upload_1d_f32(gguf, &format!("blk.{layer_idx}.ssm_norm.weight"), head_dim)?;
            let ssm_out = self.upload_matrix_2d(
                gguf,
                &format!("blk.{layer_idx}.ssm_out.weight"),
                val_dim,
                d,
            )?;

            Qwen4AttentionWeights::Gdn(Qwen4GdnWeights {
                qkv_gate,
                beta_alpha,
                conv1d,
                dt_bias,
                ssm_a,
                ssm_norm,
                ssm_out,
            })
        } else {
            let n_heads = config.n_heads;
            let n_kv = config.n_kv_heads;
            let hd = config.head_dim;
            let vd = config.value_dim;

            let q_name = format!("blk.{layer_idx}.attn_q.weight");
            let k_name = format!("blk.{layer_idx}.attn_k.weight");
            let v_name = format!("blk.{layer_idx}.attn_v.weight");
            let q_rows = n_heads * 2 * hd;
            let k_rows = n_kv * hd;
            let v_rows = n_kv * vd;
            let q_info = gguf.require_tensor(&q_name)?;
            let k_info = gguf.require_tensor(&k_name)?;
            let v_info = gguf.require_tensor(&v_name)?;
            for (name, info, rows) in [
                (&q_name, q_info, q_rows),
                (&k_name, k_info, k_rows),
                (&v_name, v_info, v_rows),
            ] {
                if info.dims[0] as usize != d || info.dims[1] as usize != rows {
                    return Err(EngineError::InvalidArgument(format!(
                        "tensor '{name}' dims {:?} != [{d}, {rows}]",
                        info.dims
                    )));
                }
            }
            let (attn_qkv, attn_q, attn_k, attn_v) = if hd == vd
                && d % 32 == 0
                && q_info.ggml_type == GgmlType::Q8_0
                && k_info.ggml_type == GgmlType::Q8_0
                && v_info.ggml_type == GgmlType::Q8_0
            {
                let total_rows = q_rows + k_rows + v_rows;
                let n_blocks = d / 32;
                let row_bytes = n_blocks * 34;
                let qkv_label = format!("blk.{layer_idx}.attn_qkv");
                let qs_buf = self.alloc_buf(total_rows * n_blocks * 32, &qkv_label)?;
                let sc_buf = self.alloc_buf(total_rows * n_blocks * 2, &qkv_label)?;
                let q_raw = gguf.tensor_data(q_info);
                let k_raw = gguf.tensor_data(k_info);
                let v_raw = gguf.tensor_data(v_info);
                self.repack_q8_0_rows(q_raw, &qs_buf, &sc_buf, q_rows, n_blocks, row_bytes, 0)?;
                self.repack_q8_0_rows(k_raw, &qs_buf, &sc_buf, k_rows, n_blocks, row_bytes, q_rows)?;
                self.repack_q8_0_rows(
                    v_raw,
                    &qs_buf,
                    &sc_buf,
                    v_rows,
                    n_blocks,
                    row_bytes,
                    q_rows + k_rows,
                )?;
                self.evict_tensor_pages(gguf, q_raw);
                self.evict_tensor_pages(gguf, k_raw);
                self.evict_tensor_pages(gguf, v_raw);
                let qs_full = qs_buf.full_view();
                let sc_full = sc_buf.full_view();
                let mk = |row_off: usize, rows: usize| -> Result<Qwen4MatrixWeight> {
                    let qs_bytes = rows * n_blocks * 32;
                    let sc_bytes = rows * n_blocks * 2;
                    Ok(Qwen4MatrixWeight::Q8_0(CudaPackedQ8_0Parts {
                        qs: qs_full.slice(row_off * n_blocks * 32, qs_bytes)?,
                        scales: sc_full.slice(row_off * n_blocks * 2, sc_bytes)?,
                        n_rows: rows,
                        n_cols: d,
                        byte_size: qs_bytes + sc_bytes,
                    }))
                };
                let qkv = mk(0, total_rows)?;
                let q = mk(0, q_rows)?;
                let k = mk(q_rows, k_rows)?;
                let v = mk(q_rows + k_rows, v_rows)?;
                (Some(qkv), q, k, v)
            } else if hd == vd
                && d % 32 == 0
                && q_info.ggml_type == GgmlType::Q4_0
                && k_info.ggml_type == GgmlType::Q4_0
                && v_info.ggml_type == GgmlType::Q4_0
            {
                let total_rows = q_rows + k_rows + v_rows;
                let n_blocks = d / 32;
                let row_bytes = n_blocks * 18;
                let qkv_label = format!("blk.{layer_idx}.attn_qkv");
                let qs_buf = self.alloc_buf(total_rows * n_blocks * 16, &qkv_label)?;
                let sc_buf = self.alloc_buf(total_rows * n_blocks * 2, &qkv_label)?;
                let q_raw = gguf.tensor_data(q_info);
                let k_raw = gguf.tensor_data(k_info);
                let v_raw = gguf.tensor_data(v_info);
                self.repack_q4_0_rows(q_raw, &qs_buf, &sc_buf, q_rows, n_blocks, row_bytes, 0)?;
                self.repack_q4_0_rows(k_raw, &qs_buf, &sc_buf, k_rows, n_blocks, row_bytes, q_rows)?;
                self.repack_q4_0_rows(
                    v_raw,
                    &qs_buf,
                    &sc_buf,
                    v_rows,
                    n_blocks,
                    row_bytes,
                    q_rows + k_rows,
                )?;
                self.evict_tensor_pages(gguf, q_raw);
                self.evict_tensor_pages(gguf, k_raw);
                self.evict_tensor_pages(gguf, v_raw);
                let qs_full = qs_buf.full_view();
                let sc_full = sc_buf.full_view();
                let mk = |row_off: usize, rows: usize| -> Result<Qwen4MatrixWeight> {
                    let qs_bytes = rows * n_blocks * 16;
                    let sc_bytes = rows * n_blocks * 2;
                    Ok(Qwen4MatrixWeight::Q4_0(CudaPackedQ4Parts {
                        qs: qs_full.slice(row_off * n_blocks * 16, qs_bytes)?,
                        scales: sc_full.slice(row_off * n_blocks * 2, sc_bytes)?,
                        n_rows: rows,
                        n_cols: d,
                        byte_size: qs_bytes + sc_bytes,
                    }))
                };
                let qkv = mk(0, total_rows)?;
                let q = mk(0, q_rows)?;
                let k = mk(q_rows, k_rows)?;
                let v = mk(q_rows + k_rows, v_rows)?;
                (Some(qkv), q, k, v)
            } else {
                let q = self.upload_matrix_2d(gguf, &q_name, d, q_rows)?;
                let k = self.upload_matrix_2d(gguf, &k_name, d, k_rows)?;
                let v = self.upload_matrix_2d(gguf, &v_name, d, v_rows)?;
                (None, q, k, v)
            };
            let attn_q_norm =
                self.upload_1d_f32(gguf, &format!("blk.{layer_idx}.attn_q_norm.weight"), hd)?;
            let attn_k_norm =
                self.upload_1d_f32(gguf, &format!("blk.{layer_idx}.attn_k_norm.weight"), hd)?;
            let attn_output = self.upload_matrix_2d(
                gguf,
                &format!("blk.{layer_idx}.attn_output.weight"),
                n_heads * vd,
                d,
            )?;

            let indexer = if lcfg.compress_ratio > 0 {
                let idx_nh = config.indexer_n_heads;
                let idx_hd = config.indexer_head_dim;
                let q_proj = self.upload_matrix_2d(
                    gguf,
                    &format!("blk.{layer_idx}.indexer.q_proj.weight"),
                    d,
                    idx_nh * idx_hd,
                )?;
                let k_proj = self.upload_matrix_2d(
                    gguf,
                    &format!("blk.{layer_idx}.indexer.k_proj.weight"),
                    d,
                    idx_hd,
                )?;
                let q_norm = self.upload_1d_f32(
                    gguf,
                    &format!("blk.{layer_idx}.indexer.q_norm.weight"),
                    idx_hd,
                )?;
                let k_norm = self.upload_1d_f32(
                    gguf,
                    &format!("blk.{layer_idx}.indexer.k_norm.weight"),
                    idx_hd,
                )?;
                Some(Qwen4IndexerWeights {
                    q_proj,
                    k_proj,
                    q_norm,
                    k_norm,
                })
            } else {
                None
            };

            Qwen4AttentionWeights::Qsa(Qwen4QsaWeights {
                attn_qkv,
                attn_q,
                attn_k,
                attn_v,
                attn_q_norm,
                attn_k_norm,
                attn_output,
                indexer,
            })
        };

        let hc_ffn = self.load_hc_weights(
            gguf,
            &format!("blk.{layer_idx}.hc_ffn_norm.weight"),
            Some(&format!("blk.{layer_idx}.hc_ffn_down_inject.weight")),
            &format!("blk.{layer_idx}.hc_ffn_down.weight"),
            Some(&format!("blk.{layer_idx}.hc_ffn_inject.weight")),
            &format!("blk.{layer_idx}.hc_ffn_up.weight"),
            hc_dim,
            hc_lr,
            hc,
        )?;

        let n_exp = config.n_experts;
        let moe_ff = config.expert_ff;
        let sh_ff = config.shared_expert_ff;

        let router = self.upload_matrix_2d(
            gguf,
            &format!("blk.{layer_idx}.ffn_gate_inp.weight"),
            d,
            n_exp,
        )?;

        let fused_gu_name = format!("blk.{layer_idx}.ffn_gate_up_exps.weight");
        let (gate_exps, up_exps) = if let Some(info) = gguf.tensor(&fused_gu_name) {
            self.upload_fused_moe_gate_up(gguf, info, d, moe_ff, n_exp)?
        } else {
            let g = self.upload_moe_3d(
                gguf,
                &format!("blk.{layer_idx}.ffn_gate_exps.weight"),
                d,
                moe_ff,
                n_exp,
            )?;
            let u = self.upload_moe_3d(
                gguf,
                &format!("blk.{layer_idx}.ffn_up_exps.weight"),
                d,
                moe_ff,
                n_exp,
            )?;
            (g, u)
        };
        let down_exps = self.upload_moe_3d(
            gguf,
            &format!("blk.{layer_idx}.ffn_down_exps.weight"),
            moe_ff,
            d,
            n_exp,
        )?;

        let shexp_gate_inp = self.upload_1d_f32(
            gguf,
            &format!("blk.{layer_idx}.ffn_gate_inp_shexp.weight"),
            d,
        )?;
        let shexp_gate = self.upload_matrix_2d(
            gguf,
            &format!("blk.{layer_idx}.ffn_gate_shexp.weight"),
            d,
            sh_ff,
        )?;
        let shexp_up = self.upload_matrix_2d(
            gguf,
            &format!("blk.{layer_idx}.ffn_up_shexp.weight"),
            d,
            sh_ff,
        )?;
        let shexp_down = self.upload_matrix_2d(
            gguf,
            &format!("blk.{layer_idx}.ffn_down_shexp.weight"),
            sh_ff,
            d,
        )?;

        Ok(Qwen4LayerWeights {
            layer_idx,
            ple,
            hc_attn,
            attn,
            hc_ffn,
            moe: Qwen4MoeWeights {
                router,
                gate_exps,
                up_exps,
                down_exps,
                shexp_gate_inp,
                shexp_gate,
                shexp_up,
                shexp_down,
            },
        })
    }
}

impl Qwen4Weights {
    pub fn load_from_gguf(device: CudaDevice, path: impl AsRef<Path>) -> Result<Self> {
        let gguf = Arc::new(GgufFile::open(path)?);
        Self::load_from_gguf_file(device, gguf)
    }

    pub fn load_from_gguf_file(device: CudaDevice, gguf: Arc<GgufFile>) -> Result<Self> {
        if gguf.is_split() {
            return Err(EngineError::Unsupported(
                "split GGUF files are not supported by Qwen4 CUDA weights".into(),
            ));
        }
        let config = Qwen4Config::from_gguf(&gguf)?;
        let param_stats = config.estimate_params(&gguf);
        let d = config.hidden_size;
        let hc = config.hc_count;
        let hc_dim = config.hc_dim();
        let hc_lr = config.hc_low_rank;

        let mut up = Qwen4Uploader::new(device.clone(), &gguf)?;

        let token_embd =
            up.upload_matrix_2d(&gguf, "token_embd.weight", d, config.vocab_size)?;
        let token_embd_raw = match &token_embd {
            Qwen4MatrixWeight::Q8_0(_) | Qwen4MatrixWeight::Q6_K(_) => None,
            _ => {
                let info = gguf.require_tensor("token_embd.weight")?;
                let qt = CudaQuantType::from_ggml(info.ggml_type)?;
                let view = up.upload_bytes(gguf.tensor_data(info), "token_embd.raw")?;
                Some((qt, view))
            }
        };

        let output_weight = if gguf.tensor("output.weight").is_some() {
            Some(up.upload_matrix_2d(&gguf, "output.weight", d, config.vocab_size)?)
        } else {
            None
        };
        let output_weight_raw = match output_weight.as_ref() {
            Some(Qwen4MatrixWeight::Q8_0(_)) | Some(Qwen4MatrixWeight::Q6_K(_)) => None,
            Some(_) => {
                let info = gguf.require_tensor("output.weight")?;
                let qt = CudaQuantType::from_ggml(info.ggml_type)?;
                let view = up.upload_bytes(gguf.tensor_data(info), "output.raw")?;
                Some((qt, view))
            }
            None => token_embd_raw.clone(),
        };
        let lm_head_bp4 = if lmh_exact_prune_enabled() {
            if let Qwen4MatrixWeight::Q8_0(p) = output_weight.as_ref().unwrap_or(&token_embd) {
                if p.n_cols == 2048 {
                    let w_hi_buf = up.alloc_buf(p.n_rows * (p.n_cols / 2), "lm_head.bp4.hi")?;
                    let r_norm_buf = up.alloc_buf(p.n_rows * 2, "lm_head.bp4.rnorm")?;
                    up.kernels.qwen4_split_q8_0_bitplane4(
                        &up.stream,
                        p.qs.dev_ptr(),
                        p.scales.dev_ptr(),
                        p.n_rows as u32,
                        p.n_cols as u32,
                        w_hi_buf.dev_ptr(),
                        r_norm_buf.dev_ptr(),
                    )?;
                    Some(Qwen4BitPlane4 {
                        w_hi: w_hi_buf.full_view(),
                        r_norm: r_norm_buf.full_view(),
                    })
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let output_hc = up.load_hc_weights(
            &gguf,
            "output_hc_norm.weight",
            None,
            "output_hc_down.weight",
            None,
            "output_hc_up.weight",
            hc_dim,
            hc_lr,
            hc,
        )?;

        let mut trunk_layers = Vec::with_capacity(config.n_trunk_layers);
        for i in 0..config.n_trunk_layers {
            trunk_layers.push(up.load_layer(&gguf, &config, i)?);
        }

        let mtp = if config.has_mtp() {
            let m = config.n_trunk_layers;
            let enorm = up.upload_1d_f32(&gguf, &format!("blk.{m}.nextn.enorm.weight"), d)?;
            let hnorm =
                up.upload_1d_f32(&gguf, &format!("blk.{m}.nextn.hnorm.weight"), hc_dim)?;
            let eh_proj = up.upload_matrix_2d(
                &gguf,
                &format!("blk.{m}.nextn.eh_proj.weight"),
                2 * d,
                d,
            )?;
            let layer = up.load_layer(&gguf, &config, m)?;
            let hc_head = up.load_hc_weights(
                &gguf,
                &format!("blk.{m}.nextn.hc_head_norm.weight"),
                None,
                &format!("blk.{m}.nextn.hc_head_down.weight"),
                None,
                &format!("blk.{m}.nextn.hc_head_up.weight"),
                hc_dim,
                hc_lr,
                hc,
            )?;
            Some(Qwen4MtpWeights {
                enorm,
                hnorm,
                eh_proj,
                layer,
                hc_head,
            })
        } else {
            None
        };

        // Ensure all repack kernels complete before dropping raw_scratch.
        up.stream.synchronize()?;

        // Evict dead GPU-weight mmap pages from Linux page cache and keep the host-resident
        // PLE table warm + MADV_RANDOM so 23 GiB RAM hosts suffer zero NVMe page faults.
        let mut ple_gpu = None;
        if let Some(ple_range) = up.ple_range.clone() {
            let t_opt = std::time::Instant::now();
            let fadv_evicted = if let Some(file) = gguf.backing_file() {
                evict_file_cache_outside(file, gguf.file_len(), ple_range.clone())
            } else {
                0
            };
            let rep = optimize_mmap_for_host_table(gguf.raw_bytes(), ple_range.clone());
            if std::env::var_os("LOOPY_VERBOSE").is_some() {
                eprintln!(
                    "[loopy] mmap optimize {:.2}s (fadvise {:.1} GiB, madvise {:.1} GiB, warmed {:.1} GiB)",
                    t_opt.elapsed().as_secs_f64(),
                    fadv_evicted as f64 / (1u64 << 30) as f64,
                    rep.evicted_bytes as f64 / (1u64 << 30) as f64,
                    rep.warmed_bytes as f64 / (1u64 << 30) as f64
                );
            }
            ple_gpu = Self::try_pin_ple(&mut up, &gguf, &config, ple_range);
        }

        Ok(Self {
            device,
            gguf,
            config,
            param_stats,
            ple_gpu,
            owned_bufs: up.owned_bufs,
            vram_bytes: up.vram_bytes,
            token_embd,
            token_embd_raw,
            output_weight,
            output_weight_raw,
            lm_head_bp4,
            output_hc,
            trunk_layers,
            mtp,
        })
    }

    pub fn device(&self) -> &CudaDevice {
        &self.device
    }

    /// Pinned, device-mapped PLE table when the zero-copy GPU gather is available.
    pub fn ple_gpu(&self) -> Option<&Qwen4PleGpu> {
        self.ple_gpu.as_ref()
    }

    /// Registers `[lo, hi)` as 1 GiB chunks from up to 8 threads (driver pinning of ~3.4M
    /// pages is the slow part of load). Chunks only form one contiguous device range when
    /// the device alias equals the host address (UVA), so otherwise fall back to a single
    /// registration.
    fn register_parallel(lo: usize, hi: usize) -> loopy_cuda::Result<Vec<HostRegistration>> {
        const CHUNK: usize = 1 << 30;
        let ranges: Vec<(usize, usize)> = (lo..hi)
            .step_by(CHUNK)
            .map(|s| (s, (s + CHUNK).min(hi)))
            .collect();
        if ranges.len() > 1 {
            let n_threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .clamp(1, 8);
            let per = ranges.len().div_ceil(n_threads);
            let results: Vec<loopy_cuda::Result<HostRegistration>> = std::thread::scope(|sc| {
                let handles: Vec<_> = ranges
                    .chunks(per)
                    .map(|group| {
                        sc.spawn(move || {
                            group
                                .iter()
                                .map(|&(a, b)| unsafe {
                                    HostRegistration::register_readonly(a as *const u8, b - a)
                                })
                                .collect::<Vec<_>>()
                        })
                    })
                    .collect();
                handles.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
            });
            let mut regs = Vec::with_capacity(results.len());
            let mut ok = true;
            for (r, &(a, _)) in results.into_iter().zip(&ranges) {
                match r {
                    Ok(reg) => {
                        ok &= reg.dev_ptr() == a as u64;
                        regs.push(reg);
                    }
                    Err(_) => ok = false,
                }
            }
            if ok && regs.len() == ranges.len() {
                return Ok(regs);
            }
            drop(regs);

            // Retry 1 GiB chunks sequentially so the driver doesn't spike 8-way pin_user_pages
            // under tight host RAM pressure before giving up on chunked UVA pinning.
            let mut seq_regs = Vec::with_capacity(ranges.len());
            let mut seq_ok = true;
            for &(a, b) in &ranges {
                match unsafe { HostRegistration::register_readonly(a as *const u8, b - a) } {
                    Ok(reg) => {
                        seq_ok &= reg.dev_ptr() == a as u64;
                        seq_regs.push(reg);
                    }
                    Err(_) => {
                        seq_ok = false;
                        break;
                    }
                }
            }
            if seq_ok && seq_regs.len() == ranges.len() {
                return Ok(seq_regs);
            }
            drop(seq_regs);
        }
        Ok(vec![unsafe { HostRegistration::register_readonly(lo as *const u8, hi - lo)? }])
    }

    /// Pins the host PLE table (`cudaHostRegister`, read-only, mapped) so it can never be
    /// paged out and decode can gather rows on the GPU. Returns `None` (CPU gather fallback)
    /// when disabled with `LOOPY_QWEN4_PLE_GPU=0`, the row type is unsupported, host RAM is
    /// too small to keep the table locked, or registration fails.
    fn try_pin_ple(
        up: &mut Qwen4Uploader,
        gguf: &GgufFile,
        config: &Qwen4Config,
        ple_range: Range<usize>,
    ) -> Option<Qwen4PleGpu> {
        if std::env::var("LOOPY_QWEN4_PLE_GPU").is_ok_and(|v| v == "0") {
            return None;
        }
        let table = gguf.tensor("per_layer_token_embd.weight")?;
        let ggml_type = match table.ggml_type {
            GgmlType::F32 | GgmlType::F16 | GgmlType::Q5_0 | GgmlType::Q8_0 => {
                table.ggml_type as i32
            }
            _ => return None,
        };
        if table.dims.len() < 2 || table.dims[0] as usize != config.ple_head_dim {
            return None;
        }
        let row_bytes = table.ggml_type.row_byte_size(table.dims[0]).ok()?;
        let n_rows = table.dims[1];
        let len = ple_range.end - ple_range.start;
        if total_host_ram_bytes().is_some_and(|total| len.saturating_add(4 << 30) > total) {
            return None;
        }
        let n_heads = config.ple_n_heads();
        if config.ple_layer_multipliers.len() < config.ple_ngram_size
            || config.ple_head_offsets.len() != n_heads
            || config.ple_head_vocab_sizes.len() != n_heads
        {
            return None;
        }
        let scale = match gguf.tensor("per_layer_token_embd.scale") {
            Some(info) => {
                let mut v = [0.0f32; 1];
                dequantize_row(info.ggml_type, gguf.tensor_data(info), &mut v).ok()?;
                v[0]
            }
            None => 1.0,
        };

        let raw = gguf.raw_bytes();
        let ps = 4096usize;
        let base = raw.as_ptr() as usize;
        let addr = base + ple_range.start;
        let lo = (addr & !(ps - 1)).max(base);
        let hi = (addr + len + ps - 1) & !(ps - 1);
        let t0 = std::time::Instant::now();
        let regs = match Self::register_parallel(lo, hi) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("[loopy] PLE table pin failed ({e}); using CPU PLE gather");
                return None;
            }
        };
        let table_dev = regs[0].dev_ptr() + (addr - lo) as u64;

        let mut params: Vec<u64> = Vec::with_capacity(config.ple_ngram_size + 2 * n_heads);
        params.extend_from_slice(&config.ple_layer_multipliers[..config.ple_ngram_size]);
        params.extend_from_slice(&config.ple_head_offsets);
        params.extend_from_slice(&config.ple_head_vocab_sizes);
        let bytes = unsafe {
            std::slice::from_raw_parts(params.as_ptr() as *const u8, params.len() * 8)
        };
        let params = up.upload_bytes(bytes, "qwen4_ple_hash_params").ok()?;
        if std::env::var_os("LOOPY_VERBOSE").is_some() {
            eprintln!(
                "[loopy] pinned PLE table {:.2} GiB in {:.2}s for GPU gather",
                len as f64 / (1u64 << 30) as f64,
                t0.elapsed().as_secs_f64()
            );
        }
        Some(Qwen4PleGpu {
            _regs: regs,
            table_dev,
            ggml_type,
            row_bytes: row_bytes as u64,
            n_rows,
            scale,
            params,
        })
    }

    pub fn gguf(&self) -> &Arc<GgufFile> {
        &self.gguf
    }

    pub fn config(&self) -> &Qwen4Config {
        &self.config
    }

    pub fn param_stats(&self) -> &ParamStats {
        &self.param_stats
    }

    pub fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    pub fn lm_head(&self) -> &Qwen4MatrixWeight {
        self.output_weight.as_ref().unwrap_or(&self.token_embd)
    }

    /// Reads a single host-side embedding row (used for diagnostic tests if needed).
    pub fn embedding_row_f32(&self, token_id: u32) -> Result<Vec<f32>> {
        let info = self.gguf.require_tensor("token_embd.weight")?;
        let d = self.config.hidden_size;
        let idx = token_id as usize;
        if idx >= self.config.vocab_size {
            return Err(EngineError::InvalidArgument(format!(
                "token_id {token_id} out of range (vocab {})",
                self.config.vocab_size
            )));
        }
        let row_bytes = info.ggml_type.row_byte_size(d as u64)?;
        let raw = self.gguf.tensor_data(info);
        let mut out = vec![0.0f32; d];
        dequantize_row(
            info.ggml_type,
            &raw[idx * row_bytes..(idx + 1) * row_bytes],
            &mut out,
        )?;
        Ok(out)
    }

    /// Approximate active weight bytes read per single-token decode step (for bandwidth reporting).
    pub fn active_bytes_per_token(&self) -> usize {
        self.param_stats.active_bytes_per_token
    }

    /// Prevents unused field warning on `owned_bufs` while keeping device allocations alive.
    pub fn buffer_count(&self) -> usize {
        self.owned_bufs.len()
    }
}
