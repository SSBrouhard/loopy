//! Qwen4 non-weight kernels: hyper-connection math, PLE fusion, Gated DeltaNet, QSA attention
//! and indexer, RoPE, norms, MoE routing from logits, MTP prep. Owner: agent OPS.
//! Contract: `docs/qwen4_metal_port.md`. Shaders: `shaders/qwen4_ops.metal`
//! (`ShaderSuite::Qwen4Ops`).
//!
//! Every wrapper only encodes into the given `CommandBatch`: no commit, no wait, no allocation and
//! no readback. Multi-dispatch wrappers (`qsa_attn`, `indexer_select`) put a buffer barrier
//! between their own dispatches. Callers put barriers between dependent wrappers.
//!
//! Buffer views that kernels read with float4 / half4 loads (GDN state, K/V cache, `qsa_q`,
//! `res_hc`, `k_pool`, `gdn_out`) must start at 16-byte aligned offsets.

use std::sync::Arc;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLComputePipelineState;

use loopy_core::{PleHasher, Qwen4Config};
use loopy_gguf::{dequantize_row, GgmlType, GgufFile};

use crate::buffer::BufferView;
use crate::command::CommandBatch;
use crate::error::MetalError;
use crate::pipeline::{PipelineCache, PipelineKey, ShaderSuite};

/// GDN head dim (`ssm_state_size`), fixed by the kernel.
pub const Q4O_GDN_HEAD_DIM: usize = 128;
/// Threads per GDN threadgroup (16 simdgroups x 8 state rows).
pub const Q4O_GDN_THREADS: u32 = 512;
/// QSA head dim, fixed by the kernels.
pub const Q4O_QSA_HEAD_DIM: usize = 256;
/// Indexer head dim, fixed by the kernels.
pub const Q4O_IDX_HEAD_DIM: usize = 128;
/// Keys per attention split for decode and verify. Verify windows must use the same value as
/// decode so that both give the same bits.
pub const Q4O_ATTN_SPLIT_KEYS: u32 = 128;
/// Split size that puts every key of a token into one split (prefill: no partials, no merge).
pub const Q4O_ATTN_SPLIT_ALL: u32 = 1 << 30;
/// u32 header words before the block ids in each `sel` row.
pub const Q4O_SEL_HEADER: usize = 4;
/// PLE fusion history slots (`(kern - 1) * dil`).
pub const Q4O_PLE_HIST: usize = 9;

/// `sel` row length (u32 words) for `top_blocks` selected blocks.
pub const fn q4o_sel_stride(top_blocks: usize) -> usize {
    Q4O_SEL_HEADER + top_blocks
}

/// Floats needed by the attention partial buffer for a call.
pub const fn q4o_attn_partial_floats(n_tok: usize, max_splits: usize, n_heads: usize) -> usize {
    n_tok * max_splits * n_heads * (Q4O_QSA_HEAD_DIM + 2)
}

/// Number of attention splits for the longest token of a call.
pub fn q4o_attn_max_splits(start_pos: u32, n_tok: u32, split_keys: u32) -> u32 {
    (start_pos + n_tok).div_ceil(split_keys)
}

// ---------------------------------------------------------------------------
// Params structs (mirrored field for field in qwen4_ops.metal)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oCopyParams {
    pub n: u32,
    pub _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oArgmaxMergeParams {
    pub n1: u32,
    pub n2: u32,
    pub want_conf: u32,
    pub _pad: u32,
}

/// `mode`: 0 RMSNorm `(x * inv_rms) * w`, 1 L2 norm `x / sqrt(sum(x^2) + eps)`.
/// Weight row for output row `r` is `r % w_rows` (`w_rows = 0`: no weight), which makes grouped
/// RMSNorm of `res_hc [T][4][2048]` a call with `n_rows = 4T`, `w_rows = 4`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oNormParams {
    pub dim: u32,
    pub n_rows: u32,
    pub x_stride: u32,
    pub out_stride: u32,
    pub w_rows: u32,
    pub mode: u32,
    pub eps: f32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oHcScaleSiluParams {
    pub n_tok: u32,
    pub n_cols: u32,
    pub n_lo: u32,
    pub in_stride: u32,
    pub li_stride: u32,
    pub lo_stride: u32,
    pub scale: f32,
    pub write_lo: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oHcCollapseParams {
    pub n_tok: u32,
    pub d: u32,
    pub n_streams: u32,
    pub xn_stride: u32,
    pub gate_stride: u32,
    pub cur_stride: u32,
    pub inv_hc: f32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oHcCombineParams {
    pub n_tok: u32,
    pub d: u32,
    pub n_streams: u32,
    pub res_stride: u32,
    pub y_stride: u32,
    pub li_stride: u32,
    pub inject_off: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oEmbedParams {
    pub n_tok: u32,
    pub d: u32,
    pub row_bytes: u32,
    pub out_stride: u32,
    pub n_streams: u32,
    pub vocab: u32,
    pub _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oMtpPrepParams {
    pub n_tok: u32,
    pub d: u32,
    pub row_bytes: u32,
    pub h_stride: u32,
    pub out_stride: u32,
    pub n_streams: u32,
    pub vocab: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oPleParams {
    pub n_tok: u32,
    pub key_stride: u32,
    pub val_stride: u32,
    pub res_stride: u32,
    pub normed_stride: u32,
    pub replay: u32,
    pub eps: f32,
    pub inv_sqrt_d: f32,
    pub gate_eps: f32,
    pub _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oGdnParams {
    pub n_tok: u32,
    pub qkvz_stride: u32,
    pub ba_stride: u32,
    pub out_stride: u32,
    pub n_k_heads: u32,
    pub n_v_heads: u32,
    pub replay: u32,
    pub eps: f32,
    pub scale: f32,
    pub _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oGdnChunkParams {
    pub n_tok: u32,
    pub n_chunks: u32,
    pub qkvz_stride: u32,
    pub ba_stride: u32,
    pub out_stride: u32,
    pub n_k_heads: u32,
    pub n_v_heads: u32,
    pub tok_offset: u32,
    pub eps: f32,
    pub scale: f32,
    pub write_conv_out: u32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oQsaPrepParams {
    pub n_tok: u32,
    pub start_pos: u32,
    pub cap: u32,
    pub n_heads: u32,
    pub n_kv: u32,
    pub rope_half: u32,
    pub qg_stride: u32,
    pub k_stride: u32,
    pub v_stride: u32,
    pub idx_k_stride: u32,
    pub has_indexer: u32,
    pub kpool: u32,
    pub eps: f32,
    pub kv_only: u32,
    pub raw_rows: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oAttnParams {
    pub n_tok: u32,
    pub start_pos: u32,
    pub cap: u32,
    pub split_keys: u32,
    pub max_splits: u32,
    pub n_heads: u32,
    pub n_kv: u32,
    pub qg_stride: u32,
    pub out_stride: u32,
    pub use_sel: u32,
    pub sparse_min_len: u32,
    pub sel_stride: u32,
    pub kpool: u32,
    pub scale: f32,
    /// `q4o_qsa_attn` only: skip tokens that do not use the selection.
    pub only_sparse: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oAttnFusedParams {
    pub a: Q4oAttnParams,
    pub rope_half: u32,
    pub eps: f32,
    pub sync_base: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oIndexerParams {
    pub n_tok: u32,
    pub start_pos: u32,
    pub n_heads: u32,
    pub rope_half: u32,
    pub idx_q_stride: u32,
    pub score_stride: u32,
    pub sel_stride: u32,
    pub sparse_min_len: u32,
    pub top_blocks: u32,
    pub kpool: u32,
    pub eps: f32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oRouterParams {
    pub n_tok: u32,
    pub n_exp: u32,
    pub top_k: u32,
    pub logit_stride: u32,
    pub out_stride: u32,
    pub renorm_eps: f32,
    pub _pad: [u32; 2],
}

// ---------------------------------------------------------------------------
// Buffer bundles
// ---------------------------------------------------------------------------

/// Inputs and outputs of `ple_fusion`. Conv states are f32 `[9][8192]`, oldest slot first.
pub struct PleFusionBufs<'a> {
    /// `[T][8192]` raw `ple_key` projection.
    pub ple_key: &'a BufferView,
    /// `[T][2048]` raw `ple_value` projection.
    pub ple_val: &'a BufferView,
    /// `[T][4][2048]`, updated in place (not touched in replay).
    pub res_hc: &'a BufferView,
    pub norm_key: &'a BufferView,
    pub norm_query: &'a BufferView,
    pub norm_conv: &'a BufferView,
    /// BF16 `[8192][4]` (`w[c * 4 + k]`).
    pub conv1d_bf16: &'a BufferView,
    pub conv_in: &'a BufferView,
    pub conv_out: &'a BufferView,
    /// `[T][8192]`: written in normal mode, read in replay mode.
    pub normed_save: &'a BufferView,
}

/// Inputs and outputs of `gdn` for one layer.
pub struct GdnBufs<'a> {
    /// `[T][12288]`: q 0..2048, k ..4096, v ..8192, z ..12288.
    pub qkvz: &'a BufferView,
    /// `[T][64]`: beta_raw 0..32, alpha_raw 32..64.
    pub ba: &'a BufferView,
    /// f32 `[8192][4]` (`w[c * 4 + k]`).
    pub conv_w: &'a BufferView,
    pub dt_bias: &'a BufferView,
    pub ssm_a: &'a BufferView,
    pub ssm_norm: &'a BufferView,
    /// f32 `[3][8192]`, oldest first.
    pub conv_in: &'a BufferView,
    pub conv_out: &'a BufferView,
    /// f32 `[32][128][128]`, `M[h][j][i] = S_h[i][j]`.
    pub ssm_in: &'a BufferView,
    pub ssm_out: &'a BufferView,
    /// `[T][4096]`; not written in replay mode.
    pub gdn_out: &'a BufferView,
}

/// Caller scratch buffers reused by chunkwise-parallel WY GDN (`gdn_chunk`).
pub struct GdnChunkScratch<'a> {
    pub ys: &'a BufferView,
    pub moe_inter: &'a BufferView,
}

/// Inputs and outputs of `qsa_prep` for one QSA layer.
pub struct QsaPrepBufs<'a> {
    /// `[T][8192]`, per head `[q(256) | gate(256)]`.
    pub qsa_qg: &'a BufferView,
    /// `[T][512]` raw K projection.
    pub qsa_k: &'a BufferView,
    /// `[T][512]` raw V projection.
    pub qsa_v: &'a BufferView,
    /// `[T][128]` raw `indexer.k_proj` output (ignored without an indexer).
    pub idx_k: &'a BufferView,
    pub q_norm: &'a BufferView,
    pub k_norm: &'a BufferView,
    pub idx_k_norm: &'a BufferView,
    /// f32 `[32]`, `1 / theta^(2i / 64)` computed on the CPU.
    pub inv_freq: &'a BufferView,
    /// f16 `[n_kv][cap][256]`.
    pub k_cache: &'a BufferView,
    pub v_cache: &'a BufferView,
    /// f32 `[rows][128]`, a ring over positions (`rows >= min(cap, n_tok + kpool)`).
    pub k_raw: &'a BufferView,
    /// f32 `[cap / 4][128]`.
    pub k_pool: &'a BufferView,
    /// `[T][16][256]` output: normed and roped q.
    pub qsa_q: &'a BufferView,
}

/// Inputs and outputs of `qsa_attn`.
pub struct QsaAttnBufs<'a> {
    pub qsa_q: &'a BufferView,
    /// Gate source: `qsa_qg` (`[T][8192]`, gate at `h*512 + 256`).
    pub qsa_qg: &'a BufferView,
    pub k_cache: &'a BufferView,
    pub v_cache: &'a BufferView,
    /// `[T][sel_stride]` u32 from `indexer_select`, read only for sparse tokens.
    pub sel: &'a BufferView,
    /// Split partials, `q4o_attn_partial_floats(T, max_splits, n_heads)` floats.
    pub part: &'a BufferView,
    /// `[T][4096]` output.
    pub attn_out: &'a BufferView,
}

/// Extra buffers needed when `qsa_attn` folds `qsa_prep` Q norm/RoPE and/or last-TG split merge.
pub struct QsaAttnFusedBufs<'a> {
    pub a: QsaAttnBufs<'a>,
    pub q_norm: &'a BufferView,
    pub inv_freq: &'a BufferView,
    /// Zeroed atomic u32 counters (`sync_base + n_tok * n_kv` u32s).
    pub sync: &'a BufferView,
}

/// Inputs and outputs of `indexer_select`.
pub struct IndexerBufs<'a> {
    /// `[T][512]` raw `indexer.q_proj` output.
    pub idx_q: &'a BufferView,
    pub q_norm: &'a BufferView,
    pub inv_freq: &'a BufferView,
    pub k_pool: &'a BufferView,
    /// f32 scratch `[T][score_stride]`, `score_stride >= (start_pos + T) / kpool`.
    pub scores: &'a BufferView,
    /// u32 `[T][sel_stride]`.
    pub sel: &'a BufferView,
}

/// Shape parameters of a QSA layer (from `Qwen4Config`).
#[derive(Clone, Copy, Debug)]
pub struct QsaShape {
    pub n_heads: u32,
    pub n_kv: u32,
    pub rope_half: u32,
    pub kpool: u32,
    pub idx_heads: u32,
    pub top_blocks: u32,
    pub cap: u32,
    pub eps: f32,
}

impl QsaShape {
    /// Shapes from the config. `cap` is the KV capacity in positions (a multiple of `kpool`).
    pub fn from_config(cfg: &Qwen4Config, cap: u32) -> Self {
        let kpool = cfg.layers.iter().map(|l| l.compress_ratio).max().unwrap_or(4).max(1) as u32;
        Self {
            n_heads: cfg.n_heads as u32,
            n_kv: cfg.n_kv_heads as u32,
            rope_half: (cfg.rope_dim / 2) as u32,
            kpool,
            idx_heads: cfg.indexer_n_heads as u32,
            top_blocks: (cfg.indexer_top_k as u32) / kpool,
            cap,
            eps: cfg.rms_norm_eps,
        }
    }

    /// Smallest causal length that uses the indexer selection (`top_k + kpool`, 2052).
    pub fn sparse_min_len(&self) -> u32 {
        self.top_blocks * self.kpool + self.kpool
    }

    pub fn sel_stride(&self) -> usize {
        q4o_sel_stride(self.top_blocks as usize)
    }
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

type Pso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

pub struct Qwen4OpsKernels {
    cache: Arc<PipelineCache>,
    /// Decode attention with one key per lane for the scores (`q4o_qsa_attn_lpk`); false uses
    /// `q4o_qsa_attn` (`LOOPY_Q4O_ATTN_LPK=0`).
    pub attn_lpk: bool,
    /// Keys per load step of `q4o_qsa_attn` (`LOOPY_Q4O_ATTN_U`: 4 by default, or 1; both give
    /// the same bits).
    pub attn_unroll: u32,
    /// Fold split merge into the last split threadgroup of `q4o_qsa_attn_lpk`
    /// (`LOOPY_Q4O_ATTN_FUSE_MERGE=1`). Default `false` until A/B confirms.
    pub attn_fuse_merge: bool,
    /// Fold Q RMSNorm + RoPE into `q4o_qsa_attn_lpk` and run K/V-only `qsa_prep_kv`
    /// (`LOOPY_Q4O_ATTN_FUSE_PREP=1`). Default `false` until A/B confirms.
    pub attn_fuse_prep: bool,
    /// Use tiled `simdgroup_float8x8` FlashAttention prefill kernel (`LOOPY_Q4O_ATTN_PF_MMA=1`,
    /// default off to preserve exact f64 `long_context` parity).
    pub attn_pf_mma: bool,
    /// Use 3-kernel chunkwise-parallel WY GDN (`LOOPY_Q4O_GDN_CHUNK=1`, default off after A/B
    /// favored single-kernel register-resident `q4o_gdn` on M4).
    pub gdn_chunk: bool,
    /// Stop the split count of a sparse attention call at the most keys a token can have
    /// (`LOOPY_Q4O_ATTN_SPLIT_CAP=0` dispatches a split per `split_keys` positions of context,
    /// as before; the extra splits have no keys and the result is the same).
    pub attn_split_cap: bool,
}

fn check_len(op: &str, what: &str, view: &BufferView, bytes: usize) -> Result<(), MetalError> {
    if view.len < bytes {
        return Err(MetalError::InvalidParams(format!(
            "{op}: {what} view has {} bytes, needs {bytes}",
            view.len
        )));
    }
    Ok(())
}

fn check_align16(op: &str, what: &str, view: &BufferView) -> Result<(), MetalError> {
    if !view.offset.is_multiple_of(16) {
        return Err(MetalError::InvalidParams(format!(
            "{op}: {what} view offset {} is not 16-byte aligned",
            view.offset
        )));
    }
    Ok(())
}

fn invalid(msg: String) -> MetalError {
    MetalError::InvalidParams(msg)
}

impl Qwen4OpsKernels {
    pub fn new(cache: Arc<PipelineCache>) -> Self {
        let attn_unroll = std::env::var("LOOPY_Q4O_ATTN_U").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4);
        let attn_lpk = std::env::var("LOOPY_Q4O_ATTN_LPK").map_or(true, |v| v.trim() != "0");
        let attn_fuse_merge = std::env::var("LOOPY_Q4O_ATTN_FUSE_MERGE").is_ok_and(|v| v.trim() == "1");
        let attn_fuse_prep = std::env::var("LOOPY_Q4O_ATTN_FUSE_PREP").is_ok_and(|v| v.trim() == "1");
        let attn_pf_mma = std::env::var("LOOPY_Q4O_ATTN_PF_MMA").is_ok_and(|v| v.trim() == "1");
        let gdn_chunk = std::env::var("LOOPY_Q4O_GDN_CHUNK").is_ok_and(|v| v.trim() == "1");
        let attn_split_cap = std::env::var("LOOPY_Q4O_ATTN_SPLIT_CAP").map_or(true, |v| v.trim() != "0");
        Self { cache, attn_lpk, attn_unroll, attn_fuse_merge, attn_fuse_prep, attn_pf_mma, gdn_chunk, attn_split_cap }
    }

    /// Splits an attention call dispatches. With a selection no token has `sparse_min_len` keys
    /// or more: a sparse token has at most `top_blocks` blocks plus a tail shorter than a block,
    /// and a dense token of the same call is shorter than `sparse_min_len`. So the count stops
    /// growing with the context.
    pub fn attn_call_splits(&self, shape: &QsaShape, start_pos: u32, n_tok: u32, use_sel: bool, split_keys: u32) -> u32 {
        let keys = start_pos + n_tok;
        let keys = if use_sel && self.attn_split_cap { keys.min(shape.sparse_min_len() - 1) } else { keys };
        keys.div_ceil(split_keys)
    }

    pub fn cache(&self) -> &Arc<PipelineCache> {
        &self.cache
    }

    fn pso(&self, name: &'static str) -> Result<Pso, MetalError> {
        self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::Qwen4Ops, name))
    }

    fn pso_threads(&self, name: &'static str, threads: u32) -> Result<Pso, MetalError> {
        let pso = self.pso(name)?;
        let max = pso.maxTotalThreadsPerThreadgroup() as u32;
        if max < threads {
            return Err(invalid(format!(
                "{name}: pipeline allows {max} threads per threadgroup, kernel needs {threads}"
            )));
        }
        Ok(pso)
    }

    /// Compile every pipeline of this suite (load-time warm-up).
    pub fn precompile(&self) -> Result<(), MetalError> {
        for name in [
            "q4o_copy_f32",
            "q4o_argmax_merge",
            "q4o_norm_rows",
            "q4o_hc_scale_silu",
            "q4o_hc_collapse",
            "q4o_hc_combine",
            "q4o_embed",
            "q4o_mtp_prep",
            "q4o_router_topk",
            "q4o_qsa_prep",
            "q4o_qsa_attn",
            "q4o_qsa_attn_u4",
            "q4o_qsa_attn_lpk",
            "q4o_qsa_attn_merge",
            "q4o_qsa_attn_prefill",
            "q4o_gdn_chunk_prep",
            "q4o_gdn_chunk_scan",
            "q4o_gdn_chunk_norm_out",
            "q4o_indexer_score",
        ] {
            self.pso_threads(name, 256)?;
        }
        self.pso_threads("q4o_qsa_attn_prefill_mma", 512)?;
        self.pso_threads("q4o_ple_fusion", 256)?;
        self.pso_threads("q4o_gdn", Q4O_GDN_THREADS)?;
        self.pso_threads("q4o_indexer_select", 1024)?;
        Ok(())
    }

    /// `dst[0..n] = src[0..n]` (f32).
    pub fn copy_f32(
        &self,
        cmd: &CommandBatch<'_>,
        src: &BufferView,
        dst: &BufferView,
        n: u32,
    ) -> Result<(), MetalError> {
        if n == 0 {
            return Ok(());
        }
        check_len("copy_f32", "src", src, n as usize * 4)?;
        check_len("copy_f32", "dst", dst, n as usize * 4)?;
        let pso = self.pso("q4o_copy_f32")?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, src);
        cmd.set_view(1, dst);
        cmd.set_bytes(2, &Q4oCopyParams { n, _pad: [0; 3] });
        cmd.dispatch_threadgroups([n.div_ceil(256), 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// Argmax of one token over `n1` lm-head partials with vocabulary rows followed by `n2`
    /// partials whose rows index `ids` (see `Qwen4QuantKernels::lm_head_argmax_partials`).
    /// With `conf` (4 floats), also writes the confidence of the pick from the partials: the best
    /// logit, the best logit of any other partial and `sum(exp(v - best))` over the partials.
    #[allow(clippy::too_many_arguments)]
    pub fn argmax_merge(
        &self,
        cmd: &CommandBatch<'_>,
        part: &BufferView,
        n1: u32,
        n2: u32,
        ids: &BufferView,
        out_tok: &BufferView,
        conf: Option<&BufferView>,
    ) -> Result<(), MetalError> {
        check_len("argmax_merge", "part", part, (n1 + n2) as usize * 8)?;
        check_len("argmax_merge", "out_tok", out_tok, 4)?;
        if let Some(c) = conf {
            check_len("argmax_merge", "conf", c, 16)?;
        }
        let pso = self.pso("q4o_argmax_merge")?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, part);
        cmd.set_view(1, ids);
        cmd.set_view(2, out_tok);
        cmd.set_bytes(3, &Q4oArgmaxMergeParams { n1, n2, want_conf: conf.is_some() as u32, _pad: 0 });
        cmd.set_view(4, conf.unwrap_or(out_tok));
        cmd.dispatch_threadgroups([1, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// RMSNorm, grouped RMSNorm or L2 norm over `n_rows` rows (see `Q4oNormParams`).
    pub fn norm_rows(
        &self,
        cmd: &CommandBatch<'_>,
        x: &BufferView,
        w: Option<&BufferView>,
        out: &BufferView,
        p: Q4oNormParams,
    ) -> Result<(), MetalError> {
        if p.n_rows == 0 {
            return Ok(());
        }
        let need = |stride: u32| ((p.n_rows - 1) * stride + p.dim) as usize * 4;
        check_len("norm_rows", "x", x, need(p.x_stride))?;
        check_len("norm_rows", "out", out, need(p.out_stride))?;
        if p.w_rows > 0 {
            let w = w.ok_or_else(|| invalid("norm_rows: w_rows > 0 needs a weight".into()))?;
            check_len("norm_rows", "w", w, (p.w_rows * p.dim) as usize * 4)?;
        }
        let pso = self.pso("q4o_norm_rows")?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, x);
        cmd.set_view(1, w.unwrap_or(x));
        cmd.set_view(2, out);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([p.n_rows, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// `li = scale * raw` for `n_cols` columns, `lo = SiLU(li)` for the first `n_lo`.
    /// `li` may alias `raw`.
    pub fn hc_scale_silu(
        &self,
        cmd: &CommandBatch<'_>,
        raw: &BufferView,
        li: &BufferView,
        lo: Option<&BufferView>,
        mut p: Q4oHcScaleSiluParams,
    ) -> Result<(), MetalError> {
        if p.n_tok == 0 {
            return Ok(());
        }
        p.write_lo = lo.is_some() as u32;
        let pso = self.pso("q4o_hc_scale_silu")?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, raw);
        cmd.set_view(1, li);
        cmd.set_view(2, lo.unwrap_or(li));
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([p.n_cols.div_ceil(256), p.n_tok, 1], [256, 1, 1]);
        Ok(())
    }

    /// `cur[t][j] = inv_hc * sum_s xn[t][s][j] * sigmoid(gate[t][s][j])`.
    pub fn hc_collapse(
        &self,
        cmd: &CommandBatch<'_>,
        xn: &BufferView,
        gate: &BufferView,
        cur: &BufferView,
        p: Q4oHcCollapseParams,
    ) -> Result<(), MetalError> {
        if p.n_tok == 0 {
            return Ok(());
        }
        let pso = self.pso("q4o_hc_collapse")?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, xn);
        cmd.set_view(1, gate);
        cmd.set_view(2, cur);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([p.d.div_ceil(256), p.n_tok, 1], [256, 1, 1]);
        Ok(())
    }

    /// `res[t][s][j] += 2 * sigmoid(li[t][inject_off + s]) * y[t][j]`.
    pub fn hc_combine(
        &self,
        cmd: &CommandBatch<'_>,
        res_hc: &BufferView,
        y: &BufferView,
        hc_li: &BufferView,
        p: Q4oHcCombineParams,
    ) -> Result<(), MetalError> {
        if p.n_tok == 0 {
            return Ok(());
        }
        let pso = self.pso("q4o_hc_combine")?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, res_hc);
        cmd.set_view(1, y);
        cmd.set_view(2, hc_li);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([p.d.div_ceil(256), p.n_tok, 1], [256, 1, 1]);
        Ok(())
    }

    /// Q4_0 embedding rows of `tok_ids[0..T]` into all streams of `res_hc[T][n_streams][d]`.
    /// `token_embd` starts at the tensor's first byte.
    #[allow(clippy::too_many_arguments)]
    pub fn embed(
        &self,
        cmd: &CommandBatch<'_>,
        token_embd: &BufferView,
        tok_ids: &BufferView,
        res_hc: &BufferView,
        n_tok: u32,
        d: u32,
        n_streams: u32,
        vocab: u32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 {
            return Ok(());
        }
        if !d.is_multiple_of(32) {
            return Err(invalid(format!("embed: d={d} must be a multiple of 32")));
        }
        let row_bytes = d / 32 * 18;
        check_len("embed", "token_embd", token_embd, vocab as usize * row_bytes as usize)?;
        check_len("embed", "tok_ids", tok_ids, n_tok as usize * 4)?;
        check_len("embed", "res_hc", res_hc, (n_tok * n_streams * d) as usize * 4)?;
        check_align16("embed", "res_hc", res_hc)?;
        let p = Q4oEmbedParams {
            n_tok,
            d,
            row_bytes,
            out_stride: n_streams * d,
            n_streams,
            vocab,
            _pad: [0; 2],
        };
        let pso = self.pso("q4o_embed")?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, token_embd);
        cmd.set_view(1, tok_ids);
        cmd.set_view(2, res_hc);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// MTP input: `eh_in[t][s] = [RMSNorm(embd(tok[t]), enorm) ; RMSNorm(h[t][s], hnorm[s])]`,
    /// a `[T][n_streams][2d]` buffer. `token_embd` is Q4_0.
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_prep(
        &self,
        cmd: &CommandBatch<'_>,
        token_embd: &BufferView,
        tok_ids: &BufferView,
        enorm: &BufferView,
        hnorm: &BufferView,
        h_nextn: &BufferView,
        eh_in: &BufferView,
        n_tok: u32,
        d: u32,
        n_streams: u32,
        vocab: u32,
        eps: f32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 {
            return Ok(());
        }
        if d > 4096 || !d.is_multiple_of(32) {
            return Err(invalid(format!("mtp_prep: d={d} must be <= 4096 and a multiple of 32")));
        }
        check_len("mtp_prep", "eh_in", eh_in, (n_tok * n_streams * 2 * d) as usize * 4)?;
        check_len("mtp_prep", "h_nextn", h_nextn, (n_tok * n_streams * d) as usize * 4)?;
        let p = Q4oMtpPrepParams {
            n_tok,
            d,
            row_bytes: d / 32 * 18,
            h_stride: n_streams * d,
            out_stride: n_streams * 2 * d,
            n_streams,
            vocab,
            eps,
        };
        let pso = self.pso("q4o_mtp_prep")?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, token_embd);
        cmd.set_view(1, tok_ids);
        cmd.set_view(2, enorm);
        cmd.set_view(3, hnorm);
        cmd.set_view(4, h_nextn);
        cmd.set_view(5, eh_in);
        cmd.set_bytes(6, &p);
        cmd.dispatch_threadgroups([1 + n_streams, n_tok, 1], [256, 1, 1]);
        Ok(())
    }

    /// PLE fusion (layer 1) for `n_tok` tokens in order. Shapes are fixed: d = 2048, 4 streams,
    /// conv kernel 4, dilation 3, 9 history slots. Reads `conv_in`, writes `conv_out`.
    /// `replay`: rebuild the conv state from `normed_save` only.
    pub fn ple_fusion(
        &self,
        cmd: &CommandBatch<'_>,
        b: &PleFusionBufs<'_>,
        n_tok: u32,
        eps: f32,
        replay: bool,
    ) -> Result<(), MetalError> {
        const D: u32 = 2048;
        const HCD: u32 = 8192;
        let t = n_tok as usize;
        check_len("ple_fusion", "conv_in", b.conv_in, Q4O_PLE_HIST * HCD as usize * 4)?;
        check_len("ple_fusion", "conv_out", b.conv_out, Q4O_PLE_HIST * HCD as usize * 4)?;
        check_len("ple_fusion", "normed_save", b.normed_save, t * HCD as usize * 4)?;
        check_len("ple_fusion", "conv1d_bf16", b.conv1d_bf16, HCD as usize * 4 * 2)?;
        if !replay {
            check_len("ple_fusion", "ple_key", b.ple_key, t * HCD as usize * 4)?;
            check_len("ple_fusion", "ple_val", b.ple_val, t * D as usize * 4)?;
            check_len("ple_fusion", "res_hc", b.res_hc, t * HCD as usize * 4)?;
        }
        let p = Q4oPleParams {
            n_tok,
            key_stride: HCD,
            val_stride: D,
            res_stride: HCD,
            normed_stride: HCD,
            replay: replay as u32,
            eps,
            inv_sqrt_d: 1.0f32 / (D as f32).sqrt(),
            gate_eps: 1e-6,
            _pad: [0; 3],
        };
        let pso = self.pso_threads("q4o_ple_fusion", 256)?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, b.ple_key);
        cmd.set_view(1, b.ple_val);
        cmd.set_view(2, b.res_hc);
        cmd.set_view(3, b.norm_key);
        cmd.set_view(4, b.norm_query);
        cmd.set_view(5, b.norm_conv);
        cmd.set_view(6, b.conv1d_bf16);
        cmd.set_view(7, b.conv_in);
        cmd.set_view(8, b.conv_out);
        cmd.set_view(9, b.normed_save);
        cmd.set_bytes(10, &p);
        cmd.dispatch_threadgroups([4, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// Fused Gated DeltaNet for one layer and `n_tok` tokens in order (decode, verify, replay
    /// and prefill). Reads `conv_in` / `ssm_in`, writes `conv_out` / `ssm_out`.
    /// `replay`: states only, `gdn_out` untouched.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn(
        &self,
        cmd: &CommandBatch<'_>,
        b: &GdnBufs<'_>,
        n_tok: u32,
        n_k_heads: u32,
        n_v_heads: u32,
        eps: f32,
        replay: bool,
    ) -> Result<(), MetalError> {
        if n_tok == 0 {
            return Ok(());
        }
        let hd = Q4O_GDN_HEAD_DIM as u32;
        let key_dim = n_k_heads * hd;
        let value_dim = n_v_heads * hd;
        let conv_ch = 2 * key_dim + value_dim;
        let qkvz_stride = conv_ch + value_dim;
        let t = n_tok as usize;
        if !n_v_heads.is_multiple_of(n_k_heads) {
            return Err(invalid(format!("gdn: n_v_heads={n_v_heads} % n_k_heads={n_k_heads} != 0")));
        }
        check_len("gdn", "qkvz", b.qkvz, t * qkvz_stride as usize * 4)?;
        check_len("gdn", "ba", b.ba, t * 2 * n_v_heads as usize * 4)?;
        check_len("gdn", "conv_in", b.conv_in, 3 * conv_ch as usize * 4)?;
        check_len("gdn", "conv_out", b.conv_out, 3 * conv_ch as usize * 4)?;
        let state_bytes = (n_v_heads * hd * hd) as usize * 4;
        check_len("gdn", "ssm_in", b.ssm_in, state_bytes)?;
        check_len("gdn", "ssm_out", b.ssm_out, state_bytes)?;
        for (what, v) in [("ssm_in", b.ssm_in), ("ssm_out", b.ssm_out), ("qkvz", b.qkvz)] {
            check_align16("gdn", what, v)?;
        }
        if !replay {
            check_len("gdn", "gdn_out", b.gdn_out, t * value_dim as usize * 4)?;
            check_align16("gdn", "gdn_out", b.gdn_out)?;
        }
        let p = Q4oGdnParams {
            n_tok,
            qkvz_stride,
            ba_stride: 2 * n_v_heads,
            out_stride: value_dim,
            n_k_heads,
            n_v_heads,
            replay: replay as u32,
            eps,
            scale: 1.0f32 / (hd as f32).sqrt(),
            _pad: [0; 3],
        };
        let pso = self.pso_threads("q4o_gdn", Q4O_GDN_THREADS)?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, b.qkvz);
        cmd.set_view(1, b.ba);
        cmd.set_view(2, b.conv_w);
        cmd.set_view(3, b.dt_bias);
        cmd.set_view(4, b.ssm_a);
        cmd.set_view(5, b.ssm_norm);
        cmd.set_view(6, b.conv_in);
        cmd.set_view(7, b.conv_out);
        cmd.set_view(8, b.ssm_in);
        cmd.set_view(9, b.ssm_out);
        cmd.set_view(10, b.gdn_out);
        cmd.set_bytes(11, &p);
        cmd.dispatch_threadgroups([n_v_heads, 1, 1], [Q4O_GDN_THREADS, 1, 1]);
        Ok(())
    }

    /// Chunkwise-parallel WY GDN (`C = 64`): 3 kernels (`prep`, `scan`, `norm_out`) reusing
    /// caller-provided `ys` and `moe_inter` scratch buffers. Automatically sub-slices if `n_tok`
    /// exceeds scratch chunk capacity without mutating `ssm_in` / `conv_in`. Returns dispatches encoded.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_chunk(
        &self,
        cmd: &CommandBatch<'_>,
        b: &GdnBufs<'_>,
        sc: &GdnChunkScratch<'_>,
        n_tok: u32,
        n_k_heads: u32,
        n_v_heads: u32,
        eps: f32,
        replay: bool,
    ) -> Result<u32, MetalError> {
        if n_tok == 0 {
            return Ok(0);
        }
        const CHUNK: usize = 64;
        let hd = Q4O_GDN_HEAD_DIM;
        let key_dim = n_k_heads as usize * hd;
        let value_dim = n_v_heads as usize * hd;
        let conv_ch = 2 * key_dim + value_dim;
        let qkvz_stride = conv_ch + value_dim;
        let t = n_tok as usize;
        if !n_v_heads.is_multiple_of(n_k_heads) {
            return Err(invalid(format!("gdn_chunk: n_v_heads={n_v_heads} % n_k_heads={n_k_heads} != 0")));
        }
        check_len("gdn_chunk", "qkvz", b.qkvz, t * qkvz_stride * 4)?;
        check_len("gdn_chunk", "ba", b.ba, t * 2 * n_v_heads as usize * 4)?;
        check_len("gdn_chunk", "conv_in", b.conv_in, 3 * conv_ch * 4)?;
        check_len("gdn_chunk", "conv_out", b.conv_out, 3 * conv_ch * 4)?;
        let state_floats = n_v_heads as usize * hd * hd;
        let state_bytes = state_floats * 4;
        check_len("gdn_chunk", "ssm_in", b.ssm_in, state_bytes)?;
        check_len("gdn_chunk", "ssm_out", b.ssm_out, state_bytes)?;
        for (what, v) in [
            ("ssm_in", b.ssm_in),
            ("ssm_out", b.ssm_out),
            ("qkvz", b.qkvz),
            ("ys", sc.ys),
            ("moe_inter", sc.moe_inter),
        ] {
            check_align16("gdn_chunk", what, v)?;
        }
        if !replay {
            check_len("gdn_chunk", "gdn_out", b.gdn_out, t * value_dim * 4)?;
            check_align16("gdn_chunk", "gdn_out", b.gdn_out)?;
        }

        let moe_floats = sc.moe_inter.len / 4;
        let ys_floats = sc.ys.len / 4;
        let qk_floats_per_c = 2 * n_k_heads as usize * CHUNK * hd;
        let ys_floats_per_c = n_v_heads as usize * (hd * hd + 2 * CHUNK * hd + CHUNK);
        let max_c_moe = moe_floats / qk_floats_per_c;
        let single_max_c_ys = ys_floats / ys_floats_per_c;
        let total_c = t.div_ceil(CHUNK);

        let conv_floats = 3 * conv_ch;
        let (max_c, need_tmp) = if total_c <= max_c_moe && total_c <= single_max_c_ys {
            (total_c, false)
        } else {
            let ys_rem = ys_floats.saturating_sub(state_floats + conv_floats);
            let mc = max_c_moe.min(ys_rem / ys_floats_per_c);
            if mc == 0 {
                return Err(invalid(format!(
                    "gdn_chunk: scratch too small (ys_floats={ys_floats}, moe_floats={moe_floats})"
                )));
            }
            (mc, true)
        };

        let s_chk_bytes = n_v_heads as usize * max_c * hd * hd * 4;
        let vu_bytes = n_v_heads as usize * max_c * CHUNK * hd * 4;
        let g_bytes = n_v_heads as usize * max_c * CHUNK * 4;
        let qk_bytes = n_k_heads as usize * max_c * CHUNK * hd * 4;

        let q_buf = sc.moe_inter.slice(0, qk_bytes);
        let k_buf = sc.moe_inter.slice(qk_bytes, qk_bytes);
        let s_chk = sc.ys.slice(0, s_chk_bytes);
        let w_buf = sc.ys.slice(s_chk_bytes, vu_bytes);
        let u_buf = sc.ys.slice(s_chk_bytes + vu_bytes, vu_bytes);
        let g_buf = sc.ys.slice(s_chk_bytes + 2 * vu_bytes, g_bytes);
        let (ssm_tmp, conv_tmp) = if need_tmp {
            let tail = (ys_floats - state_floats - conv_floats) * 4;
            (
                Some(sc.ys.slice(tail, state_floats * 4)),
                Some(sc.ys.slice(tail + state_floats * 4, conv_floats * 4)),
            )
        } else {
            (None, None)
        };

        let pso_prep = self.pso_threads("q4o_gdn_chunk_prep", 256)?;
        let pso_scan = self.pso_threads("q4o_gdn_chunk_scan", 256)?;
        let pso_norm = if replay { None } else { Some(self.pso_threads("q4o_gdn_chunk_norm_out", 256)?) };

        let step_tok = max_c * CHUNK;
        let n_slices = t.div_ceil(step_tok);
        let mut cur_ssm = b.ssm_in;
        let mut cur_conv = b.conv_in;
        let mut nd = 0u32;

        for si in 0..n_slices {
            if si > 0 {
                cmd.memory_barrier_buffers();
            }
            let t0 = si * step_tok;
            let sub_n = (t - t0).min(step_tok);
            let sub_c = sub_n.div_ceil(CHUNK) as u32;
            let remaining = n_slices - si;
            let (dst_ssm, dst_conv) = if remaining == 1 {
                (b.ssm_out, b.conv_out)
            } else if remaining.is_multiple_of(2) {
                (ssm_tmp.as_ref().unwrap(), conv_tmp.as_ref().unwrap())
            } else {
                (b.ssm_out, b.conv_out)
            };

            let p = Q4oGdnChunkParams {
                n_tok: sub_n as u32,
                n_chunks: sub_c,
                qkvz_stride: qkvz_stride as u32,
                ba_stride: (2 * n_v_heads),
                out_stride: value_dim as u32,
                n_k_heads,
                n_v_heads,
                tok_offset: t0 as u32,
                eps,
                scale: 1.0f32 / (hd as f32).sqrt(),
                write_conv_out: 1,
                _pad0: 0,
            };

            cmd.set_pipeline(&pso_prep);
            cmd.set_view(0, b.qkvz);
            cmd.set_view(1, b.ba);
            cmd.set_view(2, b.conv_w);
            cmd.set_view(3, b.dt_bias);
            cmd.set_view(4, b.ssm_a);
            cmd.set_view(5, cur_conv);
            cmd.set_view(6, dst_conv);
            cmd.set_view(7, &q_buf);
            cmd.set_view(8, &k_buf);
            cmd.set_view(9, &w_buf);
            cmd.set_view(10, &u_buf);
            cmd.set_view(11, &g_buf);
            cmd.set_bytes(12, &p);
            cmd.dispatch_threadgroups([sub_c, n_v_heads, 1], [256, 1, 1]);
            cmd.memory_barrier_buffers();
            nd += 1;

            cmd.set_pipeline(&pso_scan);
            cmd.set_view(0, cur_ssm);
            cmd.set_view(1, dst_ssm);
            cmd.set_view(2, &s_chk);
            cmd.set_view(3, &k_buf);
            cmd.set_view(4, &w_buf);
            cmd.set_view(5, &u_buf);
            cmd.set_view(6, &g_buf);
            cmd.set_bytes(7, &p);
            cmd.dispatch_threadgroups([n_v_heads, 1, 1], [256, 1, 1]);
            nd += 1;

            if let Some(ref pso_n) = pso_norm {
                cmd.memory_barrier_buffers();
                cmd.set_pipeline(pso_n);
                cmd.set_view(0, b.qkvz);
                cmd.set_view(1, b.ssm_norm);
                cmd.set_view(2, &s_chk);
                cmd.set_view(3, &q_buf);
                cmd.set_view(4, &k_buf);
                cmd.set_view(5, &u_buf);
                cmd.set_view(6, &g_buf);
                cmd.set_view(7, b.gdn_out);
                cmd.set_bytes(8, &p);
                cmd.dispatch_threadgroups([sub_c, n_v_heads, 1], [256, 1, 1]);
                nd += 1;
            }

            cur_ssm = dst_ssm;
            cur_conv = dst_conv;
        }
        Ok(nd)
    }

    /// QSA prep for `n_tok` tokens at positions `start_pos..`: normed and roped q into `qsa_q`,
    /// f16 K/V appended, `k_raw` stored and `k_pool` written for every completed block.
    pub fn qsa_prep(
        &self,
        cmd: &CommandBatch<'_>,
        b: &QsaPrepBufs<'_>,
        shape: &QsaShape,
        start_pos: u32,
        n_tok: u32,
        has_indexer: bool,
    ) -> Result<(), MetalError> {
        self.qsa_prep_mode(cmd, b, shape, start_pos, n_tok, has_indexer, false)
    }

    /// K/V + indexer-only QSA prep: skips RMSNorm + RoPE + store of `qsa_q` (`kv_only = 1`),
    /// dispatching `[shape.n_kv + has_indexer, n_tok, 1]` instead of `shape.n_heads + ...`.
    /// Pair with `qsa_attn_fused(..., fuse_prep = true, ...)`.
    pub fn qsa_prep_kv(
        &self,
        cmd: &CommandBatch<'_>,
        b: &QsaPrepBufs<'_>,
        shape: &QsaShape,
        start_pos: u32,
        n_tok: u32,
        has_indexer: bool,
    ) -> Result<(), MetalError> {
        self.qsa_prep_mode(cmd, b, shape, start_pos, n_tok, has_indexer, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn qsa_prep_mode(
        &self,
        cmd: &CommandBatch<'_>,
        b: &QsaPrepBufs<'_>,
        shape: &QsaShape,
        start_pos: u32,
        n_tok: u32,
        has_indexer: bool,
        kv_only: bool,
    ) -> Result<(), MetalError> {
        if n_tok == 0 {
            return Ok(());
        }
        let hd = Q4O_QSA_HEAD_DIM as u32;
        if start_pos + n_tok > shape.cap {
            return Err(invalid(format!(
                "qsa_prep: positions {start_pos}..{} exceed cap {}",
                start_pos + n_tok,
                shape.cap
            )));
        }
        let kv_bytes = (shape.n_kv * shape.cap * hd) as usize * 2;
        let raw_rows = ((b.k_raw.len / (Q4O_IDX_HEAD_DIM * 4)) as u32).max(1);
        check_len("qsa_prep", "k_cache", b.k_cache, kv_bytes)?;
        check_len("qsa_prep", "v_cache", b.v_cache, kv_bytes)?;
        if !kv_only {
            check_len("qsa_prep", "qsa_q", b.qsa_q, (n_tok * shape.n_heads * hd) as usize * 4)?;
        }
        if has_indexer {
            // `k_raw` is a ring over positions. It must hold this call's rows plus the block
            // that straddles `start_pos`, unless it covers every position.
            if raw_rows < shape.cap.min(n_tok + shape.kpool) {
                return Err(invalid(format!("qsa_prep: k_raw holds {raw_rows} rows, needs {}", shape.cap.min(n_tok + shape.kpool))));
            }
            check_len(
                "qsa_prep",
                "k_pool",
                b.k_pool,
                (shape.cap / shape.kpool) as usize * Q4O_IDX_HEAD_DIM * 4,
            )?;
        }
        let p = Q4oQsaPrepParams {
            n_tok,
            start_pos,
            cap: shape.cap,
            n_heads: shape.n_heads,
            n_kv: shape.n_kv,
            rope_half: shape.rope_half,
            qg_stride: shape.n_heads * 2 * hd,
            k_stride: shape.n_kv * hd,
            v_stride: shape.n_kv * hd,
            idx_k_stride: Q4O_IDX_HEAD_DIM as u32,
            has_indexer: has_indexer as u32,
            kpool: shape.kpool,
            eps: shape.eps,
            kv_only: kv_only as u32,
            raw_rows,
            _pad: 0,
        };
        let pso = self.pso("q4o_qsa_prep")?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, b.qsa_qg);
        cmd.set_view(1, b.qsa_k);
        cmd.set_view(2, b.qsa_v);
        cmd.set_view(3, b.idx_k);
        cmd.set_view(4, b.q_norm);
        cmd.set_view(5, b.k_norm);
        cmd.set_view(6, b.idx_k_norm);
        cmd.set_view(7, b.inv_freq);
        cmd.set_view(8, b.k_cache);
        cmd.set_view(9, b.v_cache);
        cmd.set_view(10, b.k_raw);
        cmd.set_view(11, b.k_pool);
        cmd.set_view(12, b.qsa_q);
        cmd.set_bytes(13, &p);
        let n_tg = if kv_only {
            shape.n_kv + has_indexer as u32
        } else {
            shape.n_heads + shape.n_kv + has_indexer as u32
        };
        cmd.dispatch_threadgroups([n_tg, n_tok, 1], [256, 1, 1]);
        Ok(())
    }

    /// QSA attention for `n_tok` query tokens at `start_pos..`, then `* sigmoid(gate)` into
    /// `attn_out`. Encodes the split pass and, when some token has more than one split, a
    /// barrier and the merge pass. Decode and verify use `Q4O_ATTN_SPLIT_KEYS`; prefill may
    /// use `Q4O_ATTN_SPLIT_ALL` (one split per token, no partials).
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_attn(
        &self,
        cmd: &CommandBatch<'_>,
        b: &QsaAttnBufs<'_>,
        shape: &QsaShape,
        start_pos: u32,
        n_tok: u32,
        use_sel: bool,
        split_keys: u32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 {
            return Ok(());
        }
        if split_keys == 0 || !split_keys.is_multiple_of(32) {
            return Err(invalid(format!("qsa_attn: split_keys={split_keys} must be a multiple of 32")));
        }
        if shape.n_heads / shape.n_kv != 8 {
            return Err(invalid("qsa_attn: kernel assumes 8 query heads per kv head".into()));
        }
        let hd = Q4O_QSA_HEAD_DIM as u32;
        let max_splits = self.attn_call_splits(shape, start_pos, n_tok, use_sel, split_keys);
        if max_splits > 1 {
            check_len(
                "qsa_attn",
                "part",
                b.part,
                q4o_attn_partial_floats(n_tok as usize, max_splits as usize, shape.n_heads as usize) * 4,
            )?;
        }
        check_len("qsa_attn", "attn_out", b.attn_out, (n_tok * shape.n_heads * hd) as usize * 4)?;
        if use_sel {
            check_len("qsa_attn", "sel", b.sel, n_tok as usize * shape.sel_stride() * 4)?;
        }
        for (what, v) in [("qsa_q", b.qsa_q), ("k_cache", b.k_cache), ("v_cache", b.v_cache)] {
            check_align16("qsa_attn", what, v)?;
        }
        let p = Q4oAttnParams {
            n_tok,
            start_pos,
            cap: shape.cap,
            split_keys,
            max_splits,
            n_heads: shape.n_heads,
            n_kv: shape.n_kv,
            qg_stride: shape.n_heads * 2 * hd,
            out_stride: shape.n_heads * hd,
            use_sel: use_sel as u32,
            sparse_min_len: shape.sparse_min_len(),
            sel_stride: shape.sel_stride() as u32,
            kpool: shape.kpool,
            scale: 1.0f32 / (hd as f32).sqrt(),
            only_sparse: 0,
            _pad: 0,
        };
        let pso = self.pso(match (self.attn_lpk, self.attn_unroll) {
            (true, _) => "q4o_qsa_attn_lpk",
            (false, 4) => "q4o_qsa_attn_u4",
            _ => "q4o_qsa_attn",
        })?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, b.qsa_q);
        cmd.set_view(1, b.qsa_qg);
        cmd.set_view(2, b.k_cache);
        cmd.set_view(3, b.v_cache);
        cmd.set_view(4, b.sel);
        cmd.set_view(5, b.part);
        cmd.set_view(6, b.attn_out);
        cmd.set_bytes(7, &p);
        cmd.dispatch_threadgroups([max_splits, shape.n_kv, n_tok], [256, 1, 1]);
        if max_splits > 1 {
            cmd.memory_barrier_buffers();
            let pso = self.pso("q4o_qsa_attn_merge")?;
            cmd.set_pipeline(&pso);
            cmd.set_view(0, b.qsa_qg);
            cmd.set_view(1, b.sel);
            cmd.set_view(2, b.part);
            cmd.set_view(3, b.attn_out);
            cmd.set_bytes(4, &p);
            cmd.dispatch_threadgroups([shape.n_heads, n_tok, 1], [256, 1, 1]);
        }
        Ok(())
    }

    /// QSA attention with optional folded Q RMSNorm/RoPE (`fuse_prep`) and/or last-TG split
    /// merge (`fuse_merge`). Requires `self.attn_lpk`; falls back to `qsa_attn` when both flags
    /// are false or `!self.attn_lpk`. Returns the number of dispatches encoded (`1` or `2`).
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_attn_fused(
        &self,
        cmd: &CommandBatch<'_>,
        b: &QsaAttnFusedBufs<'_>,
        shape: &QsaShape,
        start_pos: u32,
        n_tok: u32,
        use_sel: bool,
        split_keys: u32,
        sync_base: u32,
        fuse_prep: bool,
        fuse_merge: bool,
    ) -> Result<u32, MetalError> {
        if n_tok == 0 {
            return Ok(0);
        }
        let max_splits = self.attn_call_splits(shape, start_pos, n_tok, use_sel, split_keys);
        let do_merge = fuse_merge && max_splits > 1;
        if !self.attn_lpk || (!fuse_prep && !do_merge) {
            self.qsa_attn(cmd, &b.a, shape, start_pos, n_tok, use_sel, split_keys)?;
            return Ok(if max_splits > 1 { 2 } else { 1 });
        }
        if split_keys == 0 || !split_keys.is_multiple_of(32) {
            return Err(invalid(format!("qsa_attn_fused: split_keys={split_keys} must be a multiple of 32")));
        }
        if shape.n_heads / shape.n_kv != 8 {
            return Err(invalid("qsa_attn_fused: kernel assumes 8 query heads per kv head".into()));
        }
        let hd = Q4O_QSA_HEAD_DIM as u32;
        if max_splits > 1 {
            check_len(
                "qsa_attn_fused",
                "part",
                b.a.part,
                q4o_attn_partial_floats(n_tok as usize, max_splits as usize, shape.n_heads as usize) * 4,
            )?;
        }
        check_len("qsa_attn_fused", "attn_out", b.a.attn_out, (n_tok * shape.n_heads * hd) as usize * 4)?;
        if use_sel {
            check_len("qsa_attn_fused", "sel", b.a.sel, n_tok as usize * shape.sel_stride() * 4)?;
        }
        if do_merge {
            check_len("qsa_attn_fused", "sync", b.sync, (sync_base + n_tok * shape.n_kv) as usize * 4)?;
        }
        for (what, v) in [("k_cache", b.a.k_cache), ("v_cache", b.a.v_cache)] {
            check_align16("qsa_attn_fused", what, v)?;
        }
        if !fuse_prep {
            check_align16("qsa_attn_fused", "qsa_q", b.a.qsa_q)?;
        }
        let a = Q4oAttnParams {
            n_tok,
            start_pos,
            cap: shape.cap,
            split_keys,
            max_splits,
            n_heads: shape.n_heads,
            n_kv: shape.n_kv,
            qg_stride: shape.n_heads * 2 * hd,
            out_stride: shape.n_heads * hd,
            use_sel: use_sel as u32,
            sparse_min_len: shape.sparse_min_len(),
            sel_stride: shape.sel_stride() as u32,
            kpool: shape.kpool,
            scale: 1.0f32 / (hd as f32).sqrt(),
            only_sparse: 0,
            _pad: 0,
        };
        let fp = Q4oAttnFusedParams { a, rope_half: shape.rope_half, eps: shape.eps, sync_base, _pad: 0 };
        let fn_name = match (fuse_prep, do_merge) {
            (false, true) => "q4o_qsa_attn_lpk_m",
            (true, false) => "q4o_qsa_attn_lpk_p",
            (true, true) => "q4o_qsa_attn_lpk_pm",
            (false, false) => unreachable!(),
        };
        let pso = self.pso(fn_name)?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, b.a.qsa_q);
        cmd.set_view(1, b.a.qsa_qg);
        cmd.set_view(2, b.a.k_cache);
        cmd.set_view(3, b.a.v_cache);
        cmd.set_view(4, b.a.sel);
        cmd.set_view(5, b.a.part);
        cmd.set_view(6, b.a.attn_out);
        cmd.set_bytes(7, &fp);
        cmd.set_view(8, b.q_norm);
        cmd.set_view(9, b.inv_freq);
        cmd.set_view(10, b.sync);
        cmd.dispatch_threadgroups([max_splits, shape.n_kv, n_tok], [256, 1, 1]);
        if max_splits > 1 && !do_merge {
            cmd.memory_barrier_buffers();
            let pso = self.pso("q4o_qsa_attn_merge")?;
            cmd.set_pipeline(&pso);
            cmd.set_view(0, b.a.qsa_qg);
            cmd.set_view(1, b.a.sel);
            cmd.set_view(2, b.a.part);
            cmd.set_view(3, b.a.attn_out);
            cmd.set_bytes(4, &a);
            cmd.dispatch_threadgroups([shape.n_heads, n_tok, 1], [256, 1, 1]);
            Ok(2)
        } else {
            Ok(1)
        }
    }

    /// Causal prefill attention for `n_tok` query tokens at `start_pos..`. Dense tokens go through
    /// the tiled kernel (4 query tokens share each K/V row load); when `use_sel`, tokens with
    /// `L >= sparse_min_len` then run the per-token kernel over their selection in one split.
    /// Prefill results are not bitwise equal to the split decode form, so verify windows must use
    /// `qsa_attn` with `Q4O_ATTN_SPLIT_KEYS`. `part` is unused.
    pub fn qsa_attn_prefill(
        &self,
        cmd: &CommandBatch<'_>,
        b: &QsaAttnBufs<'_>,
        shape: &QsaShape,
        start_pos: u32,
        n_tok: u32,
        use_sel: bool,
    ) -> Result<(), MetalError> {
        if n_tok == 0 {
            return Ok(());
        }
        if shape.n_heads / shape.n_kv != 8 {
            return Err(invalid("qsa_attn_prefill: kernel assumes 8 query heads per kv head".into()));
        }
        let hd = Q4O_QSA_HEAD_DIM as u32;
        check_len("qsa_attn_prefill", "attn_out", b.attn_out, (n_tok * shape.n_heads * hd) as usize * 4)?;
        for (what, v) in [("qsa_q", b.qsa_q), ("k_cache", b.k_cache), ("v_cache", b.v_cache)] {
            check_align16("qsa_attn_prefill", what, v)?;
        }
        let any_sparse = use_sel && start_pos + n_tok >= shape.sparse_min_len();
        if any_sparse {
            check_len("qsa_attn_prefill", "sel", b.sel, n_tok as usize * shape.sel_stride() * 4)?;
        }
        let mut p = Q4oAttnParams {
            n_tok,
            start_pos,
            cap: shape.cap,
            split_keys: Q4O_ATTN_SPLIT_ALL,
            max_splits: 1,
            n_heads: shape.n_heads,
            n_kv: shape.n_kv,
            qg_stride: shape.n_heads * 2 * hd,
            out_stride: shape.n_heads * hd,
            use_sel: use_sel as u32,
            sparse_min_len: shape.sparse_min_len(),
            sel_stride: shape.sel_stride() as u32,
            kpool: shape.kpool,
            scale: 1.0f32 / (hd as f32).sqrt(),
            only_sparse: 0,
            _pad: 0,
        };
        let has_dense = !use_sel || start_pos + 1 < shape.sparse_min_len();
        if has_dense {
            if self.attn_pf_mma {
                let pso = self.pso_threads("q4o_qsa_attn_prefill_mma", 512)?;
                cmd.set_pipeline(&pso);
                cmd.set_view(0, b.qsa_q);
                cmd.set_view(1, b.qsa_qg);
                cmd.set_view(2, b.k_cache);
                cmd.set_view(3, b.v_cache);
                cmd.set_view(4, b.attn_out);
                cmd.set_bytes(5, &p);
                cmd.dispatch_threadgroups([n_tok.div_ceil(4), shape.n_kv, 1], [512, 1, 1]);
            } else {
                let pso = self.pso("q4o_qsa_attn_prefill")?;
                cmd.set_pipeline(&pso);
                cmd.set_view(0, b.qsa_q);
                cmd.set_view(1, b.qsa_qg);
                cmd.set_view(2, b.k_cache);
                cmd.set_view(3, b.v_cache);
                cmd.set_view(4, b.attn_out);
                cmd.set_bytes(5, &p);
                cmd.dispatch_threadgroups([n_tok.div_ceil(4), shape.n_kv, 1], [256, 1, 1]);
            }
        }
        if any_sparse {
            p.only_sparse = 1;
            let pso = self.pso("q4o_qsa_attn")?;
            cmd.set_pipeline(&pso);
            cmd.set_view(0, b.qsa_q);
            cmd.set_view(1, b.qsa_qg);
            cmd.set_view(2, b.k_cache);
            cmd.set_view(3, b.v_cache);
            cmd.set_view(4, b.sel);
            cmd.set_view(5, b.part);
            cmd.set_view(6, b.attn_out);
            cmd.set_bytes(7, &p);
            cmd.dispatch_threadgroups([1, shape.n_kv, n_tok], [256, 1, 1]);
        }
        Ok(())
    }

    /// Lightning indexer for `n_tok` query tokens at `start_pos..`: scores, barrier, top-k
    /// selection into `sel`. Tokens with `L < sparse_min_len` are skipped by the kernels.
    /// Returns `false` (and encodes nothing) when no token of the call reaches the sparse range;
    /// pass the return value as `use_sel` to `qsa_attn`.
    pub fn indexer_select(
        &self,
        cmd: &CommandBatch<'_>,
        b: &IndexerBufs<'_>,
        shape: &QsaShape,
        start_pos: u32,
        n_tok: u32,
    ) -> Result<bool, MetalError> {
        if n_tok == 0 || start_pos + n_tok < shape.sparse_min_len() {
            return Ok(false);
        }
        if shape.idx_heads > 4 {
            return Err(invalid(format!("indexer_select: {} heads > 4", shape.idx_heads)));
        }
        let max_blocks = (start_pos + n_tok) / shape.kpool;
        let score_stride = max_blocks.next_multiple_of(4);
        check_len("indexer_select", "scores", b.scores, (n_tok * score_stride) as usize * 4)?;
        check_len("indexer_select", "sel", b.sel, n_tok as usize * shape.sel_stride() * 4)?;
        check_len("indexer_select", "k_pool", b.k_pool, max_blocks as usize * Q4O_IDX_HEAD_DIM * 4)?;
        check_align16("indexer_select", "k_pool", b.k_pool)?;
        check_align16("indexer_select", "idx_q", b.idx_q)?;
        let p = Q4oIndexerParams {
            n_tok,
            start_pos,
            n_heads: shape.idx_heads,
            rope_half: shape.rope_half,
            idx_q_stride: shape.idx_heads * Q4O_IDX_HEAD_DIM as u32,
            score_stride,
            sel_stride: shape.sel_stride() as u32,
            sparse_min_len: shape.sparse_min_len(),
            top_blocks: shape.top_blocks,
            kpool: shape.kpool,
            eps: shape.eps,
            scale: 1.0f32 / (Q4O_IDX_HEAD_DIM as f32).sqrt(),
        };
        let pso = self.pso("q4o_indexer_score")?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, b.idx_q);
        cmd.set_view(1, b.q_norm);
        cmd.set_view(2, b.inv_freq);
        cmd.set_view(3, b.k_pool);
        cmd.set_view(4, b.scores);
        cmd.set_bytes(5, &p);
        cmd.dispatch_threadgroups([max_blocks.div_ceil(256), n_tok, 1], [256, 1, 1]);
        cmd.memory_barrier_buffers();
        let pso = self.pso_threads("q4o_indexer_select", 1024)?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, b.scores);
        cmd.set_view(1, b.sel);
        cmd.set_bytes(2, &p);
        cmd.dispatch_threadgroups([n_tok, 1, 1], [1024, 1, 1]);
        Ok(true)
    }

    /// Softmax over `n_exp` router logits per token, top-k by probability (ties to the lower
    /// id), weights `p / max(sum_topk p, renorm_eps)` in rank order.
    pub fn router_topk(
        &self,
        cmd: &CommandBatch<'_>,
        logits: &BufferView,
        topk_ids: &BufferView,
        topk_w: &BufferView,
        p: Q4oRouterParams,
    ) -> Result<(), MetalError> {
        if p.n_tok == 0 {
            return Ok(());
        }
        if p.n_exp > 256 || p.top_k > 32 || p.top_k > p.n_exp {
            return Err(invalid(format!("router_topk: n_exp={} top_k={}", p.n_exp, p.top_k)));
        }
        let pso = self.pso("q4o_router_topk")?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, logits);
        cmd.set_view(1, topk_ids);
        cmd.set_view(2, topk_w);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([p.n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }
}

/// RoPE inverse frequencies for the QSA and indexer RoPE, computed exactly as
/// `rope_neox_inplace` does: `1 / theta^(2i / rope_dim)`.
pub fn qwen4_rope_inv_freq(rope_dim: usize, theta: f32) -> Vec<f32> {
    let half = rope_dim / 2;
    (0..half)
        .map(|i| 1.0f32 / theta.powf(2.0 * (i as f32) / (rope_dim as f32)))
        .collect()
}

// ---------------------------------------------------------------------------
// Host-side PLE gather
// ---------------------------------------------------------------------------

/// CPU gather of the per-layer token embedding (PLE) rows: hashes each position's n-grams and
/// dequantizes the 16 selected 128-wide rows of `per_layer_token_embd.weight` straight from the
/// GGUF mmap into a `[T][2048]` f32 destination (head h at `h * 128`). The table never goes to
/// the GPU. Same rows and values as `PleHasher::gather_ple_rows_f32`.
/// Gathers of at least this many tokens use several threads.
const PLE_PAR_MIN_TOK: usize = 8;
const PLE_MAX_THREADS: usize = 8;

pub struct Qwen4PleGather {
    gguf: Arc<GgufFile>,
    hasher: PleHasher,
    ty: GgmlType,
    shard_index: usize,
    /// Byte offset of the table inside `shard_data_slice(self.shard_index)`.
    table_offset: usize,
    row_bytes: usize,
    n_rows: u64,
    scale: Option<f32>,
}

impl Qwen4PleGather {
    pub fn new(gguf: Arc<GgufFile>, config: &Qwen4Config) -> Result<Self, MetalError> {
        let hasher = PleHasher::from_config(config).map_err(|e| invalid(format!("PLE: {e}")))?;
        let table = gguf
            .require_tensor("per_layer_token_embd.weight")
            .map_err(|e| invalid(format!("PLE: {e}")))?;
        if table.dims[0] as usize != hasher.head_dim() {
            return Err(invalid(format!(
                "PLE table ne0 {} != head_dim {}",
                table.dims[0],
                hasher.head_dim()
            )));
        }
        let ty = table.ggml_type;
        let row_bytes = ty
            .row_byte_size(hasher.head_dim() as u64)
            .map_err(|e| invalid(format!("PLE: {e}")))?;
        let shard_index = table.shard_index;
        let table_offset = table.byte_offset as usize;
        let n_rows = table.dims[1];
        let scale = match gguf.tensor("per_layer_token_embd.scale") {
            Some(info) => {
                let mut s = [0.0f32; 1];
                dequantize_row(info.ggml_type, gguf.tensor_data(info), &mut s)
                    .map_err(|e| invalid(format!("PLE scale: {e}")))?;
                Some(s[0])
            }
            None => None,
        };
        // Gathers hit random rows, so readahead around a fault only pulls in pages nobody reads
        // and pushes weight pages out of the page cache.
        let n_bytes = usize::try_from(n_rows)
            .ok()
            .and_then(|r| r.checked_mul(row_bytes))
            .ok_or_else(|| invalid("PLE table byte size overflow".into()))?;
        let data = gguf.shard_data_slice(shard_index);
        if table_offset.checked_add(n_bytes).is_some_and(|end| end <= data.len()) {
            // Safety: the range is inside the GGUF shard mapping, which `gguf` keeps alive.
            unsafe { crate::mmap_advise(data.as_ptr().add(table_offset), n_bytes, crate::MmapAdvice::Random) };
        }
        Ok(Self {
            gguf,
            hasher,
            ty,
            shard_index,
            table_offset,
            row_bytes,
            n_rows,
            scale,
        })
    }

    /// Floats per token (`n_heads * head_dim`, 2048).
    pub fn output_dim(&self) -> usize {
        self.hasher.output_dim()
    }

    pub fn hasher(&self) -> &PleHasher {
        &self.hasher
    }

    /// Gathers rows for positions `start_pos..start_pos + n_tok` of `token_history` into `out`
    /// (`n_tok * output_dim()` floats).
    pub fn gather(
        &self,
        token_history: &[u32],
        start_pos: usize,
        n_tok: usize,
        out: &mut [f32],
    ) -> Result<(), MetalError> {
        let dim = self.output_dim();
        if out.len() < n_tok * dim {
            return Err(invalid(format!("PLE gather: out has {} floats, needs {}", out.len(), n_tok * dim)));
        }
        if start_pos + n_tok > token_history.len() {
            return Err(invalid(format!(
                "PLE gather: positions {start_pos}..{} past history len {}",
                start_pos + n_tok,
                token_history.len()
            )));
        }
        let n_heads = self.hasher.n_heads();
        let mut rows = vec![0u64; n_tok * n_heads];
        for (t, tok_rows) in rows.chunks_mut(n_heads).enumerate() {
            self.hasher
                .hash_position(token_history, start_pos + t, tok_rows)
                .map_err(|e| invalid(format!("PLE hash: {e}")))?;
            if let Some(&row) = tok_rows.iter().find(|&&r| r >= self.n_rows) {
                return Err(invalid(format!("PLE row {row} >= table rows {}", self.n_rows)));
            }
        }
        // The rows are random 4 KiB pages of a 10.7 GiB table that mostly sits on the SSD, so a
        // cold gather is page-fault bound. Several threads keep several reads in flight; every
        // token is still computed by exactly one thread, so the values do not change.
        let out = &mut out[..n_tok * dim];
        let threads = if n_tok >= PLE_PAR_MIN_TOK {
            std::thread::available_parallelism().map_or(1, |n| n.get()).min(PLE_MAX_THREADS).min(n_tok)
        } else {
            1
        };
        if threads <= 1 {
            return self.gather_rows(&rows, out);
        }
        let per = n_tok.div_ceil(threads);
        std::thread::scope(|sc| {
            let jobs: Vec<_> = out
                .chunks_mut(per * dim)
                .zip(rows.chunks(per * n_heads))
                .map(|(o, r)| sc.spawn(move || self.gather_rows(r, o)))
                .collect();
            jobs.into_iter().try_for_each(|j| j.join().unwrap_or_else(|_| Err(invalid("PLE gather thread panicked".into()))))
        })
    }

    /// Dequantizes the hashed `rows` (`n_heads` per token) into `out` (`output_dim()` per token).
    fn gather_rows(&self, rows: &[u64], out: &mut [f32]) -> Result<(), MetalError> {
        let data = self.gguf.shard_data_slice(self.shard_index);
        let hd = self.hasher.head_dim();
        let n_heads = self.hasher.n_heads();
        for (tok_rows, tok_out) in rows.chunks(n_heads).zip(out.chunks_mut(self.output_dim())) {
            for (h, &row) in tok_rows.iter().enumerate() {
                let off = self.table_offset + row as usize * self.row_bytes;
                dequantize_row(self.ty, &data[off..off + self.row_bytes], &mut tok_out[h * hd..(h + 1) * hd])
                    .map_err(|e| invalid(format!("PLE dequant: {e}")))?;
            }
            if let Some(s) = self.scale {
                for v in tok_out.iter_mut() {
                    *v *= s;
                }
            }
        }
        Ok(())
    }

    /// `gather` straight into a shared-storage buffer view (`ple_emb`). The caller must make sure
    /// no GPU work reads the view while this runs (the decode plan signals a shared event after).
    pub fn gather_into(
        &self,
        token_history: &[u32],
        start_pos: usize,
        n_tok: usize,
        dst: &BufferView,
    ) -> Result<(), MetalError> {
        let n = n_tok * self.output_dim();
        check_len("PLE gather_into", "dst", dst, n * 4)?;
        if !dst.buffer.is_shared() || !dst.offset.is_multiple_of(4) {
            return Err(invalid("PLE gather_into: dst must be shared and 4-byte aligned".into()));
        }
        // Safety: the view is in bounds (checked) and shared; the caller guarantees no GPU access.
        let out = unsafe {
            std::slice::from_raw_parts_mut(dst.buffer.contents_ptr().add(dst.offset).cast::<f32>(), n)
        };
        self.gather(token_history, start_pos, n_tok, out)
    }
}
