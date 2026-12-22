//! Qwen4 weight kernels: GEMV/GEMM over raw GGUF blocks (Q4_0, Q4_K, Q5_K, Q6_K, IQ2_XS, IQ2_S,
//! IQ3_XXS, BF16, F32), grouped MoE, router and LM head. Owner: agent QUANT.
//! Contract: `docs/qwen4_metal_port.md`. Shaders: `shaders/qwen4_quant.metal`
//! (`ShaderSuite::Qwen4Quant`).
//!
//! Every wrapper only encodes into the given `CommandBatch`. The caller owns all buffers,
//! including the small scratch buffers some kernels need (router logits, LM-head partials, MoE
//! plans, grouped down outputs); the `*_bytes` / `*_words` helpers give their sizes.
//!
//! Bitwise rule: for every kernel with a 1-token and an n-token form, token `t` of an n-token
//! call equals the 1-token call on the same input. The kernels pick their work split from the
//! matrix shape only, never from `n_tok`.

#![allow(clippy::too_many_arguments)]

use std::sync::Arc;

use crate::buffer::BufferView;
use crate::command::CommandBatch;
use crate::error::MetalError;
use crate::pipeline::{PipelineCache, PipelineKey, QuantType, ShaderSuite};

/// Token group of the n-token kernels. Weights are read once per group of `Q4Q_NT` tokens.
pub const Q4Q_NT: u32 = 8;
/// Maximum readiness polls per helper in the fused split-stream projection.
pub const Q4Q_HC_MAX_POLLS: u32 = 128;
/// Max tokens of a decode/verify MoE plan (`moe_plan`, grouped MoE kernels).
pub const Q4Q_PLAN_MAX_TOK: u32 = 16;
/// Slots of a decode/verify plan: 256 routed experts + the shared expert.
pub const Q4Q_PLAN_SLOTS: u32 = 257;
/// u32 words of a decode/verify MoE plan buffer.
pub const Q4Q_PLAN_WORDS: usize = 4 + 2 * 257 + 257 * 16;
/// MoE slots per token in `moe_inter` and the grouped down scratch: 8 routed + 1 shared.
pub const Q4Q_MOE_SLOTS: u32 = 9;
/// Rows per threadgroup of the LM-head argmax stage 1.
pub const Q4Q_LM_ROWS_PER_TG: u32 = 16;
/// Tile edge of the prefill GEMMs (rows and tokens).
pub const Q4Q_GEMM_TILE: u32 = 32;

const TPG: [u32; 3] = [128, 1, 1];

// ---------------------------------------------------------------------------
// Params mirrored in qwen4_quant.metal
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4qMatDesc {
    pub rows: u32,
    pub cols: u32,
    pub ty: u32,
    pub ks: u32,
    pub row_bytes: u32,
    pub out_stride: u32,
    pub tg_begin: u32,
    pub tg_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4qGemvParams {
    pub m: [Q4qMatDesc; 4],
    pub n_mats: u32,
    pub n_tok: u32,
    pub x_stride: u32,
    pub epi: u32,
    pub hc_li_stride: u32,
    pub inj_off: u32,
    pub res_tok_stride: u32,
    pub res_stream_stride: u32,
    pub n_streams: u32,
    pub k_split: u32,
    pub _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4qHcParams {
    pub n_tok: u32,
    pub d: u32,
    pub d_shift: u32,
    pub n_streams: u32,
    pub res_tok_stride: u32,
    pub hc_li_stride: u32,
    pub n_out: u32,
    pub n_lr: u32,
    pub row_bytes: u32,
    pub ks: u32,
    pub out_stride: u32,
    pub eps: f32,
    pub scale: f32,
    /// 1: `hc_down` also writes the grouped inverse RMS `[T][4]`, `hc_up_collapse` reads it.
    pub inv_buf: u32,
    /// Rows per half of `q4q_hc_down_xn`.
    pub r: u32,
    /// `>0`: packed stream-major stride in bytes (`hc_down`), or column-major flag (`1`, `hc_up`).
    pub stream_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4qRouterParams {
    pub n_tok: u32,
    pub n_exp: u32,
    pub top_k: u32,
    pub logits_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4qPlanParams {
    pub n_tok: u32,
    pub top_k: u32,
    pub _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4qMoeParams {
    pub n_tok: u32,
    pub d: u32,
    pub ff: u32,
    pub top_k: u32,
    pub gu_row_bytes: u32,
    pub gu_expert_stride: u32,
    pub sh_gu_row_bytes: u32,
    pub down_row_bytes: u32,
    pub down_expert_stride: u32,
    pub sh_down_row_bytes: u32,
    pub x_stride: u32,
    pub res_tok_stride: u32,
    pub res_stream_stride: u32,
    pub n_streams: u32,
    pub hc_li_stride: u32,
    pub inj_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4qMoePfParams {
    pub m: Q4qMoeParams,
    pub max_tiles: u32,
    pub _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4qPlan2Params {
    pub n_tok: u32,
    pub top_k: u32,
    pub gv_max: u32,
    pub max32: u32,
    pub gu_x_gv: u32,
    pub gu_x_mma: u32,
    pub dn_x_gv: u32,
    pub dn_x_mma: u32,
    pub use64: u32,
    pub _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4qMoe2Params {
    pub m: Q4qMoeParams,
    pub max32: u32,
    pub _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4qLmParams {
    pub n_tok: u32,
    pub n_rows: u32,
    pub cols: u32,
    pub row_bytes: u32,
    pub x_stride: u32,
    pub n_tg: u32,
    pub _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4qGemmParams {
    pub rows: u32,
    pub cols: u32,
    pub row_bytes: u32,
    pub n_tok: u32,
    pub x_stride: u32,
    pub out_stride: u32,
    pub epi: u32,
    pub hc_li_stride: u32,
    pub inj_off: u32,
    pub res_tok_stride: u32,
    pub res_stream_stride: u32,
    pub n_streams: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4qDeqParams {
    pub rows: u32,
    pub cols: u32,
    pub row_bytes: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4qHead1bParams {
    pub vocab: u32,
    pub cols: u32,
    pub vocab_pad: u32,
    pub n_tok: u32,
    pub x_stride: u32,
    pub n_tg: u32,
    pub k_tg: u32,
    pub row_bytes: u32,
    pub m_cand: u32,
    pub top_k: u32,
    pub logit_scale: f32,
    pub softcap: f32,
}

// ---------------------------------------------------------------------------
// Public argument types
// ---------------------------------------------------------------------------

/// A GGUF or repacked weight tensor on the GPU.
#[derive(Clone, Debug)]
pub struct Q4Weight {
    pub view: BufferView,
    pub ty: QuantType,
    pub packed: bool,
}

impl Q4Weight {
    pub fn raw(view: BufferView, ty: QuantType) -> Self {
        Self { view, ty, packed: false }
    }
}

/// One matrix of `gemv_multi` / `gemm_prefill`: `out[t * out_stride + r] = (W @ x[t])[r]`.
#[derive(Clone, Debug)]
pub struct Q4Mat {
    pub w: BufferView,
    pub ty: QuantType,
    pub rows: u32,
    pub cols: u32,
    pub out: BufferView,
    pub out_stride: u32,
    /// `w` holds the 4-row interleaved layout of .loopy-pack (`ilv_words`). Only the dense GEMV,
    /// MMA and half-staged kernels read it, and every matrix of one call must agree.
    pub ilv: bool,
}

/// Hyper-connection geometry: `res_hc [T][n_streams][d]`, `hc_li [T][hc_li_stride]` with
/// `hc_li[0..n_lr]` the low-rank part and `hc_li[n_lr..n_lr + n_streams]` the inject logits.
#[derive(Clone, Copy, Debug)]
pub struct Q4HcShape {
    pub d: u32,
    pub n_streams: u32,
    pub n_lr: u32,
    pub hc_li_stride: u32,
    pub eps: f32,
}

impl Q4HcShape {
    /// Qwen4-35B-A3B: d 2048, 4 streams, low rank 256, `hc_li` stride 260, eps 1e-6.
    pub fn qwen4(d: u32, n_streams: u32, n_lr: u32, eps: f32) -> Self {
        Self { d, n_streams, n_lr, hc_li_stride: n_lr + n_streams, eps }
    }
}

/// Output epilogue of `gemv_multi` / `gemm_prefill`.
#[derive(Clone, Debug)]
pub enum Q4Epilogue {
    /// Write `y` to the matrix's `out`.
    None,
    /// `res_hc[t][s][r] += 2 * sigmoid(hc_li[t][n_lr + s]) * y[t][r]`, with `res_hc` = the
    /// matrix's `out` view. Only valid with a single matrix.
    HcCombine { hc_li: BufferView, shape: Q4HcShape },
}

/// MoE weights of one layer. Routed tensors are the full 3-D `[cols, rows, n_experts]` views.
#[derive(Clone, Debug)]
pub struct Q4MoeWeights {
    pub gate_exps: BufferView,
    pub up_exps: BufferView,
    pub down_exps: BufferView,
    /// Type of `gate_exps` and `up_exps` (always equal in this model).
    pub gu_ty: QuantType,
    pub down_ty: QuantType,
    pub sh_gate: BufferView,
    pub sh_up: BufferView,
    pub sh_down: BufferView,
    /// Type of the three shared-expert matrices.
    pub sh_ty: QuantType,
    /// `ffn_gate_inp_shexp` (F32 `[d]`).
    pub sh_inp: BufferView,
    pub d: u32,
    /// Expert FFN width; the shared expert must have the same width.
    pub ff: u32,
    pub n_experts: u32,
    pub top_k: u32,
    pub gu_packed: bool,
    pub down_packed: bool,
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Tile classes of the half-staged expert GEMM: (pairs per tile, bytes of staging memory).
/// Class 64 stages 32 rows x 64 columns twice, class 32 stages 64 x 64, class 16 stages 128 x 32.
const XMOE_CLASSES: [(u32, usize); 3] = [(64, 2 * 32 * 64 * 2), (32, 2 * 64 * 64 * 2), (16, 2 * 128 * 32 * 2)];

/// Capacities of the plan of the half-staged expert GEMM (`xmoe_plan`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XmoeDims {
    /// Tiles of class 64 the plan can list.
    pub max64: u32,
    /// Groups of 16 pairs the plan can hold.
    pub max_groups: u32,
}

impl XmoeDims {
    /// For windows of up to `max_pairs` pairs over `n_exp` experts. An expert rounds its pairs up
    /// to whole groups and takes one tile of class 64 per 4 groups, plus one for 3 groups left.
    pub fn new(max_pairs: usize, n_exp: usize) -> Self {
        let groups = max_pairs.div_ceil(16) + n_exp;
        Self { max64: ((groups + n_exp) / 4 + 1) as u32, max_groups: groups as u32 }
    }

    /// Bytes of the plan buffer.
    pub fn plan_bytes(&self) -> usize {
        (self.slot_off() as usize + 16 * self.max_groups as usize) * 4
    }

    /// Bytes of a per-group half copy of rows of `cols` values.
    pub fn half_bytes(&self, cols: u32) -> usize {
        self.max_groups as usize * cols as usize * 16 * 2
    }

    fn list_off(&self, class: usize) -> u32 {
        40 + match class {
            0 => 0,
            1 => 4 * self.max64,
            _ => 4 * self.max64 + 1024,
        }
    }

    fn slot_off(&self) -> u32 {
        40 + 4 * self.max64 + 2048
    }
}

fn ggml_id(ty: QuantType) -> u32 {
    ty as u32
}

fn check_ty(op: &str, ty: QuantType) -> Result<(), MetalError> {
    match ty {
        QuantType::F32
        | QuantType::BF16
        | QuantType::Q4_0
        | QuantType::Q4K
        | QuantType::Q5K
        | QuantType::Q6K
        | QuantType::IQ2XS
        | QuantType::IQ2S
        | QuantType::IQ3XXS
        | QuantType::IQ3S
        | QuantType::IQ4XS
        | QuantType::Q3K => Ok(()),
        other => Err(MetalError::InvalidParams(format!("{op}: unsupported weight type {other:?}"))),
    }
}

/// Bytes of threadgroup memory for the IQ grid of `ty` (16 when the type has none).
pub fn grid_bytes(ty: QuantType) -> usize {
    match ty {
        QuantType::IQ2XS => 4096,
        QuantType::IQ2S => 8192,
        QuantType::IQ3XXS => 1024,
        QuantType::IQ3S => 2048,
        _ => 16,
    }
}

/// Threadgroup bytes of the half-float table `q4q_load_hgrid` fills: 8 per uint grid word for
/// IQ3_S and 16 for IQ3_XXS, a 2 KB value table plus 2 bytes per grid entry for the IQ2 types,
/// 2 KB for Q3_K.
fn hgrid_bytes(ty: QuantType) -> usize {
    match ty {
        QuantType::IQ2XS => 2048 + 2 * 512,
        QuantType::IQ2S => 2048 + 2 * 1024,
        QuantType::Q3K => 2048,
        QuantType::IQ3XXS | QuantType::IQ3S => 4096,
        _ => 16,
    }
}

fn row_bytes(ty: QuantType, cols: u32) -> u32 {
    ty.row_bytes(cols as usize) as u32
}

/// 32-bit words per 256-column block and row of the 4-row interleaved layout (`FC_ILV`): word 0
/// holds d and the rest the GGUF block after d. `None` for types without the layout.
pub fn ilv_words(ty: QuantType) -> Option<u32> {
    match ty {
        QuantType::IQ2XS => Some(19),
        QuantType::IQ2S => Some(21),
        QuantType::IQ3XXS => Some(25),
        QuantType::IQ3S => Some(28),
        _ => None,
    }
}

/// Row stride the kernels see: in the interleaved layout a 4-row group spans 4 times this.
fn mat_row_bytes(m: &Q4Mat) -> u32 {
    match (m.ilv, ilv_words(m.ty)) {
        (true, Some(w)) => (m.cols / 256) * 4 * w,
        _ => row_bytes(m.ty, m.cols),
    }
}

/// Layout of a call's matrices: all raw or all interleaved (types with `ilv_words`, rows a
/// multiple of 4).
fn mats_ilv(op: &str, mats: &[Q4Mat]) -> Result<bool, MetalError> {
    let ilv = mats.first().is_some_and(|m| m.ilv);
    for m in mats {
        if m.ilv != ilv {
            return Err(invalid(format!("{op}: interleaved and raw matrices in one call")));
        }
        if m.ilv && (ilv_words(m.ty).is_none() || !m.rows.is_multiple_of(4)) {
            return Err(invalid(format!("{op}: no interleaved layout for {:?} with {} rows", m.ty, m.rows)));
        }
    }
    Ok(ilv)
}

fn invalid(msg: String) -> MetalError {
    MetalError::InvalidParams(msg)
}

fn check_cols(op: &str, cols: u32) -> Result<(), MetalError> {
    if cols == 0 || !cols.is_multiple_of(256) {
        return Err(invalid(format!("{op}: cols={cols} must be a positive multiple of 256")));
    }
    Ok(())
}

fn check_x(op: &str, x: &BufferView, x_stride: u32) -> Result<(), MetalError> {
    if !x.offset.is_multiple_of(16) || !x_stride.is_multiple_of(4) {
        return Err(invalid(format!(
            "{op}: activation view offset {} must be 16-byte aligned and stride {x_stride} a multiple of 4",
            x.offset
        )));
    }
    Ok(())
}

fn check_w(op: &str, w: &BufferView, ty: QuantType) -> Result<(), MetalError> {
    let align = match ty {
        QuantType::Q4K | QuantType::Q5K => 16,
        QuantType::F32 => 4,
        QuantType::BF16 => 8,
        _ => 2,
    };
    if !w.offset.is_multiple_of(align) {
        return Err(invalid(format!("{op}: weight view offset {} not {align}-byte aligned", w.offset)));
    }
    Ok(())
}

/// Number of halves (of 8 per threadgroup) that split the blocks of the same rows, picked from
/// the matrix shape only: grow until the grid has at least 256 threadgroups.
pub fn gemv_ks(rows: u32, cols: u32) -> u32 {
    ks_for(rows, cols, 2)
}

/// `gemv_ks` for kernels whose halves own `rows_per_half` rows.
fn ks_for(rows: u32, cols: u32, rows_per_half: u32) -> u32 {
    let nblk = cols / 256;
    let mut ks = 1u32;
    while ks < 8 && ks * 2 <= nblk && rows.div_ceil(rows_per_half * (8 / ks)) < 256 {
        ks *= 2;
    }
    ks
}

/// (rows, tokens, threads) of a prefill GEMM tile code (0 = the original 32x32 kernel).
pub fn gemm_tile_dims(tile: u32) -> (u32, u32, u32) {
    match tile {
        2 => (64, 32, 128),
        3 => (32, 64, 128),
        5 => (32, 128, 256),
        6 => (64, 64, 256),
        7 => (64, 128, 512),
        8 => (32, 8, 128),
        9 => (64, 8, 128),
        10 => (32, 16, 128),
        11 => (64, 16, 256),
        _ => (32, 32, 128),
    }
}

/// Threadgroup bytes of the `q4q_gemm_pf` tile memory for `nw` matrices.
fn gemm_tile_bytes(nw: u32, tm: u32, tn: u32) -> usize {
    (4 * (nw * tm * 32 + tn * 32).max(nw * tm * tn)) as usize
}

/// `LOOPY_Q4Q_GEMM_TILE` (debug): force the dense prefill GEMM tile code.
fn gemm_tile_override() -> Option<u32> {
    static V: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("LOOPY_Q4Q_GEMM_TILE").ok().and_then(|v| v.trim().parse().ok()))
}

/// Prefill GEMM tile for a matrix of `rows` outputs over `n_tok` tokens (`LOOPY_Q4Q_GEMM_TILE`
/// overrides it). Wide token tiles only pay off when the row tiles alone fill the GPU.
fn gemm_auto_tile(rows: u32, n_tok: u32) -> u32 {
    if rows < 1024 || n_tok <= 32 {
        0
    } else if n_tok >= 128 {
        5
    } else {
        3
    }
}

/// Narrow `TN = 8` / `TN = 16` MMA tile for batched decode (`5 <= n_tok <= 16`).
pub fn gemm_batch_tile(rows: u32, n_tok: u32) -> u32 {
    if n_tok <= 8 {
        if rows >= 1024 { 9 } else { 8 }
    } else if n_tok <= 16 {
        if rows >= 1024 { 11 } else { 10 }
    } else {
        gemm_auto_tile(rows, n_tok)
    }
}

/// Rows per half of `hc_down`.
const HC_DOWN_R: u32 = 4;
/// Output columns per threadgroup of `hc_up_collapse` (one per half).
const HC_UP_COLS_PER_TG: u32 = 8;

/// Function constant `n_tok` of the token-group kernels: the token group NT (1, 2, 4 or 8), so a
/// 2-token verify window does not pay for 8-token groups. Every NT gives the same per-token bits.
fn n_tok_key(n_tok: u32) -> u32 {
    match n_tok {
        0 | 1 => 1,
        2 => 2,
        3 | 4 => 4,
        _ => 8,
    }
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Qwen4QuantKernels {
    pub cache: Arc<PipelineCache>,
    /// The per-token MoE kernels read the IQ grids from constant memory instead of copying them
    /// into threadgroup memory first (function constant 2). `LOOPY_Q4_GRIDC=0` restores the copy.
    pub grid_const: bool,
    /// Load IQ2_XS / IQ2_S / IQ3_XXS lookup grids from device memory (`buffer(13)`) in MoE kernels
    /// (`LOOPY_QWEN4_GRID_DEV=1`, sets function constant 6 `Q4Q_EXP3`). Default `false`.
    pub grid_dev: bool,
    /// The grouped decode MoE kernels size the token group to each expert's entry count and read
    /// the IQ grid from constant memory (function constant 2). Same bits as the fixed 8-token
    /// group. `LOOPY_Q4_GROUPED_FIT=0` restores the fixed group and the threadgroup grid copy.
    pub grouped_fit: bool,
    /// Windows of at least this many tokens run the epilogues of the GEMV with the HcCombine
    /// epilogue, hc_down_xn and hc_up_xn one token per lane (function constant 7). Same bits.
    /// `LOOPY_Q4_PAR_EPI` (0 = never).
    pub par_epi_min: u32,
    /// Bits of experimental, bitwise-equal kernel variants for A/B runs, set as function constants
    /// 3 (bit 0), 1 (bit 1) and 6 (bit 2) on every pipeline of the suite. `LOOPY_Q4_EXP=<bits>`.
    pub exp: u32,
    /// Long windows of the Gemma 4 linears run on the half-staged GEMM (`mmh_multi`), which
    /// rounds the activations to f16. `LOOPY_Q4Q_PREFILL_F32=1` keeps them on the f32 MMA kernel.
    pub half_prefill: bool,
    /// Whether callers should split the columns of few-row matrices on `mmh_multi`
    /// (`LOOPY_Q4Q_MMH_SPLIT=0` turns it off).
    pub half_split: bool,
    dev_grid: BufferView,
}

impl Qwen4QuantKernels {
    pub fn new(cache: Arc<PipelineCache>) -> Self {
        let grid_const = std::env::var("LOOPY_Q4_GRIDC").map_or(true, |v| v.trim() != "0");
        let grid_dev = std::env::var("LOOPY_QWEN4_GRID_DEV").is_ok_and(|v| v.trim() == "1");
        let grouped_fit = std::env::var("LOOPY_Q4_GROUPED_FIT").map_or(true, |v| v.trim() != "0");
        let par_epi_min = std::env::var("LOOPY_Q4_PAR_EPI").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8);
        let raw_exp: u32 = std::env::var("LOOPY_Q4_EXP").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0);
        let exp = if grid_dev { raw_exp | 4 } else { raw_exp };
        let dev_grid_bytes = 3328 * 4;
        let dev_grid = cache
            .device()
            .alloc_shared_zeroed(dev_grid_bytes, Some("q4q_dev_grid"))
            .expect("allocate q4q_dev_grid")
            .full_view();
        {
            let key = PipelineKey {
                suite: ShaderSuite::Qwen4Quant,
                fn_name: "q4q_init_dev_grids",
                quant_type: QuantType::F32,
                quant_type_2: QuantType::F32,
                n_tok: 1,
                is_swa: exp & 1 != 0,
                k_eq_v: exp & 2 != 0,
                separate_gu: exp & 4 != 0,
                ..Default::default()
            };
            let pso = cache.get_pipeline(key).expect("compile q4q_init_dev_grids");
            let cmd = CommandBatch::begin(cache.device(), None, Some("q4q_init_dev_grids"))
                .expect("begin q4q_init_dev_grids");
            cmd.set_pipeline(&pso);
            cmd.set_view(0, &dev_grid);
            cmd.dispatch_threadgroups([13, 1, 1], [256, 1, 1]);
            cmd.commit_and_wait().expect("commit q4q_init_dev_grids");
        }
        let half_prefill = !std::env::var("LOOPY_Q4Q_PREFILL_F32").is_ok_and(|v| v.trim() == "1");
        let half_split = !std::env::var("LOOPY_Q4Q_MMH_SPLIT").is_ok_and(|v| v.trim() == "0");
        Self { cache, grid_const, grid_dev, grouped_fit, par_epi_min, exp, half_prefill, half_split, dev_grid }
    }

    fn key(&self, fn_name: &'static str, qt: QuantType, qt2: QuantType, n_tok_key: u32) -> PipelineKey {
        PipelineKey {
            suite: ShaderSuite::Qwen4Quant,
            fn_name,
            quant_type: qt,
            quant_type_2: qt2,
            n_tok: n_tok_key,
            is_swa: self.exp & 1 != 0,
            k_eq_v: self.exp & 2 != 0,
            separate_gu: self.exp & 4 != 0,
            ..Default::default()
        }
    }

    fn bind(
        &self,
        cmd: &CommandBatch<'_>,
        fn_name: &'static str,
        qt: QuantType,
        qt2: QuantType,
        n_tok_key: u32,
    ) -> Result<(), MetalError> {
        self.bind_packed(cmd, fn_name, qt, qt2, n_tok_key, false)
    }

    fn bind_packed(
        &self,
        cmd: &CommandBatch<'_>,
        fn_name: &'static str,
        qt: QuantType,
        qt2: QuantType,
        n_tok_key: u32,
        packed: bool,
    ) -> Result<(), MetalError> {
        let mut key = self.key(fn_name, qt, qt2, n_tok_key);
        key.indirect_pos = packed;
        let pso = self.cache.get_pipeline(key)?;
        cmd.set_pipeline(&pso);
        Ok(())
    }

    /// `bind` with function constant 2 (`FC_FP16_ACC`, the kernel's variant switch) set.
    fn bind_fc2_packed(
        &self,
        cmd: &CommandBatch<'_>,
        fn_name: &'static str,
        qt: QuantType,
        qt2: QuantType,
        n_tok_key: u32,
        fc2: bool,
        packed: bool,
    ) -> Result<(), MetalError> {
        let mut key = self.key(fn_name, qt, qt2, n_tok_key);
        key.fp16_acc = fc2;
        key.indirect_pos = packed;
        let pso = self.cache.get_pipeline(key)?;
        cmd.set_pipeline(&pso);
        Ok(())
    }

    /// Whether an `n_tok`-token call runs the per-lane epilogue.
    fn par_epi(&self, n_tok: u32) -> bool {
        self.par_epi_min > 0 && n_tok >= self.par_epi_min
    }

    /// `bind` with function constants 2 and 7 set.
    fn bind_fc27(
        &self,
        cmd: &CommandBatch<'_>,
        fn_name: &'static str,
        qt: QuantType,
        qt2: QuantType,
        n_tok_key: u32,
        fc2: bool,
        fc7: bool,
    ) -> Result<(), MetalError> {
        let mut key = self.key(fn_name, qt, qt2, n_tok_key);
        key.fp16_acc = fc2;
        key.use_softcap = fc7;
        let pso = self.cache.get_pipeline(key)?;
        cmd.set_pipeline(&pso);
        Ok(())
    }

    /// Threadgroup bytes of the grid slot: none when the kernel reads the grid from constant or device memory.
    fn moe_grid_bytes(&self, ty: QuantType) -> usize {
        if self.grid_const || self.grid_dev {
            16
        } else {
            grid_bytes(ty)
        }
    }

    /// Compile every pipeline variant this model needs (optional warm-up).
    pub fn warm_up(&self) -> Result<(), MetalError> {
        use QuantType::*;
        for nk in [1, 2, 4, 8] {
            for (a, b) in [(Q6K, Q6K), (Q6K, BF16), (Q4K, Q4K), (Q5K, Q5K), (F32, F32), (BF16, BF16)] {
                self.cache.get_pipeline(self.key("q4q_gemv_multi", a, b, nk))?;
            }
            for t in [Q5K, Q6K, Q4K] {
                self.cache.get_pipeline(self.key("q4q_hc_down", t, t, nk))?;
                self.cache.get_pipeline(self.key("q4q_hc_down_pf_split", t, t, 16))?;
                self.cache.get_pipeline(self.key("q4q_hc_down_pf_split", t, t, 32))?;
                self.cache.get_pipeline(self.key("q4q_hc_up_collapse", t, t, nk))?;
            }
            self.cache.get_pipeline(self.key("q4q_hc_down_pf_reduce", F32, F32, 1))?;
            self.cache.get_pipeline(self.key("q4q_lm_head_argmax_s1", Q6K, Q6K, nk))?;
        }
        for (gu, dn, sh) in [(IQ2XS, IQ2S, Q6K), (IQ2S, IQ3XXS, Q6K), (Q4K, Q4K, Q4K)] {
            for packed in [false, true] {
                if packed && matches!(gu, Q4K) {
                    continue;
                }
                let mut k = self.key("q4q_moe_gate_up", gu, sh, 1);
                k.fp16_acc = self.grid_const;
                k.indirect_pos = packed;
                self.cache.get_pipeline(k)?;
                let mut k = self.key("q4q_moe_gate_up_grouped", gu, sh, 2);
                k.fp16_acc = self.grouped_fit;
                k.indirect_pos = packed;
                self.cache.get_pipeline(k)?;
                let mut k = self.key("q4q_moe_down_combine", dn, sh, 1);
                k.fp16_acc = self.grid_const;
                k.indirect_pos = packed;
                self.cache.get_pipeline(k)?;
                let mut k = self.key("q4q_moe_down_grouped", dn, sh, 2);
                k.fp16_acc = self.grouped_fit;
                k.indirect_pos = packed;
                self.cache.get_pipeline(k)?;
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // gemv_multi
    // -----------------------------------------------------------------------

    /// Up to 4 matrices sharing the input `x[t]` (`t < n_tok`, row `t` at `t * x_stride`) in one
    /// dispatch. The matrices may use at most 2 distinct types. With `Q4Epilogue::HcCombine`
    /// there must be exactly one matrix, whose `out` is `res_hc`.
    pub fn gemv_multi(
        &self,
        cmd: &CommandBatch<'_>,
        mats: &[Q4Mat],
        x: &BufferView,
        x_stride: u32,
        n_tok: u32,
        epi: &Q4Epilogue,
    ) -> Result<(), MetalError> {
        self.gemv_multi_rows(cmd, mats, x, x_stride, n_tok, epi, 2)
    }

    /// `gemv_multi` for one token with `rows_per_half` (4, 8 or 16) rows per half instead of 2: a
    /// lane loads its inputs once per that many decoded rows. The K split follows the wider half,
    /// so the bits can differ from `gemv_multi`.
    pub fn gemv_wide(
        &self,
        cmd: &CommandBatch<'_>,
        mats: &[Q4Mat],
        x: &BufferView,
        x_stride: u32,
        rows_per_half: u32,
    ) -> Result<(), MetalError> {
        if !matches!(rows_per_half, 4 | 8 | 16) {
            return Err(invalid(format!("gemv_wide: rows_per_half={rows_per_half} (4, 8 or 16)")));
        }
        self.gemv_multi_rows(cmd, mats, x, x_stride, 1, &Q4Epilogue::None, rows_per_half)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemv_multi_rows(
        &self,
        cmd: &CommandBatch<'_>,
        mats: &[Q4Mat],
        x: &BufferView,
        x_stride: u32,
        n_tok: u32,
        epi: &Q4Epilogue,
        rph: u32,
    ) -> Result<(), MetalError> {
        let wide = rph != 2;
        if mats.is_empty() || mats.len() > 4 {
            return Err(invalid(format!("gemv_multi: {} matrices (1..=4)", mats.len())));
        }
        if n_tok == 0 {
            return Err(invalid("gemv_multi: n_tok == 0".into()));
        }
        check_x("gemv_multi", x, x_stride)?;
        let qt = mats[0].ty;
        let mut qt2 = qt;
        for m in mats {
            check_ty("gemv_multi", m.ty)?;
            check_cols("gemv_multi", m.cols)?;
            check_w("gemv_multi", &m.w, m.ty)?;
            if m.ty != qt {
                if qt2 != qt && m.ty != qt2 {
                    return Err(invalid("gemv_multi: more than 2 weight types".into()));
                }
                qt2 = m.ty;
            }
            if m.cols > x_stride && n_tok > 1 {
                return Err(invalid(format!("gemv_multi: x_stride {x_stride} < cols {}", m.cols)));
            }
        }
        let ilv = mats_ilv("gemv_multi", mats)?;
        let mut p = Q4qGemvParams { n_mats: mats.len() as u32, n_tok, x_stride, ..Default::default() };
        let mut tg = 0u32;
        for (i, m) in mats.iter().enumerate() {
            let ks = ks_for(m.rows, m.cols, rph);
            let rows_per_tg = rph * (8 / ks);
            let count = m.rows.div_ceil(rows_per_tg);
            p.m[i] = Q4qMatDesc {
                rows: m.rows,
                cols: m.cols,
                ty: ggml_id(m.ty),
                ks,
                row_bytes: mat_row_bytes(m),
                out_stride: m.out_stride,
                tg_begin: tg,
                tg_count: count,
            };
            tg += count;
        }
        let mut hc_li_view = None;
        if let Q4Epilogue::HcCombine { hc_li, shape } = epi {
            if mats.len() != 1 {
                return Err(invalid("gemv_multi: HcCombine needs exactly one matrix".into()));
            }
            p.epi = 1;
            p.hc_li_stride = shape.hc_li_stride;
            p.inj_off = shape.n_lr;
            p.res_tok_stride = shape.n_streams * shape.d;
            p.res_stream_stride = shape.d;
            p.n_streams = shape.n_streams;
            hc_li_view = Some(hc_li);
        }
        // The per-lane epilogue pays off for the HcCombine epilogue only (plain stores are cheap).
        let pe = self.par_epi(n_tok) && matches!(epi, Q4Epilogue::HcCombine { .. });
        let key = if wide { rph } else { n_tok_key(n_tok) };
        let mut pk = self.key("q4q_gemv_multi", qt, qt2, key);
        pk.fp16_acc = wide;
        pk.use_softcap = pe;
        pk.ilv = ilv;
        let pso = self.cache.get_pipeline(pk)?;
        cmd.set_pipeline(&pso);
        for i in 0..4 {
            let m = mats.get(i).unwrap_or(&mats[0]);
            cmd.set_view(i, &m.w);
            cmd.set_view(5 + i, &m.out);
        }
        cmd.set_view(4, x);
        cmd.set_view(9, hc_li_view.unwrap_or(x));
        cmd.set_bytes(10, &p);
        cmd.set_threadgroup_memory(0, hgrid_bytes(qt).max(hgrid_bytes(qt2)));
        cmd.dispatch_threadgroups([tg, 1, 1], TPG);
        Ok(())
    }

    /// Single-matrix GEMV convenience: `out[t][r] = W @ x[t]`.
    pub fn gemv(
        &self,
        cmd: &CommandBatch<'_>,
        mat: Q4Mat,
        x: &BufferView,
        x_stride: u32,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        self.gemv_multi(cmd, std::slice::from_ref(&mat), x, x_stride, n_tok, &Q4Epilogue::None)
    }

    // -----------------------------------------------------------------------
    // mma
    // -----------------------------------------------------------------------

    /// Up to 4 matrices sharing the input `x[t]` on `simdgroup_float8x8` matrices that each lane
    /// fills from its own registers (`q4q_mma`). The weights are decoded once per 8 * `rt` tokens,
    /// so a few-token window costs little more than one token. `nr` (1, 2 or 4) is the number of
    /// 8-row tiles per simdgroup, `rt` (1, 2, 4 or 8) the number of 8-token tiles, and the `nsg`
    /// simdgroups of a threadgroup split K. Token `t` has the same bits for every window, `nr`
    /// and `rt` at a fixed `nsg`, but not the bits of `gemv_multi`. `half` rounds weights and
    /// inputs to f16 inside the matrices and keeps the sums in f32.
    #[allow(clippy::too_many_arguments)]
    pub fn mma_multi_tiled(
        &self,
        cmd: &CommandBatch<'_>,
        mats: &[Q4Mat],
        x: &BufferView,
        x_stride: u32,
        n_tok: u32,
        nr: u32,
        rt: u32,
        nsg: u32,
        half: bool,
    ) -> Result<(), MetalError> {
        if mats.is_empty() || mats.len() > 4 {
            return Err(invalid(format!("mma_multi: {} matrices (1..=4)", mats.len())));
        }
        if n_tok == 0 || !matches!(nr, 1 | 2 | 4) || !matches!(rt, 1 | 2 | 4 | 8) || nsg == 0 || nsg > 32 {
            return Err(invalid(format!("mma_multi: n_tok={n_tok} nr={nr} rt={rt} nsg={nsg}")));
        }
        check_x("mma_multi", x, x_stride)?;
        let qt = mats[0].ty;
        let mut qt2 = qt;
        for m in mats {
            check_ty("mma_multi", m.ty)?;
            check_cols("mma_multi", m.cols)?;
            check_w("mma_multi", &m.w, m.ty)?;
            if m.ty != qt {
                if qt2 != qt && m.ty != qt2 {
                    return Err(invalid("mma_multi: more than 2 weight types".into()));
                }
                qt2 = m.ty;
            }
            if m.cols > x_stride && n_tok > 1 {
                return Err(invalid(format!("mma_multi: x_stride {x_stride} < cols {}", m.cols)));
            }
        }
        let mut p = Q4qGemvParams { n_mats: mats.len() as u32, n_tok, x_stride, ..Default::default() };
        let mut tg = 0u32;
        for (i, m) in mats.iter().enumerate() {
            let count = m.rows.div_ceil(8 * nr);
            p.m[i] = Q4qMatDesc {
                rows: m.rows,
                cols: m.cols,
                ty: ggml_id(m.ty),
                ks: nsg,
                row_bytes: mat_row_bytes(m),
                out_stride: m.out_stride,
                tg_begin: tg,
                tg_count: count,
            };
            tg += count;
        }
        let mut pk = self.key("q4q_mma", qt, qt2, nr + 16 * rt);
        pk.fp16_acc = half;
        pk.ilv = mats_ilv("mma_multi", mats)?;
        let pso = self.cache.get_pipeline(pk)?;
        cmd.set_pipeline(&pso);
        for i in 0..4 {
            let m = mats.get(i).unwrap_or(&mats[0]);
            cmd.set_view(i, &m.w);
            cmd.set_view(5 + i, &m.out);
        }
        cmd.set_view(4, x);
        cmd.set_bytes(10, &p);
        cmd.set_threadgroup_memory(0, hgrid_bytes(qt).max(hgrid_bytes(qt2)));
        cmd.set_threadgroup_memory(1, (nsg * nr * rt * 64 * 4) as usize);
        cmd.dispatch_threadgroups([tg, n_tok.div_ceil(8 * rt), 1], [32 * nsg, 1, 1]);
        Ok(())
    }

    /// Whether the GEMV and MMA kernels of this suite decode weights of `ty`.
    pub fn supports(ty: QuantType) -> bool {
        check_ty("", ty).is_ok()
    }

    /// Whether `mmh_multi` takes weights of `ty`: the types with 16 contiguous weights per decoded
    /// slice, Q6_K, which the kernel decodes 16 contiguous columns at a time, and Q8_0, which the
    /// GEMV and MMA kernels of this suite do not take.
    pub fn mmh_supports(ty: QuantType) -> bool {
        matches!(
            ty,
            QuantType::IQ2XS
                | QuantType::IQ2S
                | QuantType::IQ3XXS
                | QuantType::IQ3S
                | QuantType::IQ4XS
                | QuantType::Q4_0
                | QuantType::Q4K
                | QuantType::BF16
                | QuantType::F32
                | QuantType::Q6K
                | QuantType::Q8_0
        )
    }

    /// Whether `mmh_multi` takes `cols` columns of `ty` on a tile that steps over 16 * `ks`
    /// columns. Q8_0 has 32-weight blocks, so its columns only have to fill whole steps. The
    /// other types have 256-weight blocks.
    pub fn mmh_cols_ok(ty: QuantType, cols: u32, ks: u32) -> bool {
        cols != 0 && if ty == QuantType::Q8_0 { cols.is_multiple_of(16 * ks) } else { cols.is_multiple_of(256) }
    }

    /// Halves the copy of the activations of an `n_tok`-token `mmh_multi` holds.
    pub fn mmh_halves(x_stride: u32, n_tok: u32) -> usize {
        n_tok.div_ceil(64) as usize * 64 * x_stride as usize
    }

    /// Writes the f16 copy (saturated) of `n_tok` rows of `x_stride` floats in the layout
    /// `mmh_multi` reads: one block per 64 tokens, column-major inside the block. `y` holds
    /// `mmh_halves(x_stride, n_tok)` halves.
    pub fn to_half(&self, cmd: &CommandBatch<'_>, x: &BufferView, y: &BufferView, x_stride: u32, n_tok: u32) -> Result<(), MetalError> {
        if !x_stride.is_multiple_of(4) || !x.offset.is_multiple_of(16) || !y.offset.is_multiple_of(16) || n_tok == 0 {
            return Err(invalid(format!("to_half: stride {x_stride} must be a multiple of 4 and the views aligned")));
        }
        self.bind(cmd, "q4q_to_half", QuantType::F32, QuantType::F32, 0)?;
        cmd.set_view(0, x);
        cmd.set_view(1, y);
        cmd.set_bytes(2, &[n_tok, x_stride]);
        cmd.dispatch_threadgroups([(x_stride / 4).div_ceil(64), n_tok.div_ceil(4), 1], [64, 4, 1]);
        Ok(())
    }

    /// `out[t] = W * x[t]` for `n_tok` tokens and up to 4 matrices of at most 2 types on the
    /// half-staged GEMM (`q4q_mmh`), the fast path of long windows. `xh` is the f16 copy of the
    /// activations from `to_half`. The inputs are rounded to f16, IQ weights are exact (IQ4_XS
    /// nearly), other weights are rounded to f16, and products and sums are f32, so the bits
    /// differ from `mma_multi_tiled` and from `gemv_multi`. The tile does not change the bits:
    /// a threadgroup has `rg` (1 or 2) groups of 32 rows, steps over 16 * `ks` (4 or 8, `ks` 8
    /// needs `rg` 1) columns and covers 64 * `tt` tokens (`tt` 2 needs `rg` 1 and `ks` 8). With
    /// `tt` 2 a row of weights is decoded once per 128 tokens instead of once per 64.
    ///
    /// `split` = (scratch, n) cuts the columns of a single matrix into `n` chunks that separate
    /// threadgroups sum into `scratch` (`mmh_split_bytes` bytes), and a second kernel adds the
    /// chunks into the output. A matrix with few rows has few, long threadgroups, and the GPU
    /// runs part idle while the last of them finish. On an M4 Pro the 5376 x 21504 down
    /// projection of Gemma 4 31B takes 2975 us for 64 tokens unsplit and 2815 us in 4 chunks
    /// (5387 and 5320 us for 128 tokens). The chunk sums change the rounding, so the bits depend
    /// on `n`.
    #[allow(clippy::too_many_arguments)]
    pub fn mmh_multi(
        &self,
        cmd: &CommandBatch<'_>,
        mats: &[Q4Mat],
        xh: &BufferView,
        x_stride: u32,
        n_tok: u32,
        rg: u32,
        ks: u32,
        tt: u32,
        split: Option<(&BufferView, u32)>,
    ) -> Result<(), MetalError> {
        if !matches!((rg, ks, tt), (1, 4, 1) | (2, 4, 1) | (1, 8, 1) | (1, 8, 2)) {
            return Err(invalid(format!("mmh_multi: rg={rg} ks={ks} tt={tt}")));
        }
        if let Some((parts, nk)) = split {
            let m = &mats[0];
            if mats.len() != 1 || !Self::mmh_can_split(m, nk) {
                return Err(invalid(format!("mmh_multi: split {nk} of {} matrices, {} x {}", mats.len(), m.rows, m.cols)));
            }
            if parts.offset % 16 != 0 || parts.len < Self::mmh_split_bytes(m.rows, n_tok, nk) {
                return Err(invalid(format!("mmh_multi: split scratch of {} bytes at {}", parts.len, parts.offset)));
            }
        }
        if mats.is_empty() || mats.len() > 4 || n_tok == 0 {
            return Err(invalid(format!("mmh_multi: {} matrices (1..=4), n_tok={n_tok}", mats.len())));
        }
        if !xh.offset.is_multiple_of(16) || !x_stride.is_multiple_of(8) {
            return Err(invalid(format!("mmh_multi: activation offset {} / stride {x_stride}", xh.offset)));
        }
        let qt = mats[0].ty;
        let mut qt2 = qt;
        for m in mats {
            check_w("mmh_multi", &m.w, m.ty)?;
            if !Self::mmh_supports(m.ty) || !Self::mmh_cols_ok(m.ty, m.cols, ks) {
                return Err(invalid(format!("mmh_multi: {:?} weights with {} columns on tile rg={rg} ks={ks}", m.ty, m.cols)));
            }
            if m.ty != qt {
                if qt2 != qt && m.ty != qt2 {
                    return Err(invalid("mmh_multi: more than 2 weight types".into()));
                }
                qt2 = m.ty;
            }
            if m.cols > x_stride {
                return Err(invalid(format!("mmh_multi: x_stride {x_stride} < cols {}", m.cols)));
            }
        }
        let nk = split.map_or(1, |s| s.1);
        let mut p = Q4qGemvParams { n_mats: mats.len() as u32, n_tok, x_stride, k_split: nk, ..Default::default() };
        let mut tg = 0u32;
        for (i, m) in mats.iter().enumerate() {
            let count = m.rows.div_ceil(32 * rg);
            p.m[i] = Q4qMatDesc {
                rows: m.rows,
                cols: m.cols,
                ty: ggml_id(m.ty),
                ks: 0,
                row_bytes: mat_row_bytes(m),
                out_stride: m.out_stride,
                tg_begin: tg,
                tg_count: count,
            };
            tg += count;
        }
        let mut pk = self.key("q4q_mmh", qt, qt2, rg + 16 * ks + 256 * (tt - 1));
        pk.ilv = mats_ilv("mmh_multi", mats)?;
        let pso = self.cache.get_pipeline(pk)?;
        cmd.set_pipeline(&pso);
        for i in 0..4 {
            let m = mats.get(i).unwrap_or(&mats[0]);
            cmd.set_view(i, &m.w);
            cmd.set_view(5 + i, split.map_or(&m.out, |s| s.0));
        }
        cmd.set_view(4, xh);
        cmd.set_bytes(10, &p);
        cmd.set_threadgroup_memory(0, hgrid_bytes(qt).max(hgrid_bytes(qt2)));
        cmd.set_threadgroup_memory(1, (2 * 32 * rg * 16 * ks * 2) as usize);
        cmd.dispatch_threadgroups([tg, n_tok.div_ceil(64 * tt), nk], [128 * rg * tt, 1, 1]);
        if let Some((parts, nk)) = split {
            let m = &mats[0];
            cmd.memory_barrier_buffers();
            self.bind(cmd, "q4q_sum_parts", QuantType::F32, QuantType::F32, 0)?;
            cmd.set_view(0, parts);
            cmd.set_view(1, &m.out);
            cmd.set_bytes(2, &[m.rows, m.out_stride, n_tok, nk]);
            cmd.dispatch_threadgroups([(m.rows / 4).div_ceil(64), n_tok.div_ceil(4), 1], [64, 4, 1]);
        }
        Ok(())
    }

    /// Small-window half-staged GEMM (`tile_nt` in `{8, 16, 32}`, 64 rows per TG, 4 active simdgroups).
    /// Keeps 100% of MMA lanes busy during speculative verification and small-batch decode.
    pub fn mmh_small_multi(
        &self,
        cmd: &CommandBatch<'_>,
        mats: &[Q4Mat],
        xh: &BufferView,
        x_stride: u32,
        n_tok: u32,
        tile_nt: u32,
    ) -> Result<(), MetalError> {
        let mode_id = match tile_nt {
            8 => 801u32,
            16 => 802u32,
            32 => 803u32,
            other => return Err(invalid(format!("mmh_small_multi: unsupported tile_nt {other}"))),
        };
        if mats.is_empty() || mats.len() > 4 || n_tok == 0 {
            return Err(invalid(format!("mmh_small_multi: {} matrices, n_tok={n_tok}", mats.len())));
        }
        if !xh.offset.is_multiple_of(16) || !x_stride.is_multiple_of(8) {
            return Err(invalid(format!("mmh_small_multi: activation offset {} / stride {x_stride}", xh.offset)));
        }
        let qt = mats[0].ty;
        let mut qt2 = qt;
        for m in mats {
            check_w("mmh_small_multi", &m.w, m.ty)?;
            if !Self::mmh_supports(m.ty) || !Self::mmh_cols_ok(m.ty, m.cols, 4) {
                return Err(invalid(format!("mmh_small_multi: {:?} cols {}", m.ty, m.cols)));
            }
            if m.ty != qt {
                if qt2 != qt && m.ty != qt2 {
                    return Err(invalid("mmh_small_multi: more than 2 weight types".into()));
                }
                qt2 = m.ty;
            }
            if m.cols > x_stride {
                return Err(invalid(format!("mmh_small_multi: x_stride {x_stride} < cols {}", m.cols)));
            }
        }
        let mut p = Q4qGemvParams { n_mats: mats.len() as u32, n_tok, x_stride, k_split: 1, ..Default::default() };
        let mut tg = 0u32;
        for (i, m) in mats.iter().enumerate() {
            let count = m.rows.div_ceil(64);
            p.m[i] = Q4qMatDesc {
                rows: m.rows,
                cols: m.cols,
                ty: ggml_id(m.ty),
                ks: 0,
                row_bytes: mat_row_bytes(m),
                out_stride: m.out_stride,
                tg_begin: tg,
                tg_count: count,
            };
            tg += count;
        }
        let mut pk = self.key("q4q_mmh", qt, qt2, mode_id);
        pk.ilv = mats_ilv("mmh_small_multi", mats)?;
        let pso = self.cache.get_pipeline(pk)?;
        cmd.set_pipeline(&pso);
        for i in 0..4 {
            let m = mats.get(i).unwrap_or(&mats[0]);
            cmd.set_view(i, &m.w);
            cmd.set_view(5 + i, &m.out);
        }
        cmd.set_view(4, xh);
        cmd.set_bytes(10, &p);
        cmd.set_threadgroup_memory(0, hgrid_bytes(qt).max(hgrid_bytes(qt2)));
        cmd.set_threadgroup_memory(1, 2 * 64 * 64 * 2);
        cmd.dispatch_threadgroups([tg, n_tok.div_ceil(tile_nt), 1], [128, 1, 1]);
        Ok(())
    }

    /// Whether `mmh_multi` can cut the columns of `m` into `nk` chunks: whole 256-column blocks
    /// per chunk, and rows the adding kernel can take 4 at a time.
    pub fn mmh_can_split(m: &Q4Mat, nk: u32) -> bool {
        matches!(nk, 2 | 4 | 8) && m.cols.is_multiple_of(256 * nk) && m.rows.is_multiple_of(4) && m.out_stride.is_multiple_of(4) && m.out.offset.is_multiple_of(16)
    }

    /// Bytes of the scratch a split `mmh_multi` needs.
    pub fn mmh_split_bytes(rows: u32, n_tok: u32, nk: u32) -> usize {
        nk as usize * n_tok as usize * rows as usize * 4
    }

    // -----------------------------------------------------------------------
    // Half-staged expert GEMM of prefill windows (Gemma 4 grouped MoE)
    // -----------------------------------------------------------------------

    /// Whether the half-staged expert kernels (`xmoe_gate_up`, `xmoe_down`) take a matrix of
    /// `ty` with `cols` columns.
    pub fn xmoe_type_ok(ty: QuantType, cols: u32) -> bool {
        match ty {
            QuantType::IQ2XS | QuantType::IQ2S | QuantType::IQ3XXS | QuantType::IQ3S | QuantType::IQ4XS => cols.is_multiple_of(256),
            QuantType::IQ4NL | QuantType::Q8_0 => cols.is_multiple_of(64),
            _ => false,
        }
    }

    /// Groups the pairs of a window by expert and writes the tile lists of the half-staged
    /// expert GEMM into `xp` (`dims.plan_bytes()`), the indirect grids of the kernels that
    /// follow, and into `iplan` (an `Ink2MoePrefillPlan`), `pair_tok` and `pair_kslot` the lists
    /// of the experts with at most `gv_max` pairs, which the Inkling 2 GEMV kernels run on grids
    /// (experts, `gv_gu_y`) and (experts, `gv_dn_y`). `exp_ids` holds `n_tok * top_k` expert ids
    /// below `n_exp` (at most 256), distinct per token.
    ///
    /// One threadgroup, one thread per expert, pairs in window order inside an expert.
    #[allow(clippy::too_many_arguments)]
    pub fn xmoe_plan(
        &self,
        cmd: &CommandBatch<'_>,
        exp_ids: &BufferView,
        iplan: &BufferView,
        pair_tok: &BufferView,
        pair_kslot: &BufferView,
        xp: &BufferView,
        dims: XmoeDims,
        n_tok: u32,
        n_exp: u32,
        top_k: u32,
        gv_max: u32,
        d: u32,
        ff: u32,
        gv_gu_y: u32,
        gv_dn_y: u32,
    ) -> Result<(), MetalError> {
        let pairs = n_tok as usize * top_k as usize;
        let need = XmoeDims::new(pairs, n_exp as usize);
        if n_exp > 256 || n_tok == 0 || need.max64 > dims.max64 || need.max_groups > dims.max_groups || xp.len < dims.plan_bytes() {
            return Err(invalid(format!("xmoe_plan: n_tok={n_tok} top_k={top_k} n_exp={n_exp} does not fit {dims:?}")));
        }
        let p = [
            n_tok,
            n_exp,
            top_k,
            gv_max,
            ff.div_ceil(16),
            ff.div_ceil(32),
            ff.div_ceil(64),
            d.div_ceil(32),
            d.div_ceil(64),
            d.div_ceil(128),
            gv_gu_y,
            gv_dn_y,
            d.div_ceil(256),
            dims.max64,
            dims.max_groups,
        ];
        self.bind(cmd, "q4q_xplan", QuantType::F32, QuantType::F32, 0)?;
        cmd.set_view(0, exp_ids);
        cmd.set_view(1, iplan);
        cmd.set_view(2, pair_tok);
        cmd.set_view(3, pair_kslot);
        cmd.set_view(4, xp);
        cmd.set_bytes(5, &p);
        cmd.dispatch_threadgroups([1, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// Half copy of the inputs of the planned tiles: `xg[(group * d + k) * 16 + slot]`
    /// (`dims.half_bytes(d)`), from `x` with `x_stride` floats per token.
    #[allow(clippy::too_many_arguments)]
    pub fn xmoe_gather(
        &self,
        cmd: &CommandBatch<'_>,
        x: &BufferView,
        xp: &BufferView,
        xg: &BufferView,
        dims: XmoeDims,
        d: u32,
        x_stride: u32,
        top_k: u32,
    ) -> Result<(), MetalError> {
        check_x("xmoe_gather", x, x_stride)?;
        if !d.is_multiple_of(4) || !xg.offset.is_multiple_of(16) || xg.len < dims.half_bytes(d) {
            return Err(invalid(format!("xmoe_gather: d={d}, {} bytes of halves", xg.len)));
        }
        let p = [d, 0, top_k, 0, 0, 0, dims.slot_off(), x_stride];
        self.bind(cmd, "q4q_xgather", QuantType::F32, QuantType::F32, 0)?;
        cmd.set_view(0, x);
        cmd.set_view(1, xp);
        cmd.set_view(2, xg);
        cmd.set_bytes(3, &p);
        cmd.dispatch_indirect(&xp.buffer, xp.offset, [64, 4, 1]);
        Ok(())
    }

    /// Gate/up of the planned tiles on raw GGUF rows (`[n_exp][2 ff][d]`, gate rows first):
    /// `ih[(group * ff + j) * 16 + slot] = gelu(Wg[e] x) * (Wu[e] x)` as halves
    /// (`dims.half_bytes(ff)`), the input layout of `xmoe_down`. Weights are staged as in
    /// `mmh_multi`: IQ weights exact, inputs rounded to f16, products and sums f32.
    #[allow(clippy::too_many_arguments)]
    pub fn xmoe_gate_up(
        &self,
        cmd: &CommandBatch<'_>,
        ty: QuantType,
        gu_exps: &BufferView,
        xg: &BufferView,
        xp: &BufferView,
        ih: &BufferView,
        dims: XmoeDims,
        d: u32,
        ff: u32,
        top_k: u32,
    ) -> Result<(), MetalError> {
        check_w("xmoe_gate_up", gu_exps, ty)?;
        if !Self::xmoe_type_ok(ty, d) || ff == 0 || !xg.offset.is_multiple_of(16) || !ih.offset.is_multiple_of(16) || ih.len < dims.half_bytes(ff) {
            return Err(invalid(format!("xmoe_gate_up: {ty:?} experts of 2 x {ff} x {d}")));
        }
        let rb = row_bytes(ty, d);
        for (i, class) in XMOE_CLASSES.iter().enumerate() {
            let p = [d, ff, top_k, rb, 2 * ff * rb, dims.list_off(i), dims.slot_off(), 0];
            self.bind(cmd, "q4q_xgate_up", ty, ty, class.0)?;
            cmd.set_view(0, gu_exps);
            cmd.set_view(1, xg);
            cmd.set_view(2, xp);
            cmd.set_view(3, ih);
            cmd.set_bytes(4, &p);
            cmd.set_threadgroup_memory(0, hgrid_bytes(ty));
            cmd.set_threadgroup_memory(1, class.1);
            cmd.dispatch_indirect(&xp.buffer, xp.offset + 16 * (1 + i), TPG);
        }
        Ok(())
    }

    /// Down of the planned tiles on raw GGUF rows (`[n_exp][d][ff]`):
    /// `out[(t * top_k + k) * d + row] = Wd[e] ih`, unweighted, for every pair of a planned tile.
    #[allow(clippy::too_many_arguments)]
    pub fn xmoe_down(
        &self,
        cmd: &CommandBatch<'_>,
        ty: QuantType,
        down_exps: &BufferView,
        ih: &BufferView,
        xp: &BufferView,
        out: &BufferView,
        dims: XmoeDims,
        d: u32,
        ff: u32,
        top_k: u32,
    ) -> Result<(), MetalError> {
        check_w("xmoe_down", down_exps, ty)?;
        if !Self::xmoe_type_ok(ty, ff) || d == 0 || !ih.offset.is_multiple_of(16) || !out.offset.is_multiple_of(4) {
            return Err(invalid(format!("xmoe_down: {ty:?} experts of {d} x {ff}")));
        }
        let rb = row_bytes(ty, ff);
        for (i, class) in XMOE_CLASSES.iter().enumerate() {
            let p = [ff, d, top_k, rb, d * rb, dims.list_off(i), dims.slot_off(), 0];
            self.bind(cmd, "q4q_xdown", ty, ty, class.0)?;
            cmd.set_view(0, down_exps);
            cmd.set_view(1, ih);
            cmd.set_view(2, xp);
            cmd.set_view(3, out);
            cmd.set_bytes(4, &p);
            cmd.set_threadgroup_memory(0, hgrid_bytes(ty));
            cmd.set_threadgroup_memory(1, class.1);
            cmd.dispatch_indirect(&xp.buffer, xp.offset + 16 * (4 + i), TPG);
        }
        Ok(())
    }

    /// `out[t * out_stride + i]` = the sum over `k` of `partial[(t * top_k + k) * d + i] *
    /// wts[t * top_k + k]` in slot order, four columns per thread.
    #[allow(clippy::too_many_arguments)]
    pub fn xmoe_combine(
        &self,
        cmd: &CommandBatch<'_>,
        partial: &BufferView,
        wts: &BufferView,
        out: &BufferView,
        n_tok: u32,
        d: u32,
        top_k: u32,
        out_stride: u32,
    ) -> Result<(), MetalError> {
        if !d.is_multiple_of(4) || !out_stride.is_multiple_of(4) || !partial.offset.is_multiple_of(16) || !out.offset.is_multiple_of(16) || n_tok == 0 {
            return Err(invalid(format!("xmoe_combine: d={d} out_stride={out_stride} must be multiples of 4 and the views aligned")));
        }
        self.bind(cmd, "q4q_xcombine", QuantType::F32, QuantType::F32, 0)?;
        cmd.set_view(0, partial);
        cmd.set_view(1, wts);
        cmd.set_view(2, out);
        cmd.set_bytes(3, &[n_tok, d, top_k, out_stride]);
        cmd.dispatch_threadgroups([(d / 4).div_ceil(64), n_tok.div_ceil(4), 1], [64, 4, 1]);
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Hyper-connections
    // -----------------------------------------------------------------------

    fn hc_params(shape: &Q4HcShape, n_tok: u32) -> Result<Q4qHcParams, MetalError> {
        if shape.n_streams != 4 {
            return Err(invalid(format!("hc: n_streams={} (kernels need 4)", shape.n_streams)));
        }
        if !shape.d.is_power_of_two() || !shape.d.is_multiple_of(256) {
            return Err(invalid(format!("hc: d={} must be a power of two >= 256", shape.d)));
        }
        if shape.n_lr == 0 || shape.n_lr > 256 || !shape.n_lr.is_multiple_of(256) {
            return Err(invalid(format!("hc: n_lr={} must be 256", shape.n_lr)));
        }
        Ok(Q4qHcParams {
            n_tok,
            d: shape.d,
            d_shift: shape.d.trailing_zeros(),
            n_streams: shape.n_streams,
            res_tok_stride: shape.n_streams * shape.d,
            hc_li_stride: shape.hc_li_stride,
            n_lr: shape.n_lr,
            eps: shape.eps,
            scale: 1.0 / shape.n_streams as f32,
            ..Default::default()
        })
    }

    fn set_hc_down_layout(p: &mut Q4qHcParams, w_down: &Q4Weight, n_out: u32, shape: &Q4HcShape) {
        p.n_out = n_out;
        if w_down.packed {
            let stream_rb = row_bytes(w_down.ty, shape.d);
            p.row_bytes = stream_rb;
            p.stream_stride = (n_out * stream_rb).div_ceil(64) * 64;
        } else {
            p.row_bytes = row_bytes(w_down.ty, shape.n_streams * shape.d);
            p.stream_stride = 0;
        }
    }

    fn set_hc_up_layout(p: &mut Q4qHcParams, w_up: &Q4Weight, shape: &Q4HcShape) {
        p.row_bytes = row_bytes(w_up.ty, shape.n_lr);
        p.stream_stride = u32::from(w_up.packed);
    }

    /// `hc_li[t][r] = (1/hc) * (W_down @ GroupedRMSNorm(res_hc[t]))[r]` for `r < n_out`.
    pub fn hc_down(
        &self,
        cmd: &CommandBatch<'_>,
        res_hc: &BufferView,
        norm_w: &BufferView,
        w_down: &Q4Weight,
        hc_li: &BufferView,
        n_out: u32,
        shape: &Q4HcShape,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        self.hc_down_inv(cmd, res_hc, norm_w, w_down, hc_li, n_out, shape, n_tok, None)
    }

    /// `hc_down` that also writes the grouped inverse RMS of each token (`inv_out [T][4]` f32),
    /// so `hc_up_collapse_inv` on the same `res_hc` can skip recomputing it.
    pub fn hc_down_inv(
        &self,
        cmd: &CommandBatch<'_>,
        res_hc: &BufferView,
        norm_w: &BufferView,
        w_down: &Q4Weight,
        hc_li: &BufferView,
        n_out: u32,
        shape: &Q4HcShape,
        n_tok: u32,
        inv_out: Option<&BufferView>,
    ) -> Result<(), MetalError> {
        check_ty("hc_down", w_down.ty)?;
        check_w("hc_down", &w_down.view, w_down.ty)?;
        check_x("hc_down", res_hc, 4)?;
        if n_tok == 0 {
            return Err(invalid("hc_down: n_tok == 0".into()));
        }
        let mut p = Self::hc_params(shape, n_tok)?;
        let cols = shape.n_streams * shape.d;
        Self::set_hc_down_layout(&mut p, w_down, n_out, shape);
        p.ks = ks_for(n_out, cols, HC_DOWN_R);
        let rows_per_tg = HC_DOWN_R * (8 / p.ks);
        self.bind(cmd, "q4q_hc_down", w_down.ty, w_down.ty, n_tok_key(n_tok))?;
        cmd.set_view(0, &w_down.view);
        cmd.set_view(1, res_hc);
        cmd.set_view(2, norm_w);
        cmd.set_view(3, hc_li);
        p.inv_buf = inv_out.is_some() as u32;
        if let Some(v) = inv_out {
            if v.len < n_tok as usize * 16 {
                return Err(invalid(format!("hc_down inv_out: {} bytes < n_tok * 16", v.len)));
            }
        }
        cmd.set_bytes(4, &p);
        cmd.set_view(5, inv_out.unwrap_or(hc_li));
        cmd.set_threadgroup_memory(0, grid_bytes(w_down.ty));
        cmd.dispatch_threadgroups([n_out.div_ceil(rows_per_tg), 1, 1], TPG);
        Ok(())
    }

    /// `cur[t][j] = (1/hc) * sum_s xn[t][s][j] * sigmoid((W_up @ SiLU(hc_li[t][0..n_lr]))[s*d + j])`.
    pub fn hc_up_collapse(
        &self,
        cmd: &CommandBatch<'_>,
        res_hc: &BufferView,
        norm_w: &BufferView,
        hc_li: &BufferView,
        w_up: &Q4Weight,
        cur: &BufferView,
        cur_stride: u32,
        shape: &Q4HcShape,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        self.hc_up_collapse_inv(cmd, res_hc, norm_w, hc_li, w_up, cur, cur_stride, shape, n_tok, None)
    }

    /// `hc_up_collapse` that reads the inverse RMS `hc_down_inv` wrote (`inv_in [T][4]`).
    pub fn hc_up_collapse_inv(
        &self,
        cmd: &CommandBatch<'_>,
        res_hc: &BufferView,
        norm_w: &BufferView,
        hc_li: &BufferView,
        w_up: &Q4Weight,
        cur: &BufferView,
        cur_stride: u32,
        shape: &Q4HcShape,
        n_tok: u32,
        inv_in: Option<&BufferView>,
    ) -> Result<(), MetalError> {
        check_ty("hc_up_collapse", w_up.ty)?;
        check_w("hc_up_collapse", &w_up.view, w_up.ty)?;
        check_x("hc_up_collapse", res_hc, 4)?;
        if n_tok == 0 {
            return Err(invalid("hc_up_collapse: n_tok == 0".into()));
        }
        let mut p = Self::hc_params(shape, n_tok)?;
        Self::set_hc_up_layout(&mut p, w_up, shape);
        p.out_stride = cur_stride;
        p.ks = 1;
        if !shape.d.is_multiple_of(HC_UP_COLS_PER_TG) {
            return Err(invalid("hc_up_collapse: d must be a multiple of 8".into()));
        }
        self.bind(cmd, "q4q_hc_up_collapse", w_up.ty, w_up.ty, n_tok_key(n_tok))?;
        cmd.set_view(0, &w_up.view);
        cmd.set_view(1, res_hc);
        cmd.set_view(2, norm_w);
        cmd.set_view(3, hc_li);
        cmd.set_view(4, cur);
        p.inv_buf = inv_in.is_some() as u32;
        if let Some(v) = inv_in {
            if v.len < n_tok as usize * 16 {
                return Err(invalid(format!("hc_up_collapse inv_in: {} bytes < n_tok * 16", v.len)));
            }
        }
        cmd.set_bytes(5, &p);
        cmd.set_view(6, inv_in.unwrap_or(hc_li));
        cmd.set_threadgroup_memory(0, grid_bytes(w_up.ty));
        cmd.dispatch_threadgroups([shape.d / HC_UP_COLS_PER_TG, 1, 1], TPG);
        Ok(())
    }

    /// Decode HC, step 1 of 3: `xn[t] = GroupedRMSNorm(res_hc[t]) * norm_w` (`[T][n_streams * d]`)
    /// and the inverse RMS `inv_out [T][4]`, with the arithmetic of `hc_down`'s on-the-fly norm.
    pub fn hc_norm(
        &self,
        cmd: &CommandBatch<'_>,
        res_hc: &BufferView,
        norm_w: &BufferView,
        xn: &BufferView,
        inv_out: &BufferView,
        shape: &Q4HcShape,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        check_x("hc_norm", res_hc, 4)?;
        if n_tok == 0 || xn.len < (n_tok * shape.n_streams * shape.d) as usize * 4 || inv_out.len < n_tok as usize * 16 {
            return Err(invalid(format!("hc_norm: n_tok={n_tok} or short xn/inv buffers")));
        }
        let p = Self::hc_params(shape, n_tok)?;
        self.bind(cmd, "q4q_hc_norm", QuantType::F32, QuantType::F32, 1)?;
        cmd.set_view(0, res_hc);
        cmd.set_view(1, norm_w);
        cmd.set_view(2, xn);
        cmd.set_view(3, inv_out);
        cmd.set_bytes(4, &p);
        cmd.dispatch_threadgroups([shape.n_streams, 8, n_tok], [32, 1, 1]);
        Ok(())
    }

    /// Decode HC, step 2 of 3: `hc_li[t][r] = (1/hc) * (W_down @ xn[t])[r]` and
    /// `lo[t][r] = SiLU(hc_li[t][r])` for `r < n_lr` (`lo [T][n_lr]`). Bitwise equal to `hc_down`;
    /// `rows_per_half` (1, 2 or 4) only changes the grid.
    pub fn hc_down_xn(
        &self,
        cmd: &CommandBatch<'_>,
        xn: &BufferView,
        w_down: &Q4Weight,
        hc_li: &BufferView,
        lo: &BufferView,
        n_out: u32,
        shape: &Q4HcShape,
        n_tok: u32,
        rows_per_half: u32,
    ) -> Result<(), MetalError> {
        check_ty("hc_down_xn", w_down.ty)?;
        check_w("hc_down_xn", &w_down.view, w_down.ty)?;
        check_x("hc_down_xn", xn, 4)?;
        if n_tok == 0 || !matches!(rows_per_half, 1 | 2 | 4) {
            return Err(invalid(format!("hc_down_xn: n_tok={n_tok} rows_per_half={rows_per_half}")));
        }
        let mut p = Self::hc_params(shape, n_tok)?;
        let cols = shape.n_streams * shape.d;
        Self::set_hc_down_layout(&mut p, w_down, n_out, shape);
        // Same block split as hc_down, so every row gets the same reduction order.
        p.ks = ks_for(n_out, cols, HC_DOWN_R);
        p.r = rows_per_half;
        let rows_per_tg = rows_per_half * (8 / p.ks);
        self.bind_fc27(cmd, "q4q_hc_down_xn", w_down.ty, w_down.ty, n_tok_key(n_tok), false, self.par_epi(n_tok))?;
        cmd.set_view(0, &w_down.view);
        cmd.set_view(1, xn);
        cmd.set_view(2, hc_li);
        cmd.set_view(3, lo);
        cmd.set_bytes(4, &p);
        cmd.set_threadgroup_memory(0, grid_bytes(w_down.ty));
        cmd.dispatch_threadgroups([n_out.div_ceil(rows_per_tg), 1, 1], TPG);
        Ok(())
    }

    /// Decode HC, step 3 of 3: `cur[t][j] = (1/hc) * sum_s xn[t][s][j] * sigmoid((W_up @ lo[t])[s*d + j])`.
    /// Bitwise equal to `hc_up_collapse`.
    pub fn hc_up_xn(
        &self,
        cmd: &CommandBatch<'_>,
        xn: &BufferView,
        lo: &BufferView,
        w_up: &Q4Weight,
        cur: &BufferView,
        cur_stride: u32,
        shape: &Q4HcShape,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        check_ty("hc_up_xn", w_up.ty)?;
        check_w("hc_up_xn", &w_up.view, w_up.ty)?;
        check_x("hc_up_xn", lo, 4)?;
        if n_tok == 0 || !shape.d.is_multiple_of(HC_UP_COLS_PER_TG) {
            return Err(invalid(format!("hc_up_xn: n_tok={n_tok} d={}", shape.d)));
        }
        let mut p = Self::hc_params(shape, n_tok)?;
        Self::set_hc_up_layout(&mut p, w_up, shape);
        p.out_stride = cur_stride;
        p.ks = 1;
        self.bind_fc27(cmd, "q4q_hc_up_xn", w_up.ty, w_up.ty, n_tok_key(n_tok), false, self.par_epi(n_tok))?;
        cmd.set_view(0, &w_up.view);
        cmd.set_view(1, xn);
        cmd.set_view(2, lo);
        cmd.set_view(3, cur);
        cmd.set_bytes(4, &p);
        cmd.set_threadgroup_memory(0, grid_bytes(w_up.ty));
        cmd.dispatch_threadgroups([shape.d / HC_UP_COLS_PER_TG, 1, 1], TPG);
        Ok(())
    }

    /// Decode HC split by stream, step 1 of 2: the stream partials
    /// `part[t][s][r] = W_down[r][s*d..(s+1)*d] . (res_hc[t][s] * norm_w[s])` (`[T][4][hc_li_stride]`)
    /// and the inverse RMS `inv_out [T][4]` (the bits of `hc_down_inv`). Every (stream, row tile)
    /// is its own threadgroup. `rows_per_half` (1, 2 or 4) only changes the grid; `ks` (1, 2, 4
    /// or 8 halves per row, splitting the 8 blocks of a stream) sets the summation order, so the
    /// engine keeps it fixed for every window size.
    pub fn hcs_down(
        &self,
        cmd: &CommandBatch<'_>,
        res_hc: &BufferView,
        norm_w: &BufferView,
        w_down: &Q4Weight,
        part: &BufferView,
        inv_out: &BufferView,
        n_out: u32,
        shape: &Q4HcShape,
        n_tok: u32,
        rows_per_half: u32,
        ks: u32,
    ) -> Result<(), MetalError> {
        check_ty("hcs_down", w_down.ty)?;
        check_w("hcs_down", &w_down.view, w_down.ty)?;
        check_x("hcs_down", res_hc, 4)?;
        let mut p = Self::hc_params(shape, n_tok)?;
        if n_tok == 0 || !matches!(rows_per_half, 1 | 2 | 4) || !matches!(ks, 1 | 2 | 4 | 8) || ks > shape.d / 256 {
            return Err(invalid(format!("hcs_down: n_tok={n_tok} rows_per_half={rows_per_half} ks={ks}")));
        }
        if part.len < (n_tok * 4 * shape.hc_li_stride) as usize * 4 || inv_out.len < n_tok as usize * 16 {
            return Err(invalid("hcs_down: short part/inv buffers".into()));
        }
        Self::set_hc_down_layout(&mut p, w_down, n_out, shape);
        p.ks = ks;
        p.r = rows_per_half;
        let rows_per_tg = rows_per_half * (8 / ks);
        let n_tiles = n_out.div_ceil(rows_per_tg);
        self.bind_fc27(cmd, "q4q_hcs_down", w_down.ty, w_down.ty, n_tok_key(n_tok), false, self.par_epi(n_tok))?;
        cmd.set_view(0, &w_down.view);
        cmd.set_view(1, res_hc);
        cmd.set_view(2, norm_w);
        cmd.set_view(3, part);
        cmd.set_bytes(4, &p);
        cmd.set_view(5, inv_out);
        cmd.set_threadgroup_memory(0, grid_bytes(w_down.ty));
        cmd.dispatch_threadgroups([1 + shape.n_streams * n_tiles, 1, 1], TPG);
        Ok(())
    }

    /// Run both projections in one dispatch. The last down group and any ready helpers
    /// share the up tiles. A zero poll budget leaves all tiles to the last down group.
    /// Each overlapping call needs its own four-word sync slot, zero on entry and exit.
    /// Word 2 stays set if the number of tile claims falls outside the valid range.
    /// With `lo` scratch the last down group computes SiLU once for all up tiles.
    pub fn hcs_fused(
        &self,
        cmd: &CommandBatch<'_>,
        res_hc: &BufferView,
        norm_w: &BufferView,
        w_down: &Q4Weight,
        w_up: &Q4Weight,
        part: &BufferView,
        inv: &BufferView,
        hc_li: &BufferView,
        cur: &BufferView,
        cur_stride: u32,
        n_out: u32,
        shape: &Q4HcShape,
        n_tok: u32,
        rows_per_half: u32,
        ks: u32,
        up_cols: u32,
        lo: Option<&BufferView>,
        sync: &BufferView,
        slot: u32,
        spin_cap: u32,
    ) -> Result<(), MetalError> {
        check_ty("hcs_fused", w_down.ty)?;
        check_w("hcs_fused", &w_down.view, w_down.ty)?;
        check_w("hcs_fused", &w_up.view, w_up.ty)?;
        check_x("hcs_fused", res_hc, 4)?;
        if w_up.ty != w_down.ty {
            return Err(invalid("hcs_fused: down and up types differ".into()));
        }
        if n_tok == 0 || !matches!(rows_per_half, 1 | 2 | 4) || !matches!(ks, 1 | 2 | 4 | 8) || ks > shape.d / 256 {
            return Err(invalid(format!("hcs_fused: n_tok={n_tok} rows_per_half={rows_per_half} ks={ks}")));
        }
        Self::check_up_cols("hcs_fused", up_cols, n_tok)?;
        if lo.is_some_and(|l| l.len < (n_tok * shape.n_lr) as usize * 4) {
            return Err(invalid("hcs_fused: short lo buffer".into()));
        }
        if part.len < (n_tok * 4 * shape.hc_li_stride) as usize * 4 || inv.len < n_tok as usize * 16 || sync.len < (slot as usize + 1) * 16 {
            return Err(invalid("hcs_fused: short part/inv/sync buffers".into()));
        }
        if !shape.d.is_multiple_of(4 * HC_UP_COLS_PER_TG) || n_out < shape.n_lr || n_out > shape.hc_li_stride || n_out - shape.n_lr > 128 {
            return Err(invalid(format!("hcs_fused: d={} n_out={n_out}", shape.d)));
        }
        let mut p = Self::hc_params(shape, n_tok)?;
        Self::set_hc_down_layout(&mut p, w_down, n_out, shape);
        p.ks = ks;
        p.r = rows_per_half;
        let mut pu = Self::hc_params(shape, n_tok)?;
        pu.n_out = n_out;
        Self::set_hc_up_layout(&mut pu, w_up, shape);
        pu.out_stride = cur_stride;
        pu.ks = 1;
        pu.r = up_cols;
        let rows_per_tg = rows_per_half * (8 / ks);
        let n_dn = 1 + shape.n_streams * n_out.div_ceil(rows_per_tg);
        let n_up = shape.d / (HC_UP_COLS_PER_TG * up_cols);
        // Older callers requested millions of polls. Let the GPU schedule producers promptly.
        let sy: [u32; 5] = [slot, n_dn, n_up, spin_cap.min(Q4Q_HC_MAX_POLLS), lo.is_some() as u32];
        self.bind_fc27(cmd, "q4q_hcs_fused", w_down.ty, w_down.ty, n_tok_key(n_tok), false, self.par_epi(n_tok))?;
        cmd.set_view(0, &w_down.view);
        cmd.set_view(1, res_hc);
        cmd.set_view(2, norm_w);
        cmd.set_view(3, part);
        cmd.set_bytes(4, &p);
        cmd.set_view(5, inv);
        cmd.set_view(6, &w_up.view);
        cmd.set_view(7, cur);
        cmd.set_view(8, hc_li);
        cmd.set_view(9, sync);
        cmd.set_bytes(10, &pu);
        cmd.set_bytes(11, &sy);
        cmd.set_view(12, lo.unwrap_or(part));
        cmd.set_threadgroup_memory(0, grid_bytes(w_down.ty));
        cmd.dispatch_threadgroups([n_dn + n_up, 1, 1], TPG);
        Ok(())
    }

    /// `hcs_down` whose last threadgroup to finish also writes `hc_li` (all `n_out` rows) and
    /// `lo = SiLU(hc_li[.., 0..n_lr])` (`[n_tok][n_lr]`) for `hcs_up_lo`. `sync` and `slot` as in
    /// `hcs_fused` (the slot's counter is zero on entry and on exit). Same bits as hcs_down +
    /// hcs_up.
    pub fn hcs_down_fin(
        &self,
        cmd: &CommandBatch<'_>,
        res_hc: &BufferView,
        norm_w: &BufferView,
        w_down: &Q4Weight,
        part: &BufferView,
        inv_out: &BufferView,
        lo: &BufferView,
        hc_li: &BufferView,
        n_out: u32,
        shape: &Q4HcShape,
        n_tok: u32,
        rows_per_half: u32,
        ks: u32,
        sync: &BufferView,
        slot: u32,
    ) -> Result<(), MetalError> {
        check_ty("hcs_down_fin", w_down.ty)?;
        check_w("hcs_down_fin", &w_down.view, w_down.ty)?;
        check_x("hcs_down_fin", res_hc, 4)?;
        let mut p = Self::hc_params(shape, n_tok)?;
        if n_tok == 0 || !matches!(rows_per_half, 1 | 2 | 4) || !matches!(ks, 1 | 2 | 4 | 8) || ks > shape.d / 256 {
            return Err(invalid(format!("hcs_down_fin: n_tok={n_tok} rows_per_half={rows_per_half} ks={ks}")));
        }
        if n_out < shape.n_lr || n_out > shape.hc_li_stride {
            return Err(invalid(format!("hcs_down_fin: n_out={n_out}")));
        }
        if part.len < (n_tok * 4 * shape.hc_li_stride) as usize * 4
            || inv_out.len < n_tok as usize * 16
            || lo.len < (n_tok * shape.n_lr) as usize * 4
            || hc_li.len < (n_tok * shape.hc_li_stride) as usize * 4
            || sync.len < (slot as usize + 1) * 16
        {
            return Err(invalid("hcs_down_fin: short part/inv/lo/hc_li/sync buffers".into()));
        }
        Self::set_hc_down_layout(&mut p, w_down, n_out, shape);
        p.ks = ks;
        p.r = rows_per_half;
        let rows_per_tg = rows_per_half * (8 / ks);
        let n_dn = 1 + shape.n_streams * n_out.div_ceil(rows_per_tg);
        let sy: [u32; 5] = [slot, n_dn, 0, 0, 0];
        self.bind_fc27(cmd, "q4q_hcs_down_fin", w_down.ty, w_down.ty, n_tok_key(n_tok), false, self.par_epi(n_tok))?;
        cmd.set_view(0, &w_down.view);
        cmd.set_view(1, res_hc);
        cmd.set_view(2, norm_w);
        cmd.set_view(3, part);
        cmd.set_bytes(4, &p);
        cmd.set_view(5, inv_out);
        cmd.set_view(6, lo);
        cmd.set_view(7, hc_li);
        cmd.set_view(8, sync);
        cmd.set_bytes(9, &sy);
        cmd.set_threadgroup_memory(0, grid_bytes(w_down.ty));
        cmd.dispatch_threadgroups([n_dn, 1, 1], TPG);
        Ok(())
    }

    /// The up half after `hcs_down_fin`: the GEMV on `lo` (`[n_tok][n_lr]`) and the collapse into
    /// `cur`, as in `hcs_up`. `up_cols` as in `hcs_up`.
    pub fn hcs_up_lo(
        &self,
        cmd: &CommandBatch<'_>,
        res_hc: &BufferView,
        norm_w: &BufferView,
        lo: &BufferView,
        inv_in: &BufferView,
        w_up: &Q4Weight,
        cur: &BufferView,
        cur_stride: u32,
        shape: &Q4HcShape,
        n_tok: u32,
        up_cols: u32,
    ) -> Result<(), MetalError> {
        check_ty("hcs_up_lo", w_up.ty)?;
        check_w("hcs_up_lo", &w_up.view, w_up.ty)?;
        check_x("hcs_up_lo", res_hc, 4)?;
        if n_tok == 0 || !shape.d.is_multiple_of(4 * HC_UP_COLS_PER_TG) {
            return Err(invalid(format!("hcs_up_lo: n_tok={n_tok} d={}", shape.d)));
        }
        Self::check_up_cols("hcs_up_lo", up_cols, n_tok)?;
        let mut p = Self::hc_params(shape, n_tok)?;
        Self::set_hc_up_layout(&mut p, w_up, shape);
        p.out_stride = cur_stride;
        p.ks = 1;
        p.r = up_cols;
        self.bind_fc27(cmd, "q4q_hcs_upd", w_up.ty, w_up.ty, n_tok_key(n_tok), false, self.par_epi(n_tok))?;
        cmd.set_view(0, &w_up.view);
        cmd.set_view(1, res_hc);
        cmd.set_view(2, norm_w);
        cmd.set_view(3, lo);
        cmd.set_view(4, cur);
        cmd.set_bytes(5, &p);
        cmd.set_view(6, inv_in);
        cmd.set_threadgroup_memory(0, grid_bytes(w_up.ty));
        cmd.dispatch_threadgroups([shape.d / (HC_UP_COLS_PER_TG * up_cols), 1, 1], TPG);
        Ok(())
    }

    /// Decode HC split by stream, step 2 of 2: `hc_li[t][r] = (1/hc) * sum_s inv[t][s] * part[t][s][r]`
    /// (stream order) for `r < n_out`, then `cur` as in `hc_up_collapse_inv`. Each half owns
    /// `up_cols` output columns (1, 2, or 4 for windows of at most 4 tokens): grid only, same bits.
    pub fn hcs_up(
        &self,
        cmd: &CommandBatch<'_>,
        res_hc: &BufferView,
        norm_w: &BufferView,
        part: &BufferView,
        inv_in: &BufferView,
        hc_li: &BufferView,
        w_up: &Q4Weight,
        cur: &BufferView,
        cur_stride: u32,
        n_out: u32,
        shape: &Q4HcShape,
        n_tok: u32,
        up_cols: u32,
    ) -> Result<(), MetalError> {
        check_ty("hcs_up", w_up.ty)?;
        check_w("hcs_up", &w_up.view, w_up.ty)?;
        check_x("hcs_up", res_hc, 4)?;
        if n_tok == 0 || !shape.d.is_multiple_of(4 * HC_UP_COLS_PER_TG) || n_out < shape.n_lr || n_out > shape.hc_li_stride || n_out - shape.n_lr > 128 {
            return Err(invalid(format!("hcs_up: n_tok={n_tok} d={} n_out={n_out}", shape.d)));
        }
        Self::check_up_cols("hcs_up", up_cols, n_tok)?;
        let mut p = Self::hc_params(shape, n_tok)?;
        p.n_out = n_out;
        Self::set_hc_up_layout(&mut p, w_up, shape);
        p.out_stride = cur_stride;
        p.ks = 1;
        p.r = up_cols;
        self.bind_fc27(cmd, "q4q_hcs_up", w_up.ty, w_up.ty, n_tok_key(n_tok), false, self.par_epi(n_tok))?;
        cmd.set_view(0, &w_up.view);
        cmd.set_view(1, res_hc);
        cmd.set_view(2, norm_w);
        cmd.set_view(3, part);
        cmd.set_view(4, cur);
        cmd.set_bytes(5, &p);
        cmd.set_view(6, inv_in);
        cmd.set_view(7, hc_li);
        cmd.set_threadgroup_memory(0, grid_bytes(w_up.ty));
        cmd.dispatch_threadgroups([shape.d / (HC_UP_COLS_PER_TG * up_cols), 1, 1], TPG);
        Ok(())
    }

    /// Output columns per half of hcs_up: 1, 2, or 4 when the kernel's token group is at most 4.
    fn check_up_cols(name: &str, up_cols: u32, n_tok: u32) -> Result<(), MetalError> {
        if matches!(up_cols, 1 | 2) || (up_cols == 4 && n_tok_key(n_tok) <= 4) {
            Ok(())
        } else {
            Err(invalid(format!("{name}: up_cols={up_cols} n_tok={n_tok}")))
        }
    }

    // -----------------------------------------------------------------------
    // Router and MoE
    // -----------------------------------------------------------------------

    /// Router: `logits = W @ cur` (F32 `[d -> n_exp]`, written to `logits_scratch [T][n_exp]`),
    /// softmax, top-k by probability (ties to the lower id), `w = p / max(sum, 2^-14)`.
    /// 2 dispatches. `n_exp` must be 256.
    pub fn router_topk(
        &self,
        cmd: &CommandBatch<'_>,
        w_router: &BufferView,
        cur: &BufferView,
        cur_stride: u32,
        d: u32,
        n_exp: u32,
        top_k: u32,
        logits_scratch: &BufferView,
        topk_ids: &BufferView,
        topk_w: &BufferView,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        self.router_gemv(cmd, w_router, cur, cur_stride, d, n_exp, logits_scratch, n_tok)?;
        cmd.memory_barrier_buffers();
        self.router_select(cmd, n_exp, top_k, logits_scratch, topk_ids, topk_w, n_tok)
    }

    /// First half of `router_topk`: the F32 router GEMV into `logits_scratch [T][n_exp]`.
    #[allow(clippy::too_many_arguments)]
    pub fn router_gemv(
        &self,
        cmd: &CommandBatch<'_>,
        w_router: &BufferView,
        cur: &BufferView,
        cur_stride: u32,
        d: u32,
        n_exp: u32,
        logits_scratch: &BufferView,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        if n_exp != 256 {
            return Err(invalid(format!("router_gemv: n_exp={n_exp}")));
        }
        self.gemv(
            cmd,
            Q4Mat {
                w: w_router.clone(),
                ty: QuantType::F32,
                rows: n_exp,
                cols: d,
                out: logits_scratch.clone(),
                out_stride: n_exp,
                ilv: false,
            },
            cur,
            cur_stride,
            n_tok,
        )
    }

    /// Second half of `router_topk`: softmax and top-k of the logits (needs a barrier after
    /// `router_gemv`).
    pub fn router_select(
        &self,
        cmd: &CommandBatch<'_>,
        n_exp: u32,
        top_k: u32,
        logits_scratch: &BufferView,
        topk_ids: &BufferView,
        topk_w: &BufferView,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        if n_exp != 256 || top_k == 0 || top_k > 16 {
            return Err(invalid(format!("router_select: n_exp={n_exp} top_k={top_k}")));
        }
        let p = Q4qRouterParams { n_tok, n_exp, top_k, logits_stride: n_exp };
        self.bind(cmd, "q4q_router_select", QuantType::F32, QuantType::F32, 1)?;
        cmd.set_view(0, logits_scratch);
        cmd.set_view(1, topk_ids);
        cmd.set_view(2, topk_w);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// Per-expert token lists for `n_tok <= 16` (`plan` holds `Q4Q_PLAN_WORDS` u32).
    pub fn moe_plan(
        &self,
        cmd: &CommandBatch<'_>,
        topk_ids: &BufferView,
        plan: &BufferView,
        top_k: u32,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 || n_tok > Q4Q_PLAN_MAX_TOK || top_k > 8 {
            return Err(invalid(format!("moe_plan: n_tok={n_tok} top_k={top_k}")));
        }
        let p = Q4qPlanParams { n_tok, top_k, _pad: [0; 2] };
        self.bind(cmd, "q4q_moe_plan", QuantType::F32, QuantType::F32, 1)?;
        cmd.set_view(0, topk_ids);
        cmd.set_view(1, plan);
        cmd.set_bytes(2, &p);
        cmd.dispatch_threadgroups([1, 1, 1], [256, 1, 1]);
        Ok(())
    }

    fn packed_ggml_ty(ty: QuantType) -> Result<loopy_gguf::GgmlType, MetalError> {
        match ty {
            QuantType::IQ2XS => Ok(loopy_gguf::GgmlType::IQ2_XS),
            QuantType::IQ2S => Ok(loopy_gguf::GgmlType::IQ2_S),
            QuantType::IQ3XXS => Ok(loopy_gguf::GgmlType::IQ3_XXS),
            _ => Err(invalid(format!("packed MoE only supports IQ2XS/IQ2S/IQ3XXS, got {ty:?}"))),
        }
    }

    fn moe_params(w: &Q4MoeWeights, cur_stride: u32, n_tok: u32) -> Result<Q4qMoeParams, MetalError> {
        check_ty("moe", w.gu_ty)?;
        check_ty("moe", w.down_ty)?;
        check_ty("moe", w.sh_ty)?;
        check_cols("moe d", w.d)?;
        check_cols("moe ff", w.ff)?;
        if w.top_k != 8 || w.n_experts > 256 {
            return Err(invalid(format!("moe: top_k={} n_experts={}", w.top_k, w.n_experts)));
        }
        if !w.d.is_multiple_of(128) || !w.ff.is_multiple_of(32) {
            return Err(invalid("moe: d % 128 and ff % 32 must be 0".into()));
        }
        check_w("moe gate_exps", &w.gate_exps, w.gu_ty)?;
        check_w("moe up_exps", &w.up_exps, w.gu_ty)?;
        check_w("moe down_exps", &w.down_exps, w.down_ty)?;
        check_w("moe sh_gate", &w.sh_gate, w.sh_ty)?;
        check_w("moe sh_up", &w.sh_up, w.sh_ty)?;
        check_w("moe sh_down", &w.sh_down, w.sh_ty)?;
        let gu_rb = row_bytes(w.gu_ty, w.d);
        let dn_rb = row_bytes(w.down_ty, w.ff);
        let gu_expert_stride = if w.gu_packed {
            if !w.gate_exps.offset.is_multiple_of(16) {
                return Err(invalid("moe packed gate_exps must be 16-byte aligned".into()));
            }
            let ggml_ty = Self::packed_ggml_ty(w.gu_ty)?;
            loopy_gguf::qwen4_moe_gu_packed_layout_params(ggml_ty, w.ff as usize, w.d as usize)
                .ok_or_else(|| invalid("invalid packed MoE gate/up shape".into()))?
                .2 as u32
        } else {
            gu_rb * w.ff
        };
        let down_expert_stride = if w.down_packed {
            if !w.down_exps.offset.is_multiple_of(16) {
                return Err(invalid("moe packed down_exps must be 16-byte aligned".into()));
            }
            let ggml_ty = Self::packed_ggml_ty(w.down_ty)?;
            loopy_gguf::qwen4_moe_down_packed_layout_params(ggml_ty, w.d as usize, w.ff as usize)
                .ok_or_else(|| invalid("invalid packed MoE down shape".into()))?
                .2 as u32
        } else {
            dn_rb * w.d
        };
        Ok(Q4qMoeParams {
            n_tok,
            d: w.d,
            ff: w.ff,
            top_k: w.top_k,
            gu_row_bytes: gu_rb,
            gu_expert_stride,
            sh_gu_row_bytes: row_bytes(w.sh_ty, w.d),
            down_row_bytes: dn_rb,
            down_expert_stride,
            sh_down_row_bytes: row_bytes(w.sh_ty, w.ff),
            x_stride: cur_stride,
            ..Default::default()
        })
    }

    fn set_hc(p: &mut Q4qMoeParams, shape: &Q4HcShape) {
        p.res_tok_stride = shape.n_streams * shape.d;
        p.res_stream_stride = shape.d;
        p.n_streams = shape.n_streams;
        p.hc_li_stride = shape.hc_li_stride;
        p.inj_off = shape.n_lr;
    }

    fn bind_gate_up_common(
        &self,
        cmd: &CommandBatch<'_>,
        w: &Q4MoeWeights,
        cur: &BufferView,
        moe_inter: &BufferView,
        sh_gate: &BufferView,
    ) {
        cmd.set_view(0, &w.gate_exps);
        cmd.set_view(1, &w.up_exps);
        cmd.set_view(2, &w.sh_gate);
        cmd.set_view(3, &w.sh_up);
        cmd.set_view(4, &w.sh_inp);
        cmd.set_view(5, cur);
        cmd.set_view(7, moe_inter);
        cmd.set_view(8, sh_gate);
    }

    /// Per-token gate/up: `moe_inter[t][k] = SiLU(Wg[e] @ cur[t]) * (Wu[e] @ cur[t])` for the 8
    /// routed slots (`e = topk_ids[t][k]`) and the shared expert in slot 8; writes `sh_gate[t]`.
    pub fn moe_gate_up(
        &self,
        cmd: &CommandBatch<'_>,
        w: &Q4MoeWeights,
        cur: &BufferView,
        cur_stride: u32,
        topk_ids: &BufferView,
        moe_inter: &BufferView,
        sh_gate: &BufferView,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        check_x("moe_gate_up", cur, cur_stride)?;
        let p = Self::moe_params(w, cur_stride, n_tok)?;
        self.bind_fc2_packed(cmd, "q4q_moe_gate_up", w.gu_ty, w.sh_ty, 1, self.grid_const, w.gu_packed)?;
        self.bind_gate_up_common(cmd, w, cur, moe_inter, sh_gate);
        cmd.set_view(6, topk_ids);
        cmd.set_bytes(9, &p);
        cmd.set_view(13, &self.dev_grid);
        cmd.set_threadgroup_memory(0, self.moe_grid_bytes(w.gu_ty));
        cmd.dispatch_threadgroups([w.ff / 16, w.top_k + 1, n_tok], TPG);
        Ok(())
    }

    /// `router_select` + `moe_gate_up` in one dispatch: the gate/up threadgroups pick their expert
    /// from the router logits (`[T][256]`, softmax and top-8 with `router_select`'s arithmetic)
    /// and write `topk_ids` / `topk_w` for `moe_down_combine`. Same bits as the two dispatches.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gate_up_route(
        &self,
        cmd: &CommandBatch<'_>,
        w: &Q4MoeWeights,
        cur: &BufferView,
        cur_stride: u32,
        logits: &BufferView,
        topk_ids: &BufferView,
        topk_w: &BufferView,
        moe_inter: &BufferView,
        sh_gate: &BufferView,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        check_x("moe_gate_up_route", cur, cur_stride)?;
        if w.n_experts != 256 {
            return Err(invalid(format!("moe_gate_up_route: n_experts={}", w.n_experts)));
        }
        let p = Self::moe_params(w, cur_stride, n_tok)?;
        self.bind_fc2_packed(cmd, "q4q_moe_gate_up_route", w.gu_ty, w.sh_ty, 1, self.grid_const, w.gu_packed)?;
        self.bind_gate_up_common(cmd, w, cur, moe_inter, sh_gate);
        cmd.set_view(6, logits);
        cmd.set_bytes(9, &p);
        cmd.set_view(10, topk_ids);
        cmd.set_view(11, topk_w);
        cmd.set_view(13, &self.dev_grid);
        cmd.set_threadgroup_memory(0, self.moe_grid_bytes(w.gu_ty));
        cmd.dispatch_threadgroups([w.ff / 16, w.top_k + 1, n_tok], TPG);
        Ok(())
    }

    /// Paired 2-token `moe_gate_up_route`: deduplicates the shared expert and any overlapping routed
    /// experts between tokens 0 and 1, emitting bit-identical outputs to `moe_gate_up_route(..., 2)`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gate_up_route_pair(
        &self,
        cmd: &CommandBatch<'_>,
        w: &Q4MoeWeights,
        cur: &BufferView,
        cur_stride: u32,
        logits: &BufferView,
        topk_ids: &BufferView,
        topk_w: &BufferView,
        moe_inter: &BufferView,
        sh_gate: &BufferView,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        check_x("moe_gate_up_route_pair", cur, cur_stride)?;
        if n_tok != 2 {
            return Err(invalid(format!("moe_gate_up_route_pair: n_tok={n_tok} (expected 2)")));
        }
        if w.n_experts != 256 {
            return Err(invalid(format!("moe_gate_up_route_pair: n_experts={}", w.n_experts)));
        }
        let p = Self::moe_params(w, cur_stride, 2)?;
        self.bind_fc2_packed(cmd, "q4q_moe_gate_up_route_pair", w.gu_ty, w.sh_ty, 1, self.grid_const, w.gu_packed)?;
        self.bind_gate_up_common(cmd, w, cur, moe_inter, sh_gate);
        cmd.set_view(6, logits);
        cmd.set_bytes(9, &p);
        cmd.set_view(10, topk_ids);
        cmd.set_view(11, topk_w);
        cmd.set_view(13, &self.dev_grid);
        cmd.set_threadgroup_memory(0, self.moe_grid_bytes(w.gu_ty));
        cmd.dispatch_threadgroups([w.ff / 16, w.top_k + 1, 2], TPG);
        Ok(())
    }

    /// Grouped gate/up over a `moe_plan`: each used expert's weights are read once per window.
    /// Bitwise equal to `moe_gate_up`.
    pub fn moe_gate_up_grouped(
        &self,
        cmd: &CommandBatch<'_>,
        w: &Q4MoeWeights,
        cur: &BufferView,
        cur_stride: u32,
        plan: &BufferView,
        moe_inter: &BufferView,
        sh_gate: &BufferView,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        check_x("moe_gate_up_grouped", cur, cur_stride)?;
        if n_tok == 0 || n_tok > Q4Q_PLAN_MAX_TOK {
            return Err(invalid(format!("moe_gate_up_grouped: n_tok={n_tok}")));
        }
        let p = Self::moe_params(w, cur_stride, n_tok)?;
        let max_slots = (w.top_k * n_tok).min(256) + 1;
        self.bind_fc2_packed(cmd, "q4q_moe_gate_up_grouped", w.gu_ty, w.sh_ty, 2, self.grouped_fit, w.gu_packed)?;
        self.bind_gate_up_common(cmd, w, cur, moe_inter, sh_gate);
        cmd.set_view(6, plan);
        cmd.set_bytes(9, &p);
        cmd.set_view(13, &self.dev_grid);
        cmd.set_threadgroup_memory(0, if self.grouped_fit || self.grid_dev { 16 } else { grid_bytes(w.gu_ty) });
        cmd.dispatch_threadgroups([w.ff / 16, max_slots, 1], TPG);
        Ok(())
    }

    /// Per-token down + combine: `ffn = sum_k w[t][k] * (Wd[e_k] @ inter[t][k])` in rank order,
    /// `+ sh_gate[t] * (Wd_sh @ inter[t][8])`, then `res_hc[t][s] += 2 sigmoid(inj_s) * ffn`
    /// with `inj` from `hc_li[t][n_lr..]`.
    pub fn moe_down_combine(
        &self,
        cmd: &CommandBatch<'_>,
        w: &Q4MoeWeights,
        moe_inter: &BufferView,
        topk_ids: &BufferView,
        topk_w: &BufferView,
        sh_gate: &BufferView,
        res_hc: &BufferView,
        hc_li: &BufferView,
        shape: &Q4HcShape,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        let mut p = Self::moe_params(w, 0, n_tok)?;
        Self::set_hc(&mut p, shape);
        self.bind_fc2_packed(cmd, "q4q_moe_down_combine", w.down_ty, w.sh_ty, 1, self.grid_const, w.down_packed)?;
        cmd.set_view(0, &w.down_exps);
        cmd.set_view(1, &w.sh_down);
        cmd.set_view(2, moe_inter);
        cmd.set_view(3, topk_ids);
        cmd.set_view(4, topk_w);
        cmd.set_view(5, sh_gate);
        cmd.set_view(6, res_hc);
        cmd.set_view(7, hc_li);
        cmd.set_bytes(8, &p);
        cmd.set_view(13, &self.dev_grid);
        cmd.set_threadgroup_memory(0, self.moe_grid_bytes(w.down_ty));
        cmd.dispatch_threadgroups([w.d / 16, n_tok, 1], TPG);
        Ok(())
    }

    /// Paired 2-token down + combine: reads shared expert and overlapping routed experts once while
    /// preserving per-token rank summation order (`n_tok == 2`). Bit-identical to `moe_down_combine(..., 2)`.
    pub fn moe_down_combine_pair(
        &self,
        cmd: &CommandBatch<'_>,
        w: &Q4MoeWeights,
        moe_inter: &BufferView,
        topk_ids: &BufferView,
        topk_w: &BufferView,
        sh_gate: &BufferView,
        res_hc: &BufferView,
        hc_li: &BufferView,
        shape: &Q4HcShape,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        if n_tok != 2 {
            return Err(invalid(format!("moe_down_combine_pair: n_tok={n_tok} (expected 2)")));
        }
        let mut p = Self::moe_params(w, 0, 2)?;
        Self::set_hc(&mut p, shape);
        self.bind_fc2_packed(cmd, "q4q_moe_down_combine_pair", w.down_ty, w.sh_ty, 1, self.grid_const, w.down_packed)?;
        cmd.set_view(0, &w.down_exps);
        cmd.set_view(1, &w.sh_down);
        cmd.set_view(2, moe_inter);
        cmd.set_view(3, topk_ids);
        cmd.set_view(4, topk_w);
        cmd.set_view(5, sh_gate);
        cmd.set_view(6, res_hc);
        cmd.set_view(7, hc_li);
        cmd.set_bytes(8, &p);
        cmd.set_view(13, &self.dev_grid);
        cmd.set_threadgroup_memory(0, self.moe_grid_bytes(w.down_ty));
        cmd.dispatch_threadgroups([w.d / 16, 1, 1], TPG);
        Ok(())
    }

    /// Grouped down over a `moe_plan`: `ys[t][k][r] = Wd[e] @ inter[t][k]` (`ys [T][9][d]`).
    /// Follow with `moe_combine`.
    pub fn moe_down_grouped(
        &self,
        cmd: &CommandBatch<'_>,
        w: &Q4MoeWeights,
        moe_inter: &BufferView,
        plan: &BufferView,
        ys: &BufferView,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 || n_tok > Q4Q_PLAN_MAX_TOK {
            return Err(invalid(format!("moe_down_grouped: n_tok={n_tok}")));
        }
        let p = Self::moe_params(w, 0, n_tok)?;
        let max_slots = (w.top_k * n_tok).min(256) + 1;
        self.bind_fc2_packed(cmd, "q4q_moe_down_grouped", w.down_ty, w.sh_ty, 2, self.grouped_fit, w.down_packed)?;
        cmd.set_view(0, &w.down_exps);
        cmd.set_view(1, &w.sh_down);
        cmd.set_view(2, moe_inter);
        cmd.set_view(3, plan);
        cmd.set_view(4, ys);
        cmd.set_bytes(5, &p);
        cmd.set_view(13, &self.dev_grid);
        cmd.set_threadgroup_memory(0, if self.grouped_fit || self.grid_dev { 16 } else { grid_bytes(w.down_ty) });
        cmd.dispatch_threadgroups([w.d / 16, max_slots, 1], TPG);
        Ok(())
    }

    /// Router-weighted combine of `ys [T][9][d]` plus the `HcCombine` epilogue into `res_hc`.
    pub fn moe_combine(
        &self,
        cmd: &CommandBatch<'_>,
        w: &Q4MoeWeights,
        ys: &BufferView,
        topk_w: &BufferView,
        sh_gate: &BufferView,
        res_hc: &BufferView,
        hc_li: &BufferView,
        shape: &Q4HcShape,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        let mut p = Self::moe_params(w, 0, n_tok)?;
        Self::set_hc(&mut p, shape);
        self.bind(cmd, "q4q_moe_combine", QuantType::F32, QuantType::F32, 1)?;
        cmd.set_view(0, ys);
        cmd.set_view(1, topk_w);
        cmd.set_view(2, sh_gate);
        cmd.set_view(3, res_hc);
        cmd.set_view(4, hc_li);
        cmd.set_bytes(5, &p);
        cmd.dispatch_threadgroups([w.d / 128, n_tok, 1], TPG);
        Ok(())
    }

    // -----------------------------------------------------------------------
    // LM head
    // -----------------------------------------------------------------------

    /// Bytes of the stage-1 partials buffer of `lm_head_argmax`.
    pub fn lm_head_scratch_bytes(n_tok: u32, n_rows: u32) -> usize {
        n_tok as usize * n_rows.div_ceil(Q4Q_LM_ROWS_PER_TG) as usize * 8
    }

    /// Greedy argmax over `W_out[0..n_rows] @ cur[t]` (ties to the lower id) into `out_tok[t]`.
    /// 2 dispatches. `n_rows` below the vocab scans a prefix (draft shortlist hook).
    /// The stage-1 partials (`scratch`, `lm_head_scratch_bytes`) hold the per-threadgroup best
    /// `(f32 bits, id)` pairs `[T][n_tg]`.
    pub fn lm_head_argmax(
        &self,
        cmd: &CommandBatch<'_>,
        w_out: &Q4Weight,
        cols: u32,
        cur: &BufferView,
        cur_stride: u32,
        scratch: &BufferView,
        out_tok: &BufferView,
        n_tok: u32,
        n_rows: u32,
    ) -> Result<(), MetalError> {
        check_ty("lm_head_argmax", w_out.ty)?;
        check_cols("lm_head_argmax", cols)?;
        check_x("lm_head_argmax", cur, cur_stride)?;
        if n_tok == 0 || n_rows == 0 {
            return Err(invalid("lm_head_argmax: empty".into()));
        }
        let n_tg = n_rows.div_ceil(Q4Q_LM_ROWS_PER_TG);
        if scratch.len < Self::lm_head_scratch_bytes(n_tok, n_rows) {
            return Err(invalid("lm_head_argmax: scratch too small".into()));
        }
        let p = Q4qLmParams {
            n_tok,
            n_rows,
            cols,
            row_bytes: row_bytes(w_out.ty, cols),
            x_stride: cur_stride,
            n_tg,
            _pad: [0; 2],
        };
        self.bind(cmd, "q4q_lm_head_argmax_s1", w_out.ty, w_out.ty, n_tok_key(n_tok))?;
        cmd.set_view(0, &w_out.view);
        cmd.set_view(1, cur);
        cmd.set_view(2, scratch);
        cmd.set_bytes(3, &p);
        cmd.set_threadgroup_memory(0, grid_bytes(w_out.ty));
        cmd.dispatch_threadgroups([n_tg, 1, 1], TPG);
        cmd.memory_barrier_buffers();
        self.bind(cmd, "q4q_argmax_reduce", QuantType::F32, QuantType::F32, 1)?;
        cmd.set_view(0, scratch);
        cmd.set_view(1, out_tok);
        cmd.set_bytes(2, &p);
        cmd.dispatch_threadgroups([n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// Stage 1 of `lm_head_argmax` alone for one token: the per-threadgroup best `(f32 bits,
    /// row)` pairs of `W_out[0..n_rows] @ cur` into `part` (`n_rows.div_ceil(16)` pairs, row ids
    /// local to `w_out`). Returns the number of pairs. Lets a caller scan two row sets (the draft
    /// shortlist plus rows copied elsewhere) and merge the partials itself.
    pub fn lm_head_argmax_partials(
        &self,
        cmd: &CommandBatch<'_>,
        w_out: &Q4Weight,
        cols: u32,
        cur: &BufferView,
        part: &BufferView,
        n_rows: u32,
    ) -> Result<u32, MetalError> {
        check_ty("lm_head_argmax_partials", w_out.ty)?;
        check_cols("lm_head_argmax_partials", cols)?;
        check_x("lm_head_argmax_partials", cur, cols)?;
        let n_tg = n_rows.div_ceil(Q4Q_LM_ROWS_PER_TG);
        if n_rows == 0 || part.len < n_tg as usize * 8 {
            return Err(invalid("lm_head_argmax_partials: empty or part too small".into()));
        }
        let p = Q4qLmParams { n_tok: 1, n_rows, cols, row_bytes: row_bytes(w_out.ty, cols), x_stride: cols, n_tg, _pad: [0; 2] };
        self.bind(cmd, "q4q_lm_head_argmax_s1", w_out.ty, w_out.ty, n_tok_key(1))?;
        cmd.set_view(0, &w_out.view);
        cmd.set_view(1, cur);
        cmd.set_view(2, part);
        cmd.set_bytes(3, &p);
        cmd.set_threadgroup_memory(0, grid_bytes(w_out.ty));
        cmd.dispatch_threadgroups([n_tg, 1, 1], TPG);
        Ok(n_tg)
    }

    /// Full logits `logits[t][v] = (W_out @ cur[t])[v]`, for sampling and tests.
    pub fn lm_head_logits(
        &self,
        cmd: &CommandBatch<'_>,
        w_out: &Q4Weight,
        cols: u32,
        vocab: u32,
        cur: &BufferView,
        cur_stride: u32,
        logits: &BufferView,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        self.gemv(
            cmd,
            Q4Mat {
                w: w_out.view.clone(),
                ty: w_out.ty,
                rows: vocab,
                cols,
                out: logits.clone(),
                out_stride: vocab,
                ilv: false,
            },
            cur,
            cur_stride,
            n_tok,
        )
    }

    // -----------------------------------------------------------------------
    // Prefill
    // -----------------------------------------------------------------------

    /// `out[t][r] = W @ x[t]` for many tokens with `simdgroup_float8x8` (32x32 tiles). Weights
    /// are dequantized exactly to f32, activations and accumulation stay f32. Not bitwise equal
    /// to `gemv_multi` (different reduction order).
    pub fn gemm_prefill(
        &self,
        cmd: &CommandBatch<'_>,
        mat: &Q4Mat,
        x: &BufferView,
        x_stride: u32,
        n_tok: u32,
        epi: &Q4Epilogue,
    ) -> Result<(), MetalError> {
        let tile = gemm_tile_override().unwrap_or_else(|| gemm_auto_tile(mat.rows, n_tok));
        self.gemm_prefill_tiled(cmd, mat, x, x_stride, n_tok, epi, tile)
    }

    /// `out[t][r] = W @ x[t]` for batched decode (`n_tok <= 16`) using narrow `TN = 8` / `TN = 16`
    /// `simdgroup_float8x8` MMA tiles (`8..=11`).
    pub fn gemm_batch(
        &self,
        cmd: &CommandBatch<'_>,
        mat: &Q4Mat,
        x: &BufferView,
        x_stride: u32,
        n_tok: u32,
        epi: &Q4Epilogue,
    ) -> Result<(), MetalError> {
        let tile = gemm_tile_override().unwrap_or_else(|| gemm_batch_tile(mat.rows, n_tok));
        self.gemm_prefill_tiled(cmd, mat, x, x_stride, n_tok, epi, tile)
    }

    /// `gemm_prefill` with an explicit tile: 0 = the original 32x32 kernel, otherwise
    /// `q4q_gemm_pf` with the shape of `gemm_tile_dims`. Every tile gives the same bits.
    pub fn gemm_prefill_tiled(
        &self,
        cmd: &CommandBatch<'_>,
        mat: &Q4Mat,
        x: &BufferView,
        x_stride: u32,
        n_tok: u32,
        epi: &Q4Epilogue,
        tile: u32,
    ) -> Result<(), MetalError> {
        check_ty("gemm_prefill", mat.ty)?;
        check_w("gemm_prefill", &mat.w, mat.ty)?;
        check_x("gemm_prefill", x, x_stride)?;
        if mat.cols == 0 || !mat.cols.is_multiple_of(32) || n_tok == 0 {
            return Err(invalid(format!("gemm_prefill: cols={} n_tok={n_tok}", mat.cols)));
        }
        let mut p = Q4qGemmParams {
            rows: mat.rows,
            cols: mat.cols,
            row_bytes: row_bytes(mat.ty, mat.cols),
            n_tok,
            x_stride,
            out_stride: mat.out_stride,
            ..Default::default()
        };
        let mut hc = None;
        if let Q4Epilogue::HcCombine { hc_li, shape } = epi {
            p.epi = 1;
            p.hc_li_stride = shape.hc_li_stride;
            p.inj_off = shape.n_lr;
            p.res_tok_stride = shape.n_streams * shape.d;
            p.res_stream_stride = shape.d;
            p.n_streams = shape.n_streams;
            hc = Some(hc_li);
        }
        if tile == 0 {
            self.bind(cmd, "q4q_gemm_prefill", mat.ty, mat.ty, 1)?;
        } else {
            self.bind(cmd, "q4q_gemm_pf", mat.ty, mat.ty, tile)?;
        }
        cmd.set_view(0, &mat.w);
        cmd.set_view(1, x);
        cmd.set_view(2, &mat.out);
        cmd.set_view(3, hc.unwrap_or(x));
        cmd.set_bytes(4, &p);
        cmd.set_threadgroup_memory(0, grid_bytes(mat.ty));
        let (tm, tn, nthr) = gemm_tile_dims(tile);
        if tile != 0 {
            cmd.set_threadgroup_memory(1, gemm_tile_bytes(1, tm, tn));
        }
        cmd.dispatch_threadgroups([mat.rows.div_ceil(tm), n_tok.div_ceil(tn), 1], [nthr, 1, 1]);
        Ok(())
    }

    /// Prefill helper: `inv[t][s] = 1 / sqrt(mean(res_hc[t][s]^2) + eps)` (`inv [T][4]` f32), the
    /// same arithmetic the decode HC kernels use. Feed it to `hc_down_prefill` and
    /// `hc_up_collapse_prefill`.
    pub fn hc_rms(
        &self,
        cmd: &CommandBatch<'_>,
        res_hc: &BufferView,
        inv: &BufferView,
        shape: &Q4HcShape,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        check_x("hc_rms", res_hc, 4)?;
        let p = Self::hc_params(shape, n_tok)?;
        self.bind(cmd, "q4q_hc_rms", QuantType::F32, QuantType::F32, 1)?;
        cmd.set_view(0, res_hc);
        cmd.set_view(1, inv);
        cmd.set_bytes(2, &p);
        cmd.dispatch_threadgroups([n_tok, 1, 1], TPG);
        Ok(())
    }

    /// Prefill `hc_down` with row tiles of `tm` = 8 or 16 (2 or 4x the threadgroups of
    /// `hc_down_prefill`, whose bits it reproduces).
    pub fn hc_down_narrow(
        &self,
        cmd: &CommandBatch<'_>,
        res_hc: &BufferView,
        norm_w: &BufferView,
        inv: &BufferView,
        w_down: &Q4Weight,
        hc_li: &BufferView,
        n_out: u32,
        shape: &Q4HcShape,
        n_tok: u32,
        tm: u32,
    ) -> Result<(), MetalError> {
        check_ty("hc_down_narrow", w_down.ty)?;
        check_w("hc_down_narrow", &w_down.view, w_down.ty)?;
        if tm != 8 && tm != 16 {
            return Err(invalid(format!("hc_down_narrow: tm={tm}")));
        }
        let mut p = Self::hc_params(shape, n_tok)?;
        Self::set_hc_down_layout(&mut p, w_down, n_out, shape);
        self.bind(cmd, "q4q_hc_down_narrow", w_down.ty, w_down.ty, tm)?;
        cmd.set_view(0, &w_down.view);
        cmd.set_view(1, res_hc);
        cmd.set_view(2, norm_w);
        cmd.set_view(3, inv);
        cmd.set_view(4, hc_li);
        cmd.set_bytes(5, &p);
        cmd.set_threadgroup_memory(0, grid_bytes(w_down.ty));
        cmd.set_threadgroup_memory(1, 4 * (tm as usize * 32 + 32 * 32));
        cmd.dispatch_threadgroups([n_out.div_ceil(tm), n_tok.div_ceil(32), 1], TPG);
        Ok(())
    }

    /// Prefill `hc_down` as a simdgroup GEMM (same result as `hc_down` up to f32 rounding).
    pub fn hc_down_prefill(
        &self,
        cmd: &CommandBatch<'_>,
        res_hc: &BufferView,
        norm_w: &BufferView,
        inv: &BufferView,
        w_down: &Q4Weight,
        hc_li: &BufferView,
        n_out: u32,
        shape: &Q4HcShape,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        check_ty("hc_down_prefill", w_down.ty)?;
        check_w("hc_down_prefill", &w_down.view, w_down.ty)?;
        let mut p = Self::hc_params(shape, n_tok)?;
        Self::set_hc_down_layout(&mut p, w_down, n_out, shape);
        self.bind(cmd, "q4q_hc_down_prefill", w_down.ty, w_down.ty, 1)?;
        cmd.set_view(0, &w_down.view);
        cmd.set_view(1, res_hc);
        cmd.set_view(2, norm_w);
        cmd.set_view(3, inv);
        cmd.set_view(4, hc_li);
        cmd.set_bytes(5, &p);
        cmd.set_threadgroup_memory(0, grid_bytes(w_down.ty));
        cmd.dispatch_threadgroups([n_out.div_ceil(Q4Q_GEMM_TILE), n_tok.div_ceil(Q4Q_GEMM_TILE), 1], TPG);
        Ok(())
    }

    /// Stream-split prefill `hc_down`: 4x more threadgroups by computing each of the 4 streams
    /// (`K = d`) in parallel into `part` (`[4][n_tok][hc_li_stride]` floats), followed by
    /// `q4q_hc_down_pf_reduce` into `hc_li`. `tm` is `16` or `32`.
    pub fn hc_down_pf_split(
        &self,
        cmd: &CommandBatch<'_>,
        res_hc: &BufferView,
        norm_w: &BufferView,
        inv: &BufferView,
        w_down: &Q4Weight,
        part: &BufferView,
        hc_li: &BufferView,
        n_out: u32,
        shape: &Q4HcShape,
        n_tok: u32,
        tm: u32,
    ) -> Result<(), MetalError> {
        check_ty("hc_down_pf_split", w_down.ty)?;
        check_w("hc_down_pf_split", &w_down.view, w_down.ty)?;
        if tm != 16 && tm != 32 {
            return Err(invalid(format!("hc_down_pf_split: tm={tm}")));
        }
        if shape.n_streams != 4 {
            return Err(invalid(format!("hc_down_pf_split: n_streams={} != 4", shape.n_streams)));
        }
        let mut p = Self::hc_params(shape, n_tok)?;
        Self::set_hc_down_layout(&mut p, w_down, n_out, shape);
        let need_part = (4 * n_tok * shape.hc_li_stride) as usize * 4;
        if part.len < need_part {
            return Err(invalid(format!("hc_down_pf_split: part view {} < {need_part}", part.len)));
        }
        self.bind(cmd, "q4q_hc_down_pf_split", w_down.ty, w_down.ty, tm)?;
        cmd.set_view(0, &w_down.view);
        cmd.set_view(1, res_hc);
        cmd.set_view(2, norm_w);
        cmd.set_view(3, inv);
        cmd.set_view(4, part);
        cmd.set_bytes(5, &p);
        cmd.set_threadgroup_memory(0, grid_bytes(w_down.ty));
        cmd.set_threadgroup_memory(1, 4 * (tm as usize * 32 + 32 * 32));
        cmd.dispatch_threadgroups([n_out.div_ceil(tm), n_tok.div_ceil(32), 4], TPG);
        cmd.memory_barrier_buffers();
        self.bind(cmd, "q4q_hc_down_pf_reduce", QuantType::F32, QuantType::F32, 1)?;
        cmd.set_view(0, part);
        cmd.set_view(1, hc_li);
        cmd.set_bytes(2, &p);
        cmd.dispatch_threadgroups([n_out.div_ceil(128), n_tok, 1], TPG);
        Ok(())
    }

    /// Prefill `hc_up_collapse` as a simdgroup GEMM (same result up to f32 rounding).
    pub fn hc_up_collapse_prefill(
        &self,
        cmd: &CommandBatch<'_>,
        res_hc: &BufferView,
        norm_w: &BufferView,
        inv: &BufferView,
        hc_li: &BufferView,
        w_up: &Q4Weight,
        cur: &BufferView,
        cur_stride: u32,
        shape: &Q4HcShape,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        check_ty("hc_up_collapse_prefill", w_up.ty)?;
        check_w("hc_up_collapse_prefill", &w_up.view, w_up.ty)?;
        let mut p = Self::hc_params(shape, n_tok)?;
        Self::set_hc_up_layout(&mut p, w_up, shape);
        p.out_stride = cur_stride;
        if !shape.d.is_multiple_of(8) {
            return Err(invalid("hc_up_collapse_prefill: d % 8 != 0".into()));
        }
        self.bind(cmd, "q4q_hc_up_collapse_prefill", w_up.ty, w_up.ty, 1)?;
        cmd.set_view(0, &w_up.view);
        cmd.set_view(1, res_hc);
        cmd.set_view(2, norm_w);
        cmd.set_view(3, inv);
        cmd.set_view(4, hc_li);
        cmd.set_view(5, cur);
        cmd.set_bytes(6, &p);
        cmd.set_threadgroup_memory(0, grid_bytes(w_up.ty));
        cmd.dispatch_threadgroups([shape.d / 8, n_tok.div_ceil(Q4Q_GEMM_TILE), 1], TPG);
        Ok(())
    }

    /// Upper bound of the prefill MoE tile count for `n_tok` tokens.
    pub fn moe_prefill_max_tiles(n_tok: u32, top_k: u32) -> u32 {
        (n_tok * top_k).div_ceil(Q4Q_GEMM_TILE) + 256 + n_tok.div_ceil(Q4Q_GEMM_TILE)
    }

    /// u32 words of a prefill MoE plan buffer.
    pub fn moe_prefill_plan_words(n_tok: u32, top_k: u32) -> usize {
        4 + 514 + 2 + n_tok as usize * 9 + 2 * Self::moe_prefill_max_tiles(n_tok, top_k) as usize
    }

    /// CSR plan for the prefill MoE GEMMs (1 dispatch, 1 threadgroup).
    pub fn moe_prefill_plan(
        &self,
        cmd: &CommandBatch<'_>,
        topk_ids: &BufferView,
        plan: &BufferView,
        top_k: u32,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 || top_k > 8 {
            return Err(invalid(format!("moe_prefill_plan: n_tok={n_tok} top_k={top_k}")));
        }
        if plan.len < Self::moe_prefill_plan_words(n_tok, top_k) * 4 {
            return Err(invalid("moe_prefill_plan: plan buffer too small".into()));
        }
        let p = Q4qPlanParams { n_tok, top_k, _pad: [0; 2] };
        self.bind(cmd, "q4q_moe_plan_prefill", QuantType::F32, QuantType::F32, 1)?;
        cmd.set_view(0, topk_ids);
        cmd.set_view(1, plan);
        cmd.set_bytes(2, &p);
        cmd.dispatch_threadgroups([1, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// Prefill gate/up GEMM over the plan: writes `moe_inter [T][9][ff]` and `sh_gate [T]`.
    pub fn moe_prefill_gate_up(
        &self,
        cmd: &CommandBatch<'_>,
        w: &Q4MoeWeights,
        cur: &BufferView,
        cur_stride: u32,
        plan: &BufferView,
        moe_inter: &BufferView,
        sh_gate: &BufferView,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        check_x("moe_prefill_gate_up", cur, cur_stride)?;
        let max_tiles = Self::moe_prefill_max_tiles(n_tok, w.top_k);
        let p = Q4qMoePfParams { m: Self::moe_params(w, cur_stride, n_tok)?, max_tiles, _pad: [0; 3] };
        self.bind_packed(cmd, "q4q_moe_prefill_gate_up", w.gu_ty, w.sh_ty, 1, w.gu_packed)?;
        self.bind_gate_up_common(cmd, w, cur, moe_inter, sh_gate);
        cmd.set_view(6, plan);
        cmd.set_bytes(9, &p);
        cmd.set_threadgroup_memory(0, grid_bytes(w.gu_ty));
        cmd.dispatch_threadgroups([w.ff / Q4Q_GEMM_TILE, max_tiles, 1], TPG);
        Ok(())
    }

    /// Prefill down GEMM over the plan: `ys [T][9][d]`. Follow with `moe_combine`.
    pub fn moe_prefill_down(
        &self,
        cmd: &CommandBatch<'_>,
        w: &Q4MoeWeights,
        moe_inter: &BufferView,
        plan: &BufferView,
        ys: &BufferView,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        let max_tiles = Self::moe_prefill_max_tiles(n_tok, w.top_k);
        let p = Q4qMoePfParams { m: Self::moe_params(w, 0, n_tok)?, max_tiles, _pad: [0; 3] };
        self.bind_packed(cmd, "q4q_moe_prefill_down", w.down_ty, w.sh_ty, 1, w.down_packed)?;
        cmd.set_view(0, &w.down_exps);
        cmd.set_view(1, &w.sh_down);
        cmd.set_view(2, moe_inter);
        cmd.set_view(3, plan);
        cmd.set_view(4, ys);
        cmd.set_bytes(5, &p);
        cmd.set_threadgroup_memory(0, grid_bytes(w.down_ty));
        cmd.dispatch_threadgroups([w.d / Q4Q_GEMM_TILE, max_tiles, 1], TPG);
        Ok(())
    }

    /// Capacity of the 32-pair tile list of a v2 MoE plan.
    fn moe2_max32(n_tok: u32, top_k: u32) -> u32 {
        (n_tok * top_k).div_ceil(32) + n_tok.div_ceil(32) + 257
    }

    /// u32 words of a v2 MoE prefill plan (`moe2_plan`).
    pub fn moe2_plan_words(n_tok: u32, top_k: u32) -> usize {
        let n = n_tok as usize;
        (4 + 514 + 40 + 8) + n * 9 + 257 + 4 * Self::moe2_max32(n_tok, top_k) as usize + 4 * 257
    }

    /// v2 MoE prefill plan (1 dispatch, 1 threadgroup): pair lists per expert, per-expert tile
    /// classes and the indirect arguments of `moe2_gate_up` / `moe2_down`. Experts with at most
    /// `gv_max` pairs take the GEMV class; with `use64`, routed experts take 64-pair tiles first.
    pub fn moe2_plan(
        &self,
        cmd: &CommandBatch<'_>,
        w: &Q4MoeWeights,
        topk_ids: &BufferView,
        plan: &BufferView,
        n_tok: u32,
        gv_max: u32,
        use64: bool,
    ) -> Result<(), MetalError> {
        if n_tok == 0 || w.top_k > 8 {
            return Err(invalid(format!("moe2_plan: n_tok={n_tok} top_k={}", w.top_k)));
        }
        if plan.len < Self::moe2_plan_words(n_tok, w.top_k) * 4 || !plan.offset.is_multiple_of(16) {
            return Err(invalid("moe2_plan: plan buffer too small or not 16-byte aligned".into()));
        }
        let p = Q4qPlan2Params {
            n_tok,
            top_k: w.top_k,
            gv_max,
            max32: Self::moe2_max32(n_tok, w.top_k),
            gu_x_gv: w.ff / 16,
            gu_x_mma: w.ff / 32,
            dn_x_gv: w.d / 16,
            dn_x_mma: w.d / 32,
            use64: use64 as u32,
            _pad: [0; 3],
        };
        self.bind(cmd, "q4q_moe_plan2", QuantType::F32, QuantType::F32, 1)?;
        cmd.set_view(0, topk_ids);
        cmd.set_view(1, plan);
        cmd.set_bytes(2, &p);
        cmd.dispatch_threadgroups([1, 1, 1], [1024, 1, 1]);
        Ok(())
    }

    /// Largest token group the GEMV class of a `moe2_plan` with limit `gv_max` needs (the `gv_nt`
    /// of `moe2_gate_up` and `moe2_down`). A bigger `gv_nt` gives the same bits, only slower.
    pub fn moe2_gv_nt(gv_max: u32) -> u32 {
        n_tok_key(gv_max.max(1))
    }

    /// Byte offset in the plan of the indirect arguments of v2 kernel `i` (0..4 gate_up, 5..9 down).
    fn moe2_args(plan: &BufferView, i: usize) -> usize {
        plan.offset + (4 + 514 + 4 * i) * 4
    }

    /// v2 gate/up over a `moe2_plan`: 5 indirect dispatches (GEMV class, then MMA tiles of 32,
    /// 16, 8 and 64 pairs) that write disjoint rows, so they need no barrier between them.
    pub fn moe2_gate_up(
        &self,
        cmd: &CommandBatch<'_>,
        w: &Q4MoeWeights,
        cur: &BufferView,
        cur_stride: u32,
        plan: &BufferView,
        moe_inter: &BufferView,
        sh_gate: &BufferView,
        n_tok: u32,
        gv_nt: u32,
    ) -> Result<(), MetalError> {
        check_x("moe2_gate_up", cur, cur_stride)?;
        let p = Q4qMoe2Params { m: Self::moe_params(w, cur_stride, n_tok)?, max32: Self::moe2_max32(n_tok, w.top_k), _pad: [0; 3] };
        for (i, tn) in [(0usize, 0u32), (1, 32), (2, 16), (3, 8), (4, 64)] {
            if tn == 0 {
                self.bind_fc2_packed(
                    cmd,
                    "q4q_moe2_gate_up_gemv",
                    w.gu_ty,
                    w.sh_ty,
                    n_tok_key(gv_nt),
                    self.grid_const,
                    w.gu_packed,
                )?;
                cmd.set_view(13, &self.dev_grid);
            } else {
                self.bind_packed(cmd, "q4q_moe2_gate_up", w.gu_ty, w.sh_ty, tn, w.gu_packed)?;
                cmd.set_threadgroup_memory(1, 4 * (2 * 32 * 32 + tn as usize * 32));
            }
            self.bind_gate_up_common(cmd, w, cur, moe_inter, sh_gate);
            cmd.set_view(6, plan);
            cmd.set_bytes(9, &p);
            cmd.set_threadgroup_memory(
                0,
                if tn == 0 && (self.grid_const || self.grid_dev) {
                    16
                } else {
                    grid_bytes(w.gu_ty).max(grid_bytes(w.sh_ty))
                },
            );
            let tpg = if tn == 64 { [256, 1, 1] } else { TPG };
            cmd.dispatch_indirect(&plan.buffer, Self::moe2_args(plan, i), tpg);
        }
        Ok(())
    }

    /// v2 down over a `moe2_plan`: `ys [T][9][d]` in 4 indirect dispatches. Follow with
    /// `moe_combine`.
    pub fn moe2_down(
        &self,
        cmd: &CommandBatch<'_>,
        w: &Q4MoeWeights,
        moe_inter: &BufferView,
        plan: &BufferView,
        ys: &BufferView,
        n_tok: u32,
        gv_nt: u32,
    ) -> Result<(), MetalError> {
        let p = Q4qMoe2Params { m: Self::moe_params(w, 0, n_tok)?, max32: Self::moe2_max32(n_tok, w.top_k), _pad: [0; 3] };
        for (i, tn) in [(0usize, 0u32), (1, 32), (2, 16), (3, 8), (4, 64)] {
            if tn == 0 {
                self.bind_fc2_packed(
                    cmd,
                    "q4q_moe2_down_gemv",
                    w.down_ty,
                    w.sh_ty,
                    n_tok_key(gv_nt),
                    self.grid_const,
                    w.down_packed,
                )?;
                cmd.set_view(13, &self.dev_grid);
            } else {
                self.bind_packed(cmd, "q4q_moe2_down", w.down_ty, w.sh_ty, tn, w.down_packed)?;
                cmd.set_threadgroup_memory(1, 4 * (32 * 32 + tn as usize * 32).max(32 * tn as usize));
            }
            cmd.set_view(0, &w.down_exps);
            cmd.set_view(1, &w.sh_down);
            cmd.set_view(2, moe_inter);
            cmd.set_view(3, plan);
            cmd.set_view(4, ys);
            cmd.set_bytes(5, &p);
            cmd.set_threadgroup_memory(
                0,
                if tn == 0 && (self.grid_const || self.grid_dev) {
                    16
                } else {
                    grid_bytes(w.down_ty).max(grid_bytes(w.sh_ty))
                },
            );
            cmd.dispatch_indirect(&plan.buffer, Self::moe2_args(plan, 5 + i), TPG);
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Test helper
    // -----------------------------------------------------------------------

    /// Gemma 4 grouped expert gate/up on raw GGUF rows (`[n_exp][2 ff][d]`, gate rows first):
    /// `moe_inter[t][k] = gelu(Wg[e] x[t]) * (Wu[e] x[t])`. `plan` is a `MoePlan` built slot-major
    /// with a gate/up grid of (active experts, `ceil(ff / (2 * 8 / ks))`). The decode is the one
    /// of `gemv_multi`: on an M4 Pro, 8 IQ2_S experts of 1408 x 2816 take 106 us for one token,
    /// against 138 us on the Inkling 2 kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn gmoe_gate_up(
        &self,
        cmd: &CommandBatch<'_>,
        ty: QuantType,
        gu_exps: &BufferView,
        x: &BufferView,
        plan: &BufferView,
        moe_inter: &BufferView,
        n_tok: u32,
        d: u32,
        ff: u32,
        top_k: u32,
        ks: u32,
    ) -> Result<(), MetalError> {
        check_ty("gmoe_gate_up", ty)?;
        check_cols("gmoe_gate_up", d)?;
        check_w("gmoe_gate_up", gu_exps, ty)?;
        if !matches!(ks, 1 | 2 | 4 | 8) || n_tok == 0 || ff == 0 {
            return Err(invalid(format!("gmoe_gate_up: ks={ks} n_tok={n_tok} ff={ff}")));
        }
        let rb = row_bytes(ty, d);
        let p = [d, ff, top_k, rb, 2 * ff * rb, ks, 0u32, 0];
        self.bind(cmd, "q4q_gmoe_gate_up", ty, ty, n_tok_key(n_tok).min(4))?;
        cmd.set_view(0, gu_exps);
        cmd.set_view(1, x);
        cmd.set_view(2, plan);
        cmd.set_view(3, moe_inter);
        cmd.set_bytes(4, &p);
        cmd.set_threadgroup_memory(0, hgrid_bytes(ty));
        cmd.dispatch_indirect(&plan.buffer, plan.offset, TPG);
        Ok(())
    }

    /// `out[r][c]` = exact dequant of the weight rows (the prefill GEMM's dequant path).
    /// `out[i] = gelu_pytorch_tanh(gate[i]) * up[i]` for `i < n` (Gemma dense MLP). `out` may be
    /// the `gate` view.
    pub fn gelu_mul(
        &self,
        cmd: &CommandBatch<'_>,
        gate: &BufferView,
        up: &BufferView,
        out: &BufferView,
        n: u32,
    ) -> Result<(), MetalError> {
        if n == 0 || gate.len < n as usize * 4 || up.len < n as usize * 4 || out.len < n as usize * 4 {
            return Err(invalid(format!("gelu_mul: n={n} does not fit the views")));
        }
        let p = [n, 0u32, 0, 0];
        self.bind(cmd, "q4q_gelu_mul", QuantType::F32, QuantType::F32, 1)?;
        cmd.set_view(0, gate);
        cmd.set_view(1, up);
        cmd.set_view(2, out);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([n.div_ceil(256), 1, 1], [256, 1, 1]);
        Ok(())
    }

    pub fn dequant_rows(
        &self,
        cmd: &CommandBatch<'_>,
        w: &Q4Weight,
        rows: u32,
        cols: u32,
        out: &BufferView,
    ) -> Result<(), MetalError> {
        check_ty("dequant_rows", w.ty)?;
        let p = Q4qDeqParams { rows, cols, row_bytes: row_bytes(w.ty, cols), _pad: 0 };
        self.bind(cmd, "q4q_dequant_rows", w.ty, w.ty, 1)?;
        cmd.set_view(0, &w.view);
        cmd.set_view(1, out);
        cmd.set_bytes(2, &p);
        cmd.set_threadgroup_memory(0, grid_bytes(w.ty));
        cmd.dispatch_threadgroups([rows, 1, 1], TPG);
        Ok(())
    }

    /// Two-stage 1-bit sign coarse -> exact quant refine LM head (target argmax when `top_k == 1`,
    /// drafter top-K when `top_k <= 16`). Reads the packed 1-bit sign matrix once per 16-token
    /// tile and evaluates the exact quantized rows only on the `m_cand = n_tg * k_tg` shortlist.
    #[allow(clippy::too_many_arguments)]
    pub fn head_2stage_1b(
        &self,
        cmd: &CommandBatch<'_>,
        w_exact: &Q4Mat,
        w_bits: &BufferView,
        rnorm: &BufferView,
        x: &BufferView,
        xh: &BufferView,
        cand_ids: &BufferView,
        cand_logits: &BufferView,
        out_tok: &BufferView,
        out_val: &BufferView,
        n_tok: u32,
        x_stride: u32,
        n_tg: u32,
        k_tg: u32,
        top_k: u32,
        logit_scale: f32,
        softcap: f32,
    ) -> Result<(), MetalError> {
        check_ty("head_2stage_1b", w_exact.ty)?;
        if n_tok == 0 || !w_exact.cols.is_multiple_of(256) || k_tg == 0 || k_tg > 8 || n_tg == 0 {
            return Err(invalid(format!(
                "head_2stage_1b: invalid shape n_tok={n_tok} cols={} n_tg={n_tg} k_tg={k_tg}",
                w_exact.cols
            )));
        }
        let m_cand = n_tg * k_tg;
        let vocab_pad = w_exact.rows.next_multiple_of(128);
        let p = Q4qHead1bParams {
            vocab: w_exact.rows,
            cols: w_exact.cols,
            vocab_pad,
            n_tok,
            x_stride,
            n_tg,
            k_tg,
            row_bytes: mat_row_bytes(w_exact),
            m_cand,
            top_k,
            logit_scale,
            softcap,
        };
        let _ = xh;

        // 1. Coarse 1-bit sign M4R LUT GEMM + parallel per-TG top-k_tg shortlist (no to_half needed).
        let (nt_blk, lut_bytes) = if n_tok == 1 {
            (1u32, 2 * 256 * 4)
        } else if n_tok <= 4 {
            (4u32, 2 * 256 * 8)
        } else if n_tok <= 8 {
            (8u32, 2 * 2 * 256 * 8)
        } else {
            (16u32, 2 * 4 * 256 * 8)
        };
        self.bind(cmd, "q4q_head_coarse_1b", QuantType::F32, QuantType::F32, nt_blk)?;
        cmd.set_view(0, w_bits);
        cmd.set_view(1, rnorm);
        cmd.set_view(2, x);
        cmd.set_view(3, cand_ids);
        cmd.set_bytes(4, &p);
        cmd.set_threadgroup_memory(0, lut_bytes);
        cmd.dispatch_threadgroups([n_tg, n_tok.div_ceil(nt_blk), 1], [128, 1, 1]);
        cmd.memory_barrier_buffers();

        // 2. Exact quantized dot product ONLY on shortlisted candidate rows.
        let mut pk = self.key("q4q_head_refine_exact", w_exact.ty, w_exact.ty, 1);
        pk.ilv = w_exact.ilv;
        let pso = self.cache.get_pipeline(pk)?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, &w_exact.w);
        cmd.set_view(1, x);
        cmd.set_view(2, cand_ids);
        cmd.set_view(3, cand_logits);
        cmd.set_bytes(4, &p);
        cmd.set_threadgroup_memory(0, hgrid_bytes(w_exact.ty));
        cmd.dispatch_threadgroups([m_cand.div_ceil(8), n_tok, 1], [128, 1, 1]);
        cmd.memory_barrier_buffers();

        // 3. Final exact top-k / argmax reduction with logit_scale + softcap.
        self.bind(cmd, "q4q_head_select_topk", QuantType::F32, QuantType::F32, 1)?;
        cmd.set_view(0, cand_ids);
        cmd.set_view(1, cand_logits);
        cmd.set_view(2, out_tok);
        cmd.set_view(3, out_val);
        cmd.set_bytes(4, &p);
        cmd.dispatch_threadgroups([n_tok, 1, 1], [128, 1, 1]);
        Ok(())
    }
}
