use crate::device::CudaStream;
use crate::error::Result;
use crate::ffi::check_cuda;
use crate::inkling2_dspark::DsMat;

pub const Q4DF_MAX_LAYERS: usize = 8;
pub const Q4DF_MAX_TAPS: usize = 8;
pub const Q4DF_TOP_K: usize = 16;
pub const Q4DF_TOPK_CTAS: usize = 32;
pub const Q4DF_SELECTOR_RANK: usize = 256;
pub const Q4DF_ATTN_SPLITS: usize = 64;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4DfEmbedArgs {
    pub st: u64,
    pub embd: DsMat,
    pub out: u64,
    pub mask_tok_id: u32,
    pub len: u32,
    pub d: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4DfTapConcatArgs {
    pub taps: [u64; Q4DF_MAX_TAPS],
    pub out: u64,
    pub n_taps: u32,
    pub tap_tok_off: u32,
    pub n_tok: u32,
    pub d: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4DfCtxStoreArgs {
    pub inj_pos0: u32,
    pub pad: u32,
    pub k_raw: [u64; Q4DF_MAX_LAYERS],
    pub v_raw: [u64; Q4DF_MAX_LAYERS],
    pub k_norm: [u64; Q4DF_MAX_LAYERS],
    pub ctx_k: [u64; Q4DF_MAX_LAYERS],
    pub ctx_v: [u64; Q4DF_MAX_LAYERS],
    pub n_layers: u32,
    pub n_tok: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub rope_dim: u32,
    pub ring_cap: u32,
    pub eps: f32,
    pub theta: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4DfConvArgs {
    pub x: u64,
    pub delta: u64,
    pub base_side: u64,
    pub out: u64,
    pub block_size: u32,
    pub d: u32,
    pub num_groups: u32,
    pub side: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4DfAttnArgs {
    pub st: u64,
    pub q: u64,
    pub k: u64,
    pub v: u64,
    pub q_norm: u64,
    pub k_norm: u64,
    pub ctx_k: u64,
    pub ctx_v: u64,
    pub scratch: u64,
    pub out: u64,
    pub len: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub rope_dim: u32,
    pub window: u32,
    pub ring_cap: u32,
    pub n_splits: u32,
    pub eps: f32,
    pub scale: f32,
    pub theta: f32,
    pub pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4DfSelectArgs {
    pub st: u64,
    pub base: u64,
    pub ids: u64,
    pub g: u64,
    pub codebook_a: u64,
    pub codebook_b: u64,
    pub part_vals: u64,
    pub part_ids: u64,
    pub dbg_cand: u64,
    pub dbg_unary: u64,
    pub dbg_scores: u64,
    pub n_base: u32,
    pub n_short: u32,
    pub n_draft: u32,
    pub rank: u32,
    pub top_k: u32,
    pub n_ctas: u32,
    pub vocab_size: u32,
    pub pad: u32,
}

extern "C" {
    fn loopy_cuda_q4df_embed(stream: u64, args: *const Q4DfEmbedArgs) -> i32;
    fn loopy_cuda_q4df_tap_concat(stream: u64, args: *const Q4DfTapConcatArgs) -> i32;
    fn loopy_cuda_q4df_ctx_kv_store(stream: u64, args: *const Q4DfCtxStoreArgs) -> i32;
    fn loopy_cuda_q4df_grouped_conv(stream: u64, args: *const Q4DfConvArgs) -> i32;
    fn loopy_cuda_q4df_attn(stream: u64, args: *const Q4DfAttnArgs) -> i32;
    fn loopy_cuda_q4df_select(stream: u64, args: *const Q4DfSelectArgs) -> i32;
}

pub fn embed(stream: &CudaStream, args: &Q4DfEmbedArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_q4df_embed(stream.raw(), args) })
}

pub fn tap_concat(stream: &CudaStream, args: &Q4DfTapConcatArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_q4df_tap_concat(stream.raw(), args) })
}

pub fn ctx_kv_store(stream: &CudaStream, args: &Q4DfCtxStoreArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_q4df_ctx_kv_store(stream.raw(), args) })
}

pub fn grouped_conv(stream: &CudaStream, args: &Q4DfConvArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_q4df_grouped_conv(stream.raw(), args) })
}

pub fn attn(stream: &CudaStream, args: &Q4DfAttnArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_q4df_attn(stream.raw(), args) })
}

pub fn select(stream: &CudaStream, args: &Q4DfSelectArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_q4df_select(stream.raw(), args) })
}
