//! Rust side of the DSpark drafter kernel ABI. Every struct mirrors
//! `kernels/inkling2_dspark_api.h` field for field. Pointers are device addresses as `u64`.

use crate::device::CudaStream;
use crate::error::Result;
use crate::ffi::check_cuda;

pub const DS_MAX_TOK: usize = 16;
pub const DS_MAX_FEATS: usize = 8;
pub const DS_MAX_SEGS: usize = 16;
pub const DS_MAX_LAYERS: usize = 4;
pub const DS_MAX_HEAD_DIM: usize = 256;
pub const DS_MAX_RANK: usize = 512;
pub const DS_F_RNN_ROWS: usize = 32;
pub const DS_MARKOV_RPC: usize = 64;

pub const DS_FMT_F32: u32 = 0;
pub const DS_FMT_Q8_0: u32 = 1;
pub const DS_FMT_NVFP4: u32 = 2;
pub const DS_FMT_BF16: u32 = 3;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DsMat {
    pub qs: u64,
    pub scales: u64,
    pub fmt: u32,
    pub n_rows: u32,
    pub n_cols: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DsStep {
    pub n_ctx: u32,
    pub anchor: u32,
    pub prev: u32,
    pub inj_pos0: u32,
    pub tok: [u32; DS_MAX_TOK],
    pub conf: [f32; DS_MAX_TOK],
    pub n_short: u32,
    pub pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DsEmbedArgs {
    pub st: u64,
    pub embd: DsMat,
    pub gamma: u64,
    pub mask: u64,
    pub out: u64,
    pub state: u64,
    pub len: u32,
    pub d: u32,
    pub rank: u32,
    pub pad: u32,
    pub eps: f32,
    pub emb_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DsNormArgs {
    pub a: u64,
    pub b: u64,
    pub sum_out: u64,
    pub gamma: u64,
    pub out: u64,
    pub n_tok: u32,
    pub d: u32,
    pub eps: f32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DsSeg {
    pub w: DsMat,
    pub w2: DsMat,
    pub x: u64,
    pub bias: u64,
    pub out: u64,
    pub out_stride: u32,
    pub glu: u32,
    pub cta0: u32,
    pub n_cta: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DsGemvArgs {
    pub seg: [DsSeg; DS_MAX_SEGS],
    pub n_seg: u32,
    pub n_tok: u32,
    pub x_stride: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DsAttnArgs {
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
    pub scratch_keys: u32,
    pub pad: u32,
    pub eps: f32,
    pub scale: f32,
    pub theta: f32,
    pub pad2: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DsMixArgs {
    pub feats: [u64; DS_MAX_FEATS],
    pub mix: [u64; DS_MAX_SEGS],
    pub gamma: [u64; DS_MAX_SEGS],
    pub out: [u64; DS_MAX_SEGS],
    pub n_feats: u32,
    pub n_out: u32,
    pub n_tok: u32,
    pub d: u32,
    pub eps: f32,
    pub pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DsStoreArgs {
    pub st: u64,
    pub k_raw: [u64; DS_MAX_LAYERS],
    pub v_raw: [u64; DS_MAX_LAYERS],
    pub k_norm: [u64; DS_MAX_LAYERS],
    pub ctx_k: [u64; DS_MAX_LAYERS],
    pub ctx_v: [u64; DS_MAX_LAYERS],
    pub f_rnn_in: u64,
    pub f_rnn: u64,
    pub n_layers: u32,
    pub n_tok: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub rope_dim: u32,
    pub d: u32,
    pub cap: u32,
    pub pad: u32,
    pub eps: f32,
    pub theta: f32,
    pub pad2: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DsBaseArgs {
    pub st: u64,
    pub out_w: DsMat,
    pub x: u64,
    pub ids: u64,
    pub base: u64,
    pub n_base: u32,
    pub n_short: u32,
    pub n_tok: u32,
    pub d: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DsJointArgs {
    pub st: u64,
    pub w: DsMat,
    pub bias: u64,
    pub w1: DsMat,
    pub state: u64,
    pub h: u64,
    pub f_rnn: u64,
    pub out: u64,
    pub slot: u32,
    pub rank: u32,
    pub d: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DsMarkovArgs {
    pub st: u64,
    pub j: u64,
    pub state: u64,
    pub w2: DsMat,
    pub b2: u64,
    pub base: u64,
    pub ids: u64,
    pub cols: u64,
    pub part_val: u64,
    pub part_idx: u64,
    pub part_sum: u64,
    pub slot: u32,
    pub rank: u32,
    pub n_base: u32,
    pub n_short: u32,
    pub softcap: f32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DsArgmaxArgs {
    pub st: u64,
    pub part_val: u64,
    pub part_idx: u64,
    pub part_sum: u64,
    pub n_part: u32,
    pub slot: u32,
}

extern "C" {
    fn loopy_cuda_ds_embed(stream: u64, args: *const DsEmbedArgs) -> i32;
    fn loopy_cuda_ds_norm(stream: u64, args: *const DsNormArgs) -> i32;
    fn loopy_cuda_ds_norm_quant_f4(stream: u64, args: *const DsNormArgs) -> i32;
    fn loopy_cuda_ds_gemv(stream: u64, args: *const DsGemvArgs) -> i32;
    fn loopy_cuda_ds_gemv_preq(stream: u64, args: *const DsGemvArgs) -> i32;
    fn loopy_cuda_ds_gemv_splitk(
        stream: u64,
        args: *const DsGemvArgs,
        scratch: u64,
        split_k: u32,
    ) -> i32;
    fn loopy_cuda_ds_gemv_splitk_preq(
        stream: u64,
        args: *const DsGemvArgs,
        scratch: u64,
        split_k: u32,
    ) -> i32;
    fn loopy_cuda_ds_attn(stream: u64, args: *const DsAttnArgs) -> i32;
    fn loopy_cuda_ds_ctx_mix(stream: u64, args: *const DsMixArgs) -> i32;
    fn loopy_cuda_ds_ctx_store(stream: u64, args: *const DsStoreArgs) -> i32;
    fn loopy_cuda_ds_base(stream: u64, args: *const DsBaseArgs) -> i32;
    fn loopy_cuda_ds_base_preq(stream: u64, args: *const DsBaseArgs) -> i32;
    fn loopy_cuda_ds_joint(stream: u64, args: *const DsJointArgs) -> i32;
    fn loopy_cuda_ds_markov(stream: u64, args: *const DsMarkovArgs, out_n_cta: *mut u32) -> i32;
    fn loopy_cuda_ds_argmax(stream: u64, args: *const DsArgmaxArgs) -> i32;
    fn loopy_cuda_ds_mat_to_nvfp4(
        stream: u64,
        src: *const DsMat,
        dst_qs: u64,
        dst_scales: u64,
    ) -> i32;
    fn loopy_cuda_ds_mat_to_q8_0(
        stream: u64,
        src: *const DsMat,
        dst_qs: u64,
        dst_scales: u64,
    ) -> i32;
}

pub fn embed(stream: &CudaStream, args: &DsEmbedArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ds_embed(stream.raw(), args) })
}

pub fn norm(stream: &CudaStream, args: &DsNormArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ds_norm(stream.raw(), args) })
}

pub fn norm_quant_f4(stream: &CudaStream, args: &DsNormArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ds_norm_quant_f4(stream.raw(), args) })
}

pub fn gemv(stream: &CudaStream, args: &DsGemvArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ds_gemv(stream.raw(), args) })
}

pub fn gemv_preq(stream: &CudaStream, args: &DsGemvArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ds_gemv_preq(stream.raw(), args) })
}

pub fn gemv_splitk(
    stream: &CudaStream,
    args: &DsGemvArgs,
    scratch: u64,
    split_k: u32,
) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ds_gemv_splitk(stream.raw(), args, scratch, split_k) })
}

pub fn gemv_splitk_preq(
    stream: &CudaStream,
    args: &DsGemvArgs,
    scratch: u64,
    split_k: u32,
) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ds_gemv_splitk_preq(stream.raw(), args, scratch, split_k) })
}

pub fn attn(stream: &CudaStream, args: &DsAttnArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ds_attn(stream.raw(), args) })
}

pub fn ctx_mix(stream: &CudaStream, args: &DsMixArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ds_ctx_mix(stream.raw(), args) })
}

pub fn ctx_store(stream: &CudaStream, args: &DsStoreArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ds_ctx_store(stream.raw(), args) })
}

pub fn base(stream: &CudaStream, args: &DsBaseArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ds_base(stream.raw(), args) })
}

pub fn base_preq(stream: &CudaStream, args: &DsBaseArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ds_base_preq(stream.raw(), args) })
}

pub fn joint(stream: &CudaStream, args: &DsJointArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ds_joint(stream.raw(), args) })
}

/// Returns the number of partials the argmax launch has to merge.
pub fn markov(stream: &CudaStream, args: &DsMarkovArgs) -> Result<u32> {
    let mut n = 0u32;
    check_cuda(unsafe { loopy_cuda_ds_markov(stream.raw(), args, &mut n) })?;
    Ok(n)
}

pub fn argmax(stream: &CudaStream, args: &DsArgmaxArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ds_argmax(stream.raw(), args) })
}

pub fn mat_to_nvfp4(
    stream: &CudaStream,
    src: &DsMat,
    dst_qs: u64,
    dst_scales: u64,
) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ds_mat_to_nvfp4(stream.raw(), src, dst_qs, dst_scales) })
}

pub fn mat_to_q8_0(
    stream: &CudaStream,
    src: &DsMat,
    dst_qs: u64,
    dst_scales: u64,
) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ds_mat_to_q8_0(stream.raw(), src, dst_qs, dst_scales) })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Sizes and offsets the C header implies, so a field added on one side only fails here.
    #[test]
    fn layouts_match_the_header() {
        use std::mem::{offset_of, size_of};
        assert_eq!(size_of::<DsMat>(), 32);
        assert_eq!(size_of::<DsStep>(), 16 + 4 * DS_MAX_TOK * 2 + 16);
        assert_eq!(size_of::<DsEmbedArgs>(), 8 + 32 + 8 * 4 + 4 * 4 + 8);
        assert_eq!(size_of::<DsNormArgs>(), 5 * 8 + 16);
        assert_eq!(size_of::<DsSeg>(), 2 * 32 + 3 * 8 + 16);
        assert_eq!(
            size_of::<DsGemvArgs>(),
            DS_MAX_SEGS * size_of::<DsSeg>() + 16
        );
        assert_eq!(size_of::<DsAttnArgs>(), 10 * 8 + 8 * 4 + 4 * 4);
        assert_eq!(
            size_of::<DsMixArgs>(),
            (DS_MAX_FEATS + 3 * DS_MAX_SEGS) * 8 + 32
        );
        assert_eq!(
            size_of::<DsStoreArgs>(),
            8 + 5 * DS_MAX_LAYERS * 8 + 16 + 8 * 4 + 16
        );
        assert_eq!(size_of::<DsBaseArgs>(), 8 + 32 + 3 * 8 + 16);
        assert_eq!(size_of::<DsJointArgs>(), 8 + 32 + 8 + 32 + 4 * 8 + 16);
        assert_eq!(size_of::<DsMarkovArgs>(), 3 * 8 + 32 + 7 * 8 + 6 * 4);
        assert_eq!(size_of::<DsArgmaxArgs>(), 4 * 8 + 8);
        assert_eq!(offset_of!(DsStep, tok), 16);
        assert_eq!(offset_of!(DsStep, conf), 16 + 4 * DS_MAX_TOK);
        assert_eq!(
            offset_of!(DsGemvArgs, n_seg),
            DS_MAX_SEGS * size_of::<DsSeg>()
        );
    }
}
