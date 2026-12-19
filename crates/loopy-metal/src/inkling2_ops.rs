//! Inkling 2 non-weight kernels (`ShaderSuite::Inkling2Ops`):
//! RMSNorm, depth residual `mix`, loop controllers, causal short convs, attention prep,
//! split-K decode attention, and prefill FlashAttention.

#![allow(clippy::too_many_arguments)]

use std::sync::Arc;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLComputePipelineState;

use crate::buffer::BufferView;
use crate::command::CommandBatch;
use crate::error::MetalError;
use crate::inkling2_quant::{gemv_ks, n_tok_bucket};
use crate::pipeline::{PipelineCache, PipelineKey, QuantType, ShaderSuite};

pub const INK2_MIX_MAX_STATES: usize = 16;
pub const INK2_MIX_MAX_Q: usize = 4;
pub const INK2_MAX_CONV: usize = 8;
pub const INK2_MAX_GQA: usize = 8;
pub const INK2_ATTN_SPLIT_KEYS: u32 = 128;

const TPG_64: [u32; 3] = [64, 1, 1];
const TPG_128: [u32; 3] = [128, 1, 1];
const TPG_256: [u32; 3] = [256, 1, 1];

/// Upper threadgroup size cap for `ink2_row_fused`. The dispatcher clamps to the compiled
/// pipeline's `maxTotalThreadsPerThreadgroup` rounded down to a multiple of 32, so devices that
/// support 1024 threads get shorter serial phases while tighter GPUs still execute cleanly.
const ROW_FUSED_MAX_TPG: u32 = 1024;

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvMode {
    OutOnly = 0,
    AddResid = 1,
    StartsBlock = 2,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2NormParams {
    pub dim: u32,
    pub n_rows: u32,
    pub x_stride: u32,
    pub out_stride: u32,
    pub has_w: u32,
    pub eps: f32,
    pub _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2MixParams {
    pub n_tok: u32,
    pub d: u32,
    pub n_blocks: u32,
    pub n_queries: u32,
    pub block_t_stride: u32,
    pub cur_stride: u32,
    pub out_t_stride: u32,
    pub out_q_stride: u32,
    pub mix_eps: f32,
    pub scale: f32,
    pub _pad: [u32; 2],
    pub state_offs: [u32; INK2_MIX_MAX_STATES],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2CtrlDownParams {
    pub n_tok: u32,
    pub d: u32,
    pub rank: u32,
    pub n_ctrls: u32,
    pub cur_c_stride: u32,
    pub cur_t_stride: u32,
    pub msg_c_stride: u32,
    pub msg_t_stride: u32,
    pub g_c_stride: u32,
    pub g_t_stride: u32,
    pub w_row_bytes: u32,
    pub ks: u32,
    pub mix_eps: f32,
    pub _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2CtrlApplyParams {
    pub n_tok: u32,
    pub d: u32,
    pub rank: u32,
    pub n_ctrls: u32,
    pub transposed: u32,
    pub has_norm_w: u32,
    pub cur_c_stride: u32,
    pub cur_t_stride: u32,
    pub msg_c_stride: u32,
    pub msg_t_stride: u32,
    pub g_c_stride: u32,
    pub g_t_stride: u32,
    pub out_c_stride: u32,
    pub out_t_stride: u32,
    pub norm_w_c_stride: u32,
    pub norm_eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2ConcatRmsParams {
    pub n_tok: u32,
    pub d: u32,
    pub cur_stride: u32,
    pub msg_stride: u32,
    pub out_stride: u32,
    pub mix_eps: f32,
    pub _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2RowFusedParams {
    pub n_tok: u32,
    pub dim: u32,
    pub has_combine: u32,
    pub top_k: u32,
    pub conv_k: u32,
    pub hist_rows: u32,
    pub hist_stride: u32,
    pub hist_off: u32,
    pub pos0: u32,
    pub x_stride: u32,
    pub resid_stride: u32,
    pub out_stride: u32,
    pub block_stride: u32,
    pub conv_scale: f32,
    pub mode: u32,
    pub write_hist: u32,
    pub n_queries: u32,
    pub n_blocks: u32,
    pub block_t_stride: u32,
    pub mix_out_t_stride: u32,
    pub mix_out_q_stride: u32,
    pub mix_scale: f32,
    pub mix_eps: f32,
    pub has_norm: u32,
    pub norm_out_stride: u32,
    pub norm_eps: f32,
    pub _pad: [u32; 2],
    pub state_offs: [u32; INK2_MIX_MAX_STATES],
}

/// Inputs of the conv phase of [`Inkling2OpsKernels::row_fused`].
pub struct RowFusedConv<'v> {
    /// Conv input rows, or MoE partials (`top_k` rows of `dim` per token) when `combine_wts` is set.
    pub x: &'v BufferView,
    pub combine_wts: Option<&'v BufferView>,
    pub top_k: u32,
    pub conv_w: &'v BufferView,
    pub resid: &'v BufferView,
    pub hist: &'v BufferView,
    pub out: &'v BufferView,
    pub conv_k: u32,
    pub hist_rows: u32,
    pub hist_stride: u32,
    pub hist_off: u32,
    pub pos0: u32,
    pub scale: f32,
    pub mode: ConvMode,
}

/// Mix (and optional norm of query 0) phase of [`Inkling2OpsKernels::row_fused`].
pub struct RowFusedMix<'v> {
    pub blocks_arena: &'v BufferView,
    /// Newest block first. With `ConvMode::StartsBlock` the first entry is the block this
    /// dispatch pushes.
    pub block_byte_offs: &'v [u32],
    pub queries: &'v BufferView,
    pub n_queries: u32,
    pub out: &'v BufferView,
    pub out_q_stride: u32,
    pub norm: Option<(&'v BufferView, &'v BufferView, f32)>,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2ConvParams {
    pub n_tok: u32,
    pub dim: u32,
    pub conv_k: u32,
    pub hist_rows: u32,
    pub hist_stride: u32,
    pub hist_off: u32,
    pub pos0: u32,
    pub x_stride: u32,
    pub resid_stride: u32,
    pub out_stride: u32,
    pub block_stride: u32,
    pub scale: f32,
    pub mix_eps: f32,
    pub mode: u32,
    pub write_hist: u32,
    pub use_pos_arr: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2HistUpdParams {
    pub n_tok: u32,
    pub copy_start: u32,
    pub dim: u32,
    pub hist_rows: u32,
    pub hist_stride: u32,
    pub hist_off: u32,
    pub pos0: u32,
    pub x_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2AttnPrepParams {
    pub n_tok: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub hd: u32,
    pub rel_dim: u32,
    pub conv_k: u32,
    pub hist_rows: u32,
    pub hist_stride: u32,
    pub off_k: u32,
    pub off_v: u32,
    pub kv_cap: u32,
    pub kv_dim: u32,
    pub q_stride: u32,
    pub r_stride: u32,
    pub k_stride: u32,
    pub v_stride: u32,
    pub dyn_stride: u32,
    pub pos0: u32,
    pub has_dyn: u32,
    pub is_swa: u32,
    pub write_hist: u32,
    pub use_pos_arr: u32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub rms_eps: f32,
    pub conv_scale: f32,
    pub inv_log_scale_floor: f32,
    pub log_scale_alpha: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2AttnParams {
    pub n_tok: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub hd: u32,
    pub rel_dim: u32,
    pub rel_extent: u32,
    pub sliding_window: u32,
    pub kv_cap: u32,
    pub q_stride: u32,
    pub r_stride: u32,
    pub sinks_stride: u32,
    pub gate_stride: u32,
    pub out_stride: u32,
    pub part_stride: u32,
    pub pos0: u32,
    pub split_keys: u32,
    pub max_splits: u32,
    pub is_swa: u32,
    pub use_pos_arr: u32,
    pub kq_scale: f32,
    pub lpk_min_keys: u32,
}

/// Full-attention decode and verify tokens with at least this many keys use
/// `ink2_attn_decode_split_lpk`. The stored token streams all stay below it.
/// `LOOPY_INKLING2_ATTN_LPK_MIN` overrides it (0 turns the kernel off).
pub const INK2_ATTN_LPK_MIN_KEYS: u32 = 4096;

fn attn_lpk_min_keys() -> u32 {
    static K: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *K.get_or_init(|| {
        std::env::var("LOOPY_INKLING2_ATTN_LPK_MIN")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(INK2_ATTN_LPK_MIN_KEYS)
    })
}

/// `ink2_attn_decode_split_g3` is the generic split kernel compiled for 3 query heads per KV
/// head of 128 dims. `LOOPY_INKLING2_ATTN_G3=0` falls back to the generic kernel.
fn attn_split_kernel(n_heads: u32, n_kv_heads: u32, hd: u32) -> &'static str {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("LOOPY_INKLING2_ATTN_G3").map_or(true, |v| v.trim() != "0"));
    if on && hd == 128 && n_heads == 3 * n_kv_heads {
        "ink2_attn_decode_split_g3"
    } else {
        "ink2_attn_decode_split"
    }
}

pub const fn ink2_attn_partial_floats(
    n_tok: usize,
    max_splits: usize,
    n_heads: usize,
    hd: usize,
) -> usize {
    n_tok * max_splits * n_heads * (hd + 2)
}

fn dispatch<T: Copy>(
    batch: &CommandBatch<'_>,
    pso: &ProtocolObject<dyn MTLComputePipelineState>,
    views: &[&BufferView],
    params: &T,
    grid: [u32; 3],
    tpg: [u32; 3],
) {
    batch.set_pipeline(pso);
    for (i, v) in views.iter().enumerate() {
        batch.set_view(i, v);
    }
    batch.set_bytes(views.len(), params);
    batch.dispatch_threadgroups(grid, tpg);
}

fn check_attn_dims(op: &str, n_heads: u32, n_kv_heads: u32, hd: u32, rel_dim: u32) -> Result<(), MetalError> {
    if hd > 128
        || rel_dim > 32
        || n_kv_heads == 0
        || !n_heads.is_multiple_of(n_kv_heads)
        || n_heads / n_kv_heads > INK2_MAX_GQA as u32
    {
        return Err(MetalError::InvalidParams(format!(
            "{op}: unsupported attention dims (n_heads={n_heads}, n_kv_heads={n_kv_heads}, hd={hd}, rel_dim={rel_dim})"
        )));
    }
    Ok(())
}

pub struct Inkling2OpsKernels {
    pipelines: Arc<PipelineCache>,
    dummy: BufferView,
}

impl Inkling2OpsKernels {
    pub fn new(pipelines: Arc<PipelineCache>) -> Result<Self, MetalError> {
        let dummy = pipelines
            .device()
            .alloc_shared_zeroed(64, Some("ink2_ops_dummy"))?
            .full_view();
        Ok(Self { pipelines, dummy })
    }

    fn pso(
        &self,
        fn_name: &'static str,
        quant_type: QuantType,
        n_tok: u32,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, MetalError> {
        self.pipelines.get_pipeline(PipelineKey {
            suite: ShaderSuite::Inkling2Ops,
            fn_name,
            quant_type,
            n_tok,
            ..Default::default()
        })
    }

    pub fn rms_norm(
        &self,
        batch: &CommandBatch<'_>,
        x: &BufferView,
        w: Option<&BufferView>,
        out: &BufferView,
        dim: u32,
        n_rows: u32,
        x_stride: u32,
        out_stride: u32,
        eps: f32,
    ) -> Result<(), MetalError> {
        if n_rows == 0 {
            return Ok(());
        }
        let pso = self.pso("ink2_rms_norm", QuantType::F32, 1)?;
        let p = Ink2NormParams {
            dim,
            n_rows,
            x_stride,
            out_stride,
            has_w: u32::from(w.is_some()),
            eps,
            _pad: [0; 2],
        };
        dispatch(batch, &pso, &[x, w.unwrap_or(&self.dummy), out], &p, [n_rows, 1, 1], TPG_256);
        Ok(())
    }

    pub fn push_block(
        &self,
        batch: &CommandBatch<'_>,
        cur: &BufferView,
        block_out: &BufferView,
        dim: u32,
        n_tok: u32,
        cur_stride: u32,
        block_stride: u32,
    ) -> Result<(), MetalError> {
        self.rms_norm(batch, cur, None, block_out, dim, n_tok, cur_stride, block_stride, 1e-6)
    }

    pub fn mix(
        &self,
        batch: &CommandBatch<'_>,
        blocks_arena: &BufferView,
        block_byte_offs: &[u32],
        cur: &BufferView,
        queries: &BufferView,
        out: &BufferView,
        n_tok: u32,
        d: u32,
        n_queries: u32,
        block_t_stride: u32,
        cur_stride: u32,
        out_t_stride: u32,
        out_q_stride: u32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 || n_queries == 0 {
            return Ok(());
        }
        if block_byte_offs.len() + 1 > INK2_MIX_MAX_STATES {
            return Err(MetalError::InvalidParams(format!(
                "ink2_mix: {} states > {INK2_MIX_MAX_STATES}",
                block_byte_offs.len() + 1
            )));
        }
        if n_queries as usize > INK2_MIX_MAX_Q {
            return Err(MetalError::InvalidParams(format!(
                "ink2_mix: n_queries {n_queries} > {INK2_MIX_MAX_Q}"
            )));
        }
        let mut offs = [0u32; INK2_MIX_MAX_STATES];
        for (dst, &src) in offs.iter_mut().zip(block_byte_offs) {
            *dst = src;
        }
        let pso = self.pso("ink2_mix", QuantType::F32, 1)?;
        let p = Ink2MixParams {
            n_tok,
            d,
            n_blocks: block_byte_offs.len() as u32,
            n_queries,
            block_t_stride,
            cur_stride,
            out_t_stride,
            out_q_stride,
            mix_eps: 1e-6,
            scale: 1.0 / (d as f32).sqrt(),
            _pad: [0; 2],
            state_offs: offs,
        };
        dispatch(batch, &pso, &[blocks_arena, cur, queries, out], &p, [n_tok, 1, 1], TPG_256);
        Ok(())
    }

    pub fn loop_ctrl_down(
        &self,
        batch: &CommandBatch<'_>,
        ty: QuantType,
        w: &[&BufferView],
        cur: &BufferView,
        msg: &BufferView,
        inv_ctrl_scratch: &BufferView,
        g_out: &BufferView,
        n_tok: u32,
        d: u32,
        rank: u32,
        cur_c_stride: u32,
        cur_t_stride: u32,
        msg_c_stride: u32,
        msg_t_stride: u32,
        g_c_stride: u32,
        g_t_stride: u32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 || w.is_empty() {
            return Ok(());
        }
        if !matches!(ty, QuantType::F32 | QuantType::BF16) {
            return Err(MetalError::InvalidParams(format!(
                "ink2_loop_ctrl_down: unsupported type {ty:?}"
            )));
        }
        if w.len() > 3 {
            return Err(MetalError::InvalidParams("ink2_loop_ctrl_down: n_ctrls > 3".into()));
        }
        let n_ctrls = w.len() as u32;
        let ks = gemv_ks(rank, 2 * d, ty);
        let row_tgs = rank.div_ceil(2 * (8 / ks));
        let p = Ink2CtrlDownParams {
            n_tok,
            d,
            rank,
            n_ctrls,
            cur_c_stride,
            cur_t_stride,
            msg_c_stride,
            msg_t_stride,
            g_c_stride,
            g_t_stride,
            w_row_bytes: ty.row_bytes((2 * d) as usize) as u32,
            ks,
            mix_eps: 1e-6,
            _pad: [0; 3],
        };
        let p_inv = self.pso("ink2_ctrl_inv_rms", QuantType::F32, 1)?;
        dispatch(
            batch,
            &p_inv,
            &[cur, msg, inv_ctrl_scratch],
            &p,
            [n_ctrls, n_tok, 1],
            TPG_256,
        );
        batch.memory_barrier_buffers();

        let p_dn = self.pso("ink2_loop_ctrl_down", ty, n_tok_bucket(n_tok))?;
        dispatch(
            batch,
            &p_dn,
            &[
                w[0],
                w.get(1).copied().unwrap_or(&self.dummy),
                w.get(2).copied().unwrap_or(&self.dummy),
                cur,
                msg,
                inv_ctrl_scratch,
                g_out,
            ],
            &p,
            [row_tgs, n_ctrls, 1],
            TPG_128,
        );
        Ok(())
    }

    pub fn loop_ctrl_apply_norm(
        &self,
        batch: &CommandBatch<'_>,
        ty: QuantType,
        w_gain: &[&BufferView],
        w_forget: &[&BufferView],
        transposed: bool,
        cur: &BufferView,
        msg: &BufferView,
        g_in: &BufferView,
        norm_w: Option<&BufferView>,
        out: &BufferView,
        n_tok: u32,
        d: u32,
        rank: u32,
        cur_c_stride: u32,
        cur_t_stride: u32,
        msg_c_stride: u32,
        msg_t_stride: u32,
        g_c_stride: u32,
        g_t_stride: u32,
        out_c_stride: u32,
        out_t_stride: u32,
        norm_w_c_stride: u32,
        norm_eps: f32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 || w_gain.is_empty() {
            return Ok(());
        }
        if !matches!(ty, QuantType::F32 | QuantType::BF16) {
            return Err(MetalError::InvalidParams(format!(
                "ink2_loop_ctrl_apply_norm: unsupported type {ty:?}"
            )));
        }
        if w_gain.len() != w_forget.len() || w_gain.len() > 3 {
            return Err(MetalError::InvalidParams(
                "ink2_loop_ctrl_apply_norm: mismatched or >3 controllers".into(),
            ));
        }
        if rank > 256 {
            return Err(MetalError::InvalidParams(format!(
                "ink2_loop_ctrl_apply_norm: rank {rank} > 256"
            )));
        }
        let n_ctrls = w_gain.len() as u32;
        let p = Ink2CtrlApplyParams {
            n_tok,
            d,
            rank,
            n_ctrls,
            transposed: u32::from(transposed),
            has_norm_w: u32::from(norm_w.is_some()),
            cur_c_stride,
            cur_t_stride,
            msg_c_stride,
            msg_t_stride,
            g_c_stride,
            g_t_stride,
            out_c_stride,
            out_t_stride,
            norm_w_c_stride,
            norm_eps,
        };
        let aligned16 = w_gain
            .iter()
            .chain(w_forget.iter())
            .all(|v| v.offset.is_multiple_of(16))
            && out.offset.is_multiple_of(16)
            && norm_w.is_none_or(|v| v.offset.is_multiple_of(16));
        if aligned16 {
            let nt = n_tok_bucket(n_tok).min(8);
            let p_val = self.pso("ink2_ctrl_apply_val", ty, nt)?;
            dispatch(
                batch,
                &p_val,
                &[
                    w_gain[0],
                    w_gain.get(1).copied().unwrap_or(&self.dummy),
                    w_gain.get(2).copied().unwrap_or(&self.dummy),
                    w_forget[0],
                    w_forget.get(1).copied().unwrap_or(&self.dummy),
                    w_forget.get(2).copied().unwrap_or(&self.dummy),
                    cur,
                    msg,
                    g_in,
                    out,
                ],
                &p,
                [d.div_ceil(64), n_ctrls, n_tok.div_ceil(nt)],
                TPG_64,
            );
            batch.memory_barrier_buffers();
            let p_norm = self.pso("ink2_ctrl_rms_norm", QuantType::F32, 1)?;
            dispatch(
                batch,
                &p_norm,
                &[norm_w.unwrap_or(&self.dummy), out],
                &p,
                [n_ctrls, n_tok, 1],
                TPG_256,
            );
        } else {
            let pso = self.pso("ink2_loop_ctrl_apply_norm", ty, 1)?;
            dispatch(
                batch,
                &pso,
                &[
                    w_gain[0],
                    w_gain.get(1).copied().unwrap_or(&self.dummy),
                    w_gain.get(2).copied().unwrap_or(&self.dummy),
                    w_forget[0],
                    w_forget.get(1).copied().unwrap_or(&self.dummy),
                    w_forget.get(2).copied().unwrap_or(&self.dummy),
                    cur,
                    msg,
                    g_in,
                    norm_w.unwrap_or(&self.dummy),
                    out,
                ],
                &p,
                [n_ctrls, n_tok, 1],
                TPG_256,
            );
        }
        Ok(())
    }

    pub fn ctrl_concat_rms(
        &self,
        batch: &CommandBatch<'_>,
        cur: &BufferView,
        msg: &BufferView,
        out: &BufferView,
        n_tok: u32,
        d: u32,
        cur_stride: u32,
        msg_stride: u32,
        out_stride: u32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 {
            return Ok(());
        }
        let pso = self.pso("ink2_ctrl_concat_rms", QuantType::F32, 1)?;
        let p = Ink2ConcatRmsParams {
            n_tok,
            d,
            cur_stride,
            msg_stride,
            out_stride,
            mix_eps: 1e-6,
            _pad: [0; 2],
        };
        dispatch(batch, &pso, &[cur, msg, out], &p, [n_tok, 1, 1], TPG_256);
        Ok(())
    }

    pub fn short_conv_resid(
        &self,
        batch: &CommandBatch<'_>,
        x: &BufferView,
        conv_w: &BufferView,
        resid: Option<&BufferView>,
        hist: &BufferView,
        out: &BufferView,
        block_out: Option<&BufferView>,
        pos_arr: Option<&BufferView>,
        n_tok: u32,
        dim: u32,
        conv_k: u32,
        hist_rows: u32,
        hist_stride: u32,
        hist_off: u32,
        pos0: u32,
        x_stride: u32,
        resid_stride: u32,
        out_stride: u32,
        block_stride: u32,
        scale: f32,
        mode: ConvMode,
    ) -> Result<(), MetalError> {
        if n_tok == 0 {
            return Ok(());
        }
        let safe_inline = pos_arr.is_some() || n_tok <= hist_rows.saturating_sub(conv_k - 1);
        let pso = self.pso("ink2_short_conv_resid", QuantType::F32, 1)?;
        let p = Ink2ConvParams {
            n_tok,
            dim,
            conv_k,
            hist_rows,
            hist_stride,
            hist_off,
            pos0,
            x_stride,
            resid_stride,
            out_stride,
            block_stride,
            scale,
            mix_eps: 1e-6,
            mode: mode as u32,
            write_hist: u32::from(safe_inline),
            use_pos_arr: u32::from(pos_arr.is_some()),
        };
        dispatch(
            batch,
            &pso,
            &[
                x,
                conv_w,
                resid.unwrap_or(&self.dummy),
                hist,
                out,
                block_out.unwrap_or(&self.dummy),
                pos_arr.unwrap_or(&self.dummy),
            ],
            &p,
            [n_tok, 1, 1],
            TPG_256,
        );
        if !safe_inline {
            batch.memory_barrier_buffers();
            self.hist_update(batch, x, hist, n_tok, dim, hist_rows, hist_stride, hist_off, pos0, x_stride)?;
        }
        Ok(())
    }

    /// Whether `row_fused` can run a window of `n_tok` tokens (its conv history write is inline).
    pub fn row_fused_fits(n_tok: u32, hist_rows: u32, conv_k: u32) -> bool {
        n_tok > 0 && n_tok <= hist_rows.saturating_sub(conv_k - 1)
    }

    /// One threadgroup per token: [MoE combine] -> short conv + residual / block push ->
    /// [depth mix -> [RMSNorm]]. Matches the standalone kernels bit for bit. Rows are
    /// contiguous with stride `dim`; block rows use `block_t_stride = dim`.
    pub fn row_fused(
        &self,
        batch: &CommandBatch<'_>,
        conv: &RowFusedConv<'_>,
        mix: Option<&RowFusedMix<'_>>,
        n_tok: u32,
        dim: u32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 {
            return Ok(());
        }
        if !Self::row_fused_fits(n_tok, conv.hist_rows, conv.conv_k) || !dim.is_multiple_of(4) {
            return Err(MetalError::InvalidParams(format!(
                "ink2_row_fused: window {n_tok} does not fit hist_rows {} (conv_k {}) or dim {dim} % 4",
                conv.hist_rows, conv.conv_k
            )));
        }
        let mut offs = [0u32; INK2_MIX_MAX_STATES];
        let (n_blocks, n_queries) = match mix {
            Some(m) => {
                if m.block_byte_offs.len() + 1 > INK2_MIX_MAX_STATES || m.n_queries as usize > INK2_MIX_MAX_Q {
                    return Err(MetalError::InvalidParams("ink2_row_fused: mix too large".into()));
                }
                for (dst, &src) in offs.iter_mut().zip(m.block_byte_offs) {
                    *dst = src;
                }
                (m.block_byte_offs.len() as u32, m.n_queries)
            }
            None => (0, 0),
        };
        if conv.mode == ConvMode::StartsBlock && (mix.is_none() || n_blocks == 0) {
            return Err(MetalError::InvalidParams("ink2_row_fused: block push needs the mix block list".into()));
        }
        let norm = mix.and_then(|m| m.norm);
        let pso = self.pso("ink2_row_fused", QuantType::F32, 1)?;
        let max_tpg = pso.maxTotalThreadsPerThreadgroup() as u32;
        let tpg = max_tpg.min(ROW_FUSED_MAX_TPG) & !31;
        if tpg == 0 {
            return Err(MetalError::InvalidParams(format!(
                "ink2_row_fused: pipeline allows only {max_tpg} threads per threadgroup"
            )));
        }
        let p = Ink2RowFusedParams {
            n_tok,
            dim,
            has_combine: u32::from(conv.combine_wts.is_some()),
            top_k: conv.top_k,
            conv_k: conv.conv_k,
            hist_rows: conv.hist_rows,
            hist_stride: conv.hist_stride,
            hist_off: conv.hist_off,
            pos0: conv.pos0,
            x_stride: dim,
            resid_stride: dim,
            out_stride: dim,
            block_stride: dim,
            conv_scale: conv.scale,
            mode: conv.mode as u32,
            write_hist: 1,
            n_queries,
            n_blocks,
            block_t_stride: dim,
            mix_out_t_stride: dim,
            mix_out_q_stride: mix.map_or(0, |m| m.out_q_stride),
            mix_scale: 1.0 / (dim as f32).sqrt(),
            mix_eps: 1e-6,
            has_norm: u32::from(norm.is_some()),
            norm_out_stride: dim,
            norm_eps: norm.map_or(1e-6, |n| n.2),
            _pad: [0; 2],
            state_offs: offs,
        };
        let d = &self.dummy;
        dispatch(
            batch,
            &pso,
            &[
                conv.x,
                conv.combine_wts.unwrap_or(d),
                conv.conv_w,
                conv.resid,
                conv.hist,
                conv.out,
                mix.map_or(d, |m| m.blocks_arena),
                mix.map_or(d, |m| m.queries),
                mix.map_or(d, |m| m.out),
                norm.map_or(d, |n| n.0),
                norm.map_or(d, |n| n.1),
            ],
            &p,
            [n_tok, 1, 1],
            [tpg, 1, 1],
        );
        Ok(())
    }

    pub fn hist_update(
        &self,
        batch: &CommandBatch<'_>,
        x: &BufferView,
        hist: &BufferView,
        n_tok: u32,
        dim: u32,
        hist_rows: u32,
        hist_stride: u32,
        hist_off: u32,
        pos0: u32,
        x_stride: u32,
    ) -> Result<(), MetalError> {
        let copy_start = n_tok.saturating_sub(hist_rows);
        let cnt = n_tok - copy_start;
        if cnt == 0 {
            return Ok(());
        }
        let pso = self.pso("ink2_hist_update", QuantType::F32, 1)?;
        let p = Ink2HistUpdParams {
            n_tok,
            copy_start,
            dim,
            hist_rows,
            hist_stride,
            hist_off,
            pos0,
            x_stride,
        };
        dispatch(batch, &pso, &[x, hist], &p, [dim.div_ceil(64), cnt, 1], [64, 1, 1]);
        Ok(())
    }

    pub fn attn_prep(
        &self,
        batch: &CommandBatch<'_>,
        q: &BufferView,
        r: &BufferView,
        k_raw: &BufferView,
        v_raw: &BufferView,
        k_conv: &BufferView,
        v_conv: &BufferView,
        k_dyn: Option<&BufferView>,
        v_dyn: Option<&BufferView>,
        q_clip: &BufferView,
        rel_clip: &BufferView,
        hist: &BufferView,
        kv_k: &BufferView,
        kv_v: &BufferView,
        pos_arr: Option<&BufferView>,
        n_tok: u32,
        n_heads: u32,
        n_kv_heads: u32,
        hd: u32,
        rel_dim: u32,
        conv_k: u32,
        hist_rows: u32,
        hist_stride: u32,
        off_k: u32,
        off_v: u32,
        kv_cap: u32,
        q_stride: u32,
        r_stride: u32,
        k_stride: u32,
        v_stride: u32,
        dyn_stride: u32,
        pos0: u32,
        is_swa: bool,
        qk_clip_val: f32,
        rel_clip_val: f32,
        rms_eps: f32,
        conv_scale: f32,
        log_scale_floor: usize,
        log_scale_alpha: f32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 {
            return Ok(());
        }
        check_attn_dims("ink2_attn_prep", n_heads, n_kv_heads, hd, rel_dim)?;
        let kv_dim = n_kv_heads * hd;
        let safe_inline = pos_arr.is_some() || n_tok <= hist_rows.saturating_sub(conv_k - 1);
        let has_dyn = k_dyn.is_some() && v_dyn.is_some();
        let pso = self.pso("ink2_attn_prep", QuantType::F32, 1)?;
        let p = Ink2AttnPrepParams {
            n_tok,
            n_heads,
            n_kv_heads,
            hd,
            rel_dim,
            conv_k,
            hist_rows,
            hist_stride,
            off_k,
            off_v,
            kv_cap,
            kv_dim,
            q_stride,
            r_stride,
            k_stride,
            v_stride,
            dyn_stride,
            pos0,
            has_dyn: u32::from(has_dyn),
            is_swa: u32::from(is_swa),
            write_hist: u32::from(safe_inline),
            use_pos_arr: u32::from(pos_arr.is_some()),
            qk_clip: qk_clip_val,
            rel_clip: rel_clip_val,
            rms_eps,
            conv_scale,
            inv_log_scale_floor: 1.0f32 / (log_scale_floor.max(1) as f32),
            log_scale_alpha,
        };
        dispatch(
            batch,
            &pso,
            &[
                q,
                r,
                k_raw,
                v_raw,
                k_conv,
                v_conv,
                k_dyn.unwrap_or(&self.dummy),
                v_dyn.unwrap_or(&self.dummy),
                q_clip,
                rel_clip,
                hist,
                kv_k,
                kv_v,
                pos_arr.unwrap_or(&self.dummy),
            ],
            &p,
            [n_heads.max(n_kv_heads), n_tok, 1],
            TPG_128,
        );
        if !safe_inline {
            batch.memory_barrier_buffers();
            self.hist_update(batch, k_raw, hist, n_tok, kv_dim, hist_rows, hist_stride, off_k, pos0, k_stride)?;
            self.hist_update(batch, v_raw, hist, n_tok, kv_dim, hist_rows, hist_stride, off_v, pos0, v_stride)?;
        }
        Ok(())
    }

    /// Dispatches only the split-KV stage of decode attention, returning params if a merge pass is needed.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_decode_split(
        &self,
        batch: &CommandBatch<'_>,
        q: &BufferView,
        r: &BufferView,
        sinks: &BufferView,
        gate: &BufferView,
        rel_bias: &BufferView,
        kv_k: &BufferView,
        kv_v: &BufferView,
        part_scratch: &BufferView,
        out: &BufferView,
        pos_arr: Option<&BufferView>,
        n_tok: u32,
        n_heads: u32,
        n_kv_heads: u32,
        hd: u32,
        rel_dim: u32,
        rel_extent: u32,
        sliding_window: u32,
        kv_cap: u32,
        q_stride: u32,
        r_stride: u32,
        sinks_stride: u32,
        gate_stride: u32,
        out_stride: u32,
        pos0: u32,
        max_pos_in_window: u32,
        is_swa: bool,
    ) -> Result<Option<Ink2AttnParams>, MetalError> {
        if n_tok == 0 {
            return Ok(None);
        }
        check_attn_dims("ink2_attn_decode", n_heads, n_kv_heads, hd, rel_dim)?;
        let max_keys = if is_swa {
            (max_pos_in_window + 1).min(sliding_window)
        } else {
            max_pos_in_window + 1
        };
        let max_splits = max_keys.div_ceil(INK2_ATTN_SPLIT_KEYS).max(1);
        // The lpk kernel is compiled for 3 query heads per KV head of 128 dims, one key per
        // thread of a 128-thread group.
        let lpk_ok = !is_swa && hd == 128 && n_heads == 3 * n_kv_heads && INK2_ATTN_SPLIT_KEYS == 128;
        let lpk_min_keys = if lpk_ok { attn_lpk_min_keys() } else { 0 };
        let p = Ink2AttnParams {
            n_tok,
            n_heads,
            n_kv_heads,
            hd,
            rel_dim,
            rel_extent,
            sliding_window,
            kv_cap,
            q_stride,
            r_stride,
            sinks_stride,
            gate_stride,
            out_stride,
            part_stride: hd + 2,
            pos0,
            split_keys: INK2_ATTN_SPLIT_KEYS,
            max_splits,
            is_swa: u32::from(is_swa),
            use_pos_arr: u32::from(pos_arr.is_some()),
            kq_scale: 1.0f32 / (hd as f32).sqrt(),
            lpk_min_keys,
        };
        // Without pos_arr the window is positions pos0..=max_pos_in_window, so the CPU knows
        // which of the two kernels has tokens. Each kernel skips the tokens of the other.
        let lpk_on = lpk_min_keys != 0;
        let (any_old, any_lpk) = if !lpk_on {
            (true, false)
        } else if pos_arr.is_some() {
            (true, true)
        } else {
            (pos0 + 1 < lpk_min_keys, max_pos_in_window + 1 >= lpk_min_keys)
        };
        let bufs = [
            q,
            r,
            sinks,
            gate,
            rel_bias,
            kv_k,
            kv_v,
            part_scratch,
            out,
            pos_arr.unwrap_or(&self.dummy),
        ];
        if any_old {
            let p_sp = self.pso(attn_split_kernel(n_heads, n_kv_heads, hd), QuantType::F32, 1)?;
            dispatch(batch, &p_sp, &bufs, &p, [max_splits, n_kv_heads, n_tok], TPG_256);
        }
        if any_lpk {
            let p_lpk = self.pso("ink2_attn_decode_split_lpk", QuantType::F32, 1)?;
            dispatch(batch, &p_lpk, &bufs, &p, [max_splits, n_kv_heads, n_tok], TPG_128);
        }
        Ok((max_splits > 1).then_some(p))
    }

    /// Dispatches the merge stage of split-KV decode attention using params returned by `attn_decode_split`.
    pub fn attn_decode_merge(
        &self,
        batch: &CommandBatch<'_>,
        part_scratch: &BufferView,
        gate: &BufferView,
        out: &BufferView,
        pos_arr: Option<&BufferView>,
        p: &Ink2AttnParams,
    ) -> Result<(), MetalError> {
        if p.n_tok == 0 || p.max_splits <= 1 {
            return Ok(());
        }
        let p_mg = self.pso("ink2_attn_decode_merge", QuantType::F32, 1)?;
        dispatch(
            batch,
            &p_mg,
            &[part_scratch, gate, out, pos_arr.unwrap_or(&self.dummy)],
            p,
            [p.n_heads, p.n_tok, 1],
            TPG_128,
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_decode(
        &self,
        batch: &CommandBatch<'_>,
        q: &BufferView,
        r: &BufferView,
        sinks: &BufferView,
        gate: &BufferView,
        rel_bias: &BufferView,
        kv_k: &BufferView,
        kv_v: &BufferView,
        part_scratch: &BufferView,
        out: &BufferView,
        pos_arr: Option<&BufferView>,
        n_tok: u32,
        n_heads: u32,
        n_kv_heads: u32,
        hd: u32,
        rel_dim: u32,
        rel_extent: u32,
        sliding_window: u32,
        kv_cap: u32,
        q_stride: u32,
        r_stride: u32,
        sinks_stride: u32,
        gate_stride: u32,
        out_stride: u32,
        pos0: u32,
        max_pos_in_window: u32,
        is_swa: bool,
    ) -> Result<(), MetalError> {
        if let Some(p) = self.attn_decode_split(
            batch,
            q,
            r,
            sinks,
            gate,
            rel_bias,
            kv_k,
            kv_v,
            part_scratch,
            out,
            pos_arr,
            n_tok,
            n_heads,
            n_kv_heads,
            hd,
            rel_dim,
            rel_extent,
            sliding_window,
            kv_cap,
            q_stride,
            r_stride,
            sinks_stride,
            gate_stride,
            out_stride,
            pos0,
            max_pos_in_window,
            is_swa,
        )? {
            batch.memory_barrier_buffers();
            self.attn_decode_merge(batch, part_scratch, gate, out, pos_arr, &p)?;
        }
        Ok(())
    }

    pub fn attn_prefill(
        &self,
        batch: &CommandBatch<'_>,
        q: &BufferView,
        r: &BufferView,
        sinks: &BufferView,
        gate: &BufferView,
        rel_bias: &BufferView,
        kv_k: &BufferView,
        kv_v: &BufferView,
        out: &BufferView,
        n_tok: u32,
        n_heads: u32,
        n_kv_heads: u32,
        hd: u32,
        rel_dim: u32,
        rel_extent: u32,
        sliding_window: u32,
        kv_cap: u32,
        q_stride: u32,
        r_stride: u32,
        sinks_stride: u32,
        gate_stride: u32,
        out_stride: u32,
        pos0: u32,
        is_swa: bool,
    ) -> Result<(), MetalError> {
        if n_tok == 0 {
            return Ok(());
        }
        check_attn_dims("ink2_attn_prefill", n_heads, n_kv_heads, hd, rel_dim)?;
        let use_mma = hd == 128
            && rel_dim == 16
            && n_tok >= 16
            && q.offset.is_multiple_of(16)
            && r.offset.is_multiple_of(16)
            && gate.offset.is_multiple_of(16)
            && out.offset.is_multiple_of(16)
            && rel_bias.offset.is_multiple_of(16)
            && kv_k.offset.is_multiple_of(8)
            && kv_v.offset.is_multiple_of(8)
            && q_stride.is_multiple_of(4)
            && r_stride.is_multiple_of(4)
            && gate_stride.is_multiple_of(4)
            && out_stride.is_multiple_of(4);
        let (pso, grid, tpg) = if use_mma {
            (
                self.pso("ink2_attn_prefill_mma", QuantType::F32, 1)?,
                [n_tok.div_ceil(32), n_heads, 1],
                TPG_256,
            )
        } else {
            (
                self.pso("ink2_attn_prefill", QuantType::F32, 1)?,
                [n_tok.div_ceil(4), n_heads, 1],
                TPG_128,
            )
        };
        let p = Ink2AttnParams {
            n_tok,
            n_heads,
            n_kv_heads,
            hd,
            rel_dim,
            rel_extent,
            sliding_window,
            kv_cap,
            q_stride,
            r_stride,
            sinks_stride,
            gate_stride,
            out_stride,
            part_stride: 0,
            pos0,
            split_keys: 0,
            max_splits: 1,
            is_swa: u32::from(is_swa),
            use_pos_arr: 0,
            kq_scale: 1.0f32 / (hd as f32).sqrt(),
            lpk_min_keys: 0,
        };
        dispatch(
            batch,
            &pso,
            &[q, r, sinks, gate, rel_bias, kv_k, kv_v, out],
            &p,
            grid,
            tpg,
        );
        Ok(())
    }
}
