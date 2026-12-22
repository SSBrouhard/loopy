//! Muse Glimmer DFlash-2 speculative drafter Metal kernel wrappers (`ShaderSuite::GlimmerDFlash2`).

#![allow(clippy::too_many_arguments)]

use std::sync::Arc;

use crate::buffer::BufferView;
use crate::command::CommandBatch;
use crate::error::MetalError;
use crate::pipeline::{PipelineCache, PipelineKey, ShaderSuite};

pub const DFL_METAL_TOPK_TGS: u32 = 128;
pub const DFL_METAL_MAX_SPLITS: u32 = 16;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DflConvParams {
    pub n_block: u32,
    pub d: u32,
    pub kernel_sz: u32,
    pub groups: u32,
    pub group_size: u32,
    pub side: u32,
    pub add_res: u32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DflQkRopeParams {
    pub n_tok: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub hd: u32,
    pub rope_dim: u32,
    pub pos0: u32,
    pub kv_dim: u32,
    pub inject_mode: u32,
    pub eps: f32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DflBlockAttnParams {
    pub n_ctx: u32,
    pub n_block: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub hd: u32,
    pub kv_dim: u32,
    pub sliding_window: u32,
    pub is_swa: u32,
    pub n_splits: u32,
    pub scale: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DflTopkParams {
    pub n_slots: u32,
    pub vocab: u32,
    pub top_k: u32,
    pub n_tg: u32,
    pub logit_scale: f32,
    pub softcap: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DflSelectorParams {
    pub n_slots: u32,
    pub top_k: u32,
    pub rank: u32,
    pub softcap: f32,
}

#[derive(Clone)]
pub struct GlimmerDFlash2Ops {
    cache: Arc<PipelineCache>,
}

impl GlimmerDFlash2Ops {
    pub fn new(cache: Arc<PipelineCache>) -> Self {
        Self { cache }
    }

    pub fn conv_side(
        &self,
        cmd: &CommandBatch<'_>,
        x: &BufferView,
        dyn_w: &BufferView,
        base: &BufferView,
        res: &BufferView,
        out: &BufferView,
        p: DflConvParams,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerDFlash2, "dfl_conv_side"))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, x);
        cmd.set_view(1, dyn_w);
        cmd.set_view(2, base);
        cmd.set_view(3, res);
        cmd.set_view(4, out);
        cmd.set_bytes(5, &p);
        cmd.dispatch_threadgroups([p.d.div_ceil(256), p.n_block, 1], [256, 1, 1]);
        Ok(())
    }

    pub fn qk_norm_rope_neox(
        &self,
        cmd: &CommandBatch<'_>,
        q: &BufferView,
        k: &BufferView,
        v: &BufferView,
        q_norm: &BufferView,
        k_norm: &BufferView,
        rope_freq: &BufferView,
        ctx_k: &BufferView,
        ctx_v: &BufferView,
        p: DflQkRopeParams,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerDFlash2, "dfl_qk_norm_rope_neox"))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, q);
        cmd.set_view(1, k);
        cmd.set_view(2, v);
        cmd.set_view(3, q_norm);
        cmd.set_view(4, k_norm);
        cmd.set_view(5, rope_freq);
        cmd.set_view(6, ctx_k);
        cmd.set_view(7, ctx_v);
        cmd.set_bytes(8, &p);
        let nh = if p.inject_mode != 0 { p.n_kv_heads } else { p.n_heads + p.n_kv_heads };
        cmd.dispatch_threadgroups([nh, p.n_tok, 1], [32, 1, 1]);
        Ok(())
    }

    pub fn block_attn(
        &self,
        cmd: &CommandBatch<'_>,
        q: &BufferView,
        ctx_k: &BufferView,
        ctx_v: &BufferView,
        blk_k: &BufferView,
        blk_v: &BufferView,
        partials: &BufferView,
        out: &BufferView,
        mut p: DflBlockAttnParams,
    ) -> Result<(), MetalError> {
        let gqa = if p.n_kv_heads > 0 && p.n_heads % p.n_kv_heads == 0 {
            p.n_heads / p.n_kv_heads
        } else {
            0
        };
        let use_flash = p.hd == 128
            && matches!(gqa, 2 | 4)
            && p.n_block <= 16
            && std::env::var("LOOPY_GLIMMER_FLASH_ATTN").as_deref() != Ok("0");
        if use_flash {
            let ty = if gqa == 4 { p.n_block.div_ceil(8) } else { 1 };
            let total_k = p.n_ctx + p.n_block;
            p.n_splits = total_k
                .div_ceil(128)
                .min(48u32.div_ceil((p.n_kv_heads * ty).max(1)))
                .clamp(1, crate::glimmer_ops::GLM_METAL_MAX_SPLITS);
            let pso_f = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerDFlash2, "dfl_block_attn_flash"))?;
            cmd.set_pipeline(&pso_f);
            cmd.set_view(0, q);
            cmd.set_view(1, ctx_k);
            cmd.set_view(2, ctx_v);
            cmd.set_view(3, blk_k);
            cmd.set_view(4, blk_v);
            cmd.set_view(5, partials);
            cmd.set_view(6, out);
            cmd.set_bytes(7, &p);
            cmd.dispatch_threadgroups([p.n_kv_heads, ty, p.n_splits], [128, 1, 1]);
            if p.n_splits == 1 {
                return Ok(());
            }
            cmd.memory_barrier_buffers();
            let pso_m = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerDFlash2, "dfl_block_attn_merge"))?;
            cmd.set_pipeline(&pso_m);
            cmd.set_view(0, partials);
            cmd.set_view(1, out);
            cmd.set_bytes(2, &p);
            cmd.dispatch_threadgroups([p.n_heads, p.n_block, 1], [32, 1, 1]);
            return Ok(());
        }

        let pso_s = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerDFlash2, "dfl_block_attn_split"))?;
        cmd.set_pipeline(&pso_s);
        cmd.set_view(0, q);
        cmd.set_view(1, ctx_k);
        cmd.set_view(2, ctx_v);
        cmd.set_view(3, blk_k);
        cmd.set_view(4, blk_v);
        cmd.set_view(5, partials);
        cmd.set_bytes(6, &p);
        cmd.dispatch_threadgroups([p.n_heads, p.n_block, p.n_splits], [32, 1, 1]);

        cmd.memory_barrier_buffers();

        let pso_m = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerDFlash2, "dfl_block_attn_merge"))?;
        cmd.set_pipeline(&pso_m);
        cmd.set_view(0, partials);
        cmd.set_view(1, out);
        cmd.set_bytes(2, &p);
        cmd.dispatch_threadgroups([p.n_heads, p.n_block, 1], [32, 1, 1]);
        Ok(())
    }

    pub fn topk(
        &self,
        cmd: &CommandBatch<'_>,
        logits: &BufferView,
        part_tok: &BufferView,
        part_val: &BufferView,
        out_cand: &BufferView,
        out_unary: &BufferView,
        p: DflTopkParams,
    ) -> Result<(), MetalError> {
        let pso1 = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerDFlash2, "dfl_topk_s1"))?;
        cmd.set_pipeline(&pso1);
        cmd.set_view(0, logits);
        cmd.set_view(1, part_tok);
        cmd.set_view(2, part_val);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([p.n_tg, p.n_slots, 1], [128, 1, 1]);

        cmd.memory_barrier_buffers();

        let pso2 = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerDFlash2, "dfl_topk_s2"))?;
        cmd.set_pipeline(&pso2);
        cmd.set_view(0, part_tok);
        cmd.set_view(1, part_val);
        cmd.set_view(2, out_cand);
        cmd.set_view(3, out_unary);
        cmd.set_bytes(4, &p);
        cmd.dispatch_threadgroups([p.n_slots, 1, 1], [128, 1, 1]);
        Ok(())
    }

    pub fn selector_scores(
        &self,
        cmd: &CommandBatch<'_>,
        gate: &BufferView,
        unary: &BufferView,
        prev_rows: &BufferView,
        succ_rows: &BufferView,
        scores: &BufferView,
        p: DflSelectorParams,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerDFlash2, "dfl_selector_scores"))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, gate);
        cmd.set_view(1, unary);
        cmd.set_view(2, prev_rows);
        cmd.set_view(3, succ_rows);
        cmd.set_view(4, scores);
        cmd.set_bytes(5, &p);
        cmd.dispatch_threadgroups([p.top_k, p.top_k, p.n_slots], [32, 1, 1]);
        Ok(())
    }
}
