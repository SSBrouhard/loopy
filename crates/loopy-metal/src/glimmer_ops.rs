//! Muse Glimmer 1.5 target non-weight Metal kernel wrappers (`ShaderSuite::GlimmerOps`).

#![allow(clippy::too_many_arguments)]

use std::sync::Arc;

use crate::buffer::BufferView;
use crate::command::CommandBatch;
use crate::error::MetalError;
use crate::pipeline::{PipelineCache, PipelineKey, ShaderSuite};

pub const GLM_METAL_TREE_DEPTH: usize = 32;
pub const GLM_METAL_SPLIT_KEYS: u32 = 128;
pub const GLM_METAL_MAX_SPLITS: u32 = 16;
pub const GLM_METAL_ARGMAX_TGS: u32 = 256;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmRmsParams {
    pub n_tok: u32,
    pub d: u32,
    pub x_stride: u32,
    pub out_stride: u32,
    pub act_quant: u32,
    pub eps: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmPostNormResParams {
    pub n_tok: u32,
    pub d: u32,
    pub x_stride: u32,
    pub y_stride: u32,
    pub eps: f32,
    pub pre_eps: f32,
    pub out_stride: u32,
    pub act_quant: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmSwigluParams {
    pub n_tok: u32,
    pub ff: u32,
    pub gate_stride: u32,
    pub up_stride: u32,
    pub out_stride: u32,
    pub act_quant: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmQkRopeKvParams {
    pub n_tok: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub hd: u32,
    pub rope_dim: u32,
    pub q_stride: u32,
    pub k_stride: u32,
    pub v_stride: u32,
    pub kv_dim: u32,
    pub kv_slot_stride: u32,
    pub pos0: u32,
    pub slot0: u32,
    pub mode: u32,
    pub is_swa: u32,
    pub eps: f32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmAttnParams {
    pub n_tok: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub hd: u32,
    pub q_stride: u32,
    pub gate_stride: u32,
    pub out_stride: u32,
    pub kv_dim: u32,
    pub kv_slot_stride: u32,
    pub pos0: u32,
    pub slot0: u32,
    pub sliding_window: u32,
    pub is_swa: u32,
    pub mode: u32,
    pub n_splits: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmTreeCommitParams {
    pub n_keep: u32,
    pub kv_dim: u32,
    pub pos0: u32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmArgmaxParams {
    pub n_tok: u32,
    pub vocab: u32,
    pub stride: u32,
    pub n_tg: u32,
    pub logit_scale: f32,
    pub softcap: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmCopyTapParams {
    pub n_tok: u32,
    pub d: u32,
    pub src_stride: u32,
    pub tap_idx: u32,
    pub n_taps: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[derive(Clone)]
pub struct GlimmerOps {
    cache: Arc<PipelineCache>,
}

impl GlimmerOps {
    pub fn new(cache: Arc<PipelineCache>) -> Self {
        Self { cache }
    }

    pub fn attn_partial_floats(max_tok: usize, n_heads: usize, hd: usize) -> usize {
        max_tok * n_heads * (GLM_METAL_MAX_SPLITS as usize) * (hd + 2)
    }

    pub fn choose_splits(max_keys: u32, n_tok: u32, n_heads: u32) -> u32 {
        let work = n_tok * n_heads;
        let want = if work >= 64 {
            1
        } else {
            max_keys.div_ceil(GLM_METAL_SPLIT_KEYS).clamp(1, GLM_METAL_MAX_SPLITS)
        };
        want.min(max_keys.max(1))
    }

    pub fn choose_splits_gqa(
        max_keys: u32,
        n_tok: u32,
        n_heads: u32,
        n_kv_heads: u32,
        hd: u32,
        mode: u32,
    ) -> u32 {
        if hd == 128 && n_kv_heads > 0 && n_heads == n_kv_heads * 16 {
            let t_tiles = if mode == 1 { n_tok } else { n_tok.div_ceil(4) };
            let base_tgs = (n_kv_heads * t_tiles).max(1);
            if base_tgs >= 24 || max_keys <= 128 {
                return 1;
            }
            let by_keys = max_keys.div_ceil(128);
            let by_cores = 48u32.div_ceil(base_tgs);
            return by_keys.min(by_cores).clamp(1, GLM_METAL_MAX_SPLITS);
        }
        Self::choose_splits(max_keys, n_tok, n_heads)
    }

    pub fn rms_norm(
        &self,
        cmd: &CommandBatch<'_>,
        x: &BufferView,
        w: &BufferView,
        out: &BufferView,
        p: GlmRmsParams,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_rms_norm"))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, x);
        cmd.set_view(1, w);
        cmd.set_view(2, out);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([p.n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    pub fn fake_quant(
        &self,
        cmd: &CommandBatch<'_>,
        x: &BufferView,
        p: GlmRmsParams,
    ) -> Result<(), MetalError> {
        if p.act_quant == 0 {
            return Ok(());
        }
        let pso = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_fake_quant"))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, x);
        cmd.set_bytes(1, &p);
        cmd.dispatch_threadgroups([p.n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    pub fn post_norm_res(
        &self,
        cmd: &CommandBatch<'_>,
        x: &BufferView,
        y: &BufferView,
        w: &BufferView,
        p: GlmPostNormResParams,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_post_norm_res"))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, x);
        cmd.set_view(1, y);
        cmd.set_view(2, w);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([p.n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    pub fn post_norm_res_pre_norm(
        &self,
        cmd: &CommandBatch<'_>,
        x: &BufferView,
        y: &BufferView,
        post_w: &BufferView,
        pre_w: &BufferView,
        out: &BufferView,
        p: GlmPostNormResParams,
    ) -> Result<(), MetalError> {
        let pso = self
            .cache
            .get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_post_norm_res_pre_norm"))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, x);
        cmd.set_view(1, y);
        cmd.set_view(2, post_w);
        cmd.set_view(3, pre_w);
        cmd.set_view(4, out);
        cmd.set_bytes(5, &p);
        cmd.dispatch_threadgroups([p.n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    pub fn swiglu(
        &self,
        cmd: &CommandBatch<'_>,
        gate: &BufferView,
        up: &BufferView,
        out: &BufferView,
        p: GlmSwigluParams,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_swiglu"))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, gate);
        cmd.set_view(1, up);
        cmd.set_view(2, out);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([p.n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    pub fn qk_norm_rope_kv(
        &self,
        cmd: &CommandBatch<'_>,
        q: &BufferView,
        k: &BufferView,
        v: &BufferView,
        q_norm: &BufferView,
        k_norm: &BufferView,
        rope_freq: &BufferView,
        kv_k: &BufferView,
        kv_v: &BufferView,
        node_k: &BufferView,
        node_v: &BufferView,
        meta: &BufferView,
        p: GlmQkRopeKvParams,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_qk_norm_rope_kv"))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, q);
        cmd.set_view(1, k);
        cmd.set_view(2, v);
        cmd.set_view(3, q_norm);
        cmd.set_view(4, k_norm);
        cmd.set_view(5, rope_freq);
        cmd.set_view(6, kv_k);
        cmd.set_view(7, kv_v);
        cmd.set_view(8, node_k);
        cmd.set_view(9, node_v);
        cmd.set_view(10, meta);
        cmd.set_bytes(11, &p);
        cmd.dispatch_threadgroups([p.n_heads + p.n_kv_heads, p.n_tok, 1], [32, 1, 1]);
        Ok(())
    }

    pub fn attn_gated(
        &self,
        cmd: &CommandBatch<'_>,
        q: &BufferView,
        kv_k: &BufferView,
        kv_v: &BufferView,
        node_k: &BufferView,
        node_v: &BufferView,
        meta: &BufferView,
        partials: &BufferView,
        gate: &BufferView,
        out: &BufferView,
        p: GlmAttnParams,
    ) -> Result<(), MetalError> {
        let use_flash = p.hd == 128
            && p.n_kv_heads > 0
            && p.n_heads == p.n_kv_heads * 16
            && std::env::var("LOOPY_GLIMMER_FLASH_ATTN").as_deref() != Ok("0");
        if use_flash {
            let pso_f = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_attn_gqa16_flash"))?;
            cmd.set_pipeline(&pso_f);
            cmd.set_view(0, q);
            cmd.set_view(1, kv_k);
            cmd.set_view(2, kv_v);
            cmd.set_view(3, node_k);
            cmd.set_view(4, node_v);
            cmd.set_view(5, meta);
            cmd.set_view(6, partials);
            cmd.set_view(7, gate);
            cmd.set_view(8, out);
            cmd.set_bytes(9, &p);
            let ty = if p.mode == 1 { p.n_tok } else { p.n_tok.div_ceil(4) };
            cmd.dispatch_threadgroups([p.n_kv_heads, ty, p.n_splits], [128, 1, 1]);
            if p.n_splits == 1 {
                return Ok(());
            }
            cmd.memory_barrier_buffers();
            let pso_m = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_attn_merge"))?;
            cmd.set_pipeline(&pso_m);
            cmd.set_view(0, partials);
            cmd.set_view(1, gate);
            cmd.set_view(2, out);
            cmd.set_bytes(3, &p);
            cmd.dispatch_threadgroups([p.n_heads, p.n_tok, 1], [32, 1, 1]);
            return Ok(());
        }

        let pso_s = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_attn_split"))?;
        cmd.set_pipeline(&pso_s);
        cmd.set_view(0, q);
        cmd.set_view(1, kv_k);
        cmd.set_view(2, kv_v);
        cmd.set_view(3, node_k);
        cmd.set_view(4, node_v);
        cmd.set_view(5, meta);
        cmd.set_view(6, partials);
        cmd.set_bytes(7, &p);
        cmd.dispatch_threadgroups([p.n_heads, p.n_tok, p.n_splits], [32, 1, 1]);

        cmd.memory_barrier_buffers();

        let pso_m = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_attn_merge"))?;
        cmd.set_pipeline(&pso_m);
        cmd.set_view(0, partials);
        cmd.set_view(1, gate);
        cmd.set_view(2, out);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([p.n_heads, p.n_tok, 1], [32, 1, 1]);
        Ok(())
    }

    pub fn tree_commit(
        &self,
        cmd: &CommandBatch<'_>,
        node_k: &BufferView,
        node_v: &BufferView,
        kv_k: &BufferView,
        kv_v: &BufferView,
        keep: &BufferView,
        p: GlmTreeCommitParams,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_tree_commit"))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, node_k);
        cmd.set_view(1, node_v);
        cmd.set_view(2, kv_k);
        cmd.set_view(3, kv_v);
        cmd.set_view(4, keep);
        cmd.set_bytes(5, &p);
        cmd.dispatch_threadgroups([p.kv_dim.div_ceil(256), p.n_keep, 1], [256, 1, 1]);
        Ok(())
    }

    pub fn argmax(
        &self,
        cmd: &CommandBatch<'_>,
        logits: &BufferView,
        part_tok: &BufferView,
        part_val: &BufferView,
        out_tok: &BufferView,
        out_val: &BufferView,
        p: GlmArgmaxParams,
    ) -> Result<(), MetalError> {
        let pso1 = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_argmax_s1"))?;
        cmd.set_pipeline(&pso1);
        cmd.set_view(0, logits);
        cmd.set_view(1, part_tok);
        cmd.set_view(2, part_val);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([p.n_tg, p.n_tok, 1], [256, 1, 1]);

        cmd.memory_barrier_buffers();

        let pso2 = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_argmax_s2"))?;
        cmd.set_pipeline(&pso2);
        cmd.set_view(0, part_tok);
        cmd.set_view(1, part_val);
        cmd.set_view(2, out_tok);
        cmd.set_view(3, out_val);
        cmd.set_bytes(4, &p);
        cmd.dispatch_threadgroups([p.n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    pub fn copy_tap(
        &self,
        cmd: &CommandBatch<'_>,
        src: &BufferView,
        taps: &BufferView,
        p: GlmCopyTapParams,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_copy_tap"))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, src);
        cmd.set_view(1, taps);
        cmd.set_bytes(2, &p);
        cmd.dispatch_threadgroups([p.d.div_ceil(256), p.n_tok, 1], [256, 1, 1]);
        Ok(())
    }
}
