use loopy_gguf::GgmlType;

use crate::buffer::CudaBufferView;
use crate::device::CudaStream;
use crate::error::{CudaError, Result};
use crate::ffi::{self, LoopyCudaPackedQ4View, LoopyCudaPackedQ6KView};

pub use crate::ffi::{CudaMoeVerifyPlan, DeviceStepState};

pub const MOE_MAX_EXPERTS: usize = 128;
pub const MOE_MAX_TOP_K: usize = 8;
pub const MAX_VERIFY_TOKENS: usize = 16;
pub const MOE_MAX_VERIFY_TOKENS: usize = MAX_VERIFY_TOKENS;
pub const MAX_BATCH_SEQS: usize = 32;
pub const MAX_ATTN_SPLITS: usize = 16;
pub const MOE_PREFILL_MAX_PAIRS: usize = 16384;
pub const QWEN4_MOE_PLAN_BYTES: usize = 200_704;
pub const QWEN4_MAX_EXPERTS: usize = 256;

#[derive(Clone, Copy, Debug)]
pub struct CudaQwen4MoeWeightView {
    pub qtype: CudaQuantType,
    pub p0: u64,
    pub p1: u64,
    pub p2: u64,
    pub p3: u64,
}

#[allow(non_camel_case_types)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CudaQuantType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q8_0,
    Q4_K,
    Q6_K,
    Q2_K,
    Q3_K,
}

impl CudaQuantType {
    pub fn from_ggml(ty: GgmlType) -> Result<Self> {
        match ty {
            GgmlType::F32 => Ok(Self::F32),
            GgmlType::F16 => Ok(Self::F16),
            GgmlType::BF16 => Ok(Self::BF16),
            GgmlType::Q4_0 => Ok(Self::Q4_0),
            GgmlType::Q8_0 => Ok(Self::Q8_0),
            GgmlType::Q4_K => Ok(Self::Q4_K),
            GgmlType::Q6_K => Ok(Self::Q6_K),
            GgmlType::Q2_K => Ok(Self::Q2_K),
            GgmlType::Q3_K => Ok(Self::Q3_K),
            _ => Err(CudaError::Unsupported(format!("GGML type {ty:?}"))),
        }
    }

    pub const fn to_ffi_id(self) -> i32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q8_0 => 3,
            Self::Q4_K => 4,
            Self::Q6_K => 5,
            Self::Q2_K => 6,
            Self::Q3_K => 7,
            Self::BF16 => 8,
        }
    }

    pub const fn row_bytes(self, cols: usize) -> usize {
        match self {
            Self::F32 => cols * 4,
            Self::F16 | Self::BF16 => cols * 2,
            Self::Q4_0 => (cols / 32) * 18,
            Self::Q8_0 => (cols / 32) * 34,
            Self::Q4_K => (cols / 256) * 144,
            Self::Q6_K => (cols / 256) * 210,
            Self::Q2_K => (cols / 256) * 84,
            Self::Q3_K => (cols / 256) * 110,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CudaPackedQ4View<'a> {
    pub qs: &'a CudaBufferView,
    pub scales: &'a CudaBufferView,
    pub n_rows: u32,
    pub n_cols: u32,
}

impl CudaPackedQ4View<'_> {
    #[inline]
    pub fn to_ffi(self) -> LoopyCudaPackedQ4View {
        LoopyCudaPackedQ4View {
            qs_ptr: self.qs.dev_ptr(),
            scales_ptr: self.scales.dev_ptr(),
            n_rows: self.n_rows,
            n_cols: self.n_cols,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CudaPackedQ6KView<'a> {
    pub ql: &'a CudaBufferView,
    pub qh: &'a CudaBufferView,
    pub scales: &'a CudaBufferView,
    pub d: &'a CudaBufferView,
    pub n_rows: u32,
    pub n_cols: u32,
}

impl CudaPackedQ6KView<'_> {
    #[inline]
    pub fn to_ffi(self) -> LoopyCudaPackedQ6KView {
        LoopyCudaPackedQ6KView {
            ql_ptr: self.ql.dev_ptr(),
            qh_ptr: self.qh.dev_ptr(),
            scales_ptr: self.scales.dev_ptr(),
            d_ptr: self.d.dev_ptr(),
            n_rows: self.n_rows,
            n_cols: self.n_cols,
        }
    }
}

#[derive(Clone, Copy, Default)]
pub struct CudaKernels;

impl CudaKernels {
    pub fn new() -> Self {
        Self
    }

    #[allow(clippy::too_many_arguments)]
    pub fn repack_q4_0(
        &self,
        stream: &CudaStream,
        raw_src: u64,
        dst_qs: u64,
        dst_scales: u64,
        n_rows: u32,
        n_blocks: u32,
        dst_row_offset: u32,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_repack_q4_0(
                stream.raw(),
                raw_src,
                dst_qs,
                dst_scales,
                n_rows,
                n_blocks,
                dst_row_offset,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn repack_q6_k(
        &self,
        stream: &CudaStream,
        raw_src: u64,
        dst_ql: u64,
        dst_qh: u64,
        dst_scales: u64,
        dst_d: u64,
        n_rows: u32,
        n_blocks: u32,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_repack_q6_k(
                stream.raw(),
                raw_src,
                dst_ql,
                dst_qh,
                dst_scales,
                dst_d,
                n_rows,
                n_blocks,
            )
        })
    }

    pub fn repack_q8_0_to_q4_0(
        &self,
        stream: &CudaStream,
        raw_q8: u64,
        dst_qs: u64,
        dst_scales: u64,
        n_rows: u32,
        n_blocks: u32,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_repack_q8_0_to_q4_0(
                stream.raw(),
                raw_q8,
                dst_qs,
                dst_scales,
                n_rows,
                n_blocks,
            )
        })
    }

    pub fn repack_f32_to_f16(
        &self,
        stream: &CudaStream,
        src: u64,
        dst: u64,
        count: u32,
    ) -> Result<()> {
        ffi::check_cuda(unsafe { ffi::loopy_cuda_repack_f32_to_f16(stream.raw(), src, dst, count) })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn embed_q6k(
        &self,
        stream: &CudaStream,
        embd: CudaPackedQ6KView<'_>,
        tok_ids_ptr: u64,
        n_tok: u32,
        state_ptr: u64,
        imm_tok_id: u32,
        indirect: bool,
        scale: f32,
        out_ptr: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_embed_q6k(
                stream.raw(),
                embd.to_ffi(),
                tok_ids_ptr,
                n_tok,
                state_ptr,
                imm_tok_id,
                i32::from(indirect),
                scale,
                out_ptr,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn embed_raw(
        &self,
        stream: &CudaStream,
        qtype: CudaQuantType,
        raw_embd: u64,
        vocab_size: u32,
        d: u32,
        tok_ids_ptr: u64,
        n_tok: u32,
        state_ptr: u64,
        indirect: bool,
        scale: f32,
        out_ptr: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_embed_raw(
                stream.raw(),
                qtype.to_ffi_id(),
                raw_embd,
                vocab_size,
                d,
                tok_ids_ptr,
                n_tok,
                state_ptr,
                i32::from(indirect),
                scale,
                out_ptr,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_rmsnorm_qkv_q4(
        &self,
        stream: &CudaStream,
        inp_l: u64,
        attn_norm: u64,
        eps: f32,
        w_qkv: CudaPackedQ4View<'_>,
        q_dim: u32,
        k_dim: u32,
        v_dim: u32,
        q_out: u64,
        k_out: u64,
        v_out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_fused_rmsnorm_qkv_q4(
                stream.raw(),
                inp_l,
                attn_norm,
                eps,
                w_qkv.to_ffi(),
                q_dim,
                k_dim,
                v_dim,
                q_out,
                k_out,
                v_out,
            )
        })
    }

    pub fn gemv_q4(
        &self,
        stream: &CudaStream,
        w: CudaPackedQ4View<'_>,
        x: u64,
        out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe { ffi::loopy_cuda_gemv_q4(stream.raw(), w.to_ffi(), x, out) })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_raw(
        &self,
        stream: &CudaStream,
        qtype: CudaQuantType,
        data: u64,
        rows: u32,
        cols: u32,
        x: u64,
        out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_gemv_raw(stream.raw(), qtype.to_ffi_id(), data, rows, cols, x, out)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm(
        &self,
        stream: &CudaStream,
        x: u64,
        weight: u64,
        d: u32,
        n_tok: u32,
        eps: f32,
        out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_rms_norm(stream.raw(), x, weight, d, n_tok, eps, out)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_post_attn_prep(
        &self,
        stream: &CudaStream,
        attn_proj_out: u64,
        inp_l: u64,
        post_attn_norm: u64,
        ffn_norm: u64,
        pre_ffw_norm_2: u64,
        gate_inp_scale: u64,
        d: u32,
        n_tok: u32,
        eps: f32,
        is_moe: bool,
        attn_out: u64,
        ffn_in: u64,
        x_moe: u64,
        tmp_router: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_fused_post_attn_prep(
                stream.raw(),
                attn_proj_out,
                inp_l,
                post_attn_norm,
                ffn_norm,
                pre_ffw_norm_2,
                gate_inp_scale,
                d,
                n_tok,
                eps,
                i32::from(is_moe),
                attn_out,
                ffn_in,
                x_moe,
                tmp_router,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn router_f16(
        &self,
        stream: &CudaStream,
        gate_inp_f16: u64,
        down_exps_scale: u64,
        tmp_router: u64,
        n_experts: u32,
        top_k: u32,
        d: u32,
        n_tok: u32,
        router_logits: u64,
        topk_experts: u64,
        topk_weights: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_router_f16(
                stream.raw(),
                gate_inp_f16,
                down_exps_scale,
                tmp_router,
                n_experts,
                top_k,
                d,
                n_tok,
                router_logits,
                topk_experts,
                topk_weights,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn router_raw(
        &self,
        stream: &CudaStream,
        qtype: CudaQuantType,
        gate_inp_raw: u64,
        down_exps_scale: u64,
        tmp_router: u64,
        n_experts: u32,
        top_k: u32,
        d: u32,
        n_tok: u32,
        router_logits: u64,
        topk_experts: u64,
        topk_weights: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_router_raw(
                stream.raw(),
                qtype.to_ffi_id(),
                gate_inp_raw,
                down_exps_scale,
                tmp_router,
                n_experts,
                top_k,
                d,
                n_tok,
                router_logits,
                topk_experts,
                topk_weights,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_shared_moe_gu_q4(
        &self,
        stream: &CudaStream,
        ffn_in: u64,
        x_moe: u64,
        shared_gu: CudaPackedQ4View<'_>,
        ff: u32,
        moe_g_qs: u64,
        moe_g_sc: u64,
        moe_u_qs: u64,
        moe_u_sc: u64,
        moe_ff: u32,
        d: u32,
        top_k: u32,
        topk_experts: u64,
        mlp_inter: u64,
        moe_inter: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_fused_shared_moe_gu_q4(
                stream.raw(),
                ffn_in,
                x_moe,
                shared_gu.to_ffi(),
                ff,
                moe_g_qs,
                moe_g_sc,
                moe_u_qs,
                moe_u_sc,
                moe_ff,
                d,
                top_k,
                topk_experts,
                mlp_inter,
                moe_inter,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dense_gu_q4(
        &self,
        stream: &CudaStream,
        x: u64,
        gate: CudaPackedQ4View<'_>,
        up: CudaPackedQ4View<'_>,
        ff: u32,
        d: u32,
        out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_dense_gu_q4(
                stream.raw(),
                x,
                gate.to_ffi(),
                up.to_ffi(),
                ff,
                d,
                out,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_shared_moe_down_q4(
        &self,
        stream: &CudaStream,
        mlp_inter: u64,
        moe_inter: u64,
        shared_down: CudaPackedQ4View<'_>,
        moe_d_qs: u64,
        moe_d_sc: u64,
        d: u32,
        ff: u32,
        moe_ff: u32,
        top_k: u32,
        topk_experts: u64,
        topk_weights: u64,
        mlp_down: u64,
        moe_acc: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_fused_shared_moe_down_q4(
                stream.raw(),
                mlp_inter,
                moe_inter,
                shared_down.to_ffi(),
                moe_d_qs,
                moe_d_sc,
                d,
                ff,
                moe_ff,
                top_k,
                topk_experts,
                topk_weights,
                mlp_down,
                moe_acc,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_post_ffn_combine(
        &self,
        stream: &CudaStream,
        mlp_down: u64,
        moe_acc: u64,
        attn_out: u64,
        p1: u64,
        p2: u64,
        p_final: u64,
        d: u32,
        n_tok: u32,
        eps: f32,
        layer_output_scale: f32,
        is_moe: bool,
        inp_l: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_fused_post_ffn_combine(
                stream.raw(),
                mlp_down,
                moe_acc,
                attn_out,
                p1,
                p2,
                p_final,
                d,
                n_tok,
                eps,
                layer_output_scale,
                i32::from(is_moe),
                inp_l,
            )
        })
    }

    pub fn mul_gelu_tanh(&self, stream: &CudaStream, gate: u64, up: u64, count: u32) -> Result<()> {
        ffi::check_cuda(unsafe { ffi::loopy_cuda_mul_gelu_tanh(stream.raw(), gate, up, count) })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_raw_single_token(
        &self,
        stream: &CudaStream,
        gu_qtype: CudaQuantType,
        dn_qtype: CudaQuantType,
        gate_raw: u64,
        up_raw: u64,
        is_fused_gu: bool,
        down_raw: u64,
        x_moe: u64,
        d: u32,
        moe_ff: u32,
        top_k: u32,
        topk_experts: u64,
        topk_weights: u64,
        moe_inter: u64,
        moe_acc: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_moe_raw_single_token(
                stream.raw(),
                gu_qtype.to_ffi_id(),
                dn_qtype.to_ffi_id(),
                gate_raw,
                up_raw,
                i32::from(is_fused_gu),
                down_raw,
                x_moe,
                d,
                moe_ff,
                top_k,
                topk_experts,
                topk_weights,
                moe_inter,
                moe_acc,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qk_v_norm_rope_kv_write(
        &self,
        stream: &CudaStream,
        q: u64,
        k: u64,
        v: u64,
        q_norm: u64,
        k_norm: u64,
        rope_freqs: u64,
        kv_k: u64,
        kv_v: u64,
        n_heads: u32,
        n_kv: u32,
        hd: u32,
        vd: u32,
        rope_dim: u32,
        rope_theta: f32,
        eps: f32,
        k_eq_v: bool,
        skip_kv_write: bool,
        swa_cap: u32,
        kv_layer_cap: u32,
        n_tok: u32,
        imm_start_pos: u32,
        state_ptr: u64,
        indirect_pos: bool,
        batch_pos: u64,
        batch_k_offsets: u64,
        batch_v_offsets: u64,
    ) -> Result<()> {
        self.qk_v_norm_rope_kv_write_indirect_mode(
            stream,
            q,
            k,
            v,
            q_norm,
            k_norm,
            rope_freqs,
            kv_k,
            kv_v,
            n_heads,
            n_kv,
            hd,
            vd,
            rope_dim,
            rope_theta,
            eps,
            k_eq_v,
            skip_kv_write,
            swa_cap,
            kv_layer_cap,
            n_tok,
            imm_start_pos,
            state_ptr,
            i32::from(indirect_pos),
            batch_pos,
            batch_k_offsets,
            batch_v_offsets,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qk_v_norm_rope_kv_write_indirect_mode(
        &self,
        stream: &CudaStream,
        q: u64,
        k: u64,
        v: u64,
        q_norm: u64,
        k_norm: u64,
        rope_freqs: u64,
        kv_k: u64,
        kv_v: u64,
        n_heads: u32,
        n_kv: u32,
        hd: u32,
        vd: u32,
        rope_dim: u32,
        rope_theta: f32,
        eps: f32,
        k_eq_v: bool,
        skip_kv_write: bool,
        swa_cap: u32,
        kv_layer_cap: u32,
        n_tok: u32,
        imm_start_pos: u32,
        state_ptr: u64,
        indirect_pos_mode: i32,
        batch_pos: u64,
        batch_k_offsets: u64,
        batch_v_offsets: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qk_v_norm_rope_kv_write(
                stream.raw(),
                q,
                k,
                v,
                q_norm,
                k_norm,
                rope_freqs,
                kv_k,
                kv_v,
                n_heads,
                n_kv,
                hd,
                vd,
                rope_dim,
                rope_theta,
                eps,
                i32::from(k_eq_v),
                i32::from(skip_kv_write),
                swa_cap,
                kv_layer_cap,
                n_tok,
                imm_start_pos,
                state_ptr,
                indirect_pos_mode,
                batch_pos,
                batch_k_offsets,
                batch_v_offsets,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_decoding_splitk(
        &self,
        stream: &CudaStream,
        q: u64,
        kv_k: u64,
        kv_v: u64,
        n_heads: u32,
        n_kv: u32,
        hd: u32,
        vd: u32,
        attn_scale: f32,
        softcap: f32,
        swa_window: u32,
        swa_cap: u32,
        n_splits: u32,
        n_tok: u32,
        imm_pos: u32,
        state_ptr: u64,
        indirect_pos: bool,
        kv_len_clamp: u32,
        batch_pos: u64,
        batch_k_offsets: u64,
        batch_v_offsets: u64,
        partial_o: u64,
        partial_ml: u64,
        out: u64,
    ) -> Result<()> {
        self.flash_decoding_splitk_indirect_mode(
            stream,
            q,
            kv_k,
            kv_v,
            n_heads,
            n_kv,
            hd,
            vd,
            attn_scale,
            softcap,
            swa_window,
            swa_cap,
            n_splits,
            n_tok,
            imm_pos,
            state_ptr,
            i32::from(indirect_pos),
            kv_len_clamp,
            batch_pos,
            batch_k_offsets,
            batch_v_offsets,
            partial_o,
            partial_ml,
            out,
        )
    }

    /// Sets, for the calling thread, whether Qwen4 Q8_0 GEMMs with 2..16 tokens use the
    /// bit-exact kernels (default) or the faster tensor-core ones. Returns the previous value.
    /// Takes effect when kernels are encoded, so it also applies to graph captures.
    pub fn qwen4_set_ntok_exact(on: bool) -> bool {
        unsafe { ffi::loopy_cuda_qwen4_set_ntok_exact(i32::from(on)) != 0 }
    }

    /// Sets, for the calling thread, whether batched 5..16-token dense Q8_0 GEMMs may use x16 tensor cores.
    pub fn qwen4_set_batch_x16(on: bool) -> bool {
        unsafe { ffi::loopy_cuda_qwen4_set_batch_x16(i32::from(on)) != 0 }
    }

    /// Overrides, for the calling thread, the LOOPY_QWEN4_PX bitmask (f32-activation decode
    /// kernels); -1 clears the override. Returns the previous override. Takes effect when
    /// kernels are encoded.
    pub fn qwen4_set_px_override(flags: i32) -> i32 {
        unsafe { ffi::loopy_cuda_qwen4_set_px_override(flags) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_decoding_splitk_indirect_mode(
        &self,
        stream: &CudaStream,
        q: u64,
        kv_k: u64,
        kv_v: u64,
        n_heads: u32,
        n_kv: u32,
        hd: u32,
        vd: u32,
        attn_scale: f32,
        softcap: f32,
        swa_window: u32,
        swa_cap: u32,
        n_splits: u32,
        n_tok: u32,
        imm_pos: u32,
        state_ptr: u64,
        indirect_pos_mode: i32,
        kv_len_clamp: u32,
        batch_pos: u64,
        batch_k_offsets: u64,
        batch_v_offsets: u64,
        partial_o: u64,
        partial_ml: u64,
        out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_flash_decoding_splitk(
                stream.raw(),
                q,
                kv_k,
                kv_v,
                n_heads,
                n_kv,
                hd,
                vd,
                attn_scale,
                softcap,
                swa_window,
                swa_cap,
                n_splits,
                n_tok,
                imm_pos,
                state_ptr,
                indirect_pos_mode,
                kv_len_clamp,
                batch_pos,
                batch_k_offsets,
                batch_v_offsets,
                partial_o,
                partial_ml,
                out,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_decoding_splitk_indirect_mode_gated(
        &self,
        stream: &CudaStream,
        q: u64,
        kv_k: u64,
        kv_v: u64,
        n_heads: u32,
        n_kv: u32,
        hd: u32,
        vd: u32,
        attn_scale: f32,
        softcap: f32,
        swa_window: u32,
        swa_cap: u32,
        n_splits: u32,
        n_tok: u32,
        imm_pos: u32,
        state_ptr: u64,
        indirect_pos_mode: i32,
        kv_len_clamp: u32,
        batch_pos: u64,
        batch_k_offsets: u64,
        batch_v_offsets: u64,
        partial_o: u64,
        partial_ml: u64,
        out: u64,
        gate: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_flash_decoding_splitk_gated(
                stream.raw(),
                q,
                kv_k,
                kv_v,
                n_heads,
                n_kv,
                hd,
                vd,
                attn_scale,
                softcap,
                swa_window,
                swa_cap,
                n_splits,
                n_tok,
                imm_pos,
                state_ptr,
                indirect_pos_mode,
                kv_len_clamp,
                batch_pos,
                batch_k_offsets,
                batch_v_offsets,
                partial_o,
                partial_ml,
                out,
                gate,
            )
        })
    }

    /// Like `flash_decoding_splitk_indirect_mode` but always 256 threads per CTA, so a
    /// multi-token window computes each token exactly as a 1-token launch does.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_decoding_splitk_indirect_mode_wide(
        &self,
        stream: &CudaStream,
        q: u64,
        kv_k: u64,
        kv_v: u64,
        n_heads: u32,
        n_kv: u32,
        hd: u32,
        vd: u32,
        attn_scale: f32,
        softcap: f32,
        swa_window: u32,
        swa_cap: u32,
        n_splits: u32,
        n_tok: u32,
        imm_pos: u32,
        state_ptr: u64,
        indirect_pos_mode: i32,
        kv_len_clamp: u32,
        batch_pos: u64,
        batch_k_offsets: u64,
        batch_v_offsets: u64,
        partial_o: u64,
        partial_ml: u64,
        out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_flash_decoding_splitk_wide(
                stream.raw(),
                q,
                kv_k,
                kv_v,
                n_heads,
                n_kv,
                hd,
                vd,
                attn_scale,
                softcap,
                swa_window,
                swa_cap,
                n_splits,
                n_tok,
                imm_pos,
                state_ptr,
                indirect_pos_mode,
                kv_len_clamp,
                batch_pos,
                batch_k_offsets,
                batch_v_offsets,
                partial_o,
                partial_ml,
                out,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_decoding_splitk_indirect_mode_wide_gated(
        &self,
        stream: &CudaStream,
        q: u64,
        kv_k: u64,
        kv_v: u64,
        n_heads: u32,
        n_kv: u32,
        hd: u32,
        vd: u32,
        attn_scale: f32,
        softcap: f32,
        swa_window: u32,
        swa_cap: u32,
        n_splits: u32,
        n_tok: u32,
        imm_pos: u32,
        state_ptr: u64,
        indirect_pos_mode: i32,
        kv_len_clamp: u32,
        batch_pos: u64,
        batch_k_offsets: u64,
        batch_v_offsets: u64,
        partial_o: u64,
        partial_ml: u64,
        out: u64,
        gate: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_flash_decoding_splitk_wide_gated(
                stream.raw(),
                q,
                kv_k,
                kv_v,
                n_heads,
                n_kv,
                hd,
                vd,
                attn_scale,
                softcap,
                swa_window,
                swa_cap,
                n_splits,
                n_tok,
                imm_pos,
                state_ptr,
                indirect_pos_mode,
                kv_len_clamp,
                batch_pos,
                batch_k_offsets,
                batch_v_offsets,
                partial_o,
                partial_ml,
                out,
                gate,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention_prefill(
        &self,
        stream: &CudaStream,
        q: u64,
        kv_k: u64,
        kv_v: u64,
        n_tok: u32,
        imm_start_pos: u32,
        state_ptr: u64,
        indirect_pos: bool,
        n_heads: u32,
        n_kv: u32,
        hd: u32,
        vd: u32,
        attn_scale: f32,
        softcap: f32,
        swa_window: u32,
        swa_cap: u32,
        k_slot_offset: u64,
        v_slot_offset: u64,
        out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_flash_attention_prefill(
                stream.raw(),
                q,
                kv_k,
                kv_v,
                n_tok,
                imm_start_pos,
                state_ptr,
                i32::from(indirect_pos),
                n_heads,
                n_kv,
                hd,
                vd,
                attn_scale,
                softcap,
                swa_window,
                swa_cap,
                k_slot_offset,
                v_slot_offset,
                out,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_q4(
        &self,
        stream: &CudaStream,
        w: CudaPackedQ4View<'_>,
        x: u64,
        n_tok: u32,
        q_dim: u32,
        k_dim: u32,
        v_dim: u32,
        split_qkv: bool,
        out0: u64,
        out1: u64,
        out2: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_gemm_q4(
                stream.raw(),
                w.to_ffi(),
                x,
                n_tok,
                q_dim,
                k_dim,
                v_dim,
                i32::from(split_qkv),
                out0,
                out1,
                out2,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_ntok_gate_up_geglu_q4(
        &self,
        stream: &CudaStream,
        gate: CudaPackedQ4View<'_>,
        up: CudaPackedQ4View<'_>,
        x: u64,
        ff: u32,
        cols: u32,
        n_tok: u32,
        out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_gemm_ntok_gate_up_geglu_q4(
                stream.raw(),
                gate.to_ffi(),
                up.to_ffi(),
                x,
                ff,
                cols,
                n_tok,
                out,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_raw(
        &self,
        stream: &CudaStream,
        qtype: CudaQuantType,
        data: u64,
        rows: u32,
        cols: u32,
        x: u64,
        n_tok: u32,
        q_dim: u32,
        k_dim: u32,
        v_dim: u32,
        split_qkv: bool,
        out0: u64,
        out1: u64,
        out2: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_gemm_raw(
                stream.raw(),
                qtype.to_ffi_id(),
                data,
                rows,
                cols,
                x,
                n_tok,
                q_dim,
                k_dim,
                v_dim,
                i32::from(split_qkv),
                out0,
                out1,
                out2,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped_q4_ntok(
        &self,
        stream: &CudaStream,
        topk_experts: u64,
        topk_weights: u64,
        n_tok: u32,
        top_k: u32,
        n_experts: u32,
        d: u32,
        moe_ff: u32,
        x_moe: u64,
        moe_g_qs: u64,
        moe_g_sc: u64,
        moe_u_qs: u64,
        moe_u_sc: u64,
        moe_d_qs: u64,
        moe_d_sc: u64,
        plan_ptr: u64,
        moe_slot_inter: u64,
        moe_slot_out: u64,
        moe_acc: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_moe_grouped_q4_ntok(
                stream.raw(),
                topk_experts,
                topk_weights,
                n_tok,
                top_k,
                n_experts,
                d,
                moe_ff,
                x_moe,
                moe_g_qs,
                moe_g_sc,
                moe_u_qs,
                moe_u_sc,
                moe_d_qs,
                moe_d_sc,
                plan_ptr,
                moe_slot_inter,
                moe_slot_out,
                moe_acc,
            )
        })
    }

    pub fn prefill_warmup(&self, stream: &CudaStream) -> Result<()> {
        ffi::check_cuda(unsafe { ffi::loopy_cuda_prefill_warmup(stream.raw()) })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_final_norm(
        &self,
        stream: &CudaStream,
        inp_l: u64,
        output_norm: u64,
        d: u32,
        n_tok: u32,
        eps: f32,
        h_final: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_lm_head_final_norm(
                stream.raw(),
                inp_l,
                output_norm,
                d,
                n_tok,
                eps,
                h_final,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_q6k_argmax(
        &self,
        stream: &CudaStream,
        lm_head: CudaPackedQ6KView<'_>,
        h_final: u64,
        n_tok: u32,
        partial_vals: u64,
        partial_idxs: u64,
        out_tokens: u64,
        state_ptr: u64,
        update_state: bool,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_lm_head_q6k_argmax(
                stream.raw(),
                lm_head.to_ffi(),
                h_final,
                n_tok,
                partial_vals,
                partial_idxs,
                out_tokens,
                state_ptr,
                i32::from(update_state),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_raw_argmax(
        &self,
        stream: &CudaStream,
        qtype: CudaQuantType,
        data: u64,
        rows: u32,
        cols: u32,
        h_final: u64,
        n_tok: u32,
        partial_vals: u64,
        partial_idxs: u64,
        out_tokens: u64,
        state_ptr: u64,
        update_state: bool,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_lm_head_raw_argmax(
                stream.raw(),
                qtype.to_ffi_id(),
                data,
                rows,
                cols,
                h_final,
                n_tok,
                partial_vals,
                partial_idxs,
                out_tokens,
                state_ptr,
                i32::from(update_state),
            )
        })
    }

    pub fn lm_head_q6k_logits(
        &self,
        stream: &CudaStream,
        lm_head: CudaPackedQ6KView<'_>,
        h_final: u64,
        n_tok: u32,
        softcap: f32,
        logits: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_lm_head_q6k_logits(
                stream.raw(),
                lm_head.to_ffi(),
                h_final,
                n_tok,
                softcap,
                logits,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_raw_logits(
        &self,
        stream: &CudaStream,
        qtype: CudaQuantType,
        data: u64,
        rows: u32,
        cols: u32,
        h_final: u64,
        n_tok: u32,
        softcap: f32,
        logits: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_lm_head_raw_logits(
                stream.raw(),
                qtype.to_ffi_id(),
                data,
                rows,
                cols,
                h_final,
                n_tok,
                softcap,
                logits,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn assistant_concat_embd_and_h(
        &self,
        stream: &CudaStream,
        embd_qtype: CudaQuantType,
        embd_raw: u64,
        embd_q4: Option<CudaPackedQ4View<'_>>,
        vocab_size: u32,
        d_out: u32,
        scale: f32,
        draft_tokens: u64,
        step: u32,
        h_prev: u64,
        xh: u64,
    ) -> Result<()> {
        let (q4_ffi, is_q4) = match embd_q4 {
            Some(v) => (v.to_ffi(), 1i32),
            None => (LoopyCudaPackedQ4View::default(), 0i32),
        };
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_assistant_concat_embd_and_h(
                stream.raw(),
                embd_qtype.to_ffi_id(),
                embd_raw,
                q4_ffi,
                is_q4,
                vocab_size,
                d_out,
                scale,
                draft_tokens,
                step,
                h_prev,
                xh,
            )
        })
    }

    pub fn scale_add_res(
        &self,
        stream: &CudaStream,
        a: u64,
        res: u64,
        scale: f32,
        count: u32,
        out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_scale_add_res(stream.raw(), a, res, scale, count, out)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn assistant_shortlist_argmax_conf(
        &self,
        stream: &CudaStream,
        embd_qtype: CudaQuantType,
        embd_raw: u64,
        embd_q4: Option<CudaPackedQ4View<'_>>,
        d: u32,
        shortlist_ids: u64,
        shortlist_len: u32,
        out_norm: u64,
        shortlist_logits: u64,
        step: u32,
        draft_tokens: u64,
        draft_probs: u64,
    ) -> Result<()> {
        let (q4_ffi, is_q4) = match embd_q4 {
            Some(v) => (v.to_ffi(), 1i32),
            None => (LoopyCudaPackedQ4View::default(), 0i32),
        };
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_assistant_shortlist_argmax_conf(
                stream.raw(),
                embd_qtype.to_ffi_id(),
                embd_raw,
                q4_ffi,
                is_q4,
                d,
                shortlist_ids,
                shortlist_len,
                out_norm,
                shortlist_logits,
                step,
                draft_tokens,
                draft_probs,
            )
        })
    }

    // ------------------------------------------------------------------
    // Qwen4 quantized kernels (`qwen4_quant.cu`)
    // ------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn repack_q8_0(
        &self,
        stream: &CudaStream,
        raw_src: u64,
        dst_qs: u64,
        dst_scales: u64,
        n_rows: u32,
        n_blocks: u32,
        dst_row_offset: u32,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_repack_q8_0(
                stream.raw(),
                raw_src,
                dst_qs,
                dst_scales,
                n_rows,
                n_blocks,
                dst_row_offset,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn repack_q4_k(
        &self,
        stream: &CudaStream,
        raw_src: u64,
        dst_qs: u64,
        dst_scales: u64,
        dst_dm: u64,
        n_rows: u32,
        n_blocks: u32,
        dst_row_offset: u32,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_repack_q4_k(
                stream.raw(),
                raw_src,
                dst_qs,
                dst_scales,
                dst_dm,
                n_rows,
                n_blocks,
                dst_row_offset,
            )
        })
    }

    pub fn qwen4_quant_warmup(&self, stream: &CudaStream) -> Result<()> {
        ffi::check_cuda(unsafe { ffi::loopy_cuda_qwen4_quant_warmup(stream.raw()) })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn embed_lookup_q8_0(
        &self,
        stream: &CudaStream,
        embd_qs: u64,
        embd_scales: u64,
        vocab_size: u32,
        d: u32,
        tok_ids: u64,
        n_tok: u32,
        state_ptr: u64,
        imm_tok_id: u32,
        indirect: bool,
        out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_embed_lookup_q8_0(
                stream.raw(),
                embd_qs,
                embd_scales,
                vocab_size,
                d,
                tok_ids,
                n_tok,
                state_ptr,
                imm_tok_id,
                i32::from(indirect),
                out,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_embed_lookup_hc_init_q8_0(
        &self,
        stream: &CudaStream,
        embd_qs: u64,
        embd_scales: u64,
        vocab_size: u32,
        d: u32,
        tok_ids: u64,
        n_tok: u32,
        state_ptr: u64,
        imm_tok_id: u32,
        indirect: bool,
        out: u64,
        hc_count: u32,
        res_hc: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_embed_lookup_hc_init_q8_0(
                stream.raw(),
                embd_qs,
                embd_scales,
                vocab_size,
                d,
                tok_ids,
                n_tok,
                state_ptr,
                imm_tok_id,
                i32::from(indirect),
                out,
                hc_count,
                res_hc,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_q8_0_argmax(
        &self,
        stream: &CudaStream,
        w_qs: u64,
        w_scales: u64,
        n_rows: u32,
        n_cols: u32,
        x: u64,
        n_tok: u32,
        partial_vals: u64,
        partial_idxs: u64,
        out_tokens: u64,
        state_ptr: u64,
        update_state: bool,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_lm_head_q8_0_argmax(
                stream.raw(),
                w_qs,
                w_scales,
                n_rows,
                n_cols,
                x,
                n_tok,
                partial_vals,
                partial_idxs,
                out_tokens,
                state_ptr,
                i32::from(update_state),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_q8_0_argmax_fused(
        &self,
        stream: &CudaStream,
        w_qs: u64,
        w_scales: u64,
        n_rows: u32,
        n_cols: u32,
        x: u64,
        n_tok: u32,
        partial_vals: u64,
        partial_idxs: u64,
        out_tokens: u64,
        state_ptr: u64,
        update_state: bool,
        lmh_done: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_lm_head_q8_0_argmax_fused(
                stream.raw(),
                w_qs,
                w_scales,
                n_rows,
                n_cols,
                x,
                n_tok,
                partial_vals,
                partial_idxs,
                out_tokens,
                state_ptr,
                i32::from(update_state),
                lmh_done,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_split_q8_0_bitplane4(
        &self,
        stream: &CudaStream,
        w_qs: u64,
        w_scales: u64,
        n_rows: u32,
        n_cols: u32,
        w_hi_out: u64,
        r_norm_out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_split_q8_0_bitplane4(
                stream.raw(),
                w_qs,
                w_scales,
                n_rows,
                n_cols,
                w_hi_out,
                r_norm_out,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_q8_0_argmax_prune4(
        &self,
        stream: &CudaStream,
        w_qs: u64,
        w_scales: u64,
        w_hi: u64,
        w_r_norm: u64,
        n_rows: u32,
        n_cols: u32,
        x: u64,
        n_tok: u32,
        seed_tok_ids: u64,
        x_norm_tmp: u64,
        lb_u32_tmp: u64,
        partial_vals: u64,
        partial_idxs: u64,
        out_tokens: u64,
        state_ptr: u64,
        update_state: bool,
        lmh_done: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_lm_head_q8_0_argmax_prune4(
                stream.raw(),
                w_qs,
                w_scales,
                w_hi,
                w_r_norm,
                n_rows,
                n_cols,
                x,
                n_tok,
                seed_tok_ids,
                x_norm_tmp,
                lb_u32_tmp,
                partial_vals,
                partial_idxs,
                out_tokens,
                state_ptr,
                i32::from(update_state),
                lmh_done,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_gdn_qkvg_ba_q8_0_f32(
        &self,
        stream: &CudaStream,
        qkvg_qs: u64,
        qkvg_scales: u64,
        n_qkvg_rows: u32,
        ba_w_f32: u64,
        n_ba_rows: u32,
        n_cols: u32,
        x: u64,
        qkvg_out: u64,
        ba_out: u64,
    ) -> Result<bool> {
        let rc = unsafe {
            ffi::loopy_cuda_qwen4_gdn_qkvg_ba_q8_0_f32(
                stream.raw(),
                qkvg_qs,
                qkvg_scales,
                n_qkvg_rows,
                ba_w_f32,
                n_ba_rows,
                n_cols,
                x,
                qkvg_out,
                ba_out,
            )
        };
        if rc < 0 {
            return Ok(false);
        }
        ffi::check_cuda(rc)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_q8_0_logits(
        &self,
        stream: &CudaStream,
        w_qs: u64,
        w_scales: u64,
        n_rows: u32,
        n_cols: u32,
        x: u64,
        n_tok: u32,
        logits: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_lm_head_q8_0_logits(
                stream.raw(),
                w_qs,
                w_scales,
                n_rows,
                n_cols,
                x,
                n_tok,
                logits,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q8_0_gemm_packed(
        &self,
        stream: &CudaStream,
        w_qs: u64,
        w_scales: u64,
        n_rows: u32,
        n_cols: u32,
        x: u64,
        n_tok: u32,
        out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_q8_0_gemm_packed(
                stream.raw(),
                w_qs,
                w_scales,
                n_rows,
                n_cols,
                x,
                n_tok,
                out,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q4_k_gemm_packed(
        &self,
        stream: &CudaStream,
        w_qs: u64,
        w_scales: u64,
        w_dm: u64,
        n_rows: u32,
        n_cols: u32,
        x: u64,
        n_tok: u32,
        out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_q4_k_gemm_packed(
                stream.raw(),
                w_qs,
                w_scales,
                w_dm,
                n_rows,
                n_cols,
                x,
                n_tok,
                out,
            )
        })
    }

    pub fn q6_k_gemm_packed(
        &self,
        stream: &CudaStream,
        w: CudaPackedQ6KView<'_>,
        x: u64,
        n_tok: u32,
        out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_q6_k_gemm_packed(stream.raw(), w.to_ffi(), x, n_tok, out)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bf16_gemm(
        &self,
        stream: &CudaStream,
        w_bf16: u64,
        n_rows: u32,
        n_cols: u32,
        x: u64,
        n_tok: u32,
        out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_bf16_gemm(stream.raw(), w_bf16, n_rows, n_cols, x, n_tok, out)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn f32_gemm(
        &self,
        stream: &CudaStream,
        w_f32: u64,
        n_rows: u32,
        n_cols: u32,
        x: u64,
        n_tok: u32,
        out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_f32_gemm(stream.raw(), w_f32, n_rows, n_cols, x, n_tok, out)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_moe_routed_forward(
        &self,
        stream: &CudaStream,
        topk_experts: u64,
        topk_weights: u64,
        n_tok: u32,
        top_k: u32,
        n_experts: u32,
        d: u32,
        moe_ff: u32,
        x: u64,
        gate: CudaQwen4MoeWeightView,
        up: CudaQwen4MoeWeightView,
        down: CudaQwen4MoeWeightView,
        plan_buf: u64,
        slot_inter: u64,
        slot_out: u64,
        moe_out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_moe_routed_forward(
                stream.raw(),
                topk_experts,
                topk_weights,
                n_tok,
                top_k,
                n_experts,
                d,
                moe_ff,
                x,
                gate.qtype.to_ffi_id(),
                gate.p0,
                gate.p1,
                gate.p2,
                gate.p3,
                up.qtype.to_ffi_id(),
                up.p0,
                up.p1,
                up.p2,
                up.p3,
                down.qtype.to_ffi_id(),
                down.p0,
                down.p1,
                down.p2,
                down.p3,
                plan_buf,
                slot_inter,
                slot_out,
                moe_out,
            )
        })
    }

    /// Routed MoE plus the shared expert in two kernels for 1..16 tokens.
    /// Returns `Ok(false)` when the shape does not qualify; the caller then runs
    /// `qwen4_moe_routed_forward` and `qwen4_shexp_swiglu_add` itself.
    /// `slot_inter` must hold `n_tok * ((top_k + 1) * moe_ff + 1)` floats.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_moe_shexp_fused(
        &self,
        stream: &CudaStream,
        topk_experts: u64,
        topk_weights: u64,
        n_tok: u32,
        top_k: u32,
        n_experts: u32,
        d: u32,
        moe_ff: u32,
        x: u64,
        gate: CudaQwen4MoeWeightView,
        up: CudaQwen4MoeWeightView,
        down: CudaQwen4MoeWeightView,
        sh_gate_inp: u64,
        sh_qtype: CudaQuantType,
        sh_g: (u64, u64),
        sh_u: (u64, u64),
        sh_d: (u64, u64),
        shexp_ff: u32,
        slot_inter: u64,
        moe_out: u64,
    ) -> Result<bool> {
        let rc = unsafe {
            ffi::loopy_cuda_qwen4_moe_shexp_fused(
                stream.raw(),
                topk_experts,
                topk_weights,
                n_tok,
                top_k,
                n_experts,
                d,
                moe_ff,
                x,
                gate.qtype.to_ffi_id(),
                gate.p0,
                gate.p1,
                gate.p2,
                gate.p3,
                up.qtype.to_ffi_id(),
                up.p0,
                up.p1,
                up.p2,
                up.p3,
                down.qtype.to_ffi_id(),
                down.p0,
                down.p1,
                down.p2,
                down.p3,
                sh_gate_inp,
                sh_qtype.to_ffi_id(),
                sh_g.0,
                sh_g.1,
                sh_u.0,
                sh_u.1,
                sh_d.0,
                sh_d.1,
                shexp_ff,
                slot_inter,
                moe_out,
            )
        };
        if rc == -1 {
            return Ok(false);
        }
        ffi::check_cuda(rc)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_moe_shexp_fused_batched(
        &self,
        stream: &CudaStream,
        topk_experts: u64,
        topk_weights: u64,
        n_tok: u32,
        top_k: u32,
        n_experts: u32,
        d: u32,
        moe_ff: u32,
        x: u64,
        gate: CudaQwen4MoeWeightView,
        up: CudaQwen4MoeWeightView,
        down: CudaQwen4MoeWeightView,
        sh_gate_inp: u64,
        sh_qtype: CudaQuantType,
        sh_g: (u64, u64),
        sh_u: (u64, u64),
        sh_d: (u64, u64),
        shexp_ff: u32,
        slot_inter: u64,
        slot_out: u64,
        moe_out: u64,
        plan_buf: u64,
    ) -> Result<bool> {
        let rc = unsafe {
            ffi::loopy_cuda_qwen4_moe_shexp_fused_batched(
                stream.raw(),
                topk_experts,
                topk_weights,
                n_tok,
                top_k,
                n_experts,
                d,
                moe_ff,
                x,
                gate.qtype.to_ffi_id(),
                gate.p0,
                gate.p1,
                gate.p2,
                gate.p3,
                up.qtype.to_ffi_id(),
                up.p0,
                up.p1,
                up.p2,
                up.p3,
                down.qtype.to_ffi_id(),
                down.p0,
                down.p1,
                down.p2,
                down.p3,
                sh_gate_inp,
                sh_qtype.to_ffi_id(),
                sh_g.0,
                sh_g.1,
                sh_u.0,
                sh_u.1,
                sh_d.0,
                sh_d.1,
                shexp_ff,
                slot_inter,
                slot_out,
                moe_out,
                plan_buf,
            )
        };
        if rc == -1 {
            return Ok(false);
        }
        ffi::check_cuda(rc)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_moe_shexp_fused_d4(
        &self,
        stream: &CudaStream,
        topk_experts: u64,
        topk_weights: u64,
        n_tok: u32,
        top_k: u32,
        n_experts: u32,
        d: u32,
        moe_ff: u32,
        x: u64,
        gate: CudaQwen4MoeWeightView,
        up: CudaQwen4MoeWeightView,
        down: CudaQwen4MoeWeightView,
        sh_gate_inp: u64,
        sh_qtype: CudaQuantType,
        sh_g: (u64, u64),
        sh_u: (u64, u64),
        sh_d: (u64, u64),
        shexp_ff: u32,
        slot_inter: u64,
        moe_out: u64,
        d4_scratch: u64,
    ) -> Result<bool> {
        let rc = unsafe {
            ffi::loopy_cuda_qwen4_moe_shexp_fused_d4(
                stream.raw(),
                topk_experts,
                topk_weights,
                n_tok,
                top_k,
                n_experts,
                d,
                moe_ff,
                x,
                gate.qtype.to_ffi_id(),
                gate.p0,
                gate.p1,
                gate.p2,
                gate.p3,
                up.qtype.to_ffi_id(),
                up.p0,
                up.p1,
                up.p2,
                up.p3,
                down.qtype.to_ffi_id(),
                down.p0,
                down.p1,
                down.p2,
                down.p3,
                sh_gate_inp,
                sh_qtype.to_ffi_id(),
                sh_g.0,
                sh_g.1,
                sh_u.0,
                sh_u.1,
                sh_d.0,
                sh_d.1,
                shexp_ff,
                slot_inter,
                moe_out,
                d4_scratch,
            )
        };
        if rc == -1 {
            return Ok(false);
        }
        ffi::check_cuda(rc)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_shexp_swiglu_add(
        &self,
        stream: &CudaStream,
        x: u64,
        gate_inp_shexp: u64,
        qtype: CudaQuantType,
        g_p0: u64,
        g_p1: u64,
        u_p0: u64,
        u_p1: u64,
        d_p0: u64,
        d_p1: u64,
        d: u32,
        shexp_ff: u32,
        n_tok: u32,
        shexp_inter: u64,
        out_accum: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_shexp_swiglu_add(
                stream.raw(),
                x,
                gate_inp_shexp,
                qtype.to_ffi_id(),
                g_p0,
                g_p1,
                u_p0,
                u_p1,
                d_p0,
                d_p1,
                d,
                shexp_ff,
                n_tok,
                shexp_inter,
                out_accum,
            )
        })
    }

    // ------------------------------------------------------------------
    // Qwen4 architecture op kernels (`qwen4_ops.cu`)
    // ------------------------------------------------------------------

    /// GPU PLE gather (see `qwen4_ple_gather_kernel`). `state != 0` selects CUDA-Graph decode mode.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_ple_gather(
        &self,
        stream: &CudaStream,
        table: u64,
        ggml_type: i32,
        row_bytes: u64,
        n_rows: u64,
        head_dim: u32,
        n_heads: u32,
        heads_per_ngram: u32,
        ngram_size: u32,
        eos: u32,
        params: u64,
        hist: u64,
        state: u64,
        start_pos: u32,
        n_tok: u32,
        scale: f32,
        out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_ple_gather(
                stream.raw(),
                table,
                ggml_type,
                row_bytes,
                n_rows,
                head_dim,
                n_heads,
                heads_per_ngram,
                ngram_size,
                eos,
                params,
                hist,
                state,
                start_pos,
                n_tok,
                scale,
                out,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_ple_gather_window(
        &self,
        stream: &CudaStream,
        table: u64,
        ggml_type: i32,
        row_bytes: u64,
        n_rows: u64,
        head_dim: u32,
        n_heads: u32,
        heads_per_ngram: u32,
        ngram_size: u32,
        eos: u32,
        params: u64,
        hist: u64,
        state: u64,
        start_pos: u32,
        n_tok: u32,
        scale: f32,
        out: u64,
        tok_ids: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_ple_gather_window(
                stream.raw(),
                table,
                ggml_type,
                row_bytes,
                n_rows,
                head_dim,
                n_heads,
                heads_per_ngram,
                ngram_size,
                eos,
                params,
                hist,
                state,
                start_pos,
                n_tok,
                scale,
                out,
                tok_ids,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_ple_gather_tree3(
        &self,
        stream: &CudaStream,
        table: u64,
        ggml_type: i32,
        row_bytes: u64,
        n_rows: u64,
        head_dim: u32,
        n_heads: u32,
        heads_per_ngram: u32,
        ngram_size: u32,
        eos: u32,
        params: u64,
        hist: u64,
        state: u64,
        start_pos: u32,
        scale: f32,
        out: u64,
        tok_ids: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_ple_gather_tree3(
                stream.raw(),
                table,
                ggml_type,
                row_bytes,
                n_rows,
                head_dim,
                n_heads,
                heads_per_ngram,
                ngram_size,
                eos,
                params,
                hist,
                state,
                start_pos,
                scale,
                out,
                tok_ids,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_ple_gather_batched(
        &self,
        stream: &CudaStream,
        table: u64,
        ggml_type: i32,
        row_bytes: u64,
        n_rows: u64,
        head_dim: u32,
        n_heads: u32,
        heads_per_ngram: u32,
        ngram_size: u32,
        eos: u32,
        params: u64,
        hist: u64,
        hist_slot_stride: u64,
        batch_pos: u64,
        batch_slots: u64,
        tok_ids: u64,
        n_tok: u32,
        scale: f32,
        out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_ple_gather_batched(
                stream.raw(),
                table,
                ggml_type,
                row_bytes,
                n_rows,
                head_dim,
                n_heads,
                heads_per_ngram,
                ngram_size,
                eos,
                params,
                hist,
                hist_slot_stride,
                batch_pos,
                batch_slots,
                tok_ids,
                n_tok,
                scale,
                out,
            )
        })
    }

    pub fn qwen4_hc_init(
        &self,
        stream: &CudaStream,
        embd: u64,
        n_tok: u32,
        hc: u32,
        d: u32,
        res_hc: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_hc_init(stream.raw(), embd, n_tok, hc, d, res_hc)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_grouped_rmsnorm(
        &self,
        stream: &CudaStream,
        x: u64,
        w: u64,
        n_tok: u32,
        hc: u32,
        d: u32,
        eps: f32,
        out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_grouped_rmsnorm(stream.raw(), x, w, n_tok, hc, d, eps, out)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_hc_silu_scale_split(
        &self,
        stream: &CudaStream,
        lo_inject: u64,
        n_tok: u32,
        hc: u32,
        hc_lr: u32,
        lo_out: u64,
        inject_out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_hc_silu_scale_split(
                stream.raw(),
                lo_inject,
                n_tok,
                hc,
                hc_lr,
                lo_out,
                inject_out,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_hc_gate_collapse(
        &self,
        stream: &CudaStream,
        xn: u64,
        gate: u64,
        n_tok: u32,
        hc: u32,
        d: u32,
        cur_out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_hc_gate_collapse(stream.raw(), xn, gate, n_tok, hc, d, cur_out)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_hc_post_combine(
        &self,
        stream: &CudaStream,
        res_hc: u64,
        block_out: u64,
        inject: u64,
        n_tok: u32,
        hc: u32,
        d: u32,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_hc_post_combine(
                stream.raw(),
                res_hc,
                block_out,
                inject,
                n_tok,
                hc,
                d,
            )
        })
    }

    /// 1-token single-stream GDN conv1d + SiLU + L2 norm fused with the F32 beta/alpha GEMV
    /// (bit-identical to the two launches). Returns false (nothing launched) for unsupported shapes.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_gdn_conv1d_ba_1tok(
        &self,
        stream: &CudaStream,
        qkv_in: u64,
        conv_w: u64,
        conv_state: u64,
        h_k: u32,
        h_v: u32,
        head_k_dim: u32,
        head_v_dim: u32,
        conv_kernel: u32,
        eps: f32,
        q_out: u64,
        k_out: u64,
        v_out: u64,
        ba_w: u64,
        n_ba_rows: u32,
        n_cols: u32,
        x: u64,
        ba_out: u64,
    ) -> Result<bool> {
        let rc = unsafe {
            ffi::loopy_cuda_qwen4_gdn_conv1d_ba_1tok(
                stream.raw(),
                qkv_in,
                conv_w,
                conv_state,
                h_k,
                h_v,
                head_k_dim,
                head_v_dim,
                conv_kernel,
                eps,
                q_out,
                k_out,
                v_out,
                ba_w,
                n_ba_rows,
                n_cols,
                x,
                ba_out,
            )
        };
        if rc < 0 {
            return Ok(false);
        }
        ffi::check_cuda(rc)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_gdn_conv1d_ba_ntok(
        &self,
        stream: &CudaStream,
        qkv_in: u64,
        qkv_stride: u32,
        conv_w: u64,
        conv_state: u64,
        n_tok: u32,
        h_k: u32,
        h_v: u32,
        head_k_dim: u32,
        head_v_dim: u32,
        conv_kernel: u32,
        eps: f32,
        q_out: u64,
        k_out: u64,
        v_out: u64,
        ba_w: u64,
        n_ba_rows: u32,
        n_cols: u32,
        x: u64,
        dt_bias: u64,
        ssm_a: u64,
        beta_out: u64,
        g_out: u64,
    ) -> Result<bool> {
        let rc = unsafe {
            ffi::loopy_cuda_qwen4_gdn_conv1d_ba_ntok(
                stream.raw(),
                qkv_in,
                qkv_stride,
                conv_w,
                conv_state,
                n_tok,
                h_k,
                h_v,
                head_k_dim,
                head_v_dim,
                conv_kernel,
                eps,
                q_out,
                k_out,
                v_out,
                ba_w,
                n_ba_rows,
                n_cols,
                x,
                dt_bias,
                ssm_a,
                beta_out,
                g_out,
            )
        };
        if rc < 0 {
            return Ok(false);
        }
        ffi::check_cuda(rc)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_gdn_conv1d_ba_ntok_pp(
        &self,
        stream: &CudaStream,
        qkv_in: u64,
        qkv_stride: u32,
        conv_w: u64,
        conv_state: u64,
        n_tok: u32,
        h_k: u32,
        h_v: u32,
        head_k_dim: u32,
        head_v_dim: u32,
        conv_kernel: u32,
        eps: f32,
        q_out: u64,
        k_out: u64,
        v_out: u64,
        ba_w: u64,
        n_ba_rows: u32,
        n_cols: u32,
        x: u64,
        dt_bias: u64,
        ssm_a: u64,
        beta_out: u64,
        g_out: u64,
        conv_state_mid: u64,
    ) -> Result<bool> {
        let rc = unsafe {
            ffi::loopy_cuda_qwen4_gdn_conv1d_ba_ntok_pp(
                stream.raw(),
                qkv_in,
                qkv_stride,
                conv_w,
                conv_state,
                n_tok,
                h_k,
                h_v,
                head_k_dim,
                head_v_dim,
                conv_kernel,
                eps,
                q_out,
                k_out,
                v_out,
                ba_w,
                n_ba_rows,
                n_cols,
                x,
                dt_bias,
                ssm_a,
                beta_out,
                g_out,
                conv_state_mid,
            )
        };
        if rc < 0 {
            return Ok(false);
        }
        ffi::check_cuda(rc)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_gdn_conv1d_ba_ntok_pp2(
        &self,
        stream: &CudaStream,
        qkv_in: u64,
        qkv_stride: u32,
        conv_w: u64,
        conv_state: u64,
        n_tok: u32,
        h_k: u32,
        h_v: u32,
        head_k_dim: u32,
        head_v_dim: u32,
        conv_kernel: u32,
        eps: f32,
        q_out: u64,
        k_out: u64,
        v_out: u64,
        ba_w: u64,
        n_ba_rows: u32,
        n_cols: u32,
        x: u64,
        dt_bias: u64,
        ssm_a: u64,
        beta_out: u64,
        g_out: u64,
        conv_state_mid: u64,
        conv_state_mid1: u64,
    ) -> Result<bool> {
        let rc = unsafe {
            ffi::loopy_cuda_qwen4_gdn_conv1d_ba_ntok_pp2(
                stream.raw(),
                qkv_in,
                qkv_stride,
                conv_w,
                conv_state,
                n_tok,
                h_k,
                h_v,
                head_k_dim,
                head_v_dim,
                conv_kernel,
                eps,
                q_out,
                k_out,
                v_out,
                ba_w,
                n_ba_rows,
                n_cols,
                x,
                dt_bias,
                ssm_a,
                beta_out,
                g_out,
                conv_state_mid,
                conv_state_mid1,
            )
        };
        if rc < 0 {
            return Ok(false);
        }
        ffi::check_cuda(rc)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_gdn_conv1d_ba_ntok_dst(
        &self,
        stream: &CudaStream,
        qkv_in: u64,
        qkv_stride: u32,
        conv_w: u64,
        conv_state: u64,
        n_tok: u32,
        h_k: u32,
        h_v: u32,
        head_k_dim: u32,
        head_v_dim: u32,
        conv_kernel: u32,
        eps: f32,
        q_out: u64,
        k_out: u64,
        v_out: u64,
        ba_w: u64,
        n_ba_rows: u32,
        n_cols: u32,
        x: u64,
        dt_bias: u64,
        ssm_a: u64,
        beta_out: u64,
        g_out: u64,
        conv_state_dst: u64,
    ) -> Result<bool> {
        let rc = unsafe {
            ffi::loopy_cuda_qwen4_gdn_conv1d_ba_ntok_dst(
                stream.raw(),
                qkv_in,
                qkv_stride,
                conv_w,
                conv_state,
                n_tok,
                h_k,
                h_v,
                head_k_dim,
                head_v_dim,
                conv_kernel,
                eps,
                q_out,
                k_out,
                v_out,
                ba_w,
                n_ba_rows,
                n_cols,
                x,
                dt_bias,
                ssm_a,
                beta_out,
                g_out,
                conv_state_dst,
            )
        };
        if rc < 0 {
            return Ok(false);
        }
        ffi::check_cuda(rc)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_gdn_conv1d_ba_batched(
        &self,
        stream: &CudaStream,
        qkv_in: u64,
        qkv_stride: u32,
        conv_w: u64,
        conv_state: u64,
        batch_slots: u64,
        batch_state_stride: u64,
        n_tok: u32,
        h_k: u32,
        h_v: u32,
        head_k_dim: u32,
        head_v_dim: u32,
        conv_kernel: u32,
        eps: f32,
        q_out: u64,
        k_out: u64,
        v_out: u64,
        ba_w: u64,
        n_ba_rows: u32,
        n_cols: u32,
        x: u64,
        dt_bias: u64,
        ssm_a: u64,
        beta_out: u64,
        g_out: u64,
    ) -> Result<bool> {
        let rc = unsafe {
            ffi::loopy_cuda_qwen4_gdn_conv1d_ba_batched(
                stream.raw(),
                qkv_in,
                qkv_stride,
                conv_w,
                conv_state,
                batch_slots,
                batch_state_stride,
                n_tok,
                h_k,
                h_v,
                head_k_dim,
                head_v_dim,
                conv_kernel,
                eps,
                q_out,
                k_out,
                v_out,
                ba_w,
                n_ba_rows,
                n_cols,
                x,
                dt_bias,
                ssm_a,
                beta_out,
                g_out,
            )
        };
        if rc < 0 {
            return Ok(false);
        }
        ffi::check_cuda(rc)?;
        Ok(true)
    }

    /// 1-token GDN recurrence (head_k_dim 128) with the beta/decay kernel folded in; reads the
    /// merged [beta | alpha] projection. Bit-identical to beta_decay + recurrence.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_gdn_recurrence_1tok_ba(
        &self,
        stream: &CudaStream,
        q: u64,
        k: u64,
        v: u64,
        ba: u64,
        dt_bias: u64,
        ssm_a: u64,
        ssm_state: u64,
        h_k: u32,
        h_v: u32,
        head_v_dim: u32,
        out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_gdn_recurrence_1tok_ba(
                stream.raw(),
                q,
                k,
                v,
                ba,
                dt_bias,
                ssm_a,
                ssm_state,
                h_k,
                h_v,
                head_v_dim,
                out,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_gdn_recurrence_1tok_ba_gated(
        &self,
        stream: &CudaStream,
        q: u64,
        k: u64,
        v: u64,
        ba: u64,
        dt_bias: u64,
        ssm_a: u64,
        ssm_state: u64,
        h_k: u32,
        h_v: u32,
        head_v_dim: u32,
        out: u64,
        z: u64,
        z_stride: u32,
        z_offset: u32,
        ssm_norm: u64,
        eps: f32,
        gdn_done: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_gdn_recurrence_1tok_ba_gated(
                stream.raw(),
                q,
                k,
                v,
                ba,
                dt_bias,
                ssm_a,
                ssm_state,
                h_k,
                h_v,
                head_v_dim,
                out,
                z,
                z_stride,
                z_offset,
                ssm_norm,
                eps,
                gdn_done,
            )
        })
    }

    /// Fused 1-token F32 router GEMV + softmax top-k (bit-identical to the two launches).
    /// `done_counter` is a zeroed device u32 owned by the caller (one per engine scratch); the
    /// last CTA to finish uses it to find out it runs the top-k. Returns false (nothing
    /// launched) for unsupported shapes.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_router_gemv_topk_f32(
        &self,
        stream: &CudaStream,
        w_f32: u64,
        n_rows: u32,
        n_cols: u32,
        x: u64,
        logits: u64,
        top_k: u32,
        topk_experts: u64,
        topk_weights: u64,
        done_counter: u64,
    ) -> Result<bool> {
        let rc = unsafe {
            ffi::loopy_cuda_qwen4_router_gemv_topk_f32(
                stream.raw(),
                w_f32,
                n_rows,
                n_cols,
                x,
                logits,
                top_k,
                topk_experts,
                topk_weights,
                done_counter,
            )
        };
        if rc < 0 {
            return Ok(false);
        }
        ffi::check_cuda(rc)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_router_gemv_topk_f32_ntok(
        &self,
        stream: &CudaStream,
        w_f32: u64,
        n_rows: u32,
        n_cols: u32,
        x: u64,
        n_tok: u32,
        logits: u64,
        top_k: u32,
        topk_experts: u64,
        topk_weights: u64,
        done_counter: u64,
    ) -> Result<bool> {
        let rc = unsafe {
            ffi::loopy_cuda_qwen4_router_gemv_topk_f32_ntok(
                stream.raw(),
                w_f32,
                n_rows,
                n_cols,
                x,
                n_tok,
                logits,
                top_k,
                topk_experts,
                topk_weights,
                done_counter,
            )
        };
        if rc < 0 {
            return Ok(false);
        }
        ffi::check_cuda(rc)?;
        Ok(true)
    }

    /// Fused 1-token `qwen4_hc_silu_scale_split` + Q8_0 hc up GEMV + `qwen4_hc_gate_collapse`,
    /// bit-identical to the three launches. Returns false (nothing launched) for unsupported shapes.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_hc_up_collapse_q8_0(
        &self,
        stream: &CudaStream,
        w_qs: u64,
        w_scales: u64,
        hc: u32,
        d: u32,
        hc_lr: u32,
        lo_inject: u64,
        inject_out: u64,
        xn: u64,
        cur_out: u64,
    ) -> Result<bool> {
        let rc = unsafe {
            ffi::loopy_cuda_qwen4_hc_up_collapse_q8_0(
                stream.raw(),
                w_qs,
                w_scales,
                hc,
                d,
                hc_lr,
                lo_inject,
                inject_out,
                xn,
                cur_out,
            )
        };
        if rc < 0 {
            return Ok(false);
        }
        ffi::check_cuda(rc)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_hc_up_collapse_q8_0_ntok(
        &self,
        stream: &CudaStream,
        w_qs: u64,
        w_scales: u64,
        hc: u32,
        d: u32,
        hc_lr: u32,
        lo_stride: u32,
        lo_inject: u64,
        n_tok: u32,
        inject_out: u64,
        xn: u64,
        cur_out: u64,
    ) -> Result<bool> {
        let rc = unsafe {
            ffi::loopy_cuda_qwen4_hc_up_collapse_q8_0_ntok(
                stream.raw(),
                w_qs,
                w_scales,
                hc,
                d,
                hc_lr,
                lo_stride,
                lo_inject,
                n_tok,
                inject_out,
                xn,
                cur_out,
            )
        };
        if rc < 0 {
            return Ok(false);
        }
        ffi::check_cuda(rc)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_hc_down_up_q8_0_ntok(
        &self,
        stream: &CudaStream,
        down_qs: u64,
        down_scales: u64,
        down_rows: u32,
        up_qs: u64,
        up_scales: u64,
        hc: u32,
        d: u32,
        hc_lr: u32,
        n_tok: u32,
        xn: u64,
        lo_tmp: u64,
        inject_out: u64,
        cur_out: u64,
    ) -> Result<bool> {
        let rc = unsafe {
            ffi::loopy_cuda_qwen4_hc_down_up_q8_0_ntok(
                stream.raw(),
                down_qs,
                down_scales,
                down_rows,
                up_qs,
                up_scales,
                hc,
                d,
                hc_lr,
                n_tok,
                xn,
                lo_tmp,
                inject_out,
                cur_out,
            )
        };
        if rc < 0 {
            return Ok(false);
        }
        ffi::check_cuda(rc)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_hc_up_collapse_bf16(
        &self,
        stream: &CudaStream,
        w_bf16: u64,
        hc: u32,
        d: u32,
        hc_lr: u32,
        lo_inject: u64,
        inject_out: u64,
        xn: u64,
        cur_out: u64,
    ) -> Result<bool> {
        let rc = unsafe {
            ffi::loopy_cuda_qwen4_hc_up_collapse_bf16(
                stream.raw(),
                w_bf16,
                hc,
                d,
                hc_lr,
                lo_inject,
                inject_out,
                xn,
                cur_out,
            )
        };
        if rc < 0 {
            return Ok(false);
        }
        ffi::check_cuda(rc)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_hc_up_collapse_bf16_ntok(
        &self,
        stream: &CudaStream,
        w_bf16: u64,
        hc: u32,
        d: u32,
        hc_lr: u32,
        lo_stride: u32,
        lo_inject: u64,
        n_tok: u32,
        inject_out: u64,
        xn: u64,
        cur_out: u64,
    ) -> Result<bool> {
        let rc = unsafe {
            ffi::loopy_cuda_qwen4_hc_up_collapse_bf16_ntok(
                stream.raw(),
                w_bf16,
                hc,
                d,
                hc_lr,
                lo_stride,
                lo_inject,
                n_tok,
                inject_out,
                xn,
                cur_out,
            )
        };
        if rc < 0 {
            return Ok(false);
        }
        ffi::check_cuda(rc)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_hc_up_collapse_q4_0(
        &self,
        stream: &CudaStream,
        w_qs: u64,
        w_scales: u64,
        hc: u32,
        d: u32,
        hc_lr: u32,
        lo_inject: u64,
        inject_out: u64,
        xn: u64,
        cur_out: u64,
    ) -> Result<bool> {
        let rc = unsafe {
            ffi::loopy_cuda_qwen4_hc_up_collapse_q4_0(
                stream.raw(),
                w_qs,
                w_scales,
                hc,
                d,
                hc_lr,
                lo_inject,
                inject_out,
                xn,
                cur_out,
            )
        };
        if rc < 0 {
            return Ok(false);
        }
        ffi::check_cuda(rc)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_hc_up_collapse_q4_0_ntok(
        &self,
        stream: &CudaStream,
        w_qs: u64,
        w_scales: u64,
        hc: u32,
        d: u32,
        hc_lr: u32,
        lo_stride: u32,
        lo_inject: u64,
        n_tok: u32,
        inject_out: u64,
        xn: u64,
        cur_out: u64,
    ) -> Result<bool> {
        let rc = unsafe {
            ffi::loopy_cuda_qwen4_hc_up_collapse_q4_0_ntok(
                stream.raw(),
                w_qs,
                w_scales,
                hc,
                d,
                hc_lr,
                lo_stride,
                lo_inject,
                n_tok,
                inject_out,
                xn,
                cur_out,
            )
        };
        if rc < 0 {
            return Ok(false);
        }
        ffi::check_cuda(rc)?;
        Ok(true)
    }

    /// Fused `qwen4_hc_post_combine` + `qwen4_grouped_rmsnorm(res_hc, w) -> out`, bit-identical
    /// to the two launches.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_hc_post_combine_rmsnorm(
        &self,
        stream: &CudaStream,
        res_hc: u64,
        block_out: u64,
        inject: u64,
        w: u64,
        n_tok: u32,
        hc: u32,
        d: u32,
        eps: f32,
        out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_hc_post_combine_rmsnorm(
                stream.raw(),
                res_hc,
                block_out,
                inject,
                w,
                n_tok,
                hc,
                d,
                eps,
                out,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_ple_gate_norm(
        &self,
        stream: &CudaStream,
        key_raw: u64,
        value: u64,
        res_hc: u64,
        norm_key: u64,
        norm_query: u64,
        norm_conv: u64,
        n_tok: u32,
        hc: u32,
        d: u32,
        eps: f32,
        gated_out: u64,
        normed_out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_ple_gate_norm(
                stream.raw(),
                key_raw,
                value,
                res_hc,
                norm_key,
                norm_query,
                norm_conv,
                n_tok,
                hc,
                d,
                eps,
                gated_out,
                normed_out,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_ple_gate_norm_strided(
        &self,
        stream: &CudaStream,
        key_raw: u64,
        value: u64,
        res_hc: u64,
        norm_key: u64,
        norm_query: u64,
        norm_conv: u64,
        n_tok: u32,
        hc: u32,
        d: u32,
        kv_tok_stride: u32,
        eps: f32,
        gated_out: u64,
        normed_out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_ple_gate_norm_strided(
                stream.raw(),
                key_raw,
                value,
                res_hc,
                norm_key,
                norm_query,
                norm_conv,
                n_tok,
                hc,
                d,
                kv_tok_stride,
                eps,
                gated_out,
                normed_out,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_ple_gate_norm_conv1d_add(
        &self,
        stream: &CudaStream,
        key_raw: u64,
        value: u64,
        res_hc: u64,
        norm_key: u64,
        norm_query: u64,
        norm_conv: u64,
        conv_w_f16: u64,
        ple_conv_state: u64,
        ple_conv_state_mid: u64,
        gated_scratch: u64,
        normed_scratch: u64,
        n_tok: u32,
        hc: u32,
        d: u32,
        conv_kernel: u32,
        dilation: u32,
        kv_tok_stride: u32,
        eps: f32,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_ple_gate_norm_conv1d_add(
                stream.raw(),
                key_raw,
                value,
                res_hc,
                norm_key,
                norm_query,
                norm_conv,
                conv_w_f16,
                ple_conv_state,
                ple_conv_state_mid,
                gated_scratch,
                normed_scratch,
                n_tok,
                hc,
                d,
                conv_kernel,
                dilation,
                kv_tok_stride,
                eps,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_ple_dilated_conv1d_add(
        &self,
        stream: &CudaStream,
        normed: u64,
        gated: u64,
        conv_w_f16: u64,
        ple_conv_state: u64,
        n_tok: u32,
        channels: u32,
        conv_kernel: u32,
        dilation: u32,
        batch_slots: u64,
        batch_state_stride: u64,
        res_hc: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_ple_dilated_conv1d_add(
                stream.raw(),
                normed,
                gated,
                conv_w_f16,
                ple_conv_state,
                n_tok,
                channels,
                conv_kernel,
                dilation,
                batch_slots,
                batch_state_stride,
                res_hc,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_ple_dilated_conv1d_add_pp(
        &self,
        stream: &CudaStream,
        normed: u64,
        gated: u64,
        conv_w_f16: u64,
        ple_conv_state: u64,
        n_tok: u32,
        channels: u32,
        conv_kernel: u32,
        dilation: u32,
        batch_slots: u64,
        batch_state_stride: u64,
        res_hc: u64,
        ple_conv_state_mid: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_ple_dilated_conv1d_add_pp(
                stream.raw(),
                normed,
                gated,
                conv_w_f16,
                ple_conv_state,
                n_tok,
                channels,
                conv_kernel,
                dilation,
                batch_slots,
                batch_state_stride,
                res_hc,
                ple_conv_state_mid,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_ple_dilated_conv1d_add_pp2(
        &self,
        stream: &CudaStream,
        normed: u64,
        gated: u64,
        conv_w_f16: u64,
        ple_conv_state: u64,
        n_tok: u32,
        channels: u32,
        conv_kernel: u32,
        dilation: u32,
        batch_slots: u64,
        batch_state_stride: u64,
        res_hc: u64,
        ple_conv_state_mid: u64,
        ple_conv_state_mid1: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_ple_dilated_conv1d_add_pp2(
                stream.raw(),
                normed,
                gated,
                conv_w_f16,
                ple_conv_state,
                n_tok,
                channels,
                conv_kernel,
                dilation,
                batch_slots,
                batch_state_stride,
                res_hc,
                ple_conv_state_mid,
                ple_conv_state_mid1,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_ple_dilated_conv1d_add_dst(
        &self,
        stream: &CudaStream,
        normed: u64,
        gated: u64,
        conv_w_f16: u64,
        ple_conv_state: u64,
        n_tok: u32,
        channels: u32,
        conv_kernel: u32,
        dilation: u32,
        batch_slots: u64,
        batch_state_stride: u64,
        res_hc: u64,
        ple_conv_state_dst: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_ple_dilated_conv1d_add_dst(
                stream.raw(),
                normed,
                gated,
                conv_w_f16,
                ple_conv_state,
                n_tok,
                channels,
                conv_kernel,
                dilation,
                batch_slots,
                batch_state_stride,
                res_hc,
                ple_conv_state_dst,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_gdn_beta_decay(
        &self,
        stream: &CudaStream,
        ba_or_beta: u64,
        alpha_in: u64,
        dt_bias: u64,
        ssm_a: u64,
        n_tok: u32,
        n_v_heads: u32,
        beta_out: u64,
        g_out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_gdn_beta_decay(
                stream.raw(),
                ba_or_beta,
                alpha_in,
                dt_bias,
                ssm_a,
                n_tok,
                n_v_heads,
                beta_out,
                g_out,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_gdn_conv1d_silu_l2norm(
        &self,
        stream: &CudaStream,
        qkv_in: u64,
        qkv_stride: u32,
        conv_w: u64,
        conv_state: u64,
        n_tok: u32,
        h_k: u32,
        h_v: u32,
        head_k_dim: u32,
        head_v_dim: u32,
        conv_kernel: u32,
        eps: f32,
        batch_slots: u64,
        batch_state_stride: u64,
        q_out: u64,
        k_out: u64,
        v_out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_gdn_conv1d_silu_l2norm(
                stream.raw(),
                qkv_in,
                qkv_stride,
                conv_w,
                conv_state,
                n_tok,
                h_k,
                h_v,
                head_k_dim,
                head_v_dim,
                conv_kernel,
                eps,
                batch_slots,
                batch_state_stride,
                q_out,
                k_out,
                v_out,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_gdn_conv1d_silu_l2norm_pp(
        &self,
        stream: &CudaStream,
        qkv_in: u64,
        qkv_stride: u32,
        conv_w: u64,
        conv_state: u64,
        n_tok: u32,
        h_k: u32,
        h_v: u32,
        head_k_dim: u32,
        head_v_dim: u32,
        conv_kernel: u32,
        eps: f32,
        batch_slots: u64,
        batch_state_stride: u64,
        q_out: u64,
        k_out: u64,
        v_out: u64,
        conv_state_mid: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_gdn_conv1d_silu_l2norm_pp(
                stream.raw(),
                qkv_in,
                qkv_stride,
                conv_w,
                conv_state,
                n_tok,
                h_k,
                h_v,
                head_k_dim,
                head_v_dim,
                conv_kernel,
                eps,
                batch_slots,
                batch_state_stride,
                q_out,
                k_out,
                v_out,
                conv_state_mid,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_gdn_conv1d_silu_l2norm_pp2(
        &self,
        stream: &CudaStream,
        qkv_in: u64,
        qkv_stride: u32,
        conv_w: u64,
        conv_state: u64,
        n_tok: u32,
        h_k: u32,
        h_v: u32,
        head_k_dim: u32,
        head_v_dim: u32,
        conv_kernel: u32,
        eps: f32,
        batch_slots: u64,
        batch_state_stride: u64,
        q_out: u64,
        k_out: u64,
        v_out: u64,
        conv_state_mid: u64,
        conv_state_mid1: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_gdn_conv1d_silu_l2norm_pp2(
                stream.raw(),
                qkv_in,
                qkv_stride,
                conv_w,
                conv_state,
                n_tok,
                h_k,
                h_v,
                head_k_dim,
                head_v_dim,
                conv_kernel,
                eps,
                batch_slots,
                batch_state_stride,
                q_out,
                k_out,
                v_out,
                conv_state_mid,
                conv_state_mid1,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_gdn_wy_prefill(
        &self,
        stream: &CudaStream,
        q: u64,
        k: u64,
        v: u64,
        g: u64,
        beta: u64,
        ssm_state: u64,
        n_tok: u32,
        h_k: u32,
        h_v: u32,
        head_k_dim: u32,
        head_v_dim: u32,
        out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_gdn_wy_prefill(
                stream.raw(),
                q,
                k,
                v,
                g,
                beta,
                ssm_state,
                n_tok,
                h_k,
                h_v,
                head_k_dim,
                head_v_dim,
                out,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_gdn_recurrence(
        &self,
        stream: &CudaStream,
        q: u64,
        k: u64,
        v: u64,
        g: u64,
        beta: u64,
        ssm_state: u64,
        n_tok: u32,
        h_k: u32,
        h_v: u32,
        head_k_dim: u32,
        head_v_dim: u32,
        batch_slots: u64,
        batch_state_stride: u64,
        out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_gdn_recurrence(
                stream.raw(),
                q,
                k,
                v,
                g,
                beta,
                ssm_state,
                n_tok,
                h_k,
                h_v,
                head_k_dim,
                head_v_dim,
                batch_slots,
                batch_state_stride,
                out,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_gdn_recurrence_gated(
        &self,
        stream: &CudaStream,
        q: u64,
        k: u64,
        v: u64,
        g: u64,
        beta: u64,
        ssm_state: u64,
        n_tok: u32,
        h_k: u32,
        h_v: u32,
        head_k_dim: u32,
        head_v_dim: u32,
        batch_slots: u64,
        batch_state_stride: u64,
        out: u64,
        z: u64,
        z_stride: u32,
        z_offset: u32,
        ssm_norm: u64,
        eps: f32,
        gdn_done: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_gdn_recurrence_gated(
                stream.raw(),
                q,
                k,
                v,
                g,
                beta,
                ssm_state,
                n_tok,
                h_k,
                h_v,
                head_k_dim,
                head_v_dim,
                batch_slots,
                batch_state_stride,
                out,
                z,
                z_stride,
                z_offset,
                ssm_norm,
                eps,
                gdn_done,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_gdn_recurrence_gated_pp(
        &self,
        stream: &CudaStream,
        q: u64,
        k: u64,
        v: u64,
        g: u64,
        beta: u64,
        ssm_state: u64,
        n_tok: u32,
        h_k: u32,
        h_v: u32,
        head_k_dim: u32,
        head_v_dim: u32,
        batch_slots: u64,
        batch_state_stride: u64,
        out: u64,
        z: u64,
        z_stride: u32,
        z_offset: u32,
        ssm_norm: u64,
        eps: f32,
        gdn_done: u64,
        ssm_state_mid: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_gdn_recurrence_gated_pp(
                stream.raw(),
                q,
                k,
                v,
                g,
                beta,
                ssm_state,
                n_tok,
                h_k,
                h_v,
                head_k_dim,
                head_v_dim,
                batch_slots,
                batch_state_stride,
                out,
                z,
                z_stride,
                z_offset,
                ssm_norm,
                eps,
                gdn_done,
                ssm_state_mid,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_gdn_recurrence_gated_pp2(
        &self,
        stream: &CudaStream,
        q: u64,
        k: u64,
        v: u64,
        g: u64,
        beta: u64,
        ssm_state: u64,
        n_tok: u32,
        h_k: u32,
        h_v: u32,
        head_k_dim: u32,
        head_v_dim: u32,
        batch_slots: u64,
        batch_state_stride: u64,
        out: u64,
        z: u64,
        z_stride: u32,
        z_offset: u32,
        ssm_norm: u64,
        eps: f32,
        gdn_done: u64,
        ssm_state_mid: u64,
        ssm_state_mid1: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_gdn_recurrence_gated_pp2(
                stream.raw(),
                q,
                k,
                v,
                g,
                beta,
                ssm_state,
                n_tok,
                h_k,
                h_v,
                head_k_dim,
                head_v_dim,
                batch_slots,
                batch_state_stride,
                out,
                z,
                z_stride,
                z_offset,
                ssm_norm,
                eps,
                gdn_done,
                ssm_state_mid,
                ssm_state_mid1,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_gdn_recurrence_gated_dst(
        &self,
        stream: &CudaStream,
        q: u64,
        k: u64,
        v: u64,
        g: u64,
        beta: u64,
        ssm_state: u64,
        n_tok: u32,
        h_k: u32,
        h_v: u32,
        head_k_dim: u32,
        head_v_dim: u32,
        batch_slots: u64,
        batch_state_stride: u64,
        out: u64,
        z: u64,
        z_stride: u32,
        z_offset: u32,
        ssm_norm: u64,
        eps: f32,
        gdn_done: u64,
        ssm_state_dst: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_gdn_recurrence_gated_dst(
                stream.raw(),
                q,
                k,
                v,
                g,
                beta,
                ssm_state,
                n_tok,
                h_k,
                h_v,
                head_k_dim,
                head_v_dim,
                batch_slots,
                batch_state_stride,
                out,
                z,
                z_stride,
                z_offset,
                ssm_norm,
                eps,
                gdn_done,
                ssm_state_dst,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_gdn_sigmoid_gated_rmsnorm(
        &self,
        stream: &CudaStream,
        out: u64,
        z: u64,
        z_stride: u32,
        z_offset: u32,
        ssm_norm: u64,
        n_tok: u32,
        h_v: u32,
        head_v_dim: u32,
        eps: f32,
        dst: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_gdn_sigmoid_gated_rmsnorm(
                stream.raw(),
                out,
                z,
                z_stride,
                z_offset,
                ssm_norm,
                n_tok,
                h_v,
                head_v_dim,
                eps,
                dst,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_qsa_qknorm_rope_kvwrite(
        &self,
        stream: &CudaStream,
        q_full: u64,
        k: u64,
        v: u64,
        q_norm: u64,
        k_norm: u64,
        kv_k: u64,
        kv_v: u64,
        n_tok: u32,
        n_heads: u32,
        n_kv: u32,
        head_dim: u32,
        rope_dim: u32,
        rope_theta: f32,
        eps: f32,
        imm_start_pos: u32,
        state: u64,
        indirect_pos: bool,
        batch_pos: u64,
        batch_k_offsets: u64,
        batch_v_offsets: u64,
        q_out: u64,
        gate_out: u64,
    ) -> Result<()> {
        self.qwen4_qsa_qknorm_rope_kvwrite_mode(
            stream,
            q_full,
            k,
            v,
            q_norm,
            k_norm,
            kv_k,
            kv_v,
            n_tok,
            n_heads,
            n_kv,
            head_dim,
            rope_dim,
            rope_theta,
            eps,
            imm_start_pos,
            state,
            i32::from(indirect_pos),
            batch_pos,
            batch_k_offsets,
            batch_v_offsets,
            q_out,
            gate_out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_qsa_qknorm_rope_kvwrite_mode(
        &self,
        stream: &CudaStream,
        q_full: u64,
        k: u64,
        v: u64,
        q_norm: u64,
        k_norm: u64,
        kv_k: u64,
        kv_v: u64,
        n_tok: u32,
        n_heads: u32,
        n_kv: u32,
        head_dim: u32,
        rope_dim: u32,
        rope_theta: f32,
        eps: f32,
        imm_start_pos: u32,
        state: u64,
        indirect_pos: i32,
        batch_pos: u64,
        batch_k_offsets: u64,
        batch_v_offsets: u64,
        q_out: u64,
        gate_out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_qsa_qknorm_rope_kvwrite(
                stream.raw(),
                q_full,
                k,
                v,
                q_norm,
                k_norm,
                kv_k,
                kv_v,
                n_tok,
                n_heads,
                n_kv,
                head_dim,
                rope_dim,
                rope_theta,
                eps,
                imm_start_pos,
                state,
                indirect_pos,
                batch_pos,
                batch_k_offsets,
                batch_v_offsets,
                q_out,
                gate_out,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_qsa_qknorm_rope_kvwrite_packed_mode(
        &self,
        stream: &CudaStream,
        q_full: u64,
        k: u64,
        v: u64,
        q_norm: u64,
        k_norm: u64,
        kv_k: u64,
        kv_v: u64,
        n_tok: u32,
        n_heads: u32,
        n_kv: u32,
        head_dim: u32,
        rope_dim: u32,
        rope_theta: f32,
        eps: f32,
        imm_start_pos: u32,
        state: u64,
        indirect_mode: i32,
        batch_pos: u64,
        batch_k_offsets: u64,
        batch_v_offsets: u64,
        q_out: u64,
        gate_out: u64,
        qkv_stride: u32,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_qsa_qknorm_rope_kvwrite_packed(
                stream.raw(),
                q_full,
                k,
                v,
                q_norm,
                k_norm,
                kv_k,
                kv_v,
                n_tok,
                n_heads,
                n_kv,
                head_dim,
                rope_dim,
                rope_theta,
                eps,
                imm_start_pos,
                state,
                indirect_mode,
                batch_pos,
                batch_k_offsets,
                batch_v_offsets,
                q_out,
                gate_out,
                qkv_stride,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_qsa_qknorm_rope_kvwrite_packed(
        &self,
        stream: &CudaStream,
        q_full: u64,
        k: u64,
        v: u64,
        q_norm: u64,
        k_norm: u64,
        kv_k: u64,
        kv_v: u64,
        n_tok: u32,
        n_heads: u32,
        n_kv: u32,
        head_dim: u32,
        rope_dim: u32,
        rope_theta: f32,
        eps: f32,
        imm_start_pos: u32,
        state: u64,
        indirect_pos: bool,
        batch_pos: u64,
        batch_k_offsets: u64,
        batch_v_offsets: u64,
        q_out: u64,
        gate_out: u64,
        qkv_stride: u32,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_qsa_qknorm_rope_kvwrite_packed(
                stream.raw(),
                q_full,
                k,
                v,
                q_norm,
                k_norm,
                kv_k,
                kv_v,
                n_tok,
                n_heads,
                n_kv,
                head_dim,
                rope_dim,
                rope_theta,
                eps,
                imm_start_pos,
                state,
                i32::from(indirect_pos),
                batch_pos,
                batch_k_offsets,
                batch_v_offsets,
                q_out,
                gate_out,
                qkv_stride,
            )
        })
    }

    pub fn qwen4_qsa_sigmoid_gate(
        &self,
        stream: &CudaStream,
        attn_out: u64,
        gate: u64,
        count: u32,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_qsa_sigmoid_gate(stream.raw(), attn_out, gate, count)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_qsa_indexer_update_pool(
        &self,
        stream: &CudaStream,
        k_raw_in: u64,
        indexer_k_norm: u64,
        k_raw_cache: u64,
        k_pool_cache: u64,
        n_tok: u32,
        indexer_head_dim: u32,
        kpool: u32,
        rope_dim: u32,
        rope_theta: f32,
        eps: f32,
        imm_start_pos: u32,
        state: u64,
        indirect_pos: bool,
        batch_pos: u64,
        batch_slots: u64,
        kraw_slot_stride: u64,
        kpool_slot_stride: u64,
    ) -> Result<()> {
        self.qwen4_qsa_indexer_update_pool_mode(
            stream,
            k_raw_in,
            indexer_k_norm,
            k_raw_cache,
            k_pool_cache,
            n_tok,
            indexer_head_dim,
            kpool,
            rope_dim,
            rope_theta,
            eps,
            imm_start_pos,
            state,
            i32::from(indirect_pos),
            batch_pos,
            batch_slots,
            kraw_slot_stride,
            kpool_slot_stride,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_qsa_indexer_update_pool_mode(
        &self,
        stream: &CudaStream,
        k_raw_in: u64,
        indexer_k_norm: u64,
        k_raw_cache: u64,
        k_pool_cache: u64,
        n_tok: u32,
        indexer_head_dim: u32,
        kpool: u32,
        rope_dim: u32,
        rope_theta: f32,
        eps: f32,
        imm_start_pos: u32,
        state: u64,
        indirect_pos: i32,
        batch_pos: u64,
        batch_slots: u64,
        kraw_slot_stride: u64,
        kpool_slot_stride: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_qsa_indexer_update_pool(
                stream.raw(),
                k_raw_in,
                indexer_k_norm,
                k_raw_cache,
                k_pool_cache,
                n_tok,
                indexer_head_dim,
                kpool,
                rope_dim,
                rope_theta,
                eps,
                imm_start_pos,
                state,
                indirect_pos,
                batch_pos,
                batch_slots,
                kraw_slot_stride,
                kpool_slot_stride,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_qsa_indexer_kproj_update_pool_bf16(
        &self,
        stream: &CudaStream,
        w_bf16: u64,
        n_cols: u32,
        x: u64,
        indexer_k_norm: u64,
        k_raw_cache: u64,
        k_pool_cache: u64,
        n_tok: u32,
        indexer_head_dim: u32,
        kpool: u32,
        rope_dim: u32,
        rope_theta: f32,
        eps: f32,
        imm_start_pos: u32,
        state: u64,
        indirect_pos: i32,
        done_counter: u64,
    ) -> Result<bool> {
        let rc = unsafe {
            ffi::loopy_cuda_qwen4_qsa_indexer_kproj_update_pool_bf16(
                stream.raw(),
                w_bf16,
                n_cols,
                x,
                indexer_k_norm,
                k_raw_cache,
                k_pool_cache,
                n_tok,
                indexer_head_dim,
                kpool,
                rope_dim,
                rope_theta,
                eps,
                imm_start_pos,
                state,
                indirect_pos,
                done_counter,
            )
        };
        if rc < 0 {
            return Ok(false);
        }
        ffi::check_cuda(rc)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_qsa_indexer_topk_and_attn(
        &self,
        stream: &CudaStream,
        q_idx_in: u64,
        indexer_q_norm: u64,
        k_pool_cache: u64,
        q_attn: u64,
        kv_k: u64,
        kv_v: u64,
        n_tok: u32,
        n_heads: u32,
        n_kv: u32,
        head_dim: u32,
        indexer_n_heads: u32,
        indexer_head_dim: u32,
        kpool: u32,
        indexer_top_k: u32,
        rope_dim: u32,
        rope_theta: f32,
        eps: f32,
        attn_scale: f32,
        imm_start_pos: u32,
        state: u64,
        indirect_pos: bool,
        batch_pos: u64,
        batch_k_offsets: u64,
        batch_v_offsets: u64,
        batch_slots: u64,
        kpool_slot_stride: u64,
        max_blocks: u32,
        block_scores_scratch: u64,
        top_blocks_scratch: u64,
        attn_out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_qsa_indexer_topk_and_attn(
                stream.raw(),
                q_idx_in,
                indexer_q_norm,
                k_pool_cache,
                q_attn,
                kv_k,
                kv_v,
                n_tok,
                n_heads,
                n_kv,
                head_dim,
                indexer_n_heads,
                indexer_head_dim,
                kpool,
                indexer_top_k,
                rope_dim,
                rope_theta,
                eps,
                attn_scale,
                imm_start_pos,
                state,
                i32::from(indirect_pos),
                batch_pos,
                batch_k_offsets,
                batch_v_offsets,
                batch_slots,
                kpool_slot_stride,
                max_blocks,
                block_scores_scratch,
                top_blocks_scratch,
                attn_out,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_qsa_indexer_topk_and_attn_gated(
        &self,
        stream: &CudaStream,
        q_idx_in: u64,
        indexer_q_norm: u64,
        k_pool_cache: u64,
        q_attn: u64,
        kv_k: u64,
        kv_v: u64,
        n_tok: u32,
        n_heads: u32,
        n_kv: u32,
        head_dim: u32,
        indexer_n_heads: u32,
        indexer_head_dim: u32,
        kpool: u32,
        indexer_top_k: u32,
        rope_dim: u32,
        rope_theta: f32,
        eps: f32,
        attn_scale: f32,
        imm_start_pos: u32,
        state: u64,
        indirect_pos: bool,
        batch_pos: u64,
        batch_k_offsets: u64,
        batch_v_offsets: u64,
        batch_slots: u64,
        kpool_slot_stride: u64,
        max_blocks: u32,
        block_scores_scratch: u64,
        top_blocks_scratch: u64,
        attn_out: u64,
        gate: u64,
    ) -> Result<()> {
        self.qwen4_qsa_indexer_topk_and_attn_gated_mode(
            stream,
            q_idx_in,
            indexer_q_norm,
            k_pool_cache,
            q_attn,
            kv_k,
            kv_v,
            n_tok,
            n_heads,
            n_kv,
            head_dim,
            indexer_n_heads,
            indexer_head_dim,
            kpool,
            indexer_top_k,
            rope_dim,
            rope_theta,
            eps,
            attn_scale,
            imm_start_pos,
            state,
            i32::from(indirect_pos),
            batch_pos,
            batch_k_offsets,
            batch_v_offsets,
            batch_slots,
            kpool_slot_stride,
            max_blocks,
            block_scores_scratch,
            top_blocks_scratch,
            attn_out,
            gate,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_qsa_indexer_topk_and_attn_gated_mode(
        &self,
        stream: &CudaStream,
        q_idx_in: u64,
        indexer_q_norm: u64,
        k_pool_cache: u64,
        q_attn: u64,
        kv_k: u64,
        kv_v: u64,
        n_tok: u32,
        n_heads: u32,
        n_kv: u32,
        head_dim: u32,
        indexer_n_heads: u32,
        indexer_head_dim: u32,
        kpool: u32,
        indexer_top_k: u32,
        rope_dim: u32,
        rope_theta: f32,
        eps: f32,
        attn_scale: f32,
        imm_start_pos: u32,
        state: u64,
        indirect_pos: i32,
        batch_pos: u64,
        batch_k_offsets: u64,
        batch_v_offsets: u64,
        batch_slots: u64,
        kpool_slot_stride: u64,
        max_blocks: u32,
        block_scores_scratch: u64,
        top_blocks_scratch: u64,
        attn_out: u64,
        gate: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_qsa_indexer_topk_and_attn_gated(
                stream.raw(),
                q_idx_in,
                indexer_q_norm,
                k_pool_cache,
                q_attn,
                kv_k,
                kv_v,
                n_tok,
                n_heads,
                n_kv,
                head_dim,
                indexer_n_heads,
                indexer_head_dim,
                kpool,
                indexer_top_k,
                rope_dim,
                rope_theta,
                eps,
                attn_scale,
                imm_start_pos,
                state,
                indirect_pos,
                batch_pos,
                batch_k_offsets,
                batch_v_offsets,
                batch_slots,
                kpool_slot_stride,
                max_blocks,
                block_scores_scratch,
                top_blocks_scratch,
                attn_out,
                gate,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_router_softmax_topk(
        &self,
        stream: &CudaStream,
        logits: u64,
        n_tok: u32,
        n_experts: u32,
        top_k: u32,
        topk_experts: u64,
        topk_weights: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_router_softmax_topk(
                stream.raw(),
                logits,
                n_tok,
                n_experts,
                top_k,
                topk_experts,
                topk_weights,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_mtp_eh_concat(
        &self,
        stream: &CudaStream,
        embd: u64,
        h_nextn: u64,
        enorm_w: u64,
        hnorm_w: u64,
        n_tok: u32,
        hc: u32,
        d: u32,
        eps: f32,
        out_concat: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_mtp_eh_concat(
                stream.raw(),
                embd,
                h_nextn,
                enorm_w,
                hnorm_w,
                n_tok,
                hc,
                d,
                eps,
                out_concat,
            )
        })
    }

    /// Draft-only Q8_0 LM head over rows `0..n_base` plus `extra_ids[0..*n_extra_ptr]`:
    /// argmax token and its softmax probability over the scanned rows (see `qwen4_spec.cu`).
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_draft_head_q8_0(
        &self,
        stream: &CudaStream,
        w_qs: u64,
        w_scales: u64,
        n_base: u32,
        n_cols: u32,
        x: u64,
        extra_ids: u64,
        n_extra_ptr: u64,
        partial_vals: u64,
        partial_idxs: u64,
        partial_sums: u64,
        out_tokens: u64,
        state: u64,
        probs: u64,
        tok_window: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_draft_head_q8_0(
                stream.raw(),
                w_qs,
                w_scales,
                n_base,
                n_cols,
                x,
                extra_ids,
                n_extra_ptr,
                partial_vals,
                partial_idxs,
                partial_sums,
                out_tokens,
                state,
                probs,
                tok_window,
            )
        })
    }

    /// Draft-only Q8_0 LM head with optional last-CTA `done_counter` fused stage-2 reduction.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_draft_head_q8_0_fused(
        &self,
        stream: &CudaStream,
        w_qs: u64,
        w_scales: u64,
        n_base: u32,
        n_cols: u32,
        x: u64,
        extra_ids: u64,
        n_extra_ptr: u64,
        partial_vals: u64,
        partial_idxs: u64,
        partial_sums: u64,
        done_counter: u64,
        out_tokens: u64,
        state: u64,
        probs: u64,
        tok_window: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_draft_head_q8_0_fused(
                stream.raw(),
                w_qs,
                w_scales,
                n_base,
                n_cols,
                x,
                extra_ids,
                n_extra_ptr,
                partial_vals,
                partial_idxs,
                partial_sums,
                done_counter,
                out_tokens,
                state,
                probs,
                tok_window,
            )
        })
    }

    /// Repack unpacked CUDA Q8_0 rows (`q8_qs`/`q8_scales`) into linear-nibble Q4_0 (`q4_qs`/`q4_scales`).
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_repack_q8_0_to_q4_0(
        &self,
        stream: &CudaStream,
        q8_qs: u64,
        q8_scales: u64,
        n_rows: u32,
        n_cols: u32,
        q4_qs: u64,
        q4_scales: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_repack_q8_0_to_q4_0(
                stream.raw(),
                q8_qs,
                q8_scales,
                n_rows,
                n_cols,
                q4_qs,
                q4_scales,
            )
        })
    }

    /// Draft-only Q4_0/Q8_0 hybrid LM head (`0..n_base` Q4_0, `extra_ids` Q8_0) with optional fused stage-2.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_draft_head_q4_0(
        &self,
        stream: &CudaStream,
        q4_qs: u64,
        q4_scales: u64,
        q8_qs: u64,
        q8_scales: u64,
        n_base: u32,
        n_cols: u32,
        x: u64,
        extra_ids: u64,
        n_extra_ptr: u64,
        partial_vals: u64,
        partial_idxs: u64,
        partial_sums: u64,
        done_counter: u64,
        out_tokens: u64,
        state: u64,
        probs: u64,
        tok_window: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_draft_head_q4_0(
                stream.raw(),
                q4_qs,
                q4_scales,
                q8_qs,
                q8_scales,
                n_base,
                n_cols,
                x,
                extra_ids,
                n_extra_ptr,
                partial_vals,
                partial_idxs,
                partial_sums,
                done_counter,
                out_tokens,
                state,
                probs,
                tok_window,
            )
        })
    }

    /// Repack unpacked CUDA Q8_0 rows into linear Q5_0 (`q5_qs`, `q5_qh`, `q5_scales`).
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_repack_q8_0_to_q5_0(
        &self,
        stream: &CudaStream,
        q8_qs: u64,
        q8_scales: u64,
        n_rows: u32,
        n_cols: u32,
        q5_qs: u64,
        q5_qh: u64,
        q5_scales: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_repack_q8_0_to_q5_0(
                stream.raw(),
                q8_qs,
                q8_scales,
                n_rows,
                n_cols,
                q5_qs,
                q5_qh,
                q5_scales,
            )
        })
    }

    /// Draft-only Q5_0/Q8_0 hybrid LM head (`0..n_base` Q5_0, `extra_ids` Q8_0) with optional fused stage-2.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_draft_head_q5_0(
        &self,
        stream: &CudaStream,
        q5_qs: u64,
        q5_qh: u64,
        q5_scales: u64,
        q8_qs: u64,
        q8_scales: u64,
        n_base: u32,
        n_cols: u32,
        x: u64,
        extra_ids: u64,
        n_extra_ptr: u64,
        partial_vals: u64,
        partial_idxs: u64,
        partial_sums: u64,
        done_counter: u64,
        out_tokens: u64,
        state: u64,
        probs: u64,
        tok_window: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_draft_head_q5_0(
                stream.raw(),
                q5_qs,
                q5_qh,
                q5_scales,
                q8_qs,
                q8_scales,
                n_base,
                n_cols,
                x,
                extra_ids,
                n_extra_ptr,
                partial_vals,
                partial_idxs,
                partial_sums,
                done_counter,
                out_tokens,
                state,
                probs,
                tok_window,
            )
        })
    }

    /// Batched D2D copy of `n_desc` `{dst, src, bytes}` u64 triples stored at `descs`
    /// (device memory); every field must be a multiple of 16 bytes.
    pub fn qwen4_multi_copy(&self, stream: &CudaStream, descs: u64, n_desc: u32, max_bytes: u64) -> Result<()> {
        ffi::check_cuda(unsafe { ffi::loopy_cuda_qwen4_multi_copy(stream.raw(), descs, n_desc, max_bytes) })
    }

    /// GQA=8 specialized dense QSA attention with inline output sigmoid gate.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_qsa_dense_attn_gqa8_gated(
        &self,
        stream: &CudaStream,
        q_attn: u64,
        kv_k: u64,
        kv_v: u64,
        n_tok: u32,
        n_heads: u32,
        n_kv: u32,
        head_dim: u32,
        n_splits: u32,
        attn_scale: f32,
        imm_start_pos: u32,
        state: u64,
        indirect_pos: bool,
        tree3_mode: i32,
        batch_pos: u64,
        batch_k_offsets: u64,
        batch_v_offsets: u64,
        attn_out: u64,
        gate: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_qsa_dense_attn_gqa8_gated(
                stream.raw(),
                q_attn,
                kv_k,
                kv_v,
                n_tok,
                n_heads,
                n_kv,
                head_dim,
                n_splits,
                attn_scale,
                imm_start_pos,
                state,
                i32::from(indirect_pos),
                tree3_mode,
                batch_pos,
                batch_k_offsets,
                batch_v_offsets,
                attn_out,
                gate,
            )
        })
    }

    /// Top-2 Q8_0 draft LM head with exact softmax probabilities over `0..n_base` + `extra_ids`.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_draft_head_q8_0_top2(
        &self,
        stream: &CudaStream,
        w_qs: u64,
        w_scales: u64,
        n_base: u32,
        n_cols: u32,
        x: u64,
        extra_ids: u64,
        n_extra_ptr: u64,
        partial_top2: u64,
        out_top2: u64,
        state: u64,
        tok_window: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_draft_head_q8_0_top2(
                stream.raw(),
                w_qs,
                w_scales,
                n_base,
                n_cols,
                x,
                extra_ids,
                n_extra_ptr,
                partial_top2,
                out_top2,
                state,
                tok_window,
            )
        })
    }

    /// Width-2 depth-1 tree3 PLE dilated conv1d returning root (`mid`), branch A (`a`), and branch B (`b`) states.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_ple_dilated_conv1d_add_tree3(
        &self,
        stream: &CudaStream,
        normed: u64,
        gated: u64,
        conv_w_f16: u64,
        ple_conv_state_in: u64,
        ple_conv_state_mid: u64,
        ple_conv_state_a: u64,
        ple_conv_state_b: u64,
        channels: u32,
        conv_kernel: u32,
        dilation: u32,
        res_hc: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_ple_dilated_conv1d_add_tree3(
                stream.raw(),
                normed,
                gated,
                conv_w_f16,
                ple_conv_state_in,
                ple_conv_state_mid,
                ple_conv_state_a,
                ple_conv_state_b,
                channels,
                conv_kernel,
                dilation,
                res_hc,
            )
        })
    }

    /// Width-2 depth-1 tree3 GDN conv1d+SiLU+L2norm + BA GEMV outputting `mid`, branch A, and branch B conv states.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_gdn_conv1d_ba_tree3(
        &self,
        stream: &CudaStream,
        qkv_in: u64,
        qkv_stride: u32,
        conv_w: u64,
        conv_state_in: u64,
        conv_state_mid: u64,
        conv_state_a: u64,
        conv_state_b: u64,
        h_k: u32,
        h_v: u32,
        head_k_dim: u32,
        head_v_dim: u32,
        conv_kernel: u32,
        eps: f32,
        q_out: u64,
        k_out: u64,
        v_out: u64,
        ba_w: u64,
        n_ba_rows: u32,
        n_cols: u32,
        x: u64,
        dt_bias: u64,
        ssm_a: u64,
        beta_out: u64,
        g_out: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_gdn_conv1d_ba_tree3(
                stream.raw(),
                qkv_in,
                qkv_stride,
                conv_w,
                conv_state_in,
                conv_state_mid,
                conv_state_a,
                conv_state_b,
                h_k,
                h_v,
                head_k_dim,
                head_v_dim,
                conv_kernel,
                eps,
                q_out,
                k_out,
                v_out,
                ba_w,
                n_ba_rows,
                n_cols,
                x,
                dt_bias,
                ssm_a,
                beta_out,
                g_out,
            )
        })
    }

    /// Width-2 depth-1 tree3 GDN recurrence (`head_k_dim == 128`) outputting `mid`, branch A, and branch B SSM states.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_gdn_recurrence_k128_tree3(
        &self,
        stream: &CudaStream,
        q: u64,
        k: u64,
        v: u64,
        g: u64,
        beta: u64,
        ssm_state_in: u64,
        ssm_state_mid: u64,
        ssm_state_a: u64,
        ssm_state_b: u64,
        h_k: u32,
        h_v: u32,
        head_v_dim: u32,
        out: u64,
        z: u64,
        z_stride: u32,
        z_offset: u32,
        ssm_norm: u64,
        eps: f32,
        gdn_done: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_gdn_recurrence_k128_tree3(
                stream.raw(),
                q,
                k,
                v,
                g,
                beta,
                ssm_state_in,
                ssm_state_mid,
                ssm_state_a,
                ssm_state_b,
                h_k,
                h_v,
                head_v_dim,
                out,
                z,
                z_stride,
                z_offset,
                ssm_norm,
                eps,
                gdn_done,
            )
        })
    }

    /// Commits branch B KV + indexer `k_raw`/`k_pool` from `base_pos + 2` into `base_pos + 1` when branch == 2.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_qsa_tree3_commit_kv(
        &self,
        stream: &CudaStream,
        descs: u64,
        n_layers: u32,
        n_kv: u32,
        head_dim: u32,
        value_dim: u32,
        idx_head_dim: u32,
        kpool: u32,
        rope_dim: u32,
        rope_theta: f32,
        eps: f32,
        imm_base_pos: u32,
        state: u64,
        indirect_pos: bool,
        branch_choice_ptr: u64,
        imm_branch_choice: u32,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_qsa_tree3_commit_kv(
                stream.raw(),
                descs,
                n_layers,
                n_kv,
                head_dim,
                value_dim,
                idx_head_dim,
                kpool,
                rope_dim,
                rope_theta,
                eps,
                imm_base_pos,
                state,
                i32::from(indirect_pos),
                branch_choice_ptr,
                imm_branch_choice,
            )
        })
    }

    /// Initializes the device-side K=1 speculative conditional loop state and graph conditionals.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_cond_k1_init(
        &self,
        stream: &CudaStream,
        cond_state: u64,
        step_state: u64,
        tok_ids: u64,
        mtp_tok_ids: u64,
        cond_while: u64,
        cond_refresh: u64,
        cond_parity: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_cond_k1_init(
                stream.raw(),
                cond_state,
                step_state,
                tok_ids,
                mtp_tok_ids,
                cond_while,
                cond_refresh,
                cond_parity,
            )
        })
    }

    /// Prepares `DeviceStepState` and `tok_ids[0]` before running the K=1 verify graph inside the loop.
    pub fn qwen4_cond_k1_prep_verify(
        &self,
        stream: &CudaStream,
        cond_state: u64,
        step_state: u64,
        tok_ids: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_cond_k1_prep_verify(stream.raw(), cond_state, step_state, tok_ids)
        })
    }

    /// Commits one verified K=1 iteration on the device and updates loop conditionals.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_cond_k1_commit_step(
        &self,
        stream: &CudaStream,
        cond_state: u64,
        step_state: u64,
        tok_ids: u64,
        mtp_tok_ids: u64,
        out_tokens: u64,
        mtp_h_saved: u64,
        mtp_h_draft: u64,
        hc_dim: u32,
        cond_while: u64,
        cond_refresh: u64,
        cond_parity: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_cond_k1_commit_step(
                stream.raw(),
                cond_state,
                step_state,
                tok_ids,
                mtp_tok_ids,
                out_tokens,
                mtp_h_saved,
                mtp_h_draft,
                hc_dim,
                cond_while,
                cond_refresh,
                cond_parity,
            )
        })
    }

    /// Initializes the adaptive conditional speculative loop state (CUDA 12.8+ `Switch` capable).
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_cond_adaptive_init(
        &self,
        stream: &CudaStream,
        cond_state: u64,
        step_state: u64,
        tok_ids: u64,
        mtp_tok_ids: u64,
        cond_while: u64,
        cond_refresh: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_cond_adaptive_init(
                stream.raw(),
                cond_state,
                step_state,
                tok_ids,
                mtp_tok_ids,
                cond_while,
                cond_refresh,
            )
        })
    }

    /// Selects the verification switch case (`0..=6`) from `Qwen4DraftTop2` and adaptive policy.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_cond_adaptive_prep_verify(
        &self,
        stream: &CudaStream,
        cond_state: u64,
        draft_top2: u64,
        step_state: u64,
        tok_ids: u64,
        cond_verify_case: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_cond_adaptive_prep_verify(
                stream.raw(),
                cond_state,
                draft_top2,
                step_state,
                tok_ids,
                cond_verify_case,
            )
        })
    }

    /// Resets `DeviceStepState` and `tok_ids[0]` before 3-token verify inside Case 6 (`K=2`).
    pub fn qwen4_cond_adaptive_prep_k2_verify(
        &self,
        stream: &CudaStream,
        cond_state: u64,
        step_state: u64,
        tok_ids: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_cond_adaptive_prep_k2_verify(
                stream.raw(),
                cond_state,
                step_state,
                tok_ids,
            )
        })
    }

    /// Commits one K=1, Tree3, or K=2 adaptive verify step on device and updates loop conditionals.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_cond_adaptive_commit_step(
        &self,
        stream: &CudaStream,
        cond_state: u64,
        step_state: u64,
        commit_step_state: u64,
        tok_ids: u64,
        mtp_tok_ids: u64,
        out_tokens: u64,
        mtp_h_saved: u64,
        mtp_h_draft: u64,
        ple_hist: u64,
        branch_choice_dev: u64,
        hc_dim: u32,
        cond_while: u64,
        cond_refresh: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_cond_adaptive_commit_step(
                stream.raw(),
                cond_state,
                step_state,
                commit_step_state,
                tok_ids,
                mtp_tok_ids,
                out_tokens,
                mtp_h_saved,
                mtp_h_draft,
                ple_hist,
                branch_choice_dev,
                hc_dim,
                cond_while,
                cond_refresh,
            )
        })
    }

    pub fn qwen4_cond_k2_init(
        &self,
        stream: &CudaStream,
        cond_state: u64,
        step_state: u64,
        tok_ids: u64,
        mtp_tok_ids: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_cond_k2_init(
                stream.raw(),
                cond_state,
                step_state,
                tok_ids,
                mtp_tok_ids,
            )
        })
    }

    pub fn qwen4_cond_k2_check_p1(
        &self,
        stream: &CudaStream,
        cond_state: u64,
        step_state: u64,
        probs: u64,
        cond_run_d2: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_cond_k2_check_p1(
                stream.raw(),
                cond_state,
                step_state,
                probs,
                cond_run_d2,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_cond_k2_prep_verify(
        &self,
        stream: &CudaStream,
        cond_state: u64,
        step_state: u64,
        tok_ids: u64,
        probs: u64,
        cond_use_k2: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_cond_k2_prep_verify(
                stream.raw(),
                cond_state,
                step_state,
                tok_ids,
                probs,
                cond_use_k2,
            )
        })
    }

    pub fn qwen4_cond_k2_finish(
        &self,
        stream: &CudaStream,
        cond_state: u64,
        out_tokens: u64,
    ) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_qwen4_cond_k2_finish(stream.raw(), cond_state, out_tokens)
        })
    }

    /// Cooperative megakernel fusing optional post_combine+grouped_rmsnorm, Q8_0 HC down_inject,
    /// Q8_0 HC up_collapse, and optionally F32 router GEMV + softmax top-k.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_hc_mega_q8_0(
        &self,
        stream: &CudaStream,
        res_hc: u64,
        block_out: u64,
        in_inject: u64,
        norm_w: u64,
        down_qs: u64,
        down_scales: u64,
        down_rows: u32,
        lo_stride: u32,
        up_qs: u64,
        up_scales: u64,
        lo_inject: u64,
        out_inject: u64,
        xn: u64,
        cur_out: u64,
        n_tok: u32,
        hc: u32,
        d: u32,
        hc_lr: u32,
        eps: f32,
        fuse_post: u32,
        router_w: u64,
        n_experts: u32,
        top_k: u32,
        router_logits: u64,
        topk_experts: u64,
        topk_weights: u64,
        grid_mult: u32,
    ) -> Result<bool> {
        let rc = unsafe {
            ffi::loopy_cuda_qwen4_hc_mega_q8_0(
                stream.raw(),
                res_hc,
                block_out,
                in_inject,
                norm_w,
                down_qs,
                down_scales,
                down_rows,
                lo_stride,
                up_qs,
                up_scales,
                lo_inject,
                out_inject,
                xn,
                cur_out,
                n_tok,
                hc,
                d,
                hc_lr,
                eps,
                fuse_post,
                router_w,
                n_experts,
                top_k,
                router_logits,
                topk_experts,
                topk_weights,
                grid_mult,
            )
        };
        if rc < 0 {
            return Ok(false);
        }
        ffi::check_cuda(rc)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_hc_postnorm_down_q8_0(
        &self,
        stream: &CudaStream,
        res_hc_in: u64,
        res_hc_out: u64,
        block_out: u64,
        in_inject: u64,
        norm_w: u64,
        w_qs: u64,
        w_scales: u64,
        n_rows: u32,
        n_tok: u32,
        hc: u32,
        d: u32,
        eps: f32,
        fuse_post: u32,
        hc_xn: u64,
        out: u64,
        mode: u32,
    ) -> Result<bool> {
        let rc = unsafe {
            ffi::loopy_cuda_qwen4_hc_postnorm_down_q8_0(
                stream.raw(),
                res_hc_in,
                res_hc_out,
                block_out,
                in_inject,
                norm_w,
                w_qs,
                w_scales,
                n_rows,
                n_tok,
                hc,
                d,
                eps,
                fuse_post,
                hc_xn,
                out,
                mode,
            )
        };
        if rc < 0 {
            return Ok(false);
        }
        ffi::check_cuda(rc)?;
        Ok(true)
    }

    /// B=4 bit-plane Cauchy-Schwarz pruned draft head with fused atomicInc stage-2 argmax+LSE.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_draft_head_prune4(
        &self,
        stream: &CudaStream,
        w_qs: u64,
        w_scales: u64,
        w_hi: u64,
        w_r_norm: u64,
        n_base: u32,
        n_rows_total: u32,
        n_cols: u32,
        x: u64,
        extra_ids: u64,
        n_extra_ptr: u64,
        x_norm_tmp: u64,
        lb_u32_tmp: u64,
        partial_vals: u64,
        partial_idxs: u64,
        partial_sums: u64,
        done_counter: u64,
        out_tokens: u64,
        state: u64,
        probs: u64,
        tok_window: u64,
    ) -> Result<bool> {
        let rc = unsafe {
            ffi::loopy_cuda_qwen4_draft_head_prune4(
                stream.raw(),
                w_qs,
                w_scales,
                w_hi,
                w_r_norm,
                n_base,
                n_rows_total,
                n_cols,
                x,
                extra_ids,
                n_extra_ptr,
                x_norm_tmp,
                lb_u32_tmp,
                partial_vals,
                partial_idxs,
                partial_sums,
                done_counter,
                out_tokens,
                state,
                probs,
                tok_window,
            )
        };
        if rc < 0 {
            return Ok(false);
        }
        ffi::check_cuda(rc)?;
        Ok(true)
    }
}
