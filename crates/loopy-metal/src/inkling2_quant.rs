//! Inkling 2 weight kernels (`ShaderSuite::Inkling2Quant`):
//! embedding lookup + norm, heterogeneous multi-matrix GEMV (`T=1..16`), tiled `float`-staged
//! prefill GEMM (`T>16`), router + biased top-k selection, decode & prefill MoE (raw & packed) with
//! SiTU + `.scale` support, and 2-stage LM head argmax / soft-capped logits.

#![allow(clippy::too_many_arguments)]

use std::sync::Arc;

use crate::buffer::BufferView;
use crate::command::CommandBatch;
use crate::error::MetalError;
use crate::pipeline::{PipelineCache, PipelineKey, QuantType, ShaderSuite};

pub const INK2_NT: u32 = 8;
pub const INK2_MOE_PLAN_MAX_TOK: usize = 16;
pub const INK2_MOE_PLAN_SLOTS: usize = 256;
pub const INK2_MOE_PLAN_BYTES: usize =
    48 + (2 + 3 * INK2_MOE_PLAN_MAX_TOK) * INK2_MOE_PLAN_SLOTS * 4;
pub const INK2_MOE_PREFILL_PLAN_BYTES: usize = 64 + 16 + 5 * INK2_MOE_PLAN_SLOTS * 4;
pub const INK2_MOE_TILE_BYTES: usize = 16;
pub const INK2_LM_ROWS_PER_TG: u32 = 16;
pub const INK2_GEMM_TILE: u32 = 32;

const TPG_128: [u32; 3] = [128, 1, 1];
const TPG_256: [u32; 3] = [256, 1, 1];

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleMode {
    None = 0,
    PerTensor = 1,
    PerRow = 2,
    PerRowExpert = 3,
}

#[derive(Clone, Debug)]
pub struct Ink2ScaleView {
    pub view: Option<BufferView>,
    pub mode: ScaleMode,
}

impl Ink2ScaleView {
    pub fn none() -> Self {
        Self {
            view: None,
            mode: ScaleMode::None,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2EmbedParams {
    pub n_tok: u32,
    pub d: u32,
    pub row_bytes: u32,
    pub out_stride: u32,
    pub vocab_size: u32,
    pub has_norm: u32,
    pub eps: f32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2GemvMatDesc {
    pub rows: u32,
    pub cols: u32,
    pub ty: u32,
    pub ks: u32,
    pub row_bytes: u32,
    pub out_stride: u32,
    pub tg_begin: u32,
    pub tg_count: u32,
    pub scale_mode: u32,
    pub _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2GemvParams {
    pub m: [Ink2GemvMatDesc; 4],
    pub n_mats: u32,
    pub n_tok: u32,
    pub x_stride: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2GemmParams {
    pub rows: u32,
    pub cols: u32,
    pub n_tok: u32,
    pub row_bytes: u32,
    pub x_stride: u32,
    pub out_stride: u32,
    pub scale_mode: u32,
    pub has_softcap: u32,
    pub softcap: f32,
    pub _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2RouterPlanParams {
    pub n_tok: u32,
    pub d: u32,
    pub n_exp: u32,
    pub top_k: u32,
    pub x_stride: u32,
    pub has_bias: u32,
    pub w_scale: f32,
    pub renorm_eps: f32,
    pub gu_row_tgs: u32,
    pub down_row_tgs: u32,
    pub n_groups: u32,
    pub _pad: u32,
}

/// Largest window `router_plan_fused` takes (its last threadgroup runs top-k per token).
pub const INK2_ROUTER_PLAN_FUSED_MAX_TOK: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2RouterParams {
    pub n_tok: u32,
    pub d: u32,
    pub n_exp: u32,
    pub top_k: u32,
    pub x_stride: u32,
    pub has_bias: u32,
    pub w_scale: f32,
    pub renorm_eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2MoePlanParams {
    pub n_tok: u32,
    pub n_exp: u32,
    pub top_k: u32,
    pub gu_row_tgs: u32,
    pub down_row_tgs: u32,
    pub _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2MoePrefillPlanParams {
    pub n_tok: u32,
    pub n_exp: u32,
    pub top_k: u32,
    pub gv_max: u32,
    pub gu_gv_row_tgs: u32,
    pub gu_mm_row_tgs: u32,
    pub dn_gv_row_tgs: u32,
    pub dn_mm_row_tgs: u32,
    pub max_tiles: u32,
    pub _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2MoeParams {
    pub n_tok: u32,
    pub d: u32,
    pub ff: u32,
    pub top_k: u32,
    pub row_bytes: u32,
    pub expert_stride: u32,
    pub d_plane_stride: u32,
    pub ks: u32,
    pub x_stride: u32,
    pub scale_mode: u32,
    pub situ_beta: f32,
    pub situ_lin_beta: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2MoeCombineParams {
    pub n_tok: u32,
    pub d: u32,
    pub top_k: u32,
    pub out_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2LmParams {
    pub n_tok: u32,
    pub n_rows: u32,
    pub cols: u32,
    pub row_bytes: u32,
    pub x_stride: u32,
    pub out_stride: u32,
    pub n_tg: u32,
    pub scale_mode: u32,
    pub softcap: f32,
    pub _pad: [u32; 3],
}

#[derive(Clone, Debug)]
pub struct Ink2Mat {
    pub w: BufferView,
    pub ty: QuantType,
    pub rows: u32,
    pub cols: u32,
    pub out: BufferView,
    pub out_stride: u32,
    pub scale: Ink2ScaleView,
}

pub fn check_supported_qt(op: &str, ty: QuantType) -> Result<(), MetalError> {
    match ty {
        QuantType::F32
        | QuantType::F16
        | QuantType::Q8_0
        | QuantType::Q4K
        | QuantType::Q5K
        | QuantType::Q6K
        | QuantType::IQ2XXS
        | QuantType::IQ2XS
        | QuantType::IQ3XXS
        | QuantType::IQ4NL
        | QuantType::IQ3S
        | QuantType::IQ2S
        | QuantType::BF16
        | QuantType::NVFP4 => Ok(()),
        other => Err(MetalError::InvalidParams(format!(
            "{op}: unsupported Inkling2 quant type {other:?}"
        ))),
    }
}

pub fn grid_bytes(ty: QuantType) -> usize {
    match ty {
        QuantType::IQ2XXS => 2048,
        QuantType::IQ2XS => 4096,
        QuantType::IQ2S => 8192,
        QuantType::IQ3XXS => 1024,
        QuantType::IQ3S => 2048,
        _ => 16,
    }
}

pub fn step_elems(cols: u32, ty: QuantType) -> u32 {
    match ty {
        QuantType::Q4K
        | QuantType::Q5K
        | QuantType::Q6K
        | QuantType::IQ2XXS
        | QuantType::IQ2XS
        | QuantType::IQ2S
        | QuantType::IQ3XXS => 256,
        QuantType::NVFP4 => 64,
        QuantType::IQ4NL | QuantType::Q8_0 => 32,
        QuantType::F32 | QuantType::F16 | QuantType::BF16 => {
            if cols.is_multiple_of(64) {
                64
            } else {
                16
            }
        }
        QuantType::Q4_0 | QuantType::Q2K | QuantType::Q3K | QuantType::IQ3S | QuantType::IQ4XS => 256,
    }
}

/// Number of 16-lane halves splitting one row's blocks; fixed by matrix shape & quant type only.
pub fn gemv_ks(rows: u32, cols: u32, ty: QuantType) -> u32 {
    let nstep = cols.div_ceil(step_elems(cols, ty));
    let mut ks = 1u32;
    while ks < 8 && ks * 2 <= nstep && rows.div_ceil(2 * (8 / ks)) < 256 {
        ks *= 2;
    }
    ks
}

pub fn gemv_row_tgs(rows: u32, cols: u32, ty: QuantType) -> u32 {
    let ks = gemv_ks(rows, cols, ty);
    let rptg = 2 * (8 / ks);
    rows.div_ceil(rptg)
}

/// Split factor for MoE experts, accounting for parallel `min_experts` active at once.
pub fn moe_ks(rows: u32, cols: u32, ty: QuantType, min_experts: u32) -> u32 {
    let nstep = cols.div_ceil(step_elems(cols, ty));
    let exps = min_experts.max(1);
    let mut ks = 1u32;
    while ks < 8 && ks * 2 <= nstep && rows.div_ceil(2 * (8 / ks)) * exps < 256 {
        ks *= 2;
    }
    ks
}

/// Rows per threadgroup of `ink2_moe_down_x4`.
const INK2_DOWN_X4_ROWS: u32 = 32;

/// Largest step `ink2_moe_down_x4` runs. It covers decode and DSpark verify windows; at batch 8
/// and 16 it was 6% and 11% slower than `ink2_moe_down` on the M4 Pro.
const INK2_DOWN_X4_MAX_TOK: u32 = 4;

/// `LOOPY_INKLING2_DOWN_X4=1`: decode MoE down on `ink2_moe_down_x4` (4 lanes per row, 32 bytes
/// of a row per lane group) for packed NVFP4 / IQ4_NL. Off by default: `ink2_moe_down`'s packed
/// cores read 128 contiguous bytes of a row per half and decode Inkling 2 Mini 2.5% faster on
/// the M6.
fn moe_down_x4(d: u32, ff: u32, ty: QuantType, top_k: u32, packed: bool, n_tok: u32) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("LOOPY_INKLING2_DOWN_X4").is_ok_and(|v| v == "1"));
    on && packed
        && n_tok <= INK2_DOWN_X4_MAX_TOK
        && matches!(ty, QuantType::NVFP4 | QuantType::IQ4NL)
        && moe_ks(d, ff, ty, top_k) == 1
        && ff.is_multiple_of(64)
}

/// Gemma 4 expert down on raw IQ4_NL rows takes the same 4-lane kernel, for every grouped window:
/// 128 experts leave one or two tokens per expert, so the wider windows that lose on Inkling 2 do
/// not lose here. On Gemma 4 26B-A4B (M4 Pro) it took one-token decode from 57.2 to 59.3 tok/s.
/// `LOOPY_GEMMA4_DOWN_X4=0` turns it off.
fn gmoe_down_x4(d: u32, ff: u32, ty: QuantType, top_k: u32, n_tok: u32) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("LOOPY_GEMMA4_DOWN_X4").map_or(true, |v| v != "0"));
    on && n_tok as usize <= INK2_MOE_PLAN_MAX_TOK && ty == QuantType::IQ4NL && moe_ks(d, ff, ty, top_k) == 1 && ff.is_multiple_of(64)
}

/// Row threadgroups of the decode MoE down kernel `moe_down` picks.
fn moe_down_row_tgs(d: u32, ff: u32, ty: QuantType, top_k: u32, packed: bool, n_tok: u32) -> u32 {
    if moe_down_x4(d, ff, ty, top_k, packed, n_tok) {
        d.div_ceil(INK2_DOWN_X4_ROWS)
    } else {
        moe_row_tgs(d, ff, ty, top_k)
    }
}


pub fn moe_row_tgs(rows: u32, cols: u32, ty: QuantType, min_experts: u32) -> u32 {
    let ks = moe_ks(rows, cols, ty, min_experts);
    let rptg = 2 * (8 / ks);
    rows.div_ceil(rptg)
}

pub fn n_tok_bucket(n_tok: u32) -> u32 {
    match n_tok {
        1 => 1,
        2 => 2,
        3 | 4 => 4,
        _ => INK2_NT,
    }
}

fn check_cols(op: &str, cols: u32, ty: QuantType) -> Result<(), MetalError> {
    let be = ty.block_elems() as u32;
    if cols == 0 || (be > 1 && !cols.is_multiple_of(be)) {
        return Err(MetalError::InvalidParams(format!(
            "{op}: cols={cols} must be a positive multiple of {be} for {ty:?}"
        )));
    }
    Ok(())
}

fn check_x(op: &str, x: &BufferView, x_stride: u32, ty: QuantType) -> Result<(), MetalError> {
    if !x.offset.is_multiple_of(16) || (!x_stride.is_multiple_of(4) && step_elems(1, ty) >= 32) {
        return Err(MetalError::InvalidParams(format!(
            "{op}: x offset {} must be 16-byte aligned and stride {x_stride} aligned for {ty:?}",
            x.offset
        )));
    }
    Ok(())
}

fn dispatch<T: Copy>(
    batch: &CommandBatch<'_>,
    pso: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLComputePipelineState>,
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

fn dispatch_with_shmem<T: Copy>(
    batch: &CommandBatch<'_>,
    pso: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLComputePipelineState>,
    views: &[&BufferView],
    params: &T,
    shmem_bytes: &[usize],
    grid: [u32; 3],
    tpg: [u32; 3],
) {
    batch.set_pipeline(pso);
    for (i, v) in views.iter().enumerate() {
        batch.set_view(i, v);
    }
    batch.set_bytes(views.len(), params);
    for (idx, &bytes) in shmem_bytes.iter().enumerate() {
        batch.set_threadgroup_memory(idx, bytes.max(16));
    }
    batch.dispatch_threadgroups(grid, tpg);
}

fn dispatch_indirect_with_shmem<T: Copy>(
    batch: &CommandBatch<'_>,
    pso: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLComputePipelineState>,
    views: &[&BufferView],
    params: &T,
    shmem_bytes: &[usize],
    indirect_view: &BufferView,
    indirect_offset: usize,
    tpg: [u32; 3],
) {
    batch.set_pipeline(pso);
    for (i, v) in views.iter().enumerate() {
        batch.set_view(i, v);
    }
    batch.set_bytes(views.len(), params);
    for (idx, &bytes) in shmem_bytes.iter().enumerate() {
        batch.set_threadgroup_memory(idx, bytes.max(16));
    }
    batch.dispatch_indirect(&indirect_view.buffer, indirect_view.offset + indirect_offset, tpg);
}

#[derive(Debug)]
pub struct Inkling2QuantKernels {
    pipelines: Arc<PipelineCache>,
    dummy: BufferView,
    router_logits: BufferView,
    router_sync: BufferView,
}

impl Inkling2QuantKernels {
    pub fn new(pipelines: Arc<PipelineCache>) -> Result<Self, MetalError> {
        let dummy = pipelines
            .device()
            .alloc_shared_zeroed(64, Some("ink2_quant_dummy"))?
            .full_view();
        let router_logits = pipelines
            .device()
            .alloc_shared_zeroed(2048 * INK2_MOE_PLAN_SLOTS * 4, Some("ink2_router_logits"))?
            .full_view();
        let router_sync = pipelines
            .device()
            .alloc_shared_zeroed(64, Some("ink2_router_sync"))?
            .full_view();
        Ok(Self {
            pipelines,
            dummy,
            router_logits,
            router_sync,
        })
    }

    fn pso(&self, fn_name: &'static str, ty: QuantType, n_tok: u32, packed: bool) -> Result<objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLComputePipelineState>>, MetalError> {
        self.pipelines.get_pipeline(PipelineKey {
            suite: ShaderSuite::Inkling2Quant,
            fn_name,
            quant_type: ty,
            n_tok,
            indirect_pos: packed,
            ..Default::default()
        })
    }

    fn scale_view<'a>(&'a self, sc: &'a Ink2ScaleView) -> &'a BufferView {
        sc.view.as_ref().unwrap_or(&self.dummy)
    }

    pub fn embed_norm(
        &self,
        batch: &CommandBatch<'_>,
        ty: QuantType,
        token_embd: &BufferView,
        token_norm: Option<&BufferView>,
        tok_ids: &BufferView,
        out: &BufferView,
        n_tok: u32,
        d: u32,
        out_stride: u32,
        vocab_size: u32,
        eps: f32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 {
            return Ok(());
        }
        check_supported_qt("ink2_embed_norm", ty)?;
        check_cols("ink2_embed_norm", d, ty)?;
        let pso = self.pso("ink2_embed_norm", ty, 1, false)?;
        let p = Ink2EmbedParams {
            n_tok,
            d,
            row_bytes: ty.row_bytes(d as usize) as u32,
            out_stride,
            vocab_size,
            has_norm: u32::from(token_norm.is_some()),
            eps,
            _pad: 0,
        };
        let norm_v = token_norm.unwrap_or(&self.dummy);
        let gb = grid_bytes(ty);
        let eb = (d as usize * 4).max(16);
        dispatch_with_shmem(
            batch,
            &pso,
            &[token_embd, norm_v, tok_ids, out],
            &p,
            &[gb, eb],
            [n_tok, 1, 1],
            TPG_256,
        );
        Ok(())
    }

    pub fn gemv_multi(
        &self,
        batch: &CommandBatch<'_>,
        mats: &[Ink2Mat],
        x: &BufferView,
        x_stride: u32,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 || mats.is_empty() {
            return Ok(());
        }
        if mats.len() > 4 {
            return Err(MetalError::InvalidParams(format!(
                "ink2_gemv_multi supports at most 4 matrices, got {}",
                mats.len()
            )));
        }
        let nt_bucket = n_tok_bucket(n_tok);
        let mut done = [false; 4];
        for start in 0..mats.len() {
            if done[start] {
                continue;
            }
            let ty = mats[start].ty;
            let pso = self.pso("ink2_gemv_typed", ty, nt_bucket, false)?;
            let mut params = Ink2GemvParams {
                n_mats: 0,
                n_tok,
                x_stride,
                ..Default::default()
            };
            let mut grp = [0usize; 4];
            let mut g_len = 0usize;
            let mut total_tg = 0u32;
            for i in start..mats.len() {
                if mats[i].ty != ty {
                    continue;
                }
                done[i] = true;
                let mat = &mats[i];
                check_supported_qt("ink2_gemv_multi", mat.ty)?;
                check_cols("ink2_gemv_multi", mat.cols, mat.ty)?;
                check_x("ink2_gemv_multi", x, x_stride, mat.ty)?;
                let ks = gemv_ks(mat.rows, mat.cols, mat.ty);
                let rptg = 2 * (8 / ks);
                let tgs = mat.rows.div_ceil(rptg);
                params.m[g_len] = Ink2GemvMatDesc {
                    rows: mat.rows,
                    cols: mat.cols,
                    ty: mat.ty as u32,
                    ks,
                    row_bytes: mat.ty.row_bytes(mat.cols as usize) as u32,
                    out_stride: mat.out_stride,
                    tg_begin: total_tg,
                    tg_count: tgs,
                    scale_mode: mat.scale.mode as u32,
                    _pad: [0; 3],
                };
                grp[g_len] = i;
                g_len += 1;
                total_tg += tgs;
            }
            params.n_mats = g_len as u32;
            let m0 = &mats[grp[0]];
            let m1 = (g_len > 1).then(|| &mats[grp[1]]);
            let m2 = (g_len > 2).then(|| &mats[grp[2]]);
            let m3 = (g_len > 3).then(|| &mats[grp[3]]);
            dispatch(
                batch,
                &pso,
                &[
                    &m0.w,
                    m1.map_or(&self.dummy, |m| &m.w),
                    m2.map_or(&self.dummy, |m| &m.w),
                    m3.map_or(&self.dummy, |m| &m.w),
                    self.scale_view(&m0.scale),
                    m1.map_or(&self.dummy, |m| self.scale_view(&m.scale)),
                    m2.map_or(&self.dummy, |m| self.scale_view(&m.scale)),
                    m3.map_or(&self.dummy, |m| self.scale_view(&m.scale)),
                    &m0.out,
                    m1.map_or(&self.dummy, |m| &m.out),
                    m2.map_or(&self.dummy, |m| &m.out),
                    m3.map_or(&self.dummy, |m| &m.out),
                    x,
                ],
                &params,
                [total_tg.max(1), 1, 1],
                TPG_128,
            );
        }
        Ok(())
    }

    pub fn gemm_prefill(
        &self,
        batch: &CommandBatch<'_>,
        mat: &Ink2Mat,
        x: &BufferView,
        x_stride: u32,
        n_tok: u32,
        softcap: f32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 || mat.rows == 0 {
            return Ok(());
        }
        check_supported_qt("ink2_gemm_prefill", mat.ty)?;
        check_cols("ink2_gemm_prefill", mat.cols, mat.ty)?;
        let use_64 = n_tok >= 64 && mat.rows >= 64;
        let (fc_tok, tile, shmem_tile, tpg) = if use_64 {
            (2, 64u32, 16384usize, TPG_256)
        } else {
            (1, INK2_GEMM_TILE, 8192usize, TPG_128)
        };
        let pso = self.pso("ink2_gemm_prefill", mat.ty, fc_tok, false)?;
        let params = Ink2GemmParams {
            rows: mat.rows,
            cols: mat.cols,
            n_tok,
            row_bytes: mat.ty.row_bytes(mat.cols as usize) as u32,
            x_stride,
            out_stride: mat.out_stride,
            scale_mode: mat.scale.mode as u32,
            has_softcap: u32::from(softcap != 0.0),
            softcap,
            _pad: [u32::from(x.offset.is_multiple_of(16)), 0, 0],
        };
        let gx = mat.rows.div_ceil(tile);
        let gy = n_tok.div_ceil(tile);
        dispatch_with_shmem(
            batch,
            &pso,
            &[&mat.w, self.scale_view(&mat.scale), x, &mat.out],
            &params,
            &[grid_bytes(mat.ty), shmem_tile],
            [gx, gy, 1],
            tpg,
        );
        Ok(())
    }

    pub fn router_select(
        &self,
        batch: &CommandBatch<'_>,
        router_ty: QuantType,
        router_w: &BufferView,
        exp_bias: Option<&BufferView>,
        x: &BufferView,
        exp_ids: &BufferView,
        exp_wts: &BufferView,
        n_tok: u32,
        d: u32,
        n_exp: u32,
        top_k: u32,
        x_stride: u32,
        w_scale: f32,
        renorm_eps: f32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 {
            return Ok(());
        }
        if !matches!(router_ty, QuantType::F32 | QuantType::BF16) {
            return Err(MetalError::InvalidParams(format!(
                "ink2_router_select: unsupported type {router_ty:?}"
            )));
        }
        if n_exp as usize > INK2_MOE_PLAN_SLOTS {
            return Err(MetalError::InvalidParams(format!(
                "ink2_router_select: n_exp {n_exp} > {INK2_MOE_PLAN_SLOTS}"
            )));
        }
        let p = Ink2RouterParams {
            n_tok,
            d,
            n_exp,
            top_k,
            x_stride,
            has_bias: u32::from(exp_bias.is_some()),
            w_scale,
            renorm_eps,
        };
        if n_tok <= 2048 {
            let nt = n_tok_bucket(n_tok).min(8);
            let p_logits = self.pso("ink2_router_logits", router_ty, nt, false)?;
            dispatch(
                batch,
                &p_logits,
                &[router_w, x, &self.router_logits],
                &p,
                [n_exp.div_ceil(8), n_tok.div_ceil(nt), 1],
                TPG_128,
            );
            batch.memory_barrier_buffers();
            let p_topk = self.pso("ink2_router_topk", QuantType::F32, 1, false)?;
            dispatch(
                batch,
                &p_topk,
                &[
                    &self.router_logits,
                    exp_bias.unwrap_or(&self.dummy),
                    exp_ids,
                    exp_wts,
                ],
                &p,
                [n_tok, 1, 1],
                TPG_128,
            );
        } else {
            let pso = self.pso("ink2_router_select", router_ty, 1, false)?;
            dispatch(
                batch,
                &pso,
                &[
                    router_w,
                    exp_bias.unwrap_or(&self.dummy),
                    x,
                    exp_ids,
                    exp_wts,
                ],
                &p,
                [n_tok, 1, 1],
                TPG_128,
            );
        }
        Ok(())
    }

    /// `router_select` followed by `moe_plan` in one dispatch for windows of up to
    /// [`INK2_ROUTER_PLAN_FUSED_MAX_TOK`] tokens, with the same results bit for bit.
    pub fn router_plan_fused(
        &self,
        batch: &CommandBatch<'_>,
        router_ty: QuantType,
        router_w: &BufferView,
        exp_bias: Option<&BufferView>,
        x: &BufferView,
        exp_ids: &BufferView,
        exp_wts: &BufferView,
        plan: &BufferView,
        n_tok: u32,
        d: u32,
        n_exp: u32,
        top_k: u32,
        x_stride: u32,
        w_scale: f32,
        renorm_eps: f32,
        ff: u32,
        gu_ty: QuantType,
        dn_ty: QuantType,
        down_packed: bool,
    ) -> Result<(), MetalError> {
        if n_tok == 0 || n_tok > INK2_ROUTER_PLAN_FUSED_MAX_TOK {
            return Err(MetalError::InvalidParams(format!("ink2_router_plan_fused: n_tok {n_tok}")));
        }
        if !matches!(router_ty, QuantType::F32 | QuantType::BF16) || n_exp as usize > INK2_MOE_PLAN_SLOTS || top_k > 16 {
            return Err(MetalError::InvalidParams(format!(
                "ink2_router_plan_fused: unsupported router {router_ty:?}, n_exp {n_exp}, top_k {top_k}"
            )));
        }
        let nt = n_tok_bucket(n_tok);
        let grid = [n_exp.div_ceil(8), n_tok.div_ceil(nt), 1];
        let p = Ink2RouterPlanParams {
            n_tok,
            d,
            n_exp,
            top_k,
            x_stride,
            has_bias: u32::from(exp_bias.is_some()),
            w_scale,
            renorm_eps,
            gu_row_tgs: moe_row_tgs(ff, d, gu_ty, top_k),
            down_row_tgs: moe_down_row_tgs(d, ff, dn_ty, top_k, down_packed, n_tok),
            n_groups: grid[0] * grid[1],
            _pad: 0,
        };
        let pso = self.pso("ink2_router_plan_fused", router_ty, nt, false)?;
        dispatch(
            batch,
            &pso,
            &[
                router_w,
                x,
                exp_bias.unwrap_or(&self.dummy),
                &self.router_logits,
                &self.router_sync,
                exp_ids,
                exp_wts,
                plan,
            ],
            &p,
            grid,
            TPG_128,
        );
        Ok(())
    }

    pub fn moe_plan(
        &self,
        batch: &CommandBatch<'_>,
        exp_ids: &BufferView,
        exp_wts: &BufferView,
        plan: &BufferView,
        n_tok: u32,
        n_exp: u32,
        top_k: u32,
        ff: u32,
        d: u32,
        gu_ty: QuantType,
        dn_ty: QuantType,
        down_packed: bool,
    ) -> Result<(), MetalError> {
        let gu_row_tgs = moe_row_tgs(ff, d, gu_ty, top_k);
        let down_row_tgs = moe_down_row_tgs(d, ff, dn_ty, top_k, down_packed, n_tok);
        let pso = self.pso("ink2_moe_plan", QuantType::F32, 1, false)?;
        let p = Ink2MoePlanParams {
            n_tok,
            n_exp,
            top_k,
            gu_row_tgs,
            down_row_tgs,
            _pad: [0; 3],
        };
        dispatch(batch, &pso, &[exp_ids, exp_wts, plan], &p, [1, 1, 1], [1, 1, 1]);
        Ok(())
    }

    pub fn moe_plan_prefill(
        &self,
        batch: &CommandBatch<'_>,
        exp_ids: &BufferView,
        plan: &BufferView,
        pair_tok: &BufferView,
        pair_kslot: &BufferView,
        mm_tiles: &BufferView,
        n_tok: u32,
        n_exp: u32,
        top_k: u32,
        ff: u32,
        d: u32,
        gu_ty: QuantType,
        dn_ty: QuantType,
        gv_max: u32,
        max_tiles: u32,
    ) -> Result<(), MetalError> {
        let gu_gv_row_tgs = moe_row_tgs(ff, d, gu_ty, top_k);
        let gu_mm_row_tgs = ff.div_ceil(INK2_GEMM_TILE);
        let dn_gv_row_tgs = moe_row_tgs(d, ff, dn_ty, top_k);
        let dn_mm_row_tgs = d.div_ceil(64);
        let pso = self.pso("ink2_moe_plan_prefill", QuantType::F32, 1, false)?;
        let p = Ink2MoePrefillPlanParams {
            n_tok,
            n_exp,
            top_k,
            gv_max,
            gu_gv_row_tgs,
            gu_mm_row_tgs,
            dn_gv_row_tgs,
            dn_mm_row_tgs,
            max_tiles,
            _pad: [0; 3],
        };
        dispatch(
            batch,
            &pso,
            &[exp_ids, plan, pair_tok, pair_kslot, mm_tiles],
            &p,
            [1, 1, 1],
            [1, 1, 1],
        );
        Ok(())
    }

    pub fn moe_gate_up(
        &self,
        batch: &CommandBatch<'_>,
        ty: QuantType,
        packed: bool,
        gu_exps: &BufferView,
        gu_scale: &Ink2ScaleView,
        x: &BufferView,
        plan: &BufferView,
        moe_inter: &BufferView,
        n_tok: u32,
        d: u32,
        ff: u32,
        top_k: u32,
        x_stride: u32,
        expert_stride: u32,
        d_plane_stride: u32,
        situ_beta: f32,
        situ_lin_beta: f32,
    ) -> Result<(), MetalError> {
        check_supported_qt("ink2_moe_gate_up", ty)?;
        check_cols("ink2_moe_gate_up", d, ty)?;
        check_x("ink2_moe_gate_up", x, x_stride, ty)?;
        let row_bytes = ty.row_bytes(d as usize) as u32;
        let exp_stride = if expert_stride == 0 {
            2 * ff * row_bytes
        } else {
            expert_stride
        };
        let ks = moe_ks(ff, d, ty, top_k);
        let pso = self.pso("ink2_moe_gate_up", ty, n_tok_bucket(n_tok).min(4), packed)?;
        let p = Ink2MoeParams {
            n_tok,
            d,
            ff,
            top_k,
            row_bytes,
            expert_stride: exp_stride,
            d_plane_stride,
            ks,
            x_stride,
            scale_mode: gu_scale.mode as u32,
            situ_beta,
            situ_lin_beta,
        };
        dispatch_indirect_with_shmem(
            batch,
            &pso,
            &[gu_exps, self.scale_view(gu_scale), x, plan, moe_inter],
            &p,
            &[grid_bytes(ty)],
            plan,
            0,
            TPG_128,
        );
        Ok(())
    }

    pub fn moe_down(
        &self,
        batch: &CommandBatch<'_>,
        ty: QuantType,
        packed: bool,
        down_exps: &BufferView,
        down_scale: &Ink2ScaleView,
        moe_inter: &BufferView,
        plan: &BufferView,
        moe_partial: &BufferView,
        n_tok: u32,
        d: u32,
        ff: u32,
        top_k: u32,
        expert_stride: u32,
        d_plane_stride: u32,
    ) -> Result<(), MetalError> {
        check_supported_qt("ink2_moe_down", ty)?;
        check_cols("ink2_moe_down", ff, ty)?;
        let row_bytes = ty.row_bytes(ff as usize) as u32;
        let exp_stride = if expert_stride == 0 {
            d * row_bytes
        } else {
            expert_stride
        };
        let ks = moe_ks(d, ff, ty, top_k);
        let name = if moe_down_x4(d, ff, ty, top_k, packed, n_tok) { "ink2_moe_down_x4" } else { "ink2_moe_down" };
        let pso = self.pso(name, ty, n_tok_bucket(n_tok).min(4), packed)?;
        let p = Ink2MoeParams {
            n_tok,
            d,
            ff,
            top_k,
            row_bytes,
            expert_stride: exp_stride,
            d_plane_stride,
            ks,
            x_stride: ff,
            scale_mode: down_scale.mode as u32,
            situ_beta: 1.0,
            situ_lin_beta: 0.0,
        };
        dispatch_indirect_with_shmem(
            batch,
            &pso,
            &[down_exps, self.scale_view(down_scale), moe_inter, plan, moe_partial],
            &p,
            &[grid_bytes(ty)],
            plan,
            16,
            TPG_128,
        );
        Ok(())
    }

    /// Whether the expert kernels decode weights of `ty` (the types of `check_supported_qt`).
    pub fn moe_supports(ty: QuantType) -> bool {
        check_supported_qt("", ty).is_ok()
    }

    /// Row threadgroups (gate/up, down) of `gmoe_gate_up` and `gmoe_down`: the y sizes of the
    /// plan's two indirect grids.
    pub fn gmoe_row_tgs(d: u32, ff: u32, gu_ty: QuantType, dn_ty: QuantType, top_k: u32, n_tok: u32) -> (u32, u32) {
        let dn = if gmoe_down_x4(d, ff, dn_ty, top_k, n_tok) {
            d.div_ceil(INK2_DOWN_X4_ROWS)
        } else {
            moe_row_tgs(d, ff, dn_ty, top_k)
        };
        (moe_row_tgs(ff, d, gu_ty, top_k), dn)
    }

    /// K split of the gate/up grid `gmoe_row_tgs` sizes.
    pub fn gmoe_gu_ks(d: u32, ff: u32, gu_ty: QuantType, top_k: u32) -> u32 {
        moe_ks(ff, d, gu_ty, top_k)
    }

    /// Gemma 4 grouped expert gate/up on raw GGUF rows (`[n_exp][2 ff][d]`, gate rows first):
    /// `moe_inter[t][k] = gelu(Wg[e] x[t]) * (Wu[e] x[t])`. `plan` is a `MoePlan` built slot-major
    /// (grid x = active experts, y = `gmoe_row_tgs().0`).
    pub fn gmoe_gate_up(
        &self,
        batch: &CommandBatch<'_>,
        ty: QuantType,
        gu_exps: &BufferView,
        x: &BufferView,
        plan: &BufferView,
        moe_inter: &BufferView,
        n_tok: u32,
        d: u32,
        ff: u32,
        top_k: u32,
    ) -> Result<(), MetalError> {
        self.moe_gate_up(
            batch,
            ty,
            false,
            gu_exps,
            &Ink2ScaleView::none(),
            x,
            plan,
            moe_inter,
            n_tok,
            d,
            ff,
            top_k,
            d,
            0,
            0,
            0.0,
            0.0,
        )
    }

    /// Gemma 4 grouped expert down on raw GGUF rows (`[n_exp][d][ff]`):
    /// `moe_partial[t][k] = (Wd[e] moe_inter[t][k]) * w`, with `w` the plan's routing weight.
    pub fn gmoe_down(
        &self,
        batch: &CommandBatch<'_>,
        ty: QuantType,
        down_exps: &BufferView,
        moe_inter: &BufferView,
        plan: &BufferView,
        moe_partial: &BufferView,
        n_tok: u32,
        d: u32,
        ff: u32,
        top_k: u32,
    ) -> Result<(), MetalError> {
        check_supported_qt("ink2_gmoe_down", ty)?;
        check_cols("ink2_gmoe_down", ff, ty)?;
        let row_bytes = ty.row_bytes(ff as usize) as u32;
        let name = if gmoe_down_x4(d, ff, ty, top_k, n_tok) { "ink2_moe_down_x4" } else { "ink2_moe_down" };
        let pso = self.pso(name, ty, n_tok_bucket(n_tok).min(4), false)?;
        let p = Ink2MoeParams {
            n_tok,
            d,
            ff,
            top_k,
            row_bytes,
            expert_stride: d * row_bytes,
            d_plane_stride: 0,
            ks: moe_ks(d, ff, ty, top_k),
            x_stride: ff,
            scale_mode: ScaleMode::None as u32,
            situ_beta: 1.0,
            situ_lin_beta: 1.0,
        };
        dispatch_indirect_with_shmem(
            batch,
            &pso,
            &[down_exps, &self.dummy, moe_inter, plan, moe_partial],
            &p,
            &[grid_bytes(ty)],
            plan,
            16,
            TPG_128,
        );
        Ok(())
    }

    pub fn moe_combine(
        &self,
        batch: &CommandBatch<'_>,
        moe_partial: &BufferView,
        exp_wts: &BufferView,
        out: &BufferView,
        n_tok: u32,
        d: u32,
        top_k: u32,
        out_stride: u32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 {
            return Ok(());
        }
        let pso = self.pso("ink2_moe_combine", QuantType::F32, 1, false)?;
        let p = Ink2MoeCombineParams {
            n_tok,
            d,
            top_k,
            out_stride,
        };
        dispatch(
            batch,
            &pso,
            &[moe_partial, exp_wts, out],
            &p,
            [d.div_ceil(64), n_tok, 1],
            [64, 1, 1],
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn pf_gu_gv(
        &self,
        batch: &CommandBatch<'_>,
        gu_ty: QuantType,
        gu_packed: bool,
        gu_exps: &BufferView,
        gu_scale: &Ink2ScaleView,
        gu_p: &Ink2MoeParams,
        x: &BufferView,
        plan: &BufferView,
        pair_tok: &BufferView,
        pair_kslot: &BufferView,
        moe_inter: &BufferView,
    ) -> Result<(), MetalError> {
        let pso = self.pso("ink2_moe_prefill_gate_up_gv", gu_ty, 1, gu_packed)?;
        dispatch_indirect_with_shmem(
            batch,
            &pso,
            &[gu_exps, self.scale_view(gu_scale), x, plan, pair_tok, pair_kslot, moe_inter],
            gu_p,
            &[grid_bytes(gu_ty)],
            plan,
            0,
            TPG_128,
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn pf_dn_gv(
        &self,
        batch: &CommandBatch<'_>,
        dn_ty: QuantType,
        dn_packed: bool,
        down_exps: &BufferView,
        down_scale: &Ink2ScaleView,
        dn_p: &Ink2MoeParams,
        moe_inter: &BufferView,
        plan: &BufferView,
        pair_tok: &BufferView,
        pair_kslot: &BufferView,
        moe_partial: &BufferView,
    ) -> Result<(), MetalError> {
        let pso = self.pso("ink2_moe_prefill_down_gv", dn_ty, 1, dn_packed)?;
        dispatch_indirect_with_shmem(
            batch,
            &pso,
            &[down_exps, self.scale_view(down_scale), moe_inter, plan, pair_tok, pair_kslot, moe_partial],
            dn_p,
            &[grid_bytes(dn_ty)],
            plan,
            32,
            TPG_128,
        );
        Ok(())
    }

    /// Grid heights of the GEMV class of a prefill plan: (gate/up, down) threadgroups per expert.
    pub fn moe_prefill_gv_tgs(d: u32, ff: u32, gu_ty: QuantType, dn_ty: QuantType, top_k: u32) -> (u32, u32) {
        (moe_row_tgs(ff, d, gu_ty, top_k), moe_row_tgs(d, ff, dn_ty, top_k))
    }

    /// Gate/up of the GEMV class alone, on raw GGUF rows with the GELU activation: the experts
    /// a plan lists in `gv_exp_id` (an `Ink2MoePrefillPlan` with the grid at offset 0), with
    /// `moe_inter[(t * top_k + k) * ff + j] = gelu(gate) * up`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_prefill_gv_gate_up(
        &self,
        batch: &CommandBatch<'_>,
        gu_ty: QuantType,
        gu_exps: &BufferView,
        x: &BufferView,
        plan: &BufferView,
        pair_tok: &BufferView,
        pair_kslot: &BufferView,
        moe_inter: &BufferView,
        n_tok: u32,
        d: u32,
        ff: u32,
        top_k: u32,
        x_stride: u32,
    ) -> Result<(), MetalError> {
        check_supported_qt("ink2_moe_prefill_gu", gu_ty)?;
        let rb = gu_ty.row_bytes(d as usize) as u32;
        let none = Ink2ScaleView::none();
        let p = Ink2MoeParams {
            n_tok,
            d,
            ff,
            top_k,
            row_bytes: rb,
            expert_stride: 2 * ff * rb,
            d_plane_stride: 0,
            ks: moe_ks(ff, d, gu_ty, top_k),
            x_stride,
            scale_mode: none.mode as u32,
            situ_beta: 0.0,
            situ_lin_beta: 0.0,
        };
        self.pf_gu_gv(batch, gu_ty, false, gu_exps, &none, &p, x, plan, pair_tok, pair_kslot, moe_inter)
    }

    /// Down of the GEMV class alone (grid at offset 32 of the plan):
    /// `moe_partial[(t * top_k + k) * d + row]`, unweighted.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_prefill_gv_down(
        &self,
        batch: &CommandBatch<'_>,
        dn_ty: QuantType,
        down_exps: &BufferView,
        moe_inter: &BufferView,
        plan: &BufferView,
        pair_tok: &BufferView,
        pair_kslot: &BufferView,
        moe_partial: &BufferView,
        n_tok: u32,
        d: u32,
        ff: u32,
        top_k: u32,
    ) -> Result<(), MetalError> {
        check_supported_qt("ink2_moe_prefill_dn", dn_ty)?;
        let rb = dn_ty.row_bytes(ff as usize) as u32;
        let none = Ink2ScaleView::none();
        let p = Ink2MoeParams {
            n_tok,
            d,
            ff,
            top_k,
            row_bytes: rb,
            expert_stride: d * rb,
            d_plane_stride: 0,
            ks: moe_ks(d, ff, dn_ty, top_k),
            x_stride: ff,
            scale_mode: none.mode as u32,
            situ_beta: 1.0,
            situ_lin_beta: 0.0,
        };
        self.pf_dn_gv(batch, dn_ty, false, down_exps, &none, &p, moe_inter, plan, pair_tok, pair_kslot, moe_partial)
    }

    pub fn moe_prefill(
        &self,
        batch: &CommandBatch<'_>,
        gu_ty: QuantType,
        gu_packed: bool,
        gu_exps: &BufferView,
        gu_scale: &Ink2ScaleView,
        gu_expert_stride: u32,
        gu_d_plane_stride: u32,
        dn_ty: QuantType,
        dn_packed: bool,
        down_exps: &BufferView,
        down_scale: &Ink2ScaleView,
        dn_expert_stride: u32,
        dn_d_plane_stride: u32,
        x: &BufferView,
        plan: &BufferView,
        pair_tok: &BufferView,
        pair_kslot: &BufferView,
        mm_tiles: &BufferView,
        moe_inter: &BufferView,
        moe_partial: &BufferView,
        exp_wts: &BufferView,
        out: &BufferView,
        n_tok: u32,
        d: u32,
        ff: u32,
        top_k: u32,
        x_stride: u32,
        out_stride: u32,
        situ_beta: f32,
        situ_lin_beta: f32,
    ) -> Result<(), MetalError> {
        check_supported_qt("ink2_moe_prefill_gu", gu_ty)?;
        check_supported_qt("ink2_moe_prefill_dn", dn_ty)?;
        let gu_rb = gu_ty.row_bytes(d as usize) as u32;
        let gu_stride = if gu_expert_stride == 0 { 2 * ff * gu_rb } else { gu_expert_stride };
        let gu_p = Ink2MoeParams {
            n_tok,
            d,
            ff,
            top_k,
            row_bytes: gu_rb,
            expert_stride: gu_stride,
            d_plane_stride: gu_d_plane_stride,
            ks: moe_ks(ff, d, gu_ty, top_k),
            x_stride,
            scale_mode: gu_scale.mode as u32,
            situ_beta,
            situ_lin_beta,
        };
        self.pf_gu_gv(batch, gu_ty, gu_packed, gu_exps, gu_scale, &gu_p, x, plan, pair_tok, pair_kslot, moe_inter)?;
        let p_gu_mm = self.pso("ink2_moe_prefill_gate_up_mm", gu_ty, 1, gu_packed)?;
        dispatch_indirect_with_shmem(
            batch,
            &p_gu_mm,
            &[
                gu_exps,
                self.scale_view(gu_scale),
                x,
                plan,
                mm_tiles,
                pair_tok,
                pair_kslot,
                moe_inter,
            ],
            &gu_p,
            &[grid_bytes(gu_ty), 12288],
            plan,
            16,
            TPG_128,
        );
        batch.memory_barrier_buffers();

        let dn_rb = dn_ty.row_bytes(ff as usize) as u32;
        let dn_stride = if dn_expert_stride == 0 { d * dn_rb } else { dn_expert_stride };
        let dn_p = Ink2MoeParams {
            n_tok,
            d,
            ff,
            top_k,
            row_bytes: dn_rb,
            expert_stride: dn_stride,
            d_plane_stride: dn_d_plane_stride,
            ks: moe_ks(d, ff, dn_ty, top_k),
            x_stride: ff,
            scale_mode: down_scale.mode as u32,
            situ_beta: 1.0,
            situ_lin_beta: 0.0,
        };
        self.pf_dn_gv(batch, dn_ty, dn_packed, down_exps, down_scale, &dn_p, moe_inter, plan, pair_tok, pair_kslot, moe_partial)?;
        let p_dn_mm = self.pso("ink2_moe_prefill_down_mm", dn_ty, 1, dn_packed)?;
        dispatch_indirect_with_shmem(
            batch,
            &p_dn_mm,
            &[
                down_exps,
                self.scale_view(down_scale),
                moe_inter,
                plan,
                mm_tiles,
                pair_tok,
                pair_kslot,
                moe_partial,
            ],
            &dn_p,
            &[grid_bytes(dn_ty), 12288],
            plan,
            48,
            TPG_128,
        );
        batch.memory_barrier_buffers();

        self.moe_combine(batch, moe_partial, exp_wts, out, n_tok, d, top_k, out_stride)
    }

    pub fn lm_head_argmax(
        &self,
        batch: &CommandBatch<'_>,
        ty: QuantType,
        w: &BufferView,
        sc: &Ink2ScaleView,
        x: &BufferView,
        part_out: &BufferView,
        out_tok: &BufferView,
        n_tok: u32,
        n_rows: u32,
        cols: u32,
        x_stride: u32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 {
            return Ok(());
        }
        check_supported_qt("ink2_lm_head_argmax", ty)?;
        check_cols("ink2_lm_head_argmax", cols, ty)?;
        let n_tg = n_rows.div_ceil(INK2_LM_ROWS_PER_TG);
        let p = Ink2LmParams {
            n_tok,
            n_rows,
            cols,
            row_bytes: ty.row_bytes(cols as usize) as u32,
            x_stride,
            out_stride: 0,
            n_tg,
            scale_mode: sc.mode as u32,
            softcap: 0.0,
            _pad: [0; 3],
        };
        let s1 = self.pso("ink2_lm_head_argmax_s1", ty, n_tok_bucket(n_tok), false)?;
        dispatch_with_shmem(
            batch,
            &s1,
            &[w, self.scale_view(sc), x, part_out],
            &p,
            &[grid_bytes(ty)],
            [n_tg, 1, 1],
            TPG_128,
        );
        batch.memory_barrier_buffers();
        let s2 = self.pso("ink2_argmax_reduce", QuantType::F32, 1, false)?;
        dispatch(batch, &s2, &[part_out, out_tok], &p, [n_tok, 1, 1], TPG_256);
        Ok(())
    }

    pub fn lm_head_logits(
        &self,
        batch: &CommandBatch<'_>,
        ty: QuantType,
        w: &BufferView,
        sc: &Ink2ScaleView,
        x: &BufferView,
        logits: &BufferView,
        n_tok: u32,
        n_rows: u32,
        cols: u32,
        x_stride: u32,
        out_stride: u32,
        softcap: f32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 {
            return Ok(());
        }
        check_supported_qt("ink2_lm_head_logits", ty)?;
        check_cols("ink2_lm_head_logits", cols, ty)?;
        if n_tok > 16 {
            return self.gemm_prefill(
                batch,
                &Ink2Mat {
                    w: w.clone(),
                    ty,
                    rows: n_rows,
                    cols,
                    out: logits.clone(),
                    out_stride,
                    scale: sc.clone(),
                },
                x,
                x_stride,
                n_tok,
                softcap,
            );
        }
        let n_tg = n_rows.div_ceil(INK2_LM_ROWS_PER_TG);
        let p = Ink2LmParams {
            n_tok,
            n_rows,
            cols,
            row_bytes: ty.row_bytes(cols as usize) as u32,
            x_stride,
            out_stride,
            n_tg,
            scale_mode: sc.mode as u32,
            softcap,
            _pad: [0; 3],
        };
        let pso = self.pso("ink2_lm_head_logits", ty, n_tok_bucket(n_tok), false)?;
        dispatch_with_shmem(
            batch,
            &pso,
            &[w, self.scale_view(sc), x, logits],
            &p,
            &[grid_bytes(ty)],
            [n_tg, 1, 1],
            TPG_128,
        );
        Ok(())
    }
}
