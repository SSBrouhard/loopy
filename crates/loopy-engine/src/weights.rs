use std::any::Any;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use half::f16;

use loopy_core::{GemmaConfig, ParamStats};
use loopy_gguf::{GgmlType, GgufFile, LoopyPack, PackedLayout, TensorInfo};
use loopy_metal::{
    BufferView, MetalBuffer, MetalDevice, MmapWeightBacking, PackedMoeQ4_0View, PackedQ4_0View,
    PackedQ6KView, QuantType, ResidencySet,
};

use crate::error::{EngineError, Result};

enum WeightBacking {
    Mmap(MmapWeightBacking),
    Owned(Arc<MetalBuffer>),
}

impl WeightBacking {
    fn new(device: &MetalDevice, gguf: &Arc<GgufFile>, label: &str) -> Result<Self> {
        let raw = gguf.raw_bytes();
        let addr = raw.as_ptr() as usize;
        let page_size = device.page_size();
        if addr.is_multiple_of(page_size) && !raw.is_empty() {
            let owner: Arc<dyn Any + Send + Sync> = gguf.clone();
            let mut mmap = MmapWeightBacking::new(
                device.clone(),
                raw.as_ptr(),
                raw.len(),
                owner,
                Some(label),
            )?;
            // A file larger than one buffer: map the tensor data as chunks that do not overlap,
            // instead of one window per out-of-range tensor.
            let data_off = gguf.data_offset();
            let spans: Vec<(usize, usize)> = gguf
                .tensors()
                .iter()
                .map(|t| {
                    let s = data_off + t.byte_offset as usize;
                    (s, s + t.byte_size)
                })
                .collect();
            mmap.map_spans(&spans)?;
            Ok(Self::Mmap(mmap))
        } else {
            let buf = device.alloc_shared_init(raw, Some(label))?;
            Ok(Self::Owned(buf))
        }
    }

    fn from_pack(device: &MetalDevice, pack: &Arc<LoopyPack>, label: &str) -> Result<Self> {
        let slice = pack.data_slice();
        let addr = slice.as_ptr() as usize;
        let page_size = device.page_size();
        if addr.is_multiple_of(page_size) && !slice.is_empty() {
            let owner: Arc<dyn Any + Send + Sync> = pack.clone();
            let mut mmap = MmapWeightBacking::new(
                device.clone(),
                slice.as_ptr(),
                slice.len(),
                owner,
                Some(label),
            )?;
            // Same as the GGUF path: chunks that do not overlap. Overlapping no-copy buffers
            // trip an assertion in the paravirtual Metal driver.
            let spans: Vec<(usize, usize)> = pack
                .entries()
                .iter()
                .map(|e| {
                    let s = e.layout.base_offset();
                    (s, s + e.layout.total_bytes())
                })
                .collect();
            mmap.map_spans(&spans)?;
            Ok(Self::Mmap(mmap))
        } else {
            let buf = device.alloc_shared_init(slice, Some(label))?;
            Ok(Self::Owned(buf))
        }
    }

    fn map_gguf_slice(
        device: &MetalDevice,
        gguf: &Arc<GgufFile>,
        abs_offset: usize,
        byte_size: usize,
        label: &str,
    ) -> Result<(Self, BufferView)> {
        let raw = gguf.raw_bytes();
        let end = abs_offset.checked_add(byte_size).ok_or_else(|| {
            EngineError::InvalidConfig(format!("tensor slice overflow at {abs_offset}+{byte_size}"))
        })?;
        if end > raw.len() {
            return Err(EngineError::InvalidConfig(format!(
                "tensor slice {abs_offset}..{end} out of bounds ({})",
                raw.len()
            )));
        }
        let page_size = device.page_size();
        let raw_addr = raw.as_ptr() as usize;
        if raw_addr.is_multiple_of(page_size) {
            let aligned_start = (abs_offset / page_size) * page_size;
            let aligned_end = end.next_multiple_of(page_size).min(raw.len());
            let slice_len = aligned_end - aligned_start;
            let owner: Arc<dyn Any + Send + Sync> = gguf.clone();
            let mut mmap = MmapWeightBacking::new(
                device.clone(),
                unsafe { raw.as_ptr().add(aligned_start) },
                slice_len,
                owner,
                Some(label),
            )?;
            let rel_off = abs_offset - aligned_start;
            let view = mmap.view_range(rel_off, byte_size)?;
            Ok((Self::Mmap(mmap), view))
        } else {
            let buf = device.alloc_shared_init(&raw[abs_offset..end], Some(label))?;
            let view = buf.full_view();
            Ok((Self::Owned(buf), view))
        }
    }

    fn view_range(&mut self, abs_offset: usize, len: usize) -> Result<BufferView> {
        match self {
            Self::Mmap(m) => Ok(m.view_range(abs_offset, len)?),
            Self::Owned(b) => Ok(b.view(abs_offset, len)),
        }
    }

    fn buffers(&self) -> Vec<Arc<MetalBuffer>> {
        match self {
            Self::Mmap(m) => m.buffers(),
            Self::Owned(b) => vec![Arc::clone(b)],
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct LoadOptions {
    pub no_pack: bool,
    pub custom_pack_path: Option<PathBuf>,
}

#[derive(Clone, Debug)]
pub struct PackedQ4_0Parts {
    pub qs: BufferView,
    pub scales: BufferView,
    pub n_rows: usize,
    pub n_cols: usize,
    pub byte_size: usize,
}

impl PackedQ4_0Parts {
    #[inline]
    pub fn as_view(&self) -> PackedQ4_0View<'_> {
        PackedQ4_0View {
            qs: &self.qs,
            scales: &self.scales,
            n_rows: self.n_rows as u32,
            n_cols: self.n_cols as u32,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PackedQ6KParts {
    pub ql: BufferView,
    pub qh: BufferView,
    pub scales: BufferView,
    pub d: BufferView,
    pub n_rows: usize,
    pub n_cols: usize,
    pub byte_size: usize,
}

impl PackedQ6KParts {
    #[inline]
    pub fn as_view(&self) -> PackedQ6KView<'_> {
        PackedQ6KView {
            ql: &self.ql,
            qh: &self.qh,
            scales: &self.scales,
            d: &self.d,
            n_rows: self.n_rows as u32,
            n_cols: self.n_cols as u32,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PackedMoeQ4_0Parts {
    pub slab: BufferView,
    pub n_experts: usize,
    pub hidden_size: usize,
    pub moe_ff: usize,
    pub expert_slab_stride: usize,
    pub gate_qs_off: usize,
    pub up_qs_off: usize,
    pub down_qs_off: usize,
    pub gate_scales_off: usize,
    pub up_scales_off: usize,
    pub down_scales_off: usize,
    pub byte_size: usize,
}

impl PackedMoeQ4_0Parts {
    #[inline]
    pub fn as_view(&self) -> PackedMoeQ4_0View<'_> {
        PackedMoeQ4_0View {
            slab: &self.slab,
            n_experts: self.n_experts as u32,
            hidden_size: self.hidden_size as u32,
            moe_ff: self.moe_ff as u32,
            expert_slab_stride: self.expert_slab_stride as u32,
            gate_qs_off: self.gate_qs_off as u32,
            up_qs_off: self.up_qs_off as u32,
            down_qs_off: self.down_qs_off as u32,
            gate_scales_off: self.gate_scales_off as u32,
            up_scales_off: self.up_scales_off as u32,
            down_scales_off: self.down_scales_off as u32,
        }
    }
}

/// Weight types the Gemma kernels cannot decode. Matrices of these types run on the Qwen4 quant
/// kernels (`LoopyKernels::q4q`).
pub(crate) fn q4q_only(qt: QuantType) -> bool {
    matches!(
        qt,
        QuantType::IQ2XS
            | QuantType::IQ2S
            | QuantType::IQ3XXS
            | QuantType::IQ3S
            | QuantType::IQ4XS
            | QuantType::Q5K
    )
}

/// Expert weight types the Gemma MoE kernels decode. Experts of other types run on the Inkling 2
/// kernels.
pub(crate) fn gemma_moe_type(qt: QuantType) -> bool {
    matches!(
        qt,
        QuantType::F32
            | QuantType::F16
            | QuantType::BF16
            | QuantType::Q4_0
            | QuantType::Q8_0
            | QuantType::Q2K
            | QuantType::Q3K
            | QuantType::Q4K
            | QuantType::Q6K
    )
}

/// Moves windows of two or more tokens of the Q6_K dense matrices onto the Qwen4 quant kernels in
/// models whose MoE experts have an IQ type. Those models already miss the packed fast paths, and
/// the Qwen4 kernels decode a window's weights once: at the Gemma 4 26B-A4B q projection
/// (4096x2816) on an M4 Pro an 8-token verify window takes 78 us there against 306 us on the
/// Gemma kernel. One token stays on the Gemma kernels: both families read the weights at memory
/// bandwidth, and inside a decode step the Gemma q/k/v, o and gate/up kernels took 5.9 ms per
/// token against 6.2 ms. A group moves only when every matrix in it is Q6_K with whole
/// 256-column blocks, since one dispatch runs the group. Other models keep their kernels and
/// their token streams. `LOOPY_GEMMA4_Q6K_Q4Q=0|1` overrides the model check.
fn route_q6k_to_q4q(layers: &mut [MainLayerWeights]) {
    let on = match std::env::var("LOOPY_GEMMA4_Q6K_Q4Q").ok().as_deref() {
        Some("0") => false,
        Some("1") => true,
        _ => has_iq_experts(layers),
    };
    if !on {
        return;
    }
    let ok = |w: &QuantWeight| w.qtype == QuantType::Q6K && w.packed_q4.is_none() && w.ne0.is_multiple_of(256);
    for l in layers {
        let qkv = ok(&l.attn_q) && l.attn_k.as_ref().is_none_or(ok) && l.attn_v.as_ref().is_none_or(ok);
        if qkv {
            l.attn_q.q4q = Q4qRoute::Windows;
            for w in [l.attn_k.as_mut(), l.attn_v.as_mut()].into_iter().flatten() {
                w.q4q = Q4qRoute::Windows;
            }
        }
        if ok(&l.attn_output) {
            l.attn_output.q4q = Q4qRoute::Windows;
        }
        if ok(&l.ffn_gate) && ok(&l.ffn_up) {
            l.ffn_gate.q4q = Q4qRoute::Windows;
            l.ffn_up.q4q = Q4qRoute::Windows;
        }
        if ok(&l.ffn_down) {
            l.ffn_down.q4q = Q4qRoute::Windows;
        }
    }
}

/// True when the MoE experts have a type the Gemma MoE kernels cannot decode.
fn has_iq_experts(layers: &[MainLayerWeights]) -> bool {
    layers.iter().any(|l| {
        l.moe.as_ref().is_some_and(|m| {
            let gu = match &m.gate_up {
                MoeGateUpWeight::Fused(w) => w.qtype,
                MoeGateUpWeight::Split { gate, .. } => gate.qtype,
            };
            m.packed_moe.is_none() && !(gemma_moe_type(gu) && gemma_moe_type(m.down_exps.qtype))
        })
    })
}

#[derive(Clone, Debug)]
pub struct QuantWeight {
    pub view: BufferView,
    pub qtype: QuantType,
    pub ne0: usize,
    pub ne1: usize,
    pub ne2: usize,
    pub byte_size: usize,
    pub packed_q4: Option<PackedQ4_0Parts>,
    /// Which windows of this matrix run on the Qwen4 quant kernels.
    pub q4q: Q4qRoute,
    /// `view` holds the 4-row interleaved .loopy-pack layout (`PackedLayout::Q4qIlv4`), which
    /// only the Qwen4 quant GEMV, MMA and half-staged kernels read.
    pub ilv: bool,
}

impl QuantWeight {
    /// Whether an `n_tok`-token window of this matrix runs on the Qwen4 quant kernels.
    pub(crate) fn on_q4q(&self, n_tok: u32) -> bool {
        match self.q4q {
            Q4qRoute::Never => false,
            Q4qRoute::Windows => n_tok > 1,
            Q4qRoute::Always => true,
        }
    }
}

/// Windows of a matrix that run on the Qwen4 quant kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q4qRoute {
    Never,
    /// Windows of two or more tokens (`route_q6k_to_q4q`). One token stays on the Gemma kernels.
    Windows,
    /// Every window: only the Qwen4 quant kernels decode the type (`q4q_only`).
    Always,
}

impl Q4qRoute {
    fn of(qt: QuantType) -> Self {
        if q4q_only(qt) {
            Q4qRoute::Always
        } else {
            Q4qRoute::Never
        }
    }
}

#[derive(Clone, Debug)]
pub enum MoeGateUpWeight {
    Fused(QuantWeight),
    Split { gate: QuantWeight, up: QuantWeight },
}

#[derive(Clone, Debug)]
pub struct MoeLayerWeights {
    pub gate_inp_scale: BufferView,
    pub gate_inp_weight: QuantWeight,
    pub pre_ffw_norm_2: BufferView,
    pub gate_up: MoeGateUpWeight,
    pub down_exps: QuantWeight,
    pub down_exps_scale: BufferView,
    pub post_ffw_norm_2: BufferView,
    pub packed_moe: Option<PackedMoeQ4_0Parts>,
}

#[derive(Clone, Debug)]
pub struct PleLayerWeights {
    pub inp_gate: QuantWeight,
    pub proj: QuantWeight,
    pub post_norm: BufferView,
}

#[derive(Clone, Debug)]
pub struct PleGlobalWeights {
    pub per_layer_token_embd: QuantWeight,
    pub per_layer_model_proj: QuantWeight,
    pub per_layer_proj_norm: BufferView,
}

#[derive(Clone, Debug)]
pub struct MainLayerWeights {
    pub attn_norm: BufferView,
    pub attn_q: QuantWeight,
    pub attn_q_norm: BufferView,
    pub attn_k: Option<QuantWeight>,
    pub attn_k_norm: Option<BufferView>,
    pub attn_v: Option<QuantWeight>,
    pub attn_output: QuantWeight,
    pub post_attention_norm: BufferView,
    pub ffn_norm: BufferView,
    pub ffn_gate: QuantWeight,
    pub ffn_up: QuantWeight,
    pub ffn_down: QuantWeight,
    pub post_ffw_norm_1: Option<BufferView>,
    pub moe: Option<MoeLayerWeights>,
    pub post_ffw_norm: BufferView,
    pub layer_output_scale: f32,
    pub ple: Option<PleLayerWeights>,
}

/// Zero-copy page-aligned Metal weight buffers pinned with `MTLResidencySet`.
pub struct ModelWeights {
    device: MetalDevice,
    gguf: Arc<GgufFile>,
    config: GemmaConfig,
    param_stats: ParamStats,
    backing: WeightBacking,
    extra_backings: Vec<WeightBacking>,
    extra_f32_bufs: Vec<Arc<MetalBuffer>>,
    pack: Option<Arc<LoopyPack>>,
    pack_path: Option<PathBuf>,
    residency: ResidencySet,
    pub token_embd: QuantWeight,
    pub output_weight: Option<QuantWeight>,
    pub packed_lm_head: Option<PackedQ6KParts>,
    pub output_norm: BufferView,
    pub rope_freqs: Option<BufferView>,
    pub ple_global: Option<PleGlobalWeights>,
    pub layers: Vec<MainLayerWeights>,
}

impl Drop for ModelWeights {
    fn drop(&mut self) {
        self.residency.end_residency();
        self.device.detach_residency_set(&self.residency);
    }
}

impl ModelWeights {
    pub fn open(device: MetalDevice, path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_options(device, path, LoadOptions::default())
    }

    pub fn open_with_options(
        device: MetalDevice,
        path: impl AsRef<Path>,
        options: LoadOptions,
    ) -> Result<Self> {
        let gguf = Arc::new(GgufFile::open(path)?);
        Self::from_gguf_with_options(device, gguf, options)
    }

    pub fn from_gguf(device: MetalDevice, gguf: Arc<GgufFile>) -> Result<Self> {
        Self::from_gguf_with_options(
            device,
            gguf,
            LoadOptions {
                no_pack: true,
                custom_pack_path: None,
            },
        )
    }

    pub fn from_gguf_with_options(
        device: MetalDevice,
        gguf: Arc<GgufFile>,
        options: LoadOptions,
    ) -> Result<Self> {
        let config = GemmaConfig::from_gguf(&gguf)?;
        if config.is_assistant() {
            return Err(EngineError::InvalidConfig(
                "use AssistantWeights for gemma4-assistant models".into(),
            ));
        }

        let env_no_pack = std::env::var("LOOPY_NO_PACK")
            .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"))
            .unwrap_or(false);
        if !options.no_pack && !env_no_pack && should_use_pack(&gguf, &config) {
            let (pack, path, _) =
                LoopyPack::open_or_build(&gguf, options.custom_pack_path.as_deref())?;
            return Self::from_pack_and_gguf(device, gguf, config, Arc::new(pack), path);
        }

        Self::from_raw_gguf(device, gguf, config)
    }

    /// Builds or validates a `.loopy-pack` file on disk for `gguf_path` without allocating
    /// Metal GPU buffers. Returns `(pack_path, was_newly_built)`.
    pub fn prebuild_pack(
        gguf_path: impl AsRef<Path>,
        custom_pack_path: Option<&Path>,
    ) -> Result<(PathBuf, bool)> {
        let gguf = GgufFile::open(gguf_path)?;
        let (_pack, path, built) = LoopyPack::open_or_build(&gguf, custom_pack_path)?;
        Ok((path, built))
    }

    fn from_raw_gguf(
        device: MetalDevice,
        gguf: Arc<GgufFile>,
        config: GemmaConfig,
    ) -> Result<Self> {

        let param_stats = config.estimate_params(&gguf);
        let mut backing = WeightBacking::new(&device, &gguf, "loopy_model_weights")?;
        let mut extra_f32_bufs = Vec::new();
        let data_offset = gguf.data_offset();

        let token_embd = load_quant_weight(&mut backing, &gguf, data_offset, "token_embd.weight")?;
        check_2d(
            "token_embd.weight",
            &token_embd,
            config.hidden_size,
            config.vocab_size,
        )?;

        let output_weight = if gguf.tensor("output.weight").is_some() {
            let ow = load_quant_weight(&mut backing, &gguf, data_offset, "output.weight")?;
            check_2d("output.weight", &ow, config.hidden_size, config.vocab_size)?;
            Some(ow)
        } else {
            None
        };

        let output_norm = load_f32_tensor(
            &mut backing,
            &gguf,
            &device,
            &mut extra_f32_bufs,
            data_offset,
            "output_norm.weight",
        )?;

        let rope_freqs = if gguf.tensor("rope_freqs.weight").is_some() {
            Some(load_f32_tensor(
                &mut backing,
                &gguf,
                &device,
                &mut extra_f32_bufs,
                data_offset,
                "rope_freqs.weight",
            )?)
        } else {
            None
        };

        let max_hd = config.head_dim_swa.max(config.head_dim_full);
        let mut ones_head_view: Option<BufferView> = None;

        let ple_global = if config.has_ple() {
            let ple_dim = config.embedding_length_per_layer_input;
            let total_ple = config
                .n_layers
                .checked_mul(ple_dim)
                .ok_or_else(|| EngineError::InvalidConfig("n_layers * ple_dim overflow".into()))?;
            let per_layer_token_embd = load_quant_weight(
                &mut backing,
                &gguf,
                data_offset,
                "per_layer_token_embd.weight",
            )?;
            check_ple_embed(
                &gguf,
                "per_layer_token_embd.weight",
                &per_layer_token_embd,
                total_ple,
                config.vocab_size,
            )?;
            let per_layer_model_proj = load_quant_weight(
                &mut backing,
                &gguf,
                data_offset,
                "per_layer_model_proj.weight",
            )?;
            check_ple_linear(
                &gguf,
                "per_layer_model_proj.weight",
                &per_layer_model_proj,
                config.hidden_size,
                total_ple,
            )?;
            let per_layer_proj_norm = load_f32_tensor(
                &mut backing,
                &gguf,
                &device,
                &mut extra_f32_bufs,
                data_offset,
                "per_layer_proj_norm.weight",
            )?;
            let expected_pnorm_bytes = ple_dim
                .checked_mul(4)
                .ok_or_else(|| EngineError::InvalidConfig("ple_dim * 4 overflow".into()))?;
            if per_layer_proj_norm.len != expected_pnorm_bytes {
                return Err(EngineError::TensorError {
                    name: "per_layer_proj_norm.weight".into(),
                    reason: format!(
                        "expected {expected_pnorm_bytes} bytes, got {}",
                        per_layer_proj_norm.len
                    ),
                });
            }
            Some(PleGlobalWeights {
                per_layer_token_embd,
                per_layer_model_proj,
                per_layer_proj_norm,
            })
        } else {
            None
        };

        let mut layers = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            let lcfg = &config.layers[i];
            let attn_norm = load_f32_tensor(
                &mut backing,
                &gguf,
                &device,
                &mut extra_f32_bufs,
                data_offset,
                &format!("blk.{i}.attn_norm.weight"),
            )?;
            let attn_q = load_quant_weight(
                &mut backing,
                &gguf,
                data_offset,
                &format!("blk.{i}.attn_q.weight"),
            )?;
            let attn_q_norm = if gguf.tensor(&format!("blk.{i}.attn_q_norm.weight")).is_some() {
                load_f32_tensor(
                    &mut backing,
                    &gguf,
                    &device,
                    &mut extra_f32_bufs,
                    data_offset,
                    &format!("blk.{i}.attn_q_norm.weight"),
                )?
            } else {
                get_or_create_ones_head(&device, max_hd, &mut ones_head_view, &mut extra_f32_bufs)?
            };

            let (attn_k, attn_k_norm, attn_v) = if lcfg.kv_source_layer.is_some() {
                (None, None, None)
            } else {
                let ak = load_quant_weight(
                    &mut backing,
                    &gguf,
                    data_offset,
                    &format!("blk.{i}.attn_k.weight"),
                )?;
                let akn = if gguf.tensor(&format!("blk.{i}.attn_k_norm.weight")).is_some() {
                    load_f32_tensor(
                        &mut backing,
                        &gguf,
                        &device,
                        &mut extra_f32_bufs,
                        data_offset,
                        &format!("blk.{i}.attn_k_norm.weight"),
                    )?
                } else {
                    get_or_create_ones_head(&device, max_hd, &mut ones_head_view, &mut extra_f32_bufs)?
                };
                let av = if lcfg.k_eq_v {
                    None
                } else {
                    Some(load_quant_weight(
                        &mut backing,
                        &gguf,
                        data_offset,
                        &format!("blk.{i}.attn_v.weight"),
                    )?)
                };
                (Some(ak), Some(akn), av)
            };

            let attn_output = load_quant_weight(
                &mut backing,
                &gguf,
                data_offset,
                &format!("blk.{i}.attn_output.weight"),
            )?;
            let post_attention_norm = load_f32_tensor(
                &mut backing,
                &gguf,
                &device,
                &mut extra_f32_bufs,
                data_offset,
                &format!("blk.{i}.post_attention_norm.weight"),
            )?;

            let ffn_norm = load_f32_tensor(
                &mut backing,
                &gguf,
                &device,
                &mut extra_f32_bufs,
                data_offset,
                &format!("blk.{i}.ffn_norm.weight"),
            )?;
            let ffn_gate = load_quant_weight(
                &mut backing,
                &gguf,
                data_offset,
                &format!("blk.{i}.ffn_gate.weight"),
            )?;
            let ffn_up = load_quant_weight(
                &mut backing,
                &gguf,
                data_offset,
                &format!("blk.{i}.ffn_up.weight"),
            )?;
            let ffn_down = load_quant_weight(
                &mut backing,
                &gguf,
                data_offset,
                &format!("blk.{i}.ffn_down.weight"),
            )?;

            let post_ffw_norm_1 = if gguf.tensor(&format!("blk.{i}.post_ffw_norm_1.weight")).is_some()
            {
                Some(load_f32_tensor(
                    &mut backing,
                    &gguf,
                    &device,
                    &mut extra_f32_bufs,
                    data_offset,
                    &format!("blk.{i}.post_ffw_norm_1.weight"),
                )?)
            } else {
                None
            };

            let moe = if config.is_moe() {
                if post_ffw_norm_1.is_none() {
                    return Err(EngineError::TensorError {
                        name: format!("blk.{i}.post_ffw_norm_1.weight"),
                        reason: "required for Gemma 4 MoE layer".into(),
                    });
                }
                let gate_inp_scale = load_f32_tensor(
                    &mut backing,
                    &gguf,
                    &device,
                    &mut extra_f32_bufs,
                    data_offset,
                    &format!("blk.{i}.ffn_gate_inp.scale"),
                )?;
                let gate_inp_weight = load_quant_weight(
                    &mut backing,
                    &gguf,
                    data_offset,
                    &format!("blk.{i}.ffn_gate_inp.weight"),
                )?;
                let pre_ffw_norm_2 = load_f32_tensor(
                    &mut backing,
                    &gguf,
                    &device,
                    &mut extra_f32_bufs,
                    data_offset,
                    &format!("blk.{i}.pre_ffw_norm_2.weight"),
                )?;
                let gate_up = if gguf
                    .tensor(&format!("blk.{i}.ffn_gate_up_exps.weight"))
                    .is_some()
                {
                    MoeGateUpWeight::Fused(load_quant_weight(
                        &mut backing,
                        &gguf,
                        data_offset,
                        &format!("blk.{i}.ffn_gate_up_exps.weight"),
                    )?)
                } else {
                    let gate = load_quant_weight(
                        &mut backing,
                        &gguf,
                        data_offset,
                        &format!("blk.{i}.ffn_gate_exps.weight"),
                    )?;
                    let up = load_quant_weight(
                        &mut backing,
                        &gguf,
                        data_offset,
                        &format!("blk.{i}.ffn_up_exps.weight"),
                    )?;
                    if gate.qtype != up.qtype {
                        return Err(EngineError::TensorError {
                            name: format!("blk.{i}.ffn_up_exps.weight"),
                            reason: format!(
                                "split MoE gate ({:?}) and up ({:?}) quant types must match",
                                gate.qtype, up.qtype
                            ),
                        });
                    }
                    MoeGateUpWeight::Split { gate, up }
                };
                let down_exps = load_quant_weight(
                    &mut backing,
                    &gguf,
                    data_offset,
                    &format!("blk.{i}.ffn_down_exps.weight"),
                )?;
                let down_exps_scale = load_f32_tensor(
                    &mut backing,
                    &gguf,
                    &device,
                    &mut extra_f32_bufs,
                    data_offset,
                    &format!("blk.{i}.ffn_down_exps.scale"),
                )?;
                let post_ffw_norm_2 = load_f32_tensor(
                    &mut backing,
                    &gguf,
                    &device,
                    &mut extra_f32_bufs,
                    data_offset,
                    &format!("blk.{i}.post_ffw_norm_2.weight"),
                )?;
                Some(MoeLayerWeights {
                    gate_inp_scale,
                    gate_inp_weight,
                    pre_ffw_norm_2,
                    gate_up,
                    down_exps,
                    down_exps_scale,
                    post_ffw_norm_2,
                    packed_moe: None,
                })
            } else {
                None
            };

            let post_ffw_norm = load_f32_tensor(
                &mut backing,
                &gguf,
                &device,
                &mut extra_f32_bufs,
                data_offset,
                &format!("blk.{i}.post_ffw_norm.weight"),
            )?;

            let layer_output_scale = if let Some(t) =
                gguf.tensor(&format!("blk.{i}.layer_output_scale.weight"))
            {
                let v = gguf.dequantize_tensor(&t.name)?;
                *v.first().ok_or_else(|| EngineError::TensorError {
                    name: t.name.clone(),
                    reason: "empty layer_output_scale.weight".into(),
                })?
            } else {
                1.0
            };

            let ple = if config.has_ple() {
                let ple_dim = config.embedding_length_per_layer_input;
                let ig_name = format!("blk.{i}.inp_gate.weight");
                let inp_gate = load_quant_weight(&mut backing, &gguf, data_offset, &ig_name)?;
                check_ple_linear(&gguf, &ig_name, &inp_gate, config.hidden_size, ple_dim)?;
                let pr_name = format!("blk.{i}.proj.weight");
                let proj = load_quant_weight(&mut backing, &gguf, data_offset, &pr_name)?;
                check_ple_linear(&gguf, &pr_name, &proj, ple_dim, config.hidden_size)?;
                let pn_name = format!("blk.{i}.post_norm.weight");
                let post_norm = load_f32_tensor(
                    &mut backing,
                    &gguf,
                    &device,
                    &mut extra_f32_bufs,
                    data_offset,
                    &pn_name,
                )?;
                let expected_pn_bytes = config
                    .hidden_size
                    .checked_mul(4)
                    .ok_or_else(|| EngineError::InvalidConfig("hidden_size * 4 overflow".into()))?;
                if post_norm.len != expected_pn_bytes {
                    return Err(EngineError::TensorError {
                        name: pn_name,
                        reason: format!(
                            "expected {expected_pn_bytes} bytes, got {}",
                            post_norm.len
                        ),
                    });
                }
                Some(PleLayerWeights {
                    inp_gate,
                    proj,
                    post_norm,
                })
            } else {
                None
            };

            layers.push(MainLayerWeights {
                attn_norm,
                attn_q,
                attn_q_norm,
                attn_k,
                attn_k_norm,
                attn_v,
                attn_output,
                post_attention_norm,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
                post_ffw_norm_1,
                moe,
                post_ffw_norm,
                layer_output_scale,
                ple,
            });
        }

        route_q6k_to_q4q(&mut layers);
        let backing_bufs = backing.buffers();
        let cap = (backing_bufs.len() + extra_f32_bufs.len()).max(4);
        let residency = device.new_residency_set_or_null(cap, Some("loopy_model_residency"));
        residency.add_buffers(backing_bufs.iter().map(|b| b.as_ref()));
        residency.add_buffers(extra_f32_bufs.iter().map(|b| b.as_ref()));
        residency.commit_and_pin();
        device.attach_residency_set(&residency);

        Ok(Self {
            device,
            gguf,
            config,
            param_stats,
            backing,
            extra_backings: Vec::new(),
            extra_f32_bufs,
            pack: None,
            pack_path: None,
            residency,
            token_embd,
            output_weight,
            packed_lm_head: None,
            output_norm,
            rope_freqs,
            ple_global,
            layers,
        })
    }

    fn from_pack_and_gguf(
        device: MetalDevice,
        gguf: Arc<GgufFile>,
        config: GemmaConfig,
        pack: Arc<LoopyPack>,
        pack_path: PathBuf,
    ) -> Result<Self> {
        let param_stats = config.estimate_params(&gguf);
        let mut pack_backing = WeightBacking::from_pack(&device, &pack, "loopy_pack_weights")?;
        let mut extra_backings = Vec::new();
        let mut extra_f32_bufs = Vec::new();
        let data_offset = gguf.data_offset();

        // Keep raw GGUF slice (~605 MB) ONLY for token_embd (and optional untied output.weight)
        // so embed_lookup, SamplingMode::Logits, and Gemma4Assistant work without pinning the
        // full 14.4 GB raw GGUF alongside the .loopy-pack file.
        let token_embd = load_gguf_raw_slice_weight(
            &device,
            &gguf,
            &mut extra_backings,
            data_offset,
            "token_embd.weight",
        )?;
        check_2d(
            "token_embd.weight",
            &token_embd,
            config.hidden_size,
            config.vocab_size,
        )?;

        let output_weight = if gguf.tensor("output.weight").is_some() {
            let ow = load_gguf_raw_slice_weight(
                &device,
                &gguf,
                &mut extra_backings,
                data_offset,
                "output.weight",
            )?;
            check_2d("output.weight", &ow, config.hidden_size, config.vocab_size)?;
            Some(ow)
        } else {
            None
        };

        let lm_name = if output_weight.is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let packed_lm_head = load_pack_q6k_parts(&mut pack_backing, &pack, lm_name)?;

        let output_norm = load_pack_f32_tensor(
            &mut pack_backing,
            &pack,
            &gguf,
            &device,
            &mut extra_f32_bufs,
            "output_norm.weight",
        )?;

        let rope_freqs = if gguf.tensor("rope_freqs.weight").is_some() {
            Some(load_pack_f32_tensor(
                &mut pack_backing,
                &pack,
                &gguf,
                &device,
                &mut extra_f32_bufs,
                "rope_freqs.weight",
            )?)
        } else {
            None
        };

        let max_hd = config.head_dim_swa.max(config.head_dim_full);
        let mut ones_head_view: Option<BufferView> = None;

        let mut layers = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            let lcfg = &config.layers[i];
            let attn_norm = load_pack_f32_tensor(
                &mut pack_backing,
                &pack,
                &gguf,
                &device,
                &mut extra_f32_bufs,
                &format!("blk.{i}.attn_norm.weight"),
            )?;
            let attn_q = load_pack_quant_weight(
                &mut pack_backing,
                &pack,
                &gguf,
                &device,
                &mut extra_backings,
                data_offset,
                &format!("blk.{i}.attn_q.weight"),
            )?;
            let attn_q_norm = if gguf.tensor(&format!("blk.{i}.attn_q_norm.weight")).is_some() {
                load_pack_f32_tensor(
                    &mut pack_backing,
                    &pack,
                    &gguf,
                    &device,
                    &mut extra_f32_bufs,
                    &format!("blk.{i}.attn_q_norm.weight"),
                )?
            } else {
                get_or_create_ones_head(&device, max_hd, &mut ones_head_view, &mut extra_f32_bufs)?
            };

            let (attn_k, attn_k_norm, attn_v) = if lcfg.kv_source_layer.is_some() {
                (None, None, None)
            } else {
                let ak = load_pack_quant_weight(
                    &mut pack_backing,
                    &pack,
                    &gguf,
                    &device,
                    &mut extra_backings,
                    data_offset,
                    &format!("blk.{i}.attn_k.weight"),
                )?;
                let akn = if gguf.tensor(&format!("blk.{i}.attn_k_norm.weight")).is_some() {
                    load_pack_f32_tensor(
                        &mut pack_backing,
                        &pack,
                        &gguf,
                        &device,
                        &mut extra_f32_bufs,
                        &format!("blk.{i}.attn_k_norm.weight"),
                    )?
                } else {
                    get_or_create_ones_head(
                        &device,
                        max_hd,
                        &mut ones_head_view,
                        &mut extra_f32_bufs,
                    )?
                };
                let av = if lcfg.k_eq_v {
                    None
                } else {
                    Some(load_pack_quant_weight(
                        &mut pack_backing,
                        &pack,
                        &gguf,
                        &device,
                        &mut extra_backings,
                        data_offset,
                        &format!("blk.{i}.attn_v.weight"),
                    )?)
                };
                (Some(ak), Some(akn), av)
            };

            let attn_output = load_pack_quant_weight(
                &mut pack_backing,
                &pack,
                &gguf,
                &device,
                &mut extra_backings,
                data_offset,
                &format!("blk.{i}.attn_output.weight"),
            )?;
            let post_attention_norm = load_pack_f32_tensor(
                &mut pack_backing,
                &pack,
                &gguf,
                &device,
                &mut extra_f32_bufs,
                &format!("blk.{i}.post_attention_norm.weight"),
            )?;
            let ffn_norm = load_pack_f32_tensor(
                &mut pack_backing,
                &pack,
                &gguf,
                &device,
                &mut extra_f32_bufs,
                &format!("blk.{i}.ffn_norm.weight"),
            )?;
            let ffn_gate = load_pack_quant_weight(
                &mut pack_backing,
                &pack,
                &gguf,
                &device,
                &mut extra_backings,
                data_offset,
                &format!("blk.{i}.ffn_gate.weight"),
            )?;
            let ffn_up = load_pack_quant_weight(
                &mut pack_backing,
                &pack,
                &gguf,
                &device,
                &mut extra_backings,
                data_offset,
                &format!("blk.{i}.ffn_up.weight"),
            )?;
            let ffn_down = load_pack_quant_weight(
                &mut pack_backing,
                &pack,
                &gguf,
                &device,
                &mut extra_backings,
                data_offset,
                &format!("blk.{i}.ffn_down.weight"),
            )?;

            let post_ffw_norm_1 = if gguf.tensor(&format!("blk.{i}.post_ffw_norm_1.weight")).is_some()
            {
                Some(load_pack_f32_tensor(
                    &mut pack_backing,
                    &pack,
                    &gguf,
                    &device,
                    &mut extra_f32_bufs,
                    &format!("blk.{i}.post_ffw_norm_1.weight"),
                )?)
            } else {
                None
            };

            let moe = if config.is_moe() {
                if post_ffw_norm_1.is_none() {
                    return Err(EngineError::TensorError {
                        name: format!("blk.{i}.post_ffw_norm_1.weight"),
                        reason: "required for Gemma 4 MoE layer".into(),
                    });
                }
                let gate_inp_scale = load_pack_f32_tensor(
                    &mut pack_backing,
                    &pack,
                    &gguf,
                    &device,
                    &mut extra_f32_bufs,
                    &format!("blk.{i}.ffn_gate_inp.scale"),
                )?;
                let gate_inp_weight = load_pack_quant_weight(
                    &mut pack_backing,
                    &pack,
                    &gguf,
                    &device,
                    &mut extra_backings,
                    data_offset,
                    &format!("blk.{i}.ffn_gate_inp.weight"),
                )?;
                let pre_ffw_norm_2 = load_pack_f32_tensor(
                    &mut pack_backing,
                    &pack,
                    &gguf,
                    &device,
                    &mut extra_f32_bufs,
                    &format!("blk.{i}.pre_ffw_norm_2.weight"),
                )?;
                let down_exps_scale = load_pack_f32_tensor(
                    &mut pack_backing,
                    &pack,
                    &gguf,
                    &device,
                    &mut extra_f32_bufs,
                    &format!("blk.{i}.ffn_down_exps.scale"),
                )?;
                let post_ffw_norm_2 = load_pack_f32_tensor(
                    &mut pack_backing,
                    &pack,
                    &gguf,
                    &device,
                    &mut extra_f32_bufs,
                    &format!("blk.{i}.post_ffw_norm_2.weight"),
                )?;

                if let Some((pm, gu_bytes, down_bytes)) =
                    load_pack_moe_parts(&mut pack_backing, &pack, i)?
                {
                    let stub_view = pm.slab.slice(0, 1);
                    let gu_placeholder = QuantWeight {
                        view: stub_view.clone(),
                        qtype: QuantType::Q4_0,
                        ne0: pm.hidden_size,
                        ne1: pm.moe_ff * 2,
                        ne2: pm.n_experts,
                        byte_size: gu_bytes,
                        packed_q4: None,
                        q4q: Q4qRoute::Never,
                        ilv: false,
                    };
                    let down_placeholder = QuantWeight {
                        view: stub_view,
                        qtype: QuantType::Q4_0,
                        ne0: pm.moe_ff,
                        ne1: pm.hidden_size,
                        ne2: pm.n_experts,
                        byte_size: down_bytes,
                        packed_q4: None,
                        q4q: Q4qRoute::Never,
                        ilv: false,
                    };
                    Some(MoeLayerWeights {
                        gate_inp_scale,
                        gate_inp_weight,
                        pre_ffw_norm_2,
                        gate_up: MoeGateUpWeight::Fused(gu_placeholder),
                        down_exps: down_placeholder,
                        down_exps_scale,
                        post_ffw_norm_2,
                        packed_moe: Some(pm),
                    })
                } else {
                    let gate_up = if gguf
                        .tensor(&format!("blk.{i}.ffn_gate_up_exps.weight"))
                        .is_some()
                    {
                        MoeGateUpWeight::Fused(load_pack_quant_weight(
                            &mut pack_backing,
                            &pack,
                            &gguf,
                            &device,
                            &mut extra_backings,
                            data_offset,
                            &format!("blk.{i}.ffn_gate_up_exps.weight"),
                        )?)
                    } else {
                        let gate = load_pack_quant_weight(
                            &mut pack_backing,
                            &pack,
                            &gguf,
                            &device,
                            &mut extra_backings,
                            data_offset,
                            &format!("blk.{i}.ffn_gate_exps.weight"),
                        )?;
                        let up = load_pack_quant_weight(
                            &mut pack_backing,
                            &pack,
                            &gguf,
                            &device,
                            &mut extra_backings,
                            data_offset,
                            &format!("blk.{i}.ffn_up_exps.weight"),
                        )?;
                        MoeGateUpWeight::Split { gate, up }
                    };
                    let down_exps = load_pack_quant_weight(
                        &mut pack_backing,
                        &pack,
                        &gguf,
                        &device,
                        &mut extra_backings,
                        data_offset,
                        &format!("blk.{i}.ffn_down_exps.weight"),
                    )?;
                    Some(MoeLayerWeights {
                        gate_inp_scale,
                        gate_inp_weight,
                        pre_ffw_norm_2,
                        gate_up,
                        down_exps,
                        down_exps_scale,
                        post_ffw_norm_2,
                        packed_moe: None,
                    })
                }
            } else {
                None
            };

            let post_ffw_norm = load_pack_f32_tensor(
                &mut pack_backing,
                &pack,
                &gguf,
                &device,
                &mut extra_f32_bufs,
                &format!("blk.{i}.post_ffw_norm.weight"),
            )?;

            let layer_output_scale = if let Some(t) =
                gguf.tensor(&format!("blk.{i}.layer_output_scale.weight"))
            {
                let v = gguf.dequantize_tensor(&t.name)?;
                *v.first().ok_or_else(|| EngineError::TensorError {
                    name: t.name.clone(),
                    reason: "empty layer_output_scale.weight".into(),
                })?
            } else {
                1.0
            };

            layers.push(MainLayerWeights {
                attn_norm,
                attn_q,
                attn_q_norm,
                attn_k,
                attn_k_norm,
                attn_v,
                attn_output,
                post_attention_norm,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
                post_ffw_norm_1,
                moe,
                post_ffw_norm,
                layer_output_scale,
                ple: None,
            });
        }

        route_q6k_to_q4q(&mut layers);
        let mut all_bufs: Vec<Arc<MetalBuffer>> = pack_backing.buffers();
        for eb in &extra_backings {
            all_bufs.extend(eb.buffers());
        }
        all_bufs.extend(extra_f32_bufs.iter().cloned());
        let residency = device.new_residency_set_or_null(all_bufs.len().max(4), Some("loopy_model_pack_residency"));
        residency.add_buffers(all_bufs.iter().map(|b| b.as_ref()));
        residency.commit_and_pin();
        device.attach_residency_set(&residency);

        Ok(Self {
            device,
            gguf,
            config,
            param_stats,
            backing: pack_backing,
            extra_backings,
            extra_f32_bufs,
            pack: Some(pack),
            pack_path: Some(pack_path),
            residency,
            token_embd,
            output_weight,
            packed_lm_head,
            output_norm,
            rope_freqs,
            ple_global: None,
            layers,
        })
    }

    pub fn device(&self) -> &MetalDevice {
        &self.device
    }

    pub fn gguf(&self) -> &Arc<GgufFile> {
        &self.gguf
    }

    pub fn config(&self) -> &GemmaConfig {
        &self.config
    }

    pub fn param_stats(&self) -> &ParamStats {
        &self.param_stats
    }

    pub fn residency_set(&self) -> &ResidencySet {
        &self.residency
    }

    pub fn is_packed(&self) -> bool {
        self.pack.is_some()
    }

    pub fn packed_path(&self) -> Option<&Path> {
        self.pack_path.as_deref()
    }

    pub fn packed_lm_head_view(&self) -> Option<PackedQ6KView<'_>> {
        self.packed_lm_head.as_ref().map(PackedQ6KParts::as_view)
    }

    pub fn lm_head(&self) -> &QuantWeight {
        self.output_weight.as_ref().unwrap_or(&self.token_embd)
    }

    /// True when a layer matrix runs on the Qwen4 quant kernels.
    pub fn uses_q4q(&self) -> bool {
        self.ple_global
            .as_ref()
            .is_some_and(|p| p.per_layer_model_proj.q4q != Q4qRoute::Never)
            || self.layers.iter().any(|l| {
                [
                    Some(&l.attn_q),
                    l.attn_k.as_ref(),
                    l.attn_v.as_ref(),
                    Some(&l.attn_output),
                    l.ple.as_ref().map(|p| &p.inp_gate),
                    l.ple.as_ref().map(|p| &p.proj),
                ]
                .into_iter()
                .flatten()
                .chain([&l.ffn_gate, &l.ffn_up, &l.ffn_down])
                .any(|w| w.q4q != Q4qRoute::Never)
            })
    }

    /// True when a dense layer matrix has a type only the Qwen4 quant kernels decode.
    pub fn iq_dense(&self) -> bool {
        self.layers.iter().any(|l| {
            [Some(&l.attn_q), l.attn_k.as_ref(), l.attn_v.as_ref(), Some(&l.attn_output)]
                .into_iter()
                .flatten()
                .chain([&l.ffn_gate, &l.ffn_up, &l.ffn_down])
                .any(|w| w.q4q == Q4qRoute::Always)
        })
    }

    /// True when the MoE experts have an IQ type and run on the Inkling 2 kernels.
    pub fn iq_experts(&self) -> bool {
        has_iq_experts(&self.layers)
    }

    pub fn pinned_bytes(&self) -> u64 {
        self.residency.allocated_size()
    }

    pub fn is_zero_copy_mmap(&self) -> bool {
        matches!(self.backing, WeightBacking::Mmap(_))
    }

    pub fn backing_buffer_count(&self) -> usize {
        self.backing.buffers().len()
            + self
                .extra_backings
                .iter()
                .map(|b| b.buffers().len())
                .sum::<usize>()
            + self.extra_f32_bufs.len()
    }
}

#[derive(Clone, Debug)]
pub struct AssistantLayerWeights {
    pub attn_norm: BufferView,
    pub attn_q: QuantWeight,
    pub attn_q_norm: BufferView,
    pub attn_output: QuantWeight,
    pub post_attention_norm: BufferView,
    pub ffn_norm: BufferView,
    pub ffn_gate: QuantWeight,
    pub ffn_up: QuantWeight,
    pub ffn_down: QuantWeight,
    pub post_ffw_norm: BufferView,
    pub layer_output_scale: f32,
}

/// Zero-copy page-aligned weights for `gemma4-assistant` MTP drafter.
pub struct AssistantWeights {
    device: MetalDevice,
    gguf: Arc<GgufFile>,
    config: GemmaConfig,
    param_stats: ParamStats,
    backing: WeightBacking,
    extra_f32_bufs: Vec<Arc<MetalBuffer>>,
    residency: ResidencySet,
    pub token_embd: QuantWeight,
    pub pre_projection: QuantWeight,
    pub post_projection: QuantWeight,
    pub output_norm: BufferView,
    pub rope_freqs: Option<BufferView>,
    pub layers: Vec<AssistantLayerWeights>,
}

impl Drop for AssistantWeights {
    fn drop(&mut self) {
        self.residency.end_residency();
        self.device.detach_residency_set(&self.residency);
    }
}

impl AssistantWeights {
    pub fn open(device: MetalDevice, path: impl AsRef<Path>) -> Result<Self> {
        let gguf = Arc::new(GgufFile::open(path)?);
        Self::from_gguf(device, gguf)
    }

    pub fn from_gguf(device: MetalDevice, gguf: Arc<GgufFile>) -> Result<Self> {
        let config = GemmaConfig::from_gguf(&gguf)?;
        if !config.is_assistant() {
            return Err(EngineError::InvalidConfig(
                "AssistantWeights requires general.architecture = 'gemma4-assistant'".into(),
            ));
        }
        let param_stats = config.estimate_params(&gguf);
        let mut backing = WeightBacking::new(&device, &gguf, "loopy_assistant_weights")?;
        let mut extra_f32_bufs = Vec::new();
        let data_offset = gguf.data_offset();

        let token_embd = load_quant_weight(&mut backing, &gguf, data_offset, "token_embd.weight")?;
        check_2d(
            "token_embd.weight",
            &token_embd,
            config.hidden_size,
            config.vocab_size,
        )?;
        let pre_projection =
            load_quant_weight(&mut backing, &gguf, data_offset, "nextn.pre_projection.weight")?;
        check_2d(
            "nextn.pre_projection.weight",
            &pre_projection,
            config.hidden_size_out * 2,
            config.hidden_size,
        )?;
        let post_projection =
            load_quant_weight(&mut backing, &gguf, data_offset, "nextn.post_projection.weight")?;
        check_2d(
            "nextn.post_projection.weight",
            &post_projection,
            config.hidden_size,
            config.hidden_size_out,
        )?;
        let output_norm = load_f32_tensor(
            &mut backing,
            &gguf,
            &device,
            &mut extra_f32_bufs,
            data_offset,
            "output_norm.weight",
        )?;
        let rope_freqs = if gguf.tensor("rope_freqs.weight").is_some() {
            Some(load_f32_tensor(
                &mut backing,
                &gguf,
                &device,
                &mut extra_f32_bufs,
                data_offset,
                "rope_freqs.weight",
            )?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            let attn_norm = load_f32_tensor(
                &mut backing,
                &gguf,
                &device,
                &mut extra_f32_bufs,
                data_offset,
                &format!("blk.{i}.attn_norm.weight"),
            )?;
            let attn_q = load_quant_weight(
                &mut backing,
                &gguf,
                data_offset,
                &format!("blk.{i}.attn_q.weight"),
            )?;
            let attn_q_norm = load_f32_tensor(
                &mut backing,
                &gguf,
                &device,
                &mut extra_f32_bufs,
                data_offset,
                &format!("blk.{i}.attn_q_norm.weight"),
            )?;
            let attn_output = load_quant_weight(
                &mut backing,
                &gguf,
                data_offset,
                &format!("blk.{i}.attn_output.weight"),
            )?;
            let post_attention_norm = load_f32_tensor(
                &mut backing,
                &gguf,
                &device,
                &mut extra_f32_bufs,
                data_offset,
                &format!("blk.{i}.post_attention_norm.weight"),
            )?;
            let ffn_norm = load_f32_tensor(
                &mut backing,
                &gguf,
                &device,
                &mut extra_f32_bufs,
                data_offset,
                &format!("blk.{i}.ffn_norm.weight"),
            )?;
            let ffn_gate = load_quant_weight(
                &mut backing,
                &gguf,
                data_offset,
                &format!("blk.{i}.ffn_gate.weight"),
            )?;
            let ffn_up = load_quant_weight(
                &mut backing,
                &gguf,
                data_offset,
                &format!("blk.{i}.ffn_up.weight"),
            )?;
            let ffn_down = load_quant_weight(
                &mut backing,
                &gguf,
                data_offset,
                &format!("blk.{i}.ffn_down.weight"),
            )?;
            let post_ffw_norm = load_f32_tensor(
                &mut backing,
                &gguf,
                &device,
                &mut extra_f32_bufs,
                data_offset,
                &format!("blk.{i}.post_ffw_norm.weight"),
            )?;
            let layer_output_scale = if let Some(t) =
                gguf.tensor(&format!("blk.{i}.layer_output_scale.weight"))
            {
                let v = gguf.dequantize_tensor(&t.name)?;
                *v.first().ok_or_else(|| EngineError::TensorError {
                    name: t.name.clone(),
                    reason: "empty layer_output_scale.weight".into(),
                })?
            } else {
                1.0
            };

            layers.push(AssistantLayerWeights {
                attn_norm,
                attn_q,
                attn_q_norm,
                attn_output,
                post_attention_norm,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
                post_ffw_norm,
                layer_output_scale,
            });
        }

        let backing_bufs = backing.buffers();
        let cap = (backing_bufs.len() + extra_f32_bufs.len()).max(4);
        let residency = device.new_residency_set_or_null(cap, Some("loopy_assistant_residency"));
        residency.add_buffers(backing_bufs.iter().map(|b| b.as_ref()));
        residency.add_buffers(extra_f32_bufs.iter().map(|b| b.as_ref()));
        residency.commit_and_pin();
        device.attach_residency_set(&residency);

        Ok(Self {
            device,
            gguf,
            config,
            param_stats,
            backing,
            extra_f32_bufs,
            residency,
            token_embd,
            pre_projection,
            post_projection,
            output_norm,
            rope_freqs,
            layers,
        })
    }

    pub fn config(&self) -> &GemmaConfig {
        &self.config
    }

    pub fn gguf(&self) -> &Arc<GgufFile> {
        &self.gguf
    }

    pub fn param_stats(&self) -> &ParamStats {
        &self.param_stats
    }

    pub fn residency_set(&self) -> &ResidencySet {
        &self.residency
    }

    pub fn is_zero_copy_mmap(&self) -> bool {
        matches!(self.backing, WeightBacking::Mmap(_))
    }

    pub fn backing_buffer_count(&self) -> usize {
        self.backing.buffers().len() + self.extra_f32_bufs.len()
    }

    /// Computes live active weight bytes across `token_embd`, projections, and all layers.
    pub fn active_matrix_bytes(&self) -> usize {
        let mut total = self.token_embd.byte_size
            + self.pre_projection.byte_size
            + self.post_projection.byte_size;
        for l in &self.layers {
            total += l.attn_q.byte_size
                + l.attn_output.byte_size
                + l.ffn_gate.byte_size
                + l.ffn_up.byte_size
                + l.ffn_down.byte_size;
        }
        total
    }

    /// Repacks `Q8_0` assistant matrices to `Q4_0` in memory and updates `MTLResidencySet`.
    /// When `include_body` is true, repacks `token_embd`, `pre_projection`, `post_projection`,
    /// and all layer linear/MLP weights; otherwise repacks `token_embd` only.
    pub fn repack_q8_to_q4_0(&mut self, include_body: bool) -> Result<bool> {
        let mut changed = false;
        changed |= repack_weight_q8_to_q4_0(
            &self.device,
            &mut self.extra_f32_bufs,
            "asst_q4_token_embd",
            &mut self.token_embd,
        )?;
        if include_body {
            changed |= repack_weight_q8_to_q4_0(
                &self.device,
                &mut self.extra_f32_bufs,
                "asst_q4_pre_proj",
                &mut self.pre_projection,
            )?;
            changed |= repack_weight_q8_to_q4_0(
                &self.device,
                &mut self.extra_f32_bufs,
                "asst_q4_post_proj",
                &mut self.post_projection,
            )?;
            for (i, lw) in self.layers.iter_mut().enumerate() {
                changed |= repack_weight_q8_to_q4_0(
                    &self.device,
                    &mut self.extra_f32_bufs,
                    &format!("asst_q4_L{i}_wq"),
                    &mut lw.attn_q,
                )?;
                changed |= repack_weight_q8_to_q4_0(
                    &self.device,
                    &mut self.extra_f32_bufs,
                    &format!("asst_q4_L{i}_wo"),
                    &mut lw.attn_output,
                )?;
                changed |= repack_weight_q8_to_q4_0(
                    &self.device,
                    &mut self.extra_f32_bufs,
                    &format!("asst_q4_L{i}_gate"),
                    &mut lw.ffn_gate,
                )?;
                changed |= repack_weight_q8_to_q4_0(
                    &self.device,
                    &mut self.extra_f32_bufs,
                    &format!("asst_q4_L{i}_up"),
                    &mut lw.ffn_up,
                )?;
                changed |= repack_weight_q8_to_q4_0(
                    &self.device,
                    &mut self.extra_f32_bufs,
                    &format!("asst_q4_L{i}_down"),
                    &mut lw.ffn_down,
                )?;
            }
        }
        if !changed {
            return Ok(false);
        }

        if include_body {
            // Detach tiny 1D F32 norm slices from the full-file mmap buffer so MTLResidencySet
            // only pins ~244 MB of Q4_0 buffers rather than keeping all 461 MB of Q8_0 pinned.
            detach_small_view(&self.device, &mut self.extra_f32_bufs, "asst_out_norm", &mut self.output_norm)?;
            if let Some(rf) = &mut self.rope_freqs {
                detach_small_view(&self.device, &mut self.extra_f32_bufs, "asst_rope_freqs", rf)?;
            }
            for (i, lw) in self.layers.iter_mut().enumerate() {
                detach_small_view(&self.device, &mut self.extra_f32_bufs, &format!("asst_L{i}_an"), &mut lw.attn_norm)?;
                detach_small_view(&self.device, &mut self.extra_f32_bufs, &format!("asst_L{i}_aqn"), &mut lw.attn_q_norm)?;
                detach_small_view(&self.device, &mut self.extra_f32_bufs, &format!("asst_L{i}_pan"), &mut lw.post_attention_norm)?;
                detach_small_view(&self.device, &mut self.extra_f32_bufs, &format!("asst_L{i}_fn"), &mut lw.ffn_norm)?;
                detach_small_view(&self.device, &mut self.extra_f32_bufs, &format!("asst_L{i}_pfn"), &mut lw.post_ffw_norm)?;
            }
        }

        // Rebuild ResidencySet over only the live weight/norm buffers.
        let mut seen = HashSet::new();
        let mut live_bufs: Vec<Arc<MetalBuffer>> = Vec::new();
        let mut push_view = |v: &BufferView| {
            let ptr = Arc::as_ptr(&v.buffer) as usize;
            if seen.insert(ptr) {
                live_bufs.push(Arc::clone(&v.buffer));
            }
        };
        push_view(&self.token_embd.view);
        push_view(&self.pre_projection.view);
        push_view(&self.post_projection.view);
        push_view(&self.output_norm);
        if let Some(rf) = &self.rope_freqs {
            push_view(rf);
        }
        for lw in &self.layers {
            push_view(&lw.attn_norm);
            push_view(&lw.attn_q.view);
            push_view(&lw.attn_q_norm);
            push_view(&lw.attn_output.view);
            push_view(&lw.post_attention_norm);
            push_view(&lw.ffn_norm);
            push_view(&lw.ffn_gate.view);
            push_view(&lw.ffn_up.view);
            push_view(&lw.ffn_down.view);
            push_view(&lw.post_ffw_norm);
        }

        let new_res = self
            .device
            .new_residency_set_or_null(live_bufs.len().max(4), Some("loopy_assistant_residency"));
        new_res.add_buffers(live_bufs.iter().map(|b| b.as_ref()));
        new_res.commit_and_pin();
        self.residency.end_residency();
        self.device.detach_residency_set(&self.residency);
        self.device.attach_residency_set(&new_res);
        self.residency = new_res;
        Ok(true)
    }
}

#[inline]
fn repack_q8_0_block_to_q4_0(src34: &[u8], dst18: &mut [u8]) {
    let d8 = f16::from_le_bytes([src34[0], src34[1]]).to_f32();
    let qs = &src34[2..34];
    let mut amax = 0i32;
    let mut max_q = 0i32;
    for &b in qs {
        let q = (b as i8) as i32;
        let aq = q.abs();
        if aq > amax {
            amax = aq;
            max_q = q;
        }
    }
    if amax == 0 || d8 == 0.0 || !d8.is_finite() {
        dst18[0] = 0;
        dst18[1] = 0;
        dst18[2..18].fill(0x88);
        return;
    }
    let d4 = ((max_q as f32) * d8) / -8.0;
    let scale = -8.0 / (max_q as f32);
    if !d4.is_finite() {
        dst18[0] = 0;
        dst18[1] = 0;
        dst18[2..18].fill(0x88);
        return;
    }
    let d4_bytes = f16::from_f32(d4).to_le_bytes();
    dst18[0] = d4_bytes[0];
    dst18[1] = d4_bytes[1];
    for j in 0..16 {
        let x0 = (qs[j] as i8 as f32) * scale;
        let x1 = (qs[j + 16] as i8 as f32) * scale;
        let q0 = ((x0 + 8.5).floor() as i32).clamp(0, 15) as u8;
        let q1 = ((x1 + 8.5).floor() as i32).clamp(0, 15) as u8;
        dst18[2 + j] = q0 | (q1 << 4);
    }
}

fn repack_weight_q8_to_q4_0(
    device: &MetalDevice,
    extra_bufs: &mut Vec<Arc<MetalBuffer>>,
    label: &str,
    w: &mut QuantWeight,
) -> Result<bool> {
    if w.qtype != QuantType::Q8_0 || w.ne0 < 32 || !w.ne0.is_multiple_of(32) {
        return Ok(false);
    }
    let rows = w.ne1.max(1) * w.ne2.max(1);
    let blocks_per_row = w.ne0 / 32;
    let total_blocks = blocks_per_row * rows;
    let expected_q8 = total_blocks * 34;
    if w.byte_size != expected_q8 || total_blocks == 0 {
        return Ok(false);
    }

    let q4_bytes = total_blocks * 18;
    let dst_buf = device.alloc_shared(q4_bytes, Some(label))?;
    let src_slice = unsafe {
        std::slice::from_raw_parts(
            w.view.buffer.contents_ptr().add(w.view.offset),
            expected_q8,
        )
    };
    let dst_slice = unsafe { std::slice::from_raw_parts_mut(dst_buf.contents_ptr(), q4_bytes) };

    if total_blocks < 4096 {
        for (src_blk, dst_blk) in src_slice.as_chunks::<34>().0.iter().zip(dst_slice.as_chunks_mut::<18>().0.iter_mut()) {
            repack_q8_0_block_to_q4_0(src_blk, dst_blk);
        }
    } else {
        let n_workers = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .clamp(2, 8);
        let blk_per_worker = total_blocks.div_ceil(n_workers);
        std::thread::scope(|s| {
            let mut src_rem = src_slice;
            let mut dst_rem = dst_slice;
            while !src_rem.is_empty() {
                let take_blks = (src_rem.len() / 34).min(blk_per_worker);
                let (s_head, s_tail) = src_rem.split_at(take_blks * 34);
                let (d_head, d_tail) = dst_rem.split_at_mut(take_blks * 18);
                src_rem = s_tail;
                dst_rem = d_tail;
                s.spawn(move || {
                    for (src_blk, dst_blk) in
                        s_head.as_chunks::<34>().0.iter().zip(d_head.as_chunks_mut::<18>().0.iter_mut())
                    {
                        repack_q8_0_block_to_q4_0(src_blk, dst_blk);
                    }
                });
            }
        });
    }

    w.view = dst_buf.full_view();
    w.qtype = QuantType::Q4_0;
    w.byte_size = q4_bytes;
    extra_bufs.push(dst_buf);
    Ok(true)
}

fn detach_small_view(
    device: &MetalDevice,
    extra_bufs: &mut Vec<Arc<MetalBuffer>>,
    label: &str,
    view: &mut BufferView,
) -> Result<()> {
    if view.buffer.len() <= view.len.saturating_mul(4).max(64 * 1024) {
        return Ok(());
    }
    let src = unsafe { std::slice::from_raw_parts(view.buffer.contents_ptr().add(view.offset), view.len) };
    let buf = device.alloc_shared_init(src, Some(label))?;
    *view = buf.full_view();
    extra_bufs.push(buf);
    Ok(())
}

fn get_or_create_ones_head(
    device: &MetalDevice,
    max_hd: usize,
    cache: &mut Option<BufferView>,
    extra_bufs: &mut Vec<Arc<MetalBuffer>>,
) -> Result<BufferView> {
    if let Some(v) = cache {
        return Ok(v.clone());
    }
    let buf = device.alloc_shared_init(&vec![1.0f32; max_hd], Some("ones_head_norm"))?;
    let v = buf.full_view();
    extra_bufs.push(buf);
    *cache = Some(v.clone());
    Ok(v)
}

fn should_use_pack(gguf: &GgufFile, config: &GemmaConfig) -> bool {
    if config.has_ple() {
        return false;
    }
    for i in 0..config.n_layers {
        for suffix in [
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ] {
            if let Some(info) = gguf.tensor(&format!("blk.{i}.{suffix}")) {
                if info.ggml_type == GgmlType::Q6_K {
                    return false;
                }
            }
        }
        if config.is_moe() {
            if let Some(info) = gguf.tensor(&format!("blk.{i}.ffn_down_exps.weight")) {
                if info.ggml_type != GgmlType::Q4_0 {
                    return false;
                }
            }
            if let Some(info) = gguf.tensor(&format!("blk.{i}.ffn_gate_up_exps.weight")) {
                if info.ggml_type != GgmlType::Q4_0 {
                    return false;
                }
            } else if let Some(info) = gguf.tensor(&format!("blk.{i}.ffn_gate_exps.weight")) {
                if info.ggml_type != GgmlType::Q4_0 {
                    return false;
                }
            }
        }
    }
    gguf.tensor("blk.0.attn_q.weight")
        .is_some_and(|t| t.ggml_type == GgmlType::Q4_0)
        || gguf
            .tensor("blk.0.ffn_gate.weight")
            .is_some_and(|t| t.ggml_type == GgmlType::Q4_0)
        || ilv_pack_wanted(gguf, config)
}

/// Dense models whose MLP weights the Qwen4 quant kernels read from the 4-row interleaved pack
/// (`PackedLayout::Q4qIlv4`). With 1-byte loads of 98-byte blocks a lane's IQ3_XXS row reads ran
/// at 110 GB/s on the M6 VM (152 GB/s peak); the interleaved rows read at 139 GB/s.
/// `LOOPY_GEMMA4_ILV=0` keeps them raw.
fn ilv_pack_wanted(gguf: &GgufFile, config: &GemmaConfig) -> bool {
    if config.is_moe() || std::env::var("LOOPY_GEMMA4_ILV").is_ok_and(|v| v.trim() == "0") {
        return false;
    }
    gguf.tensor("blk.0.ffn_gate.weight")
        .is_some_and(|t| loopy_gguf::q4q_ilv4_words(t.ggml_type).is_some())
}

fn load_gguf_raw_slice_weight(
    device: &MetalDevice,
    gguf: &Arc<GgufFile>,
    extra_backings: &mut Vec<WeightBacking>,
    data_offset: usize,
    name: &str,
) -> Result<QuantWeight> {
    let info: &TensorInfo = gguf.require_tensor(name)?;
    let qtype = QuantType::try_from(info.ggml_type)?;
    let (backing, view) = WeightBacking::map_gguf_slice(
        device,
        gguf,
        info.abs_offset(data_offset),
        info.byte_size,
        &format!("gguf_slice_{name}"),
    )?;
    extra_backings.push(backing);
    Ok(QuantWeight {
        view,
        qtype,
        ne0: info.dims[0] as usize,
        ne1: info.dims[1] as usize,
        ne2: info.dims[2] as usize,
        byte_size: info.byte_size,
        packed_q4: None,
        q4q: Q4qRoute::of(qtype),
        ilv: false,
    })
}

fn load_pack_q6k_parts(
    pack_backing: &mut WeightBacking,
    pack: &LoopyPack,
    name: &str,
) -> Result<Option<PackedQ6KParts>> {
    let Some(entry) = pack.entry(name) else {
        return Ok(None);
    };
    if let PackedLayout::LoopyQ6_K {
        n_rows,
        n_cols,
        ql_offset,
        ql_bytes,
        qh_offset,
        qh_bytes,
        scales_offset,
        scales_bytes,
        d_offset,
        d_bytes,
        ..
    } = entry.layout
    {
        let ql = pack_backing.view_range(ql_offset, ql_bytes)?;
        let qh = pack_backing.view_range(qh_offset, qh_bytes)?;
        let scales = pack_backing.view_range(scales_offset, scales_bytes)?;
        let d = pack_backing.view_range(d_offset, d_bytes)?;
        return Ok(Some(PackedQ6KParts {
            ql,
            qh,
            scales,
            d,
            n_rows,
            n_cols,
            byte_size: ql_bytes + qh_bytes + scales_bytes + d_bytes,
        }));
    }
    Ok(None)
}

fn load_pack_moe_parts(
    pack_backing: &mut WeightBacking,
    pack: &LoopyPack,
    layer_idx: usize,
) -> Result<Option<(PackedMoeQ4_0Parts, usize, usize)>> {
    let Some(entry) = pack.moe_entry(layer_idx) else {
        return Ok(None);
    };
    if let PackedLayout::LoopyMoeQ4_0 {
        n_experts,
        hidden_size,
        moe_ff,
        base_offset,
        expert_slab_stride,
        gate_qs_off,
        up_qs_off,
        down_qs_off,
        gate_scales_off,
        up_scales_off,
        down_scales_off,
        gate_row_tiles,
        gate_n_blocks,
        down_row_tiles,
        down_n_blocks,
        ..
    } = entry.layout
    {
        let total_bytes = n_experts * expert_slab_stride;
        let slab = pack_backing.view_range(base_offset, total_bytes)?;
        let gu_bytes = n_experts * 2 * (gate_row_tiles * gate_n_blocks * 72);
        let down_bytes = n_experts * (down_row_tiles * down_n_blocks * 72);
        return Ok(Some((
            PackedMoeQ4_0Parts {
                slab,
                n_experts,
                hidden_size,
                moe_ff,
                expert_slab_stride,
                gate_qs_off,
                up_qs_off,
                down_qs_off,
                gate_scales_off,
                up_scales_off,
                down_scales_off,
                byte_size: total_bytes,
            },
            gu_bytes,
            down_bytes,
        )));
    }
    Ok(None)
}

fn load_pack_quant_weight(
    pack_backing: &mut WeightBacking,
    pack: &LoopyPack,
    gguf: &Arc<GgufFile>,
    device: &MetalDevice,
    extra_backings: &mut Vec<WeightBacking>,
    data_offset: usize,
    name: &str,
) -> Result<QuantWeight> {
    if let Some(entry) = pack.entry(name) {
        match entry.layout {
            PackedLayout::LoopyQ4_0 {
                n_rows,
                n_cols,
                qs_offset,
                qs_bytes,
                scales_offset,
                scales_bytes,
                ..
            } => {
                let qs = pack_backing.view_range(qs_offset, qs_bytes)?;
                let scales = pack_backing.view_range(scales_offset, scales_bytes)?;
                let byte_size = qs_bytes + scales_bytes;
                return Ok(QuantWeight {
                    view: qs.clone(),
                    qtype: QuantType::Q4_0,
                    ne0: n_cols,
                    ne1: n_rows,
                    ne2: 1,
                    byte_size,
                    packed_q4: Some(PackedQ4_0Parts {
                        qs,
                        scales,
                        n_rows,
                        n_cols,
                        byte_size,
                    }),
                    q4q: Q4qRoute::Never,
                    ilv: false,
                });
            }
            PackedLayout::RouterF16 {
                n_rows,
                n_cols,
                offset,
                byte_size,
            } => {
                let view = pack_backing.view_range(offset, byte_size)?;
                return Ok(QuantWeight {
                    view,
                    qtype: QuantType::F16,
                    ne0: n_cols,
                    ne1: n_rows,
                    ne2: 1,
                    byte_size,
                    packed_q4: None,
                    q4q: Q4qRoute::Never,
                    ilv: false,
                });
            }
            PackedLayout::Raw {
                ggml_type,
                dims,
                offset,
                byte_size,
                ..
            } => {
                let qtype = QuantType::try_from(ggml_type)?;
                let view = pack_backing.view_range(offset, byte_size)?;
                return Ok(QuantWeight {
                    view,
                    qtype,
                    ne0: dims[0] as usize,
                    ne1: dims[1] as usize,
                    ne2: dims[2] as usize,
                    byte_size,
                    packed_q4: None,
                    q4q: Q4qRoute::of(qtype),
                    ilv: false,
                });
            }
            PackedLayout::Q4qIlv4 {
                ggml_type,
                n_rows,
                n_cols,
                offset,
                byte_size,
                ..
            } => {
                let qtype = QuantType::try_from(ggml_type)?;
                let view = pack_backing.view_range(offset, byte_size)?;
                return Ok(QuantWeight {
                    view,
                    qtype,
                    ne0: n_cols,
                    ne1: n_rows,
                    ne2: 1,
                    byte_size,
                    packed_q4: None,
                    q4q: Q4qRoute::Always,
                    ilv: true,
                });
            }
            PackedLayout::LoopyQ6_K { .. }
            | PackedLayout::LoopyMoeQ4_0 { .. }
            | PackedLayout::Qwen4HcDownStream { .. }
            | PackedLayout::Qwen4HcUpColMajor { .. }
            | PackedLayout::Qwen4MoeGateUpPair { .. }
            | PackedLayout::Qwen4MoeDownPacked { .. }
            | PackedLayout::Inkling2Bf16Mat { .. }
            | PackedLayout::Inkling2MoeGateUpPair { .. }
            | PackedLayout::Inkling2MoeDownNvfp4 { .. }
            | PackedLayout::Inkling2MoeDownIq4Nl { .. } => {}
        }
    }
    load_gguf_raw_slice_weight(device, gguf, extra_backings, data_offset, name)
}

fn load_pack_f32_tensor(
    pack_backing: &mut WeightBacking,
    pack: &LoopyPack,
    gguf: &GgufFile,
    device: &MetalDevice,
    extra_f32_bufs: &mut Vec<Arc<MetalBuffer>>,
    name: &str,
) -> Result<BufferView> {
    if let Some(entry) = pack.entry(name) {
        if let PackedLayout::Raw {
            ggml_type: GgmlType::F32,
            offset,
            byte_size,
            ..
        } = entry.layout
        {
            return pack_backing.view_range(offset, byte_size);
        }
    }
    let vals = gguf.dequantize_tensor(name)?;
    let buf = device.alloc_shared_init(&vals, Some(name))?;
    let view = buf.full_view();
    extra_f32_bufs.push(buf);
    Ok(view)
}

fn load_quant_weight(
    backing: &mut WeightBacking,
    gguf: &GgufFile,
    data_offset: usize,
    name: &str,
) -> Result<QuantWeight> {
    let info: &TensorInfo = gguf.require_tensor(name)?;
    let qtype = QuantType::try_from(info.ggml_type)?;
    let view = backing.view_range(info.abs_offset(data_offset), info.byte_size)?;
    Ok(QuantWeight {
        view,
        qtype,
        ne0: info.dims[0] as usize,
        ne1: info.dims[1] as usize,
        ne2: info.dims[2] as usize,
        byte_size: info.byte_size,
        packed_q4: None,
        q4q: Q4qRoute::of(qtype),
        ilv: false,
    })
}

fn load_f32_tensor(
    backing: &mut WeightBacking,
    gguf: &GgufFile,
    device: &MetalDevice,
    extra_bufs: &mut Vec<Arc<MetalBuffer>>,
    data_offset: usize,
    name: &str,
) -> Result<BufferView> {
    let info = gguf.require_tensor(name)?;
    if info.ggml_type == GgmlType::F32 {
        backing.view_range(info.abs_offset(data_offset), info.byte_size)
    } else {
        let vals = gguf.dequantize_tensor(name)?;
        let buf = device.alloc_shared_init(&vals, Some(name))?;
        let view = buf.full_view();
        extra_bufs.push(buf);
        Ok(view)
    }
}

fn check_2d(name: &str, w: &QuantWeight, ne0: usize, ne1: usize) -> Result<()> {
    if w.ne0 != ne0 || w.ne1 != ne1 {
        return Err(EngineError::TensorError {
            name: name.to_string(),
            reason: format!("expected [{ne0}, {ne1}], got [{}, {}]", w.ne0, w.ne1),
        });
    }
    Ok(())
}

fn check_strict_2d(gguf: &GgufFile, name: &str, w: &QuantWeight, ne0: usize, ne1: usize) -> Result<()> {
    let info = gguf.require_tensor(name)?;
    if info.ndims != 2 {
        return Err(EngineError::TensorError {
            name: name.to_string(),
            reason: format!("expected 2D tensor, got {}D", info.ndims),
        });
    }
    check_2d(name, w, ne0, ne1)
}

fn check_ple_embed(
    gguf: &GgufFile,
    name: &str,
    w: &QuantWeight,
    ne0: usize,
    ne1: usize,
) -> Result<()> {
    check_strict_2d(gguf, name, w, ne0, ne1)?;
    // Matches the explicit branches of dequant_row_thread in quant.metal.
    let ok = matches!(
        w.qtype,
        QuantType::F32
            | QuantType::F16
            | QuantType::BF16
            | QuantType::Q4_0
            | QuantType::Q8_0
            | QuantType::Q2K
            | QuantType::Q3K
            | QuantType::Q4K
            | QuantType::Q6K
    );
    if !ok {
        return Err(EngineError::Unsupported(format!(
            "{name}: unsupported PLE embedding quant type {:?}",
            w.qtype
        )));
    }
    Ok(())
}

fn check_ple_linear(
    gguf: &GgufFile,
    name: &str,
    w: &QuantWeight,
    ne0: usize,
    ne1: usize,
) -> Result<()> {
    check_strict_2d(gguf, name, w, ne0, ne1)?;
    let ok = if w.q4q != Q4qRoute::Never {
        loopy_metal::qwen4_quant::Qwen4QuantKernels::supports(w.qtype)
    } else {
        matches!(
            w.qtype,
            QuantType::F32
                | QuantType::F16
                | QuantType::BF16
                | QuantType::Q4_0
                | QuantType::Q8_0
                | QuantType::Q2K
                | QuantType::Q3K
                | QuantType::Q4K
                | QuantType::Q6K
        )
    };
    if !ok {
        return Err(EngineError::Unsupported(format!(
            "{name}: unsupported PLE linear quant type {:?}",
            w.qtype
        )));
    }
    // Vectorized float/half/bf16 loads in quant.metal require 4-element-aligned row strides.
    if matches!(w.qtype, QuantType::F32 | QuantType::F16 | QuantType::BF16) && !ne0.is_multiple_of(4) {
        return Err(EngineError::Unsupported(format!(
            "{name}: {:?} PLE linear requires column count divisible by 4, got {ne0}",
            w.qtype
        )));
    }
    Ok(())
}
