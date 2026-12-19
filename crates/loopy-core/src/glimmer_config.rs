//! Muse Glimmer (`muse-glimmer`) model configuration.
//!
//! A dense pre/post-norm transformer: every layer has gated GQA attention (the gate is a
//! projection of the attention input, applied to the attention output before `attn_output`)
//! and a SwiGLU FFN. Sliding-window layers use RoPE, global layers use no position encoding.
//! The checkpoints are trained with quantization in the loop: 4-bit weights in groups of 256 and
//! per-token int8 activations in front of every linear layer (`GlimmerActQuant`).

use loopy_gguf::{GgufArray, GgufFile, GgufValue};
use serde::{Deserialize, Serialize};

use crate::config::ParamStats;
use crate::error::{CoreError, Result};

/// `ggml_rms_norm` epsilon of the post-attention and post-FFN norms. llama.cpp hard-codes it
/// (`post_norm_eps` in `src/models/muse-glimmer.cpp`); it is not a GGUF key.
pub const GLIMMER_POST_NORM_EPS: f32 = 1e-8;

/// Smallest activation scale, `2^-24` (the smallest positive f16).
pub const GLIMMER_ACT_SCALE_MIN: f32 = 5.960_464_5e-8;

/// Largest int16 activation code. `32639 = 0x7F7F`, so both bytes of a code fit in int8 when the
/// low byte is read as signed: `a = 256 * hi + lo` with `hi, lo` in `-128..=127`.
pub const GLIMMER_ACT16_MAX: i32 = 32639;

/// How the input of each linear layer is quantized.
///
/// `Int8` is the scheme the INT4 checkpoint was trained with (`qat_quantization_spec.json`,
/// "INT4w / INT8a"): one symmetric scale per token, `scale = f16(max(amax / 127, 2^-24))`,
/// `q = rtne(x / scale)` clamped to `-127..=127`. `Int16` uses the same rule with
/// `amax / 32639` and an f32 scale. `None` keeps the activations in floating point.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GlimmerActQuant {
    None,
    Int8,
    Int16,
}

impl GlimmerActQuant {
    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" | "off" | "float" | "f32" | "0" => Some(Self::None),
            "int8" | "a8" | "8" => Some(Self::Int8),
            "int16" | "a16" | "16" => Some(Self::Int16),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Int8 => "int8",
            Self::Int16 => "int16",
        }
    }

    /// `LOOPY_GLIMMER_ACT` (`int8`, `int16` or `none`), else `default`.
    pub fn from_env_or(default: Self) -> Self {
        std::env::var("LOOPY_GLIMMER_ACT")
            .ok()
            .and_then(|v| Self::from_name(&v))
            .unwrap_or(default)
    }
}

/// Per-token int8 activation codes and their scale. Returns the scale as f32 (an exact f16).
pub fn glimmer_quantize_act_i8(x: &[f32], q: &mut [i8]) -> f32 {
    debug_assert_eq!(x.len(), q.len());
    let mut amax = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let raw = (amax / 127.0).max(GLIMMER_ACT_SCALE_MIN);
    let h = half::f16::from_f32(raw);
    let scale = if h.is_finite() { h.to_f32() } else { half::f16::MAX.to_f32() };
    for (o, &v) in q.iter_mut().zip(x) {
        *o = (v / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
    }
    scale
}

/// Per-token int16 activation codes in `-32639..=32639` and their f32 scale.
pub fn glimmer_quantize_act_i16(x: &[f32], q: &mut [i16]) -> f32 {
    debug_assert_eq!(x.len(), q.len());
    let mut amax = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let lim = GLIMMER_ACT16_MAX as f32;
    let scale = (amax / lim).max(GLIMMER_ACT_SCALE_MIN);
    for (o, &v) in q.iter_mut().zip(x) {
        *o = (v / scale).round_ties_even().clamp(-lim, lim) as i16;
    }
    scale
}

/// Replaces `x` by its quantized-then-dequantized value (`code * scale`).
pub fn glimmer_fake_quant(x: &mut [f32], mode: GlimmerActQuant) {
    match mode {
        GlimmerActQuant::None => {}
        GlimmerActQuant::Int8 => {
            let mut q = vec![0i8; x.len()];
            let s = glimmer_quantize_act_i8(x, &mut q);
            for (v, &c) in x.iter_mut().zip(&q) {
                *v = c as f32 * s;
            }
        }
        GlimmerActQuant::Int16 => {
            let mut q = vec![0i16; x.len()];
            let s = glimmer_quantize_act_i16(x, &mut q);
            for (v, &c) in x.iter_mut().zip(&q) {
                *v = c as f32 * s;
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlimmerConfig {
    pub arch: String,
    pub model_name: Option<String>,
    pub n_layers: usize,
    pub context_length: usize,
    pub vocab_size: usize,
    pub hidden_size: usize,
    /// SwiGLU width (`feed_forward_length`).
    pub ff_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// Epsilon of the embedding, pre-attention, pre-FFN, QK and final norms.
    pub rms_norm_eps: f32,
    /// Epsilon of the post-attention and post-FFN norms.
    pub post_norm_eps: f32,
    pub sliding_window: usize,
    /// Per layer, `true` = sliding window with RoPE, `false` = global attention without
    /// position encoding.
    pub layer_is_swa: Vec<bool>,
    /// RoPE base of the sliding-window layers.
    pub rope_theta: f32,
    /// Rotated dimensions per head (`rope.dimension_count`, the head dim when absent).
    pub rope_dim: usize,
    /// `0.0` means no soft cap.
    pub final_logit_softcap: f32,
    /// Multiplies the LM head output before the soft cap (`logit_scale`).
    pub logit_scale: f32,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub eot_token_id: Option<u32>,
    pub add_bos: bool,
}

impl GlimmerConfig {
    pub const ARCH: &'static str = "muse-glimmer";

    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let arch = gguf
            .get_str("general.architecture")
            .ok_or_else(|| {
                CoreError::InvalidConfig("missing 'general.architecture' metadata".into())
            })?
            .to_string();
        if arch != Self::ARCH {
            return Err(CoreError::UnsupportedArchitecture(arch));
        }
        let p = arch.as_str();

        let n_layers = req_usize(gguf, p, "block_count")?;
        let hidden_size = req_usize(gguf, p, "embedding_length")?;
        let ff_dim = req_usize(gguf, p, "feed_forward_length")?;
        let n_heads = req_usize(gguf, p, "attention.head_count")?;
        let n_kv_heads = opt_usize(gguf, p, "attention.head_count_kv").unwrap_or(n_heads);
        let head_dim = match opt_usize(gguf, p, "attention.key_length") {
            Some(v) => v,
            None => hidden_size / n_heads.max(1),
        };
        if let Some(v) = opt_usize(gguf, p, "attention.value_length") {
            if v != head_dim {
                return Err(CoreError::InvalidConfig(format!(
                    "muse-glimmer needs key_length == value_length, got {head_dim} and {v}"
                )));
            }
        }
        let context_length = req_usize(gguf, p, "context_length")?;
        let vocab_size = match opt_usize(gguf, p, "vocab_size") {
            Some(v) => v,
            None => {
                let info = gguf.require_tensor("token_embd.weight")?;
                info.dims[1] as usize
            }
        };
        let rms_norm_eps = req_f32(gguf, p, "attention.layer_norm_rms_epsilon")?;
        let sliding_window = req_usize(gguf, p, "attention.sliding_window")?;
        let pattern_key = format!("{p}.attention.sliding_window_pattern");
        let layer_is_swa = match gguf.get_metadata(&pattern_key) {
            Some(v) => bool_vec(v).ok_or_else(|| {
                CoreError::InvalidConfig(format!("invalid bool array '{pattern_key}'"))
            })?,
            // llama.cpp's default for this architecture: every fourth layer is global.
            None => (0..n_layers).map(|il| il % 4 != 3).collect(),
        };
        let rope_base = opt_f32(gguf, p, "rope.freq_base").unwrap_or(10_000.0);
        let rope_theta = opt_f32(gguf, p, "rope.freq_base_swa").unwrap_or(rope_base);
        let rope_dim = opt_usize(gguf, p, "rope.dimension_count").unwrap_or(head_dim);
        let final_logit_softcap = opt_f32(gguf, p, "final_logit_softcapping").unwrap_or(0.0);
        let logit_scale = req_f32(gguf, p, "logit_scale")?;

        let cfg = Self {
            arch,
            model_name: gguf.get_str("general.name").map(str::to_string),
            n_layers,
            context_length,
            vocab_size,
            hidden_size,
            ff_dim,
            n_heads,
            n_kv_heads,
            head_dim,
            rms_norm_eps,
            post_norm_eps: GLIMMER_POST_NORM_EPS,
            sliding_window,
            layer_is_swa,
            rope_theta,
            rope_dim,
            final_logit_softcap,
            logit_scale,
            bos_token_id: gguf.get_u32("tokenizer.ggml.bos_token_id"),
            eos_token_id: gguf.get_u32("tokenizer.ggml.eos_token_id"),
            eot_token_id: gguf.get_u32("tokenizer.ggml.eot_token_id"),
            add_bos: gguf.get_bool("tokenizer.ggml.add_bos_token").unwrap_or(false),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        let bad = |msg: String| Err(CoreError::InvalidConfig(msg));
        if self.n_layers == 0 || self.hidden_size == 0 || self.head_dim == 0 || self.ff_dim == 0 {
            return bad("muse-glimmer: zero layer count, hidden size, head dim or FFN width".into());
        }
        if self.vocab_size == 0 {
            return bad("muse-glimmer: zero vocabulary".into());
        }
        if self.n_kv_heads == 0 || !self.n_heads.is_multiple_of(self.n_kv_heads) {
            return bad(format!(
                "muse-glimmer: head_count {} must be a multiple of head_count_kv {}",
                self.n_heads, self.n_kv_heads
            ));
        }
        if self.layer_is_swa.len() < self.n_layers {
            return bad(format!(
                "muse-glimmer: sliding_window_pattern has {} entries for {} layers",
                self.layer_is_swa.len(),
                self.n_layers
            ));
        }
        if self.sliding_window == 0 {
            return bad("muse-glimmer: zero sliding window".into());
        }
        if self.rope_dim == 0 || self.rope_dim > self.head_dim || !self.rope_dim.is_multiple_of(2) {
            return bad(format!(
                "muse-glimmer: rope dimension count {} must be even and at most the head dim {}",
                self.rope_dim, self.head_dim
            ));
        }
        for v in [self.rms_norm_eps, self.post_norm_eps, self.rope_theta, self.logit_scale] {
            if !v.is_finite() || v <= 0.0 {
                return bad("muse-glimmer: eps, rope base and logit scale must be finite and positive".into());
            }
        }
        if !self.final_logit_softcap.is_finite() || self.final_logit_softcap < 0.0 {
            return bad("muse-glimmer: invalid final_logit_softcapping".into());
        }
        Ok(())
    }

    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    /// Q heads per KV head.
    pub fn gqa_group(&self) -> usize {
        self.n_heads / self.n_kv_heads
    }

    pub fn n_swa_layers(&self) -> usize {
        self.layer_is_swa[..self.n_layers].iter().filter(|&&b| b).count()
    }

    /// First visible key position for a query at `pos` on layer `il`. llama.cpp masks a key at
    /// distance `>= sliding_window` on sliding layers (`LLAMA_SWA_TYPE_STANDARD`).
    pub fn first_visible(&self, il: usize, pos: usize) -> usize {
        if self.layer_is_swa[il] {
            (pos + 1).saturating_sub(self.sliding_window)
        } else {
            0
        }
    }

    /// Parameter and byte counts. "Active" is what one decoded token reads: every layer tensor,
    /// one embedding row and the whole LM head.
    pub fn estimate_params(&self, gguf: &GgufFile) -> ParamStats {
        let mut total_params = 0u64;
        let mut active_params = 0u64;
        let mut active_bytes = 0u64;
        for t in gguf.tensors() {
            let n = t.n_elements() as u64;
            let bytes = gguf.tensor_data(t).len() as u64;
            total_params += n;
            if t.name == "token_embd.weight" {
                let rows = self.vocab_size.max(1) as u64;
                active_params += n / rows;
                active_bytes += bytes / rows;
            } else {
                active_params += n;
                active_bytes += bytes;
            }
        }
        ParamStats {
            total_params,
            active_params,
            total_tensor_bytes: gguf.total_tensor_bytes(),
            active_bytes_per_token: active_bytes as usize,
        }
    }
}

fn bool_vec(v: &GgufValue) -> Option<Vec<bool>> {
    if let Some(b) = v.as_bool_vec() {
        return Some(b);
    }
    match v.as_array()? {
        GgufArray::U8(a) => Some(a.iter().map(|&x| x != 0).collect()),
        GgufArray::I8(a) => Some(a.iter().map(|&x| x != 0).collect()),
        GgufArray::U32(a) => Some(a.iter().map(|&x| x != 0).collect()),
        GgufArray::I32(a) => Some(a.iter().map(|&x| x != 0).collect()),
        _ => None,
    }
}

fn req_usize(gguf: &GgufFile, prefix: &str, suffix: &str) -> Result<usize> {
    let key = format!("{prefix}.{suffix}");
    gguf.get_metadata(&key)
        .and_then(GgufValue::as_usize)
        .ok_or_else(|| CoreError::InvalidConfig(format!("missing or invalid integer key '{key}'")))
}

fn opt_usize(gguf: &GgufFile, prefix: &str, suffix: &str) -> Option<usize> {
    gguf.get_metadata(&format!("{prefix}.{suffix}"))
        .and_then(GgufValue::as_usize)
}

fn req_f32(gguf: &GgufFile, prefix: &str, suffix: &str) -> Result<f32> {
    let key = format!("{prefix}.{suffix}");
    gguf.get_f32(&key)
        .ok_or_else(|| CoreError::InvalidConfig(format!("missing or invalid float key '{key}'")))
}

fn opt_f32(gguf: &GgufFile, prefix: &str, suffix: &str) -> Option<f32> {
    gguf.get_f32(&format!("{prefix}.{suffix}"))
}
