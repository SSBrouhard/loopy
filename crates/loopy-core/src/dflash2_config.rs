//! DFlash-2 drafter configuration (`general.architecture = "dflash"` with a selector).
//!
//! A DFlash-2 drafter is a small non-causal transformer that fills a block of
//! `[anchor, <mask> * (block_size - 1)]` in one pass. It reads the target through features
//! (the residual stream entering `target_layers`), fused by `fc` and injected as K/V at the
//! context positions. Each layer wraps attention and FFN in a short dynamic convolution over
//! the block, and a low-rank selector picks one token per slot from the top-k candidates by
//! walking pairwise transition scores.

use loopy_gguf::{GgufFile, GgufValue};
use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DFlash2Config {
    pub model_name: Option<String>,
    pub n_layers: usize,
    pub hidden_size: usize,
    pub ff_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub rope_dim: usize,
    /// Block tokens per draft pass, anchor included. A pass yields at most `block_size - 1`
    /// tokens.
    pub block_size: usize,
    pub conv_kernel: usize,
    /// Channels that share one dynamic convolution coefficient.
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    /// Target layers whose input feeds `fc`, in `fc` input order. An entry equal to the target's
    /// layer count means the stream after its last layer.
    pub target_layers: Vec<usize>,
    /// `0` means every layer sees the whole context.
    pub sliding_window: usize,
    pub layer_is_swa: Vec<bool>,
    /// `0.0` means none. Applied to the block logits before the selector.
    pub logit_scale: f32,
    /// `0.0` means none.
    pub final_logit_softcap: f32,
    /// Soft cap the selector scores instead of the block logits.
    pub softcap_after_correction: bool,
    pub mask_token_id: u32,
}

impl DFlash2Config {
    pub const ARCH: &'static str = "dflash";

    /// `true` if `gguf` is a DFlash-2 drafter (a `dflash` model with selector tensors).
    pub fn matches(gguf: &GgufFile) -> bool {
        gguf.get_str("general.architecture") == Some(Self::ARCH)
            && gguf.tensor("selector_hidden.weight").is_some()
    }

    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let arch = gguf.get_str("general.architecture").unwrap_or("");
        if arch != Self::ARCH {
            return Err(CoreError::UnsupportedArchitecture(arch.to_string()));
        }
        if gguf.tensor("selector_hidden.weight").is_none() {
            return Err(CoreError::InvalidConfig(
                "dflash: not a DFlash-2 drafter (no selector_hidden.weight)".into(),
            ));
        }
        let p = Self::ARCH;
        let u = |s: &str| -> Result<usize> {
            let key = format!("{p}.{s}");
            gguf.get_metadata(&key)
                .and_then(GgufValue::as_u64)
                .map(|v| v as usize)
                .ok_or_else(|| CoreError::InvalidConfig(format!("missing metadata key '{key}'")))
        };
        let ou = |s: &str| {
            gguf.get_metadata(&format!("{p}.{s}"))
                .and_then(GgufValue::as_u64)
                .map(|v| v as usize)
        };
        let f = |s: &str| -> Result<f32> {
            let key = format!("{p}.{s}");
            gguf.get_f32(&key)
                .ok_or_else(|| CoreError::InvalidConfig(format!("missing metadata key '{key}'")))
        };
        let of = |s: &str| gguf.get_f32(&format!("{p}.{s}"));

        if gguf.get_bool(&format!("{p}.attention.causal")).unwrap_or(false) {
            return Err(CoreError::InvalidConfig(
                "dflash: causal block attention is not supported".into(),
            ));
        }
        let n_layers = u("block_count")?;
        let n_heads = u("attention.head_count")?;
        let hidden_size = u("embedding_length")?;
        let head_dim = match ou("attention.key_length") {
            Some(v) => v,
            None => hidden_size / n_heads.max(1),
        };
        let target_layers = gguf
            .get_metadata(&format!("{p}.target_layers"))
            .and_then(GgufValue::as_usize_vec)
            .ok_or_else(|| {
                CoreError::InvalidConfig(
                    "dflash.target_layers must be a non-negative int array".into(),
                )
            })?;
        let sliding_window = ou("attention.sliding_window").unwrap_or(0);
        let layer_is_swa = match gguf.get_metadata(&format!("{p}.attention.sliding_window_pattern")) {
            Some(v) if sliding_window > 0 => v.as_bool_vec().ok_or_else(|| {
                CoreError::InvalidConfig("dflash.attention.sliding_window_pattern must be a bool array".into())
            })?,
            _ => vec![sliding_window > 0; n_layers],
        };
        let mask_token_id = gguf.get_u32("tokenizer.ggml.mask_token_id").ok_or_else(|| {
            CoreError::InvalidConfig("missing metadata key 'tokenizer.ggml.mask_token_id'".into())
        })?;

        let cfg = Self {
            model_name: gguf.get_str("general.name").map(str::to_string),
            n_layers,
            hidden_size,
            ff_dim: u("feed_forward_length")?,
            n_heads,
            n_kv_heads: ou("attention.head_count_kv").unwrap_or(n_heads),
            head_dim,
            rms_norm_eps: f("attention.layer_norm_rms_epsilon")?,
            rope_theta: of("rope.freq_base").unwrap_or(10_000.0),
            rope_dim: ou("rope.dimension_count").unwrap_or(head_dim),
            block_size: u("block_size")?,
            conv_kernel: u("conv_kernel_size")?,
            conv_group_size: u("conv_group_size")?,
            selector_rank: u("selector_rank")?,
            selector_top_k: u("selector_top_k")?,
            target_layers,
            sliding_window,
            layer_is_swa,
            logit_scale: of("logit_scale").unwrap_or(0.0),
            final_logit_softcap: of("final_logit_softcapping").unwrap_or(0.0),
            softcap_after_correction: gguf
                .get_bool(&format!("{p}.selector_softcap_after_correction"))
                .unwrap_or(false),
            mask_token_id,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        let bad = |msg: String| Err(CoreError::InvalidConfig(msg));
        if self.n_layers == 0 || self.hidden_size == 0 || self.ff_dim == 0 || self.head_dim == 0 {
            return bad("dflash: zero layer count, hidden size, FFN width or head dim".into());
        }
        if self.n_kv_heads == 0 || !self.n_heads.is_multiple_of(self.n_kv_heads) {
            return bad(format!(
                "dflash: head_count {} must be a multiple of head_count_kv {}",
                self.n_heads, self.n_kv_heads
            ));
        }
        if self.block_size < 2 {
            return bad(format!("dflash: block_size {} must be at least 2", self.block_size));
        }
        if self.conv_kernel == 0
            || self.conv_group_size == 0
            || !self.hidden_size.is_multiple_of(self.conv_group_size)
        {
            return bad(format!(
                "dflash: hidden size {} must be divisible by conv_group_size {} (kernel {})",
                self.hidden_size, self.conv_group_size, self.conv_kernel
            ));
        }
        if self.selector_rank == 0 || self.selector_top_k == 0 {
            return bad("dflash: zero selector rank or top-k".into());
        }
        if self.target_layers.is_empty() {
            return bad("dflash: target_layers is empty".into());
        }
        if self.rope_dim == 0 || self.rope_dim > self.head_dim || !self.rope_dim.is_multiple_of(2) {
            return bad(format!(
                "dflash: rope dimension count {} must be even and at most the head dim {}",
                self.rope_dim, self.head_dim
            ));
        }
        if self.layer_is_swa.len() < self.n_layers {
            return bad(format!(
                "dflash: sliding_window_pattern has {} entries for {} layers",
                self.layer_is_swa.len(),
                self.n_layers
            ));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 || self.rope_theta <= 0.0 {
            return bad("dflash: eps and rope base must be positive".into());
        }
        Ok(())
    }

    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    pub fn gqa_group(&self) -> usize {
        self.n_heads / self.n_kv_heads
    }

    /// Longest draft of one pass.
    pub fn max_draft(&self) -> usize {
        self.block_size - 1
    }

    /// Width of the `fc` input: one target hidden state per tap.
    pub fn fc_in(&self) -> usize {
        self.target_layers.len() * self.hidden_size
    }

    pub fn conv_groups(&self) -> usize {
        self.hidden_size / self.conv_group_size
    }

    /// Rows of a conv projection: `[side, tap, group]` with the group varying fastest.
    pub fn conv_proj_dim(&self) -> usize {
        2 * self.conv_kernel * self.conv_groups()
    }

    /// First context position a query at `pos` sees on layer `il`.
    pub fn first_visible(&self, il: usize, pos: usize) -> usize {
        if self.sliding_window > 0 && self.layer_is_swa[il] {
            (pos + 1).saturating_sub(self.sliding_window)
        } else {
            0
        }
    }
}
