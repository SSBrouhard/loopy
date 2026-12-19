use loopy_gguf::{dequantize_row, GgufArray, GgufFile, GgufValue};
use serde::{Deserialize, Serialize};

use crate::config::{ParamStats, SamplingDefaults};
use crate::error::{CoreError, Result};

/// High-level model architecture family detected from GGUF `general.architecture`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelArch {
    Gemma4,
    Qwen4,
    Inkling2,
    Glimmer,
}

impl ModelArch {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Gemma4 => "Gemma4",
            Self::Qwen4 => "Qwen4",
            Self::Inkling2 => "Inkling2",
            Self::Glimmer => "Glimmer",
        }
    }
}

/// Detect the model architecture from `general.architecture`.
pub fn detect_architecture(gguf: &GgufFile) -> Result<ModelArch> {
    let arch = gguf.get_str("general.architecture").ok_or_else(|| {
        CoreError::InvalidConfig("missing 'general.architecture' metadata".into())
    })?;
    match arch {
        "qwen4exp" => Ok(ModelArch::Qwen4),
        "inkling2" | "inkling2_loop" => Ok(ModelArch::Inkling2),
        "muse-glimmer" => Ok(ModelArch::Glimmer),
        "gemma3" | "gemma4" | "gemma4-assistant" => Ok(ModelArch::Gemma4),
        other => Err(CoreError::UnsupportedArchitecture(other.to_string())),
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen4LayerConfig {
    pub layer_idx: usize,
    /// `true` = Gated DeltaNet (GDN), `false` = QSA full attention.
    pub is_recurrent: bool,
    /// `true` if PLE fusion runs at the start of this layer (layer 1 in Qwen4-35B-A3B).
    pub has_ple: bool,
    /// QSA Lightning Indexer block compression ratio (`kpool`, e.g. 4 on QSA layers, 0 on GDN layers).
    pub compress_ratio: usize,
    /// `true` if this layer is a built-in MTP layer (`layer_idx >= n_trunk_layers`).
    pub is_mtp: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Qwen4Config {
    pub arch: String,
    pub model_name: Option<String>,
    /// Total layers in GGUF (`n_trunk_layers + nextn_predict_layers`).
    pub block_count: usize,
    /// Built-in MTP layer count (`qwen4exp.nextn_predict_layers`, default 0).
    pub nextn_predict_layers: usize,
    /// Number of trunk layers (`block_count - nextn_predict_layers`).
    pub n_trunk_layers: usize,
    pub context_length: usize,
    pub vocab_size: usize,
    pub hidden_size: usize,
    /// Parallel hyper-connection residual stream count (`hc`, default 4).
    pub hc_count: usize,
    /// Hyper-connection gate bottleneck rank (`hc_lr`, default 256).
    pub hc_low_rank: usize,
    /// QSA attention query head count.
    pub n_heads: usize,
    /// QSA attention KV head count.
    pub n_kv_heads: usize,
    /// QSA attention per-head K dimension.
    pub head_dim: usize,
    /// QSA attention per-head V dimension (must equal `head_dim`).
    pub value_dim: usize,
    pub rms_norm_eps: f32,
    pub full_attention_interval: usize,
    /// Partial RoPE / IMRoPE dimension count (first `rope_dim` dims rotated).
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub rope_dimension_sections: [i32; 4],
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub expert_ff: usize,
    pub shared_expert_ff: usize,
    /// GDN causal depthwise conv kernel width (`d_conv`, default 4).
    pub ssm_conv_kernel: usize,
    /// GDN per-head key/value dimension (`head_k_dim = head_v_dim`, default 128).
    pub ssm_state_size: usize,
    /// GDN key/query head count (`H_k`, default 16).
    pub ssm_group_count: usize,
    /// GDN value/state head count (`H_v`, default 32).
    pub ssm_time_step_rank: usize,
    /// GDN inner value projection width (`head_v_dim * H_v`, default 4096).
    pub ssm_inner_size: usize,
    /// QSA Lightning Indexer query head count (default 4).
    pub indexer_n_heads: usize,
    /// QSA Lightning Indexer head dim (default 128).
    pub indexer_head_dim: usize,
    /// QSA Lightning Indexer sparse token budget (default 2048).
    pub indexer_top_k: usize,
    /// Per-layer QSA compression ratio (`kpool`, 4 on QSA layers, 0 on GDN layers).
    pub compress_ratios: Vec<usize>,
    /// 0-indexed layer IDs where PLE fusion runs (e.g. `[1]`).
    pub ple_layers: Vec<usize>,
    /// Max n-gram length (default 3 -> 2-grams and 3-grams; also PLE conv dilation).
    pub ple_ngram_size: usize,
    /// Number of PLE hash heads per n-gram order (default 8 -> 16 total heads).
    pub ple_heads_per_ngram: usize,
    /// PLE dilated causal conv kernel size (default 4).
    pub ple_conv_kernel: usize,
    /// Per-head PLE embedding width (`embedding_length_per_layer_input`, default 128).
    pub ple_head_dim: usize,
    /// Token ID that resets the PLE n-gram context window (e.g. `<|endoftext|>` = 248044).
    pub ple_eos_token_id: u32,
    /// Optional stand-in token ID for image embedding slots.
    pub ple_image_token_id: u32,
    pub ple_layer_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u64>,
    pub ple_head_vocab_sizes: Vec<u64>,
    pub default_sampling: SamplingDefaults,
    /// Layer configs for all `block_count` layers (`0..n_trunk_layers` trunk, rest MTP).
    pub layers: Vec<Qwen4LayerConfig>,
}

impl Qwen4Config {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let arch = gguf
            .get_str("general.architecture")
            .ok_or_else(|| {
                CoreError::InvalidConfig("missing 'general.architecture' metadata".into())
            })?
            .to_string();

        if arch != "qwen4exp" {
            return Err(CoreError::UnsupportedArchitecture(arch));
        }
        let prefix = "qwen4exp";

        let model_name = gguf.get_str("general.name").map(str::to_string);
        let block_count = arch_usize(gguf, prefix, "block_count")?;
        if block_count == 0 {
            return Err(CoreError::InvalidConfig("block_count cannot be 0".into()));
        }
        let nextn_predict_layers =
            arch_opt_usize(gguf, prefix, "nextn_predict_layers").unwrap_or(0);
        if nextn_predict_layers >= block_count {
            return Err(CoreError::InvalidConfig(format!(
                "nextn_predict_layers ({nextn_predict_layers}) must be < block_count ({block_count})"
            )));
        }
        let n_trunk_layers = block_count - nextn_predict_layers;

        let context_length =
            arch_opt_usize(gguf, prefix, "context_length").unwrap_or(1_048_576);
        let hidden_size = arch_usize(gguf, prefix, "embedding_length")?;
        if hidden_size == 0 {
            return Err(CoreError::InvalidConfig(
                "embedding_length cannot be 0".into(),
            ));
        }

        let vocab_size = gguf
            .tensor("token_embd.weight")
            .map(|t| t.dims[1] as usize)
            .or_else(|| {
                gguf.get_metadata("tokenizer.ggml.tokens")
                    .and_then(GgufValue::as_str_slice)
                    .map(|v| v.len())
            })
            .ok_or_else(|| CoreError::InvalidConfig("cannot determine vocab_size".into()))?;

        let hc_count = arch_opt_usize(gguf, prefix, "hyper_connection.count").unwrap_or(4);
        let hc_low_rank = arch_opt_usize(gguf, prefix, "hyper_connection.low_rank").unwrap_or(256);
        if hc_count == 0 || hc_low_rank == 0 {
            return Err(CoreError::InvalidConfig(
                "hyper_connection count and low_rank must be > 0".into(),
            ));
        }

        let n_heads = arch_usize(gguf, prefix, "attention.head_count")?;
        let n_kv_heads = match gguf.get_metadata(&format!("{prefix}.attention.head_count_kv")) {
            Some(v) => {
                if let Some(scalar) = v.as_usize() {
                    scalar
                } else if let Some(arr) = v.as_usize_vec() {
                    arr.into_iter().find(|&x| x > 0).ok_or_else(|| {
                        CoreError::InvalidConfig("head_count_kv array has no positive entry".into())
                    })?
                } else {
                    return Err(CoreError::InvalidConfig(
                        "invalid qwen4exp.attention.head_count_kv type".into(),
                    ));
                }
            }
            None => n_heads,
        };
        if n_heads == 0 || n_kv_heads == 0 || n_heads % n_kv_heads != 0 {
            return Err(CoreError::InvalidConfig(format!(
                "invalid head counts: n_heads={n_heads}, n_kv_heads={n_kv_heads}"
            )));
        }

        let default_hd = hidden_size / n_heads;
        let head_dim = arch_opt_usize(gguf, prefix, "attention.key_length").unwrap_or(default_hd);
        let value_dim = arch_opt_usize(gguf, prefix, "attention.value_length").unwrap_or(head_dim);
        if head_dim == 0 || value_dim != head_dim {
            return Err(CoreError::InvalidConfig(format!(
                "invalid attention key/value length: key_length={head_dim}, value_length={value_dim}"
            )));
        }

        let rms_norm_eps =
            arch_opt_f32(gguf, prefix, "attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let full_attention_interval =
            arch_opt_usize(gguf, prefix, "full_attention_interval").unwrap_or(4);
        if full_attention_interval == 0 {
            return Err(CoreError::InvalidConfig(
                "full_attention_interval cannot be 0".into(),
            ));
        }

        let rope_dim = arch_opt_usize(gguf, prefix, "rope.dimension_count").unwrap_or(head_dim);
        if rope_dim > head_dim || !rope_dim.is_multiple_of(2) {
            return Err(CoreError::InvalidConfig(format!(
                "invalid rope.dimension_count={rope_dim} for head_dim={head_dim}"
            )));
        }
        let rope_theta = arch_opt_f32(gguf, prefix, "rope.freq_base").unwrap_or(10_000_000.0);
        let rope_dimension_sections = match gguf
            .get_metadata(&format!("{prefix}.rope.dimension_sections"))
            .and_then(GgufValue::as_i32_vec)
        {
            Some(v) if v.len() >= 4 => [v[0], v[1], v[2], v[3]],
            Some(v) => {
                let mut arr = [0i32; 4];
                for (dst, src) in arr.iter_mut().zip(v.iter()) {
                    *dst = *src;
                }
                arr
            }
            None => [11, 11, 10, 0],
        };

        let n_experts = arch_opt_usize(gguf, prefix, "expert_count").unwrap_or(0);
        let n_experts_used = arch_opt_usize(gguf, prefix, "expert_used_count").unwrap_or(0);
        if n_experts == 0 || n_experts_used == 0 || n_experts_used > n_experts {
            return Err(CoreError::InvalidConfig(format!(
                "invalid MoE expert counts: expert_count={n_experts}, expert_used_count={n_experts_used}"
            )));
        }
        let expert_ff = arch_usize(gguf, prefix, "expert_feed_forward_length")?;
        let shared_expert_ff =
            arch_opt_usize(gguf, prefix, "expert_shared_feed_forward_length").unwrap_or(expert_ff);

        let ssm_conv_kernel = arch_opt_usize(gguf, prefix, "ssm.conv_kernel").unwrap_or(4);
        let ssm_state_size = arch_opt_usize(gguf, prefix, "ssm.state_size").unwrap_or(128);
        let ssm_group_count = arch_opt_usize(gguf, prefix, "ssm.group_count").unwrap_or(16);
        let ssm_time_step_rank = arch_opt_usize(gguf, prefix, "ssm.time_step_rank").unwrap_or(32);
        let ssm_inner_size = arch_opt_usize(gguf, prefix, "ssm.inner_size")
            .unwrap_or(ssm_state_size * ssm_time_step_rank);
        if ssm_conv_kernel == 0
            || ssm_state_size == 0
            || ssm_group_count == 0
            || ssm_time_step_rank == 0
            || ssm_inner_size != ssm_state_size * ssm_time_step_rank
        {
            return Err(CoreError::InvalidConfig(format!(
                "invalid SSM dims: conv_kernel={ssm_conv_kernel}, state_size={ssm_state_size}, \
                 group_count={ssm_group_count}, time_step_rank={ssm_time_step_rank}, inner_size={ssm_inner_size}"
            )));
        }

        let indexer_n_heads = arch_opt_usize(gguf, prefix, "attention.indexer.head_count").unwrap_or(4);
        let indexer_head_dim =
            arch_opt_usize(gguf, prefix, "attention.indexer.key_length").unwrap_or(128);
        let indexer_top_k = arch_opt_usize(gguf, prefix, "attention.indexer.top_k").unwrap_or(2048);
        if indexer_n_heads == 0 || indexer_head_dim == 0 || indexer_top_k == 0 {
            return Err(CoreError::InvalidConfig(
                "indexer head_count, key_length, and top_k must be > 0".into(),
            ));
        }

        let recurrent_layers = if let Some(v) =
            gguf.get_metadata(&format!("{prefix}.attention.recurrent_layers"))
        {
            let mut pat = v.as_bool_vec().ok_or_else(|| {
                CoreError::InvalidConfig(
                    "qwen4exp.attention.recurrent_layers must be bool/int array".into(),
                )
            })?;
            if pat.len() == n_trunk_layers && nextn_predict_layers > 0 {
                pat.resize(block_count, false);
            } else if pat.len() != block_count {
                return Err(CoreError::InvalidConfig(format!(
                    "recurrent_layers len {} != block_count {block_count}",
                    pat.len()
                )));
            }
            pat
        } else {
            (0..block_count)
                .map(|i| (i < n_trunk_layers) && ((i + 1) % full_attention_interval != 0))
                .collect()
        };

        let compress_ratios = if let Some(v) =
            gguf.get_metadata(&format!("{prefix}.attention.compress_ratios"))
        {
            let mut ratios = v.as_usize_vec().ok_or_else(|| {
                CoreError::InvalidConfig(
                    "qwen4exp.attention.compress_ratios must be an integer array".into(),
                )
            })?;
            if ratios.len() == n_trunk_layers && nextn_predict_layers > 0 {
                let default_qsa_ratio = ratios.iter().copied().find(|&r| r > 0).unwrap_or(4);
                ratios.resize(block_count, default_qsa_ratio);
            } else if ratios.len() != block_count {
                return Err(CoreError::InvalidConfig(format!(
                    "compress_ratios len {} != block_count {block_count}",
                    ratios.len()
                )));
            }
            ratios
        } else {
            recurrent_layers
                .iter()
                .map(|&is_rec| if is_rec { 0 } else { 4 })
                .collect()
        };

        let ple_layers = match gguf.get_metadata(&format!("{prefix}.ple.layers")) {
            Some(v) => v.as_usize_vec().ok_or_else(|| {
                CoreError::InvalidConfig("qwen4exp.ple.layers must be an integer array".into())
            })?,
            None => Vec::new(),
        };
        for &il in &ple_layers {
            if il >= n_trunk_layers {
                return Err(CoreError::InvalidConfig(format!(
                    "ple.layers entry {il} out of trunk layer bounds ({n_trunk_layers})"
                )));
            }
        }

        let ple_ngram_size = arch_opt_usize(gguf, prefix, "ple.ngram_size").unwrap_or(3);
        let ple_heads_per_ngram = arch_opt_usize(gguf, prefix, "ple.heads_per_ngram").unwrap_or(8);
        let ple_conv_kernel = arch_opt_usize(gguf, prefix, "ple.conv_kernel").unwrap_or(4);
        let ple_head_dim =
            arch_opt_usize(gguf, prefix, "embedding_length_per_layer_input").unwrap_or(128);
        let ple_eos_token_id = gguf
            .get_u32(&format!("{prefix}.ple.eos_token_id"))
            .or_else(|| gguf.get_u32("tokenizer.ggml.padding_token_id"))
            .unwrap_or(248_044);
        let ple_image_token_id = gguf
            .get_u32(&format!("{prefix}.ple.image_token_id"))
            .unwrap_or(ple_eos_token_id);

        let ple_layer_multipliers =
            arch_opt_u64_vec(gguf, prefix, "ple.layer_multipliers")?.unwrap_or_default();
        let ple_head_offsets =
            arch_opt_u64_vec(gguf, prefix, "ple.head_offsets")?.unwrap_or_default();
        let ple_head_vocab_sizes =
            arch_opt_u64_vec(gguf, prefix, "ple.head_vocab_sizes")?.unwrap_or_default();

        if !ple_layers.is_empty() {
            if ple_ngram_size < 2 || ple_heads_per_ngram == 0 || ple_head_dim == 0 {
                return Err(CoreError::InvalidConfig(format!(
                    "invalid PLE config: ngram_size={ple_ngram_size}, heads_per_ngram={ple_heads_per_ngram}, head_dim={ple_head_dim}"
                )));
            }
            let expected_heads = (ple_ngram_size - 1) * ple_heads_per_ngram;
            if ple_layer_multipliers.len() < ple_ngram_size {
                return Err(CoreError::InvalidConfig(format!(
                    "ple.layer_multipliers len {} < ple.ngram_size {ple_ngram_size}",
                    ple_layer_multipliers.len()
                )));
            }
            if ple_head_offsets.len() != expected_heads {
                return Err(CoreError::InvalidConfig(format!(
                    "ple.head_offsets len {} != expected heads {expected_heads}",
                    ple_head_offsets.len()
                )));
            }
            if ple_head_vocab_sizes.len() != expected_heads {
                return Err(CoreError::InvalidConfig(format!(
                    "ple.head_vocab_sizes len {} != expected heads {expected_heads}",
                    ple_head_vocab_sizes.len()
                )));
            }
            if ple_head_vocab_sizes.contains(&0) {
                return Err(CoreError::InvalidConfig(
                    "ple.head_vocab_sizes entries must be > 0".into(),
                ));
            }
        }

        let default_sampling = SamplingDefaults {
            temperature: gguf.get_f32("general.sampling.temp").unwrap_or(1.0),
            top_k: gguf
                .get_metadata("general.sampling.top_k")
                .and_then(GgufValue::as_usize)
                .unwrap_or(20),
            top_p: gguf.get_f32("general.sampling.top_p").unwrap_or(0.95),
        };

        let mut layers = Vec::with_capacity(block_count);
        for i in 0..block_count {
            layers.push(Qwen4LayerConfig {
                layer_idx: i,
                is_recurrent: recurrent_layers[i],
                has_ple: ple_layers.contains(&i),
                compress_ratio: compress_ratios[i],
                is_mtp: i >= n_trunk_layers,
            });
        }

        Ok(Self {
            arch,
            model_name,
            block_count,
            nextn_predict_layers,
            n_trunk_layers,
            context_length,
            vocab_size,
            hidden_size,
            hc_count,
            hc_low_rank,
            n_heads,
            n_kv_heads,
            head_dim,
            value_dim,
            rms_norm_eps,
            full_attention_interval,
            rope_dim,
            rope_theta,
            rope_dimension_sections,
            n_experts,
            n_experts_used,
            expert_ff,
            shared_expert_ff,
            ssm_conv_kernel,
            ssm_state_size,
            ssm_group_count,
            ssm_time_step_rank,
            ssm_inner_size,
            indexer_n_heads,
            indexer_head_dim,
            indexer_top_k,
            compress_ratios,
            ple_layers,
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_conv_kernel,
            ple_head_dim,
            ple_eos_token_id,
            ple_image_token_id,
            ple_layer_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
            default_sampling,
            layers,
        })
    }

    pub fn hc_dim(&self) -> usize {
        self.hc_count * self.hidden_size
    }

    pub fn has_ple(&self) -> bool {
        !self.ple_layers.is_empty()
    }

    pub fn has_mtp(&self) -> bool {
        self.nextn_predict_layers > 0
    }

    pub fn ple_n_heads(&self) -> usize {
        self.ple_ngram_size.saturating_sub(1) * self.ple_heads_per_ngram
    }

    pub fn ple_dim(&self) -> usize {
        self.ple_n_heads() * self.ple_head_dim
    }

    pub fn ple_conv_dilation(&self) -> usize {
        self.ple_ngram_size
    }

    pub fn ple_conv_history(&self) -> usize {
        self.ple_conv_kernel.saturating_sub(1) * self.ple_conv_dilation()
    }

    pub fn ssm_key_dim(&self) -> usize {
        self.ssm_state_size * self.ssm_group_count
    }

    pub fn ssm_value_dim(&self) -> usize {
        self.ssm_inner_size
    }

    pub fn ssm_conv_channels(&self) -> usize {
        2 * self.ssm_key_dim() + self.ssm_value_dim()
    }

    pub fn ssm_conv_history(&self) -> usize {
        self.ssm_conv_kernel.saturating_sub(1)
    }

    pub fn gdn_layer_count(&self) -> usize {
        self.layers
            .iter()
            .take(self.n_trunk_layers)
            .filter(|l| l.is_recurrent)
            .count()
    }

    pub fn qsa_layer_count(&self) -> usize {
        self.layers
            .iter()
            .take(self.n_trunk_layers)
            .filter(|l| !l.is_recurrent)
            .count()
    }

    pub fn ple_hasher(&self) -> Result<PleHasher> {
        PleHasher::from_config(self)
    }

    pub fn estimate_params(&self, gguf: &GgufFile) -> ParamStats {
        let mut total_params = 0u64;
        let mut active_params = 0u64;
        let mut total_tensor_bytes = 0usize;
        let mut active_bytes_per_token = 0usize;

        for t in gguf.tensors() {
            let elems = t.n_elements() as u64;
            total_params += elems;
            total_tensor_bytes += t.byte_size;

            // Built-in MTP layers are not part of trunk active bytes per token.
            if self.has_mtp() {
                let mtp_prefix = format!("blk.{}.", self.n_trunk_layers);
                if t.name.starts_with(&mtp_prefix) {
                    continue;
                }
            }

            if t.name == "per_layer_token_embd.weight" {
                let n_heads = self.ple_n_heads() as u64;
                let row_elems = t.dims[0];
                let total_rows = t.dims[1].max(1);
                active_params += n_heads * row_elems;
                let row_bytes = t.byte_size / (total_rows as usize).max(1);
                active_bytes_per_token += (n_heads as usize) * row_bytes;
            } else if t.name == "token_embd.weight" {
                let row_elems = t.dims[0];
                let total_rows = t.dims[1].max(1);
                active_params += row_elems;
                let row_bytes = t.byte_size / (total_rows as usize).max(1);
                active_bytes_per_token += row_bytes;
            } else if t.name.contains("exps.weight")
                && self.n_experts > 0
                && self.n_experts_used > 0
            {
                let active_elems = elems * (self.n_experts_used as u64) / (self.n_experts as u64);
                let active_bytes = t.byte_size * self.n_experts_used / self.n_experts;
                active_params += active_elems;
                active_bytes_per_token += active_bytes;
            } else {
                active_params += elems;
                active_bytes_per_token += t.byte_size;
            }
        }

        ParamStats {
            total_params,
            active_params,
            total_tensor_bytes,
            active_bytes_per_token,
        }
    }
}

/// Host CPU PLE n-gram hasher and mmap row gatherer matching `llama.cpp` `qwen4exp`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PleHasher {
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub head_dim: usize,
    pub eos_token_id: u32,
    pub layer_multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
}

impl PleHasher {
    pub fn from_config(cfg: &Qwen4Config) -> Result<Self> {
        if cfg.ple_ngram_size < 2 || cfg.ple_heads_per_ngram == 0 || cfg.ple_head_dim == 0 {
            return Err(CoreError::InvalidConfig(
                "cannot build PleHasher: invalid PLE dimensions".into(),
            ));
        }
        let n_heads = cfg.ple_n_heads();
        if cfg.ple_layer_multipliers.len() < cfg.ple_ngram_size
            || cfg.ple_head_offsets.len() != n_heads
            || cfg.ple_head_vocab_sizes.len() != n_heads
        {
            return Err(CoreError::InvalidConfig(
                "cannot build PleHasher: missing PLE hash tables in config".into(),
            ));
        }
        if cfg.ple_head_vocab_sizes.contains(&0) {
            return Err(CoreError::InvalidConfig(
                "cannot build PleHasher: ple_head_vocab_sizes contains 0".into(),
            ));
        }
        Ok(Self {
            ngram_size: cfg.ple_ngram_size,
            heads_per_ngram: cfg.ple_heads_per_ngram,
            head_dim: cfg.ple_head_dim,
            eos_token_id: cfg.ple_eos_token_id,
            layer_multipliers: cfg.ple_layer_multipliers.clone(),
            head_offsets: cfg.ple_head_offsets.clone(),
            head_vocab_sizes: cfg.ple_head_vocab_sizes.clone(),
        })
    }

    pub fn n_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn output_dim(&self) -> usize {
        self.n_heads() * self.head_dim
    }

    /// Computes the `n_heads` PLE embedding table row indices for `token_history[pos]`.
    ///
    /// Exact `qwen4exp` rule:
    /// - `ctx[0] = token_history[pos]` (EOS at `pos` itself does NOT cut its own context).
    /// - For `s in 1..ngram_size`: `cut |= (pos < s) || (token_history[pos - s] == eos)`.
    ///   `ctx[s] = if cut { eos } else { token_history[pos - s] }`.
    /// - Wrapping `u64` XOR-multiply hash across `s = 0..n` for each n-gram order `n + 1`.
    pub fn hash_position(
        &self,
        token_history: &[u32],
        pos: usize,
        out_rows: &mut [u64],
    ) -> Result<()> {
        let n_heads = self.n_heads();
        if pos >= token_history.len() {
            return Err(CoreError::InvalidArgument(format!(
                "PLE pos {pos} out of bounds for token_history len {}",
                token_history.len()
            )));
        }
        if out_rows.len() != n_heads {
            return Err(CoreError::InvalidArgument(format!(
                "PLE out_rows len {} != expected n_heads {n_heads}",
                out_rows.len()
            )));
        }

        let eos = self.eos_token_id;
        let t_cur = token_history[pos];
        let mut mixed = (t_cur as u64).wrapping_mul(self.layer_multipliers[0]);
        let mut cut = false;

        for s in 1..self.ngram_size {
            let ctx_s = if cut || pos < s {
                cut = true;
                eos
            } else {
                let prev = token_history[pos - s];
                if prev == eos {
                    cut = true;
                    eos
                } else {
                    prev
                }
            };
            mixed ^= (ctx_s as u64).wrapping_mul(self.layer_multipliers[s]);

            let head_base = (s - 1) * self.heads_per_ngram;
            for g in 0..self.heads_per_ngram {
                let h = head_base + g;
                out_rows[h] = (mixed % self.head_vocab_sizes[h]) + self.head_offsets[h];
            }
        }
        Ok(())
    }

    pub fn hash_rows(&self, token_history: &[u32], pos: usize) -> Result<Vec<u64>> {
        let mut rows = vec![0u64; self.n_heads()];
        self.hash_position(token_history, pos, &mut rows)?;
        Ok(rows)
    }

    /// Gathers and dequantizes `n_tok * n_heads` rows from mmap'd `per_layer_token_embd.weight`
    /// into `out` (`[n_tok, n_heads * head_dim]`), applying optional `per_layer_token_embd.scale`.
    pub fn gather_ple_rows_f32(
        &self,
        gguf: &GgufFile,
        token_history: &[u32],
        start_pos: usize,
        n_tok: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let n_heads = self.n_heads();
        let ple_dim = self.output_dim();
        let expected_out = n_tok * ple_dim;
        if out.len() != expected_out {
            return Err(CoreError::InvalidArgument(format!(
                "PLE output buffer len {} != n_tok({n_tok}) * ple_dim({ple_dim})",
                out.len()
            )));
        }
        if n_tok == 0 {
            return Ok(());
        }
        if start_pos.checked_add(n_tok).is_none_or(|end| end > token_history.len()) {
            return Err(CoreError::InvalidArgument(format!(
                "PLE token range {start_pos}..{} out of bounds for token_history len {}",
                start_pos.saturating_add(n_tok),
                token_history.len()
            )));
        }

        let table = gguf.require_tensor("per_layer_token_embd.weight")?;
        if table.dims[0] as usize != self.head_dim {
            return Err(CoreError::TensorShapeMismatch {
                name: "per_layer_token_embd.weight".into(),
                expected: format!("[{}, rows]", self.head_dim),
                got: table.dims,
            });
        }
        let n_table_rows = table.dims[1];
        let row_bytes = table.ggml_type.row_byte_size(self.head_dim as u64)?;
        let raw_table = gguf.tensor_data(table);

        let scale = if let Some(scale_info) = gguf.tensor("per_layer_token_embd.scale") {
            let mut s = [0.0f32; 1];
            dequantize_row(scale_info.ggml_type, gguf.tensor_data(scale_info), &mut s)?;
            Some(s[0])
        } else {
            None
        };

        let mut stack_rows = [0u64; 32];
        let mut heap_rows;
        let rows_buf: &mut [u64] = if n_heads <= stack_rows.len() {
            &mut stack_rows[..n_heads]
        } else {
            heap_rows = vec![0u64; n_heads];
            &mut heap_rows
        };

        for t in 0..n_tok {
            let pos = start_pos + t;
            self.hash_position(token_history, pos, rows_buf)?;
            let tok_out = &mut out[t * ple_dim..(t + 1) * ple_dim];
            for (h, &row_idx) in rows_buf.iter().enumerate() {
                if row_idx >= n_table_rows {
                    return Err(CoreError::InvalidArgument(format!(
                        "PLE row index {row_idx} out of bounds for table rows {n_table_rows}"
                    )));
                }
                let row_off = (row_idx as usize) * row_bytes;
                let row_src = &raw_table[row_off..row_off + row_bytes];
                let head_dst = &mut tok_out[h * self.head_dim..(h + 1) * self.head_dim];
                dequantize_row(table.ggml_type, row_src, head_dst)?;
            }
            if let Some(s) = scale {
                for v in tok_out.iter_mut() {
                    *v *= s;
                }
            }
        }

        Ok(())
    }
}

fn arch_usize(gguf: &GgufFile, prefix: &str, suffix: &str) -> Result<usize> {
    let key = format!("{prefix}.{suffix}");
    gguf.get_metadata(&key)
        .and_then(GgufValue::as_usize)
        .ok_or_else(|| CoreError::InvalidConfig(format!("missing or invalid integer key '{key}'")))
}

fn arch_opt_usize(gguf: &GgufFile, prefix: &str, suffix: &str) -> Option<usize> {
    let key = format!("{prefix}.{suffix}");
    gguf.get_metadata(&key).and_then(GgufValue::as_usize)
}

fn arch_opt_f32(gguf: &GgufFile, prefix: &str, suffix: &str) -> Option<f32> {
    let key = format!("{prefix}.{suffix}");
    gguf.get_f32(&key)
}

fn arch_opt_u64_vec(gguf: &GgufFile, prefix: &str, suffix: &str) -> Result<Option<Vec<u64>>> {
    let key = format!("{prefix}.{suffix}");
    let Some(val) = gguf.get_metadata(&key) else {
        return Ok(None);
    };
    let Some(arr) = val.as_array() else {
        return Err(CoreError::InvalidConfig(format!(
            "key '{key}' must be an integer array"
        )));
    };
    let parsed: Option<Vec<u64>> = match arr {
        GgufArray::U64(v) => Some(v.clone()),
        GgufArray::U32(v) => Some(v.iter().map(|&x| x as u64).collect()),
        GgufArray::I64(v) => v.iter().map(|&x| u64::try_from(x).ok()).collect(),
        GgufArray::I32(v) => v.iter().map(|&x| u64::try_from(x).ok()).collect(),
        _ => None,
    };
    parsed.map(Some).ok_or_else(|| {
        CoreError::InvalidConfig(format!("key '{key}' must be a non-negative integer array"))
    })
}
