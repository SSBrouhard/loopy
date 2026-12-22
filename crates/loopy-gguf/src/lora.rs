use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::error::{GgufError, Result};
use crate::gguf::GgufFile;

/// One low-rank linear adapter delta `y += scale * (B @ (A @ x))`.
///
/// Tensor layout follows GGUF/GGML conventions:
/// - `A` (`<target>.lora_a`) has GGML shape `[in_dim, rank]`, stored row-major as `rank` rows of
///   `in_dim` floats.
/// - `B` (`<target>.lora_b`) has GGML shape `[rank, out_dim]`, stored row-major as `out_dim` rows
///   of `rank` floats.
/// - `scale` equals `user_scale * (alpha / rank)`.
#[derive(Clone, Debug)]
pub struct LoraPair {
    pub target: String,
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub alpha: f32,
    pub scale: f32,
    pub a_f32: Vec<f32>,
    pub b_f32: Vec<f32>,
}

/// Parsed and validated GGUF v3 LoRA adapter.
#[derive(Clone, Debug)]
pub struct LoraAdapter {
    pub architecture: Option<String>,
    pub name: Option<String>,
    pub default_alpha: Option<f32>,
    pub user_scale: f32,
    pub pairs: Vec<LoraPair>,
}

fn invalid(msg: impl Into<String>) -> GgufError {
    GgufError::InvalidLora(msg.into())
}

impl LoraAdapter {
    pub fn open(path: impl AsRef<Path>, user_scale: f32) -> Result<Self> {
        let gguf = GgufFile::open(path)?;
        Self::from_gguf(&gguf, user_scale)
    }

    pub fn from_gguf(gguf: &GgufFile, user_scale: f32) -> Result<Self> {
        if !user_scale.is_finite() {
            return Err(invalid(format!("LoRA scale must be finite, got {user_scale}")));
        }

        match gguf.get_str("general.type") {
            Some("adapter") => {}
            Some(other) => {
                return Err(invalid(format!(
                    "expected general.type='adapter', got '{other}'"
                )));
            }
            None => {
                return Err(invalid("missing required metadata key 'general.type'"));
            }
        }
        match gguf.get_str("adapter.type") {
            Some("lora") => {}
            Some(other) => {
                return Err(invalid(format!(
                    "expected adapter.type='lora', got '{other}'"
                )));
            }
            None => {
                return Err(invalid("missing required metadata key 'adapter.type'"));
            }
        }

        let default_alpha = match gguf.get_metadata("adapter.lora.alpha") {
            Some(val) => {
                let a = val
                    .as_f32()
                    .ok_or_else(|| invalid("metadata key 'adapter.lora.alpha' must be a float"))?;
                if !a.is_finite() || a < 0.0 {
                    return Err(invalid(format!(
                        "adapter.lora.alpha must be finite and >= 0, got {a}"
                    )));
                }
                Some(a)
            }
            None => None,
        };

        let mut lora_a: BTreeMap<String, String> = BTreeMap::new();
        let mut lora_b: BTreeMap<String, String> = BTreeMap::new();
        let mut lora_alpha: BTreeMap<String, String> = BTreeMap::new();
        let mut targets: BTreeSet<String> = BTreeSet::new();

        for t in gguf.tensors() {
            if let Some(base) = t.name.strip_suffix(".lora_a") {
                if base.is_empty() {
                    return Err(invalid(format!("empty target name in '{}'", t.name)));
                }
                targets.insert(base.to_string());
                lora_a.insert(base.to_string(), t.name.clone());
            } else if let Some(base) = t.name.strip_suffix(".lora_b") {
                if base.is_empty() {
                    return Err(invalid(format!("empty target name in '{}'", t.name)));
                }
                targets.insert(base.to_string());
                lora_b.insert(base.to_string(), t.name.clone());
            } else if let Some(base) = t.name.strip_suffix(".lora_alpha") {
                if base.is_empty() {
                    return Err(invalid(format!("empty target name in '{}'", t.name)));
                }
                targets.insert(base.to_string());
                lora_alpha.insert(base.to_string(), t.name.clone());
            } else {
                return Err(invalid(format!(
                    "unsupported adapter tensor '{}' (expected .lora_a, .lora_b, or .lora_alpha)",
                    t.name
                )));
            }
        }

        if targets.is_empty() {
            return Err(invalid("LoRA adapter contains no .lora_a/.lora_b tensors"));
        }

        let mut pairs = Vec::with_capacity(targets.len());
        for target in targets {
            let a_name = lora_a
                .remove(&target)
                .ok_or_else(|| invalid(format!("missing '{target}.lora_a' for adapter target")))?;
            let b_name = lora_b
                .remove(&target)
                .ok_or_else(|| invalid(format!("missing '{target}.lora_b' for adapter target")))?;

            let a_info = gguf.require_tensor(&a_name)?;
            let b_info = gguf.require_tensor(&b_name)?;
            if a_info.ndims != 2 || a_info.dims[2] != 1 || a_info.dims[3] != 1 {
                return Err(invalid(format!(
                    "'{a_name}' must be 2D [in_dim, rank], got ndims={} dims={:?}",
                    a_info.ndims, a_info.dims
                )));
            }
            if b_info.ndims != 2 || b_info.dims[2] != 1 || b_info.dims[3] != 1 {
                return Err(invalid(format!(
                    "'{b_name}' must be 2D [rank, out_dim], got ndims={} dims={:?}",
                    b_info.ndims, b_info.dims
                )));
            }

            let in_dim = usize::try_from(a_info.dims[0])
                .map_err(|_| invalid(format!("'{a_name}' in_dim overflows usize")))?;
            let rank = usize::try_from(a_info.dims[1])
                .map_err(|_| invalid(format!("'{a_name}' rank overflows usize")))?;
            let b_rank = usize::try_from(b_info.dims[0])
                .map_err(|_| invalid(format!("'{b_name}' rank overflows usize")))?;
            let out_dim = usize::try_from(b_info.dims[1])
                .map_err(|_| invalid(format!("'{b_name}' out_dim overflows usize")))?;

            if in_dim == 0 || rank == 0 || out_dim == 0 {
                return Err(invalid(format!(
                    "'{target}' has zero dimension (in={in_dim}, rank={rank}, out={out_dim})"
                )));
            }
            if rank != b_rank {
                return Err(invalid(format!(
                    "'{target}' rank mismatch: lora_a rank={rank}, lora_b rank={b_rank}"
                )));
            }

            let alpha = match lora_alpha.remove(&target) {
                Some(alpha_name) => {
                    let info = gguf.require_tensor(&alpha_name)?;
                    if info.n_elements() != 1 {
                        return Err(invalid(format!(
                            "'{alpha_name}' must be a scalar tensor, got dims {:?}",
                            info.dims
                        )));
                    }
                    let vals = gguf.dequantize_tensor(&alpha_name)?;
                    let a = vals[0];
                    if !a.is_finite() || a < 0.0 {
                        return Err(invalid(format!(
                            "'{alpha_name}' must be finite and >= 0, got {a}"
                        )));
                    }
                    a
                }
                None => default_alpha.unwrap_or(rank as f32),
            };

            let scale_f64 = (user_scale as f64) * ((alpha as f64) / (rank as f64));
            let scale = scale_f64 as f32;
            if !scale.is_finite() {
                return Err(invalid(format!(
                    "'{target}' effective scale overflows f32 (user_scale={user_scale}, alpha={alpha}, rank={rank})"
                )));
            }

            let expected_a = in_dim
                .checked_mul(rank)
                .ok_or_else(|| invalid(format!("'{a_name}' element count overflow")))?;
            let expected_b = rank
                .checked_mul(out_dim)
                .ok_or_else(|| invalid(format!("'{b_name}' element count overflow")))?;
            let a_f32 = gguf.dequantize_tensor(&a_name)?;
            let b_f32 = gguf.dequantize_tensor(&b_name)?;
            if a_f32.len() != expected_a || b_f32.len() != expected_b {
                return Err(invalid(format!("'{target}' dequantized element count mismatch")));
            }
            if let Some(i) = a_f32.iter().position(|v| !v.is_finite()) {
                return Err(invalid(format!("'{a_name}' contains non-finite value at index {i}")));
            }
            if let Some(i) = b_f32.iter().position(|v| !v.is_finite()) {
                return Err(invalid(format!("'{b_name}' contains non-finite value at index {i}")));
            }

            pairs.push(LoraPair {
                target,
                in_dim,
                out_dim,
                rank,
                alpha,
                scale,
                a_f32,
                b_f32,
            });
        }

        let architecture = match gguf.get_metadata("general.architecture") {
            Some(v) => {
                let s = v.as_str().ok_or_else(|| {
                    invalid("metadata key 'general.architecture' must be a non-empty string")
                })?;
                if s.is_empty() {
                    return Err(invalid(
                        "metadata key 'general.architecture' must be a non-empty string",
                    ));
                }
                Some(s.to_string())
            }
            None => None,
        };

        Ok(Self {
            architecture,
            name: gguf.get_str("general.name").map(str::to_string),
            default_alpha,
            user_scale,
            pairs,
        })
    }

    pub fn check_arch(&self, model_arch: &str) -> Result<()> {
        if let Some(ref adapter_arch) = self.architecture {
            if adapter_arch != model_arch {
                return Err(invalid(format!(
                    "LoRA architecture '{adapter_arch}' does not match model architecture '{model_arch}'"
                )));
            }
        }
        Ok(())
    }

    pub fn max_rank(&self) -> usize {
        self.pairs.iter().map(|p| p.rank).max().unwrap_or(0)
    }

    pub fn total_f32_bytes(&self) -> usize {
        self.pairs
            .iter()
            .fold(0usize, |acc, p| acc.saturating_add((p.a_f32.len() + p.b_f32.len()) * 4))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::GgmlType;
    use crate::synthetic::GgufBuilder;

    #[test]
    fn parses_mixed_q8_0_and_f16_lora_and_per_tensor_alpha() {
        let mut b = GgufBuilder::new()
            .kv_str("general.architecture", "gemma4")
            .kv_str("general.type", "adapter")
            .kv_str("adapter.type", "lora")
            .kv_f32("adapter.lora.alpha", 16.0);
        let a_vals: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.01).collect();
        let b_vals: Vec<f32> = (0..16).map(|i| (i as f32) * 0.05).collect();
        b.add_quantized_tensor("blk.0.attn_q.weight.lora_a", &[32, 2], GgmlType::Q8_0, &a_vals);
        b.add_quantized_tensor("blk.0.attn_q.weight.lora_b", &[2, 8], GgmlType::F16, &b_vals);
        b.add_f32_tensor("blk.0.attn_q.weight.lora_alpha", &[1], &[8.0]);

        let gguf = GgufFile::from_bytes(b.build()).unwrap();
        let adapter = LoraAdapter::from_gguf(&gguf, 0.5).unwrap();
        assert_eq!(adapter.pairs.len(), 1);
        assert!(adapter.check_arch("gemma4").is_ok());
        assert!(adapter.check_arch("qwen4exp").is_err());

        let p = &adapter.pairs[0];
        assert_eq!(p.target, "blk.0.attn_q.weight");
        assert_eq!((p.in_dim, p.rank, p.out_dim), (32, 2, 8));
        assert_eq!(p.alpha, 8.0);
        assert!((p.scale - 2.0).abs() < 1e-6); // 0.5 * (8 / 2)
    }

    #[test]
    fn rejects_invalid_lora_adapters() {
        let mut b_missing_b = GgufBuilder::new()
            .kv_str("general.type", "adapter")
            .kv_str("adapter.type", "lora");
        b_missing_b.add_f32_tensor("blk.0.attn_q.weight.lora_a", &[4, 2], &[0.0; 8]);
        assert!(matches!(
            LoraAdapter::from_gguf(&GgufFile::from_bytes(b_missing_b.build()).unwrap(), 1.0),
            Err(GgufError::InvalidLora(_))
        ));

        let mut b_rank_mismatch = GgufBuilder::new()
            .kv_str("general.type", "adapter")
            .kv_str("adapter.type", "lora");
        b_rank_mismatch.add_f32_tensor("blk.0.attn_q.weight.lora_a", &[4, 2], &[0.0; 8]);
        b_rank_mismatch.add_f32_tensor("blk.0.attn_q.weight.lora_b", &[3, 4], &[0.0; 12]);
        assert!(matches!(
            LoraAdapter::from_gguf(&GgufFile::from_bytes(b_rank_mismatch.build()).unwrap(), 1.0),
            Err(GgufError::InvalidLora(_))
        ));

        let mut b_extra = GgufBuilder::new()
            .kv_str("general.type", "adapter")
            .kv_str("adapter.type", "lora");
        b_extra.add_f32_tensor("blk.0.attn_q.weight.lora_a", &[4, 2], &[0.0; 8]);
        b_extra.add_f32_tensor("blk.0.attn_q.weight.lora_b", &[2, 4], &[0.0; 8]);
        b_extra.add_f32_tensor("blk.0.attn_q.weight.magnitude", &[4], &[1.0; 4]);
        assert!(matches!(
            LoraAdapter::from_gguf(&GgufFile::from_bytes(b_extra.build()).unwrap(), 1.0),
            Err(GgufError::InvalidLora(_))
        ));

        let mut b_nan = GgufBuilder::new()
            .kv_str("general.type", "adapter")
            .kv_str("adapter.type", "lora");
        b_nan.add_f32_tensor("blk.0.attn_q.weight.lora_a", &[4, 1], &[0.0, f32::NAN, 0.0, 0.0]);
        b_nan.add_f32_tensor("blk.0.attn_q.weight.lora_b", &[1, 4], &[0.0; 4]);
        assert!(matches!(
            LoraAdapter::from_gguf(&GgufFile::from_bytes(b_nan.build()).unwrap(), 1.0),
            Err(GgufError::InvalidLora(_))
        ));

        let mut b_wrong_type = GgufBuilder::new()
            .kv_str("general.type", "model")
            .kv_str("adapter.type", "lora");
        b_wrong_type.add_f32_tensor("blk.0.attn_q.weight.lora_a", &[4, 1], &[0.0; 4]);
        b_wrong_type.add_f32_tensor("blk.0.attn_q.weight.lora_b", &[1, 4], &[0.0; 4]);
        assert!(matches!(
            LoraAdapter::from_gguf(&GgufFile::from_bytes(b_wrong_type.build()).unwrap(), 1.0),
            Err(GgufError::InvalidLora(_))
        ));

        let mut b_bad_arch_type = GgufBuilder::new()
            .kv_u32("general.architecture", 42)
            .kv_str("general.type", "adapter")
            .kv_str("adapter.type", "lora");
        b_bad_arch_type.add_f32_tensor("blk.0.attn_q.weight.lora_a", &[4, 1], &[0.0; 4]);
        b_bad_arch_type.add_f32_tensor("blk.0.attn_q.weight.lora_b", &[1, 4], &[0.0; 4]);
        assert!(matches!(
            LoraAdapter::from_gguf(&GgufFile::from_bytes(b_bad_arch_type.build()).unwrap(), 1.0),
            Err(GgufError::InvalidLora(_))
        ));

        let mut b_empty_arch = GgufBuilder::new()
            .kv_str("general.architecture", "")
            .kv_str("general.type", "adapter")
            .kv_str("adapter.type", "lora");
        b_empty_arch.add_f32_tensor("blk.0.attn_q.weight.lora_a", &[4, 1], &[0.0; 4]);
        b_empty_arch.add_f32_tensor("blk.0.attn_q.weight.lora_b", &[1, 4], &[0.0; 4]);
        assert!(matches!(
            LoraAdapter::from_gguf(&GgufFile::from_bytes(b_empty_arch.build()).unwrap(), 1.0),
            Err(GgufError::InvalidLora(_))
        ));

        assert!(matches!(
            LoraAdapter::from_gguf(
                &GgufFile::from_bytes(
                    GgufBuilder::new()
                        .kv_str("general.type", "adapter")
                        .kv_str("adapter.type", "lora")
                        .build()
                )
                .unwrap(),
                f32::NAN
            ),
            Err(GgufError::InvalidLora(_))
        ));
    }

    #[test]
    fn loads_real_qwen4_unsloth_lora_if_present() {
        let Some(path) = std::env::var_os("LOOPY_TEST_LORA_GGUF") else {
            return;
        };
        let path = Path::new(&path);
        assert!(path.exists(), "LOOPY_TEST_LORA_GGUF does not exist: {}", path.display());
        let adapter = LoraAdapter::open(path, 1.0).unwrap();
        assert_eq!(adapter.architecture.as_deref(), Some("qwen4exp"));
        assert_eq!(adapter.default_alpha, Some(16.0));
        assert_eq!(adapter.pairs.len(), 100);
        assert_eq!(adapter.max_rank(), 32);
        let qkv = adapter
            .pairs
            .iter()
            .find(|p| p.target == "blk.0.attn_qkv_gate.weight")
            .unwrap();
        assert_eq!((qkv.in_dim, qkv.rank, qkv.out_dim), (2048, 32, 12288));
        assert!((qkv.scale - 0.5).abs() < 1e-6);
        let ssm_out = adapter
            .pairs
            .iter()
            .find(|p| p.target == "blk.0.ssm_out.weight")
            .unwrap();
        assert_eq!((ssm_out.in_dim, ssm_out.rank, ssm_out.out_dim), (4096, 16, 2048));
        assert!((ssm_out.scale - 1.0).abs() < 1e-6);
    }
}
