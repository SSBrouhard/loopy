use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use serde::Deserialize;

use crate::error::{GgufError, Result};

const MAX_HEADER_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SafetensorsTensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

#[derive(Deserialize)]
struct RawTensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// Zero-copy mmap reader for HuggingFace `.safetensors` checkpoints.
pub struct SafetensorsFile {
    mmap: Mmap,
    data_start: usize,
    tensors: HashMap<String, SafetensorsTensorInfo>,
}

impl SafetensorsFile {
    /// Memory-maps a `.safetensors` file and parses its tensor directory.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path.as_ref())?;
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 8 {
            return Err(GgufError::SafetensorsError(format!(
                "file too short ({} bytes)",
                mmap.len()
            )));
        }
        let header_len_u64 = u64::from_le_bytes(mmap[..8].try_into().unwrap());
        let header_len = usize::try_from(header_len_u64).map_err(|_| {
            GgufError::SafetensorsError(format!("header length overflow: {header_len_u64}"))
        })?;
        if header_len == 0 || header_len > MAX_HEADER_BYTES {
            return Err(GgufError::SafetensorsError(format!(
                "invalid header length {header_len}"
            )));
        }
        let data_start = 8usize.checked_add(header_len).ok_or_else(|| {
            GgufError::SafetensorsError("header offset overflow".to_string())
        })?;
        if data_start > mmap.len() {
            return Err(GgufError::SafetensorsError(format!(
                "header extends past EOF ({data_start} > {})",
                mmap.len()
            )));
        }
        let header_str = std::str::from_utf8(&mmap[8..data_start])?;
        let raw_map: HashMap<String, serde_json::Value> = serde_json::from_str(header_str)
            .map_err(|e| GgufError::SafetensorsError(format!("invalid JSON header: {e}")))?;

        let mut tensors = HashMap::with_capacity(raw_map.len());
        let payload_len = mmap.len() - data_start;
        for (name, val) in raw_map {
            if name == "__metadata__" {
                continue;
            }
            let entry: RawTensorEntry = serde_json::from_value(val).map_err(|e| {
                GgufError::SafetensorsError(format!("invalid tensor entry '{name}': {e}"))
            })?;
            if entry.data_offsets[0] > entry.data_offsets[1] || entry.data_offsets[1] > payload_len {
                return Err(GgufError::SafetensorsError(format!(
                    "tensor '{name}' offsets {:?} out of range (payload {payload_len})",
                    entry.data_offsets
                )));
            }
            tensors.insert(
                name,
                SafetensorsTensorInfo {
                    dtype: entry.dtype,
                    shape: entry.shape,
                    data_offsets: entry.data_offsets,
                },
            );
        }

        Ok(Self {
            mmap,
            data_start,
            tensors,
        })
    }

    pub fn tensor_info(&self, name: &str) -> Result<&SafetensorsTensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| GgufError::MissingTensor(name.to_string()))
    }

    pub fn contains_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let info = self.tensor_info(name)?;
        let lo = self.data_start + info.data_offsets[0];
        let hi = self.data_start + info.data_offsets[1];
        Ok(&self.mmap[lo..hi])
    }

    /// Returns raw BF16 bytes after checking dtype, shape, and byte size.
    pub fn require_bf16(&self, name: &str, expected_shape: &[usize]) -> Result<&[u8]> {
        let info = self.tensor_info(name)?;
        if info.dtype != "BF16" {
            return Err(GgufError::InvalidTensorShape {
                name: name.to_string(),
                reason: format!("expected dtype BF16, got {}", info.dtype),
            });
        }
        if info.shape.as_slice() != expected_shape {
            return Err(GgufError::InvalidTensorShape {
                name: name.to_string(),
                reason: format!("expected shape {expected_shape:?}, got {:?}", info.shape),
            });
        }
        let bytes = self.tensor_bytes(name)?;
        let expected_bytes = expected_shape.iter().product::<usize>() * 2;
        if bytes.len() != expected_bytes {
            return Err(GgufError::InvalidTensorShape {
                name: name.to_string(),
                reason: format!(
                    "expected {expected_bytes} bytes for BF16 {expected_shape:?}, got {}",
                    bytes.len()
                ),
            });
        }
        Ok(bytes)
    }

    /// Reads a BF16 tensor into exact F32 values (`(bits as u32) << 16`).
    pub fn read_bf16_as_f32(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
        let bytes = self.require_bf16(name, expected_shape)?;
        let mut out = Vec::with_capacity(bytes.len() / 2);
        for &chunk in bytes.as_chunks::<2>().0 {
            let bits = u16::from_le_bytes(chunk);
            out.push(f32::from_bits((bits as u32) << 16));
        }
        Ok(out)
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct DFlash2InnerConfig {
    pub block_size: usize,
    pub target_layer_ids: Vec<usize>,
    pub mask_token_id: u32,
    #[serde(default = "default_conv_kernel_size")]
    pub conv_kernel_size: usize,
    #[serde(default = "default_conv_group_size")]
    pub conv_group_size: usize,
    #[serde(default = "default_selector_rank")]
    pub selector_rank: usize,
    #[serde(default = "default_selector_top_k")]
    pub selector_top_k: usize,
    #[serde(default)]
    pub output_multiplier: Option<f32>,
}

fn default_conv_kernel_size() -> usize {
    2
}
fn default_conv_group_size() -> usize {
    16
}
fn default_selector_rank() -> usize {
    256
}
fn default_selector_top_k() -> usize {
    16
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}

/// Configuration for a HuggingFace/SpecForge `DFlash2DraftModel` checkpoint.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct DFlash2Config {
    pub hidden_size: usize,
    pub vocab_size: usize,
    #[serde(default)]
    pub draft_vocab_size: Option<usize>,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub use_gemma_norm: bool,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    #[serde(default)]
    pub sliding_window: Option<usize>,
    #[serde(default)]
    pub rope_theta: Option<f32>,
    #[serde(default)]
    pub architectures: Vec<String>,
    pub dflash_config: DFlash2InnerConfig,
}

impl DFlash2Config {
    /// Resolves `(config.json, model.safetensors)` from either a directory or a file path.
    pub fn resolve_paths(path: impl AsRef<Path>) -> Result<(PathBuf, PathBuf)> {
        let p = path.as_ref();
        if p.is_dir() {
            let cfg = p.join("config.json");
            let weights = p.join("model.safetensors");
            if !cfg.is_file() {
                return Err(GgufError::SafetensorsError(format!(
                    "missing config.json in {}",
                    p.display()
                )));
            }
            if !weights.is_file() {
                return Err(GgufError::SafetensorsError(format!(
                    "missing model.safetensors in {}",
                    p.display()
                )));
            }
            return Ok((cfg, weights));
        }
        let is_st = p
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"));
        if is_st {
            let parent = p.parent().unwrap_or_else(|| Path::new("."));
            let cfg = parent.join("config.json");
            if !cfg.is_file() {
                return Err(GgufError::SafetensorsError(format!(
                    "missing sibling config.json next to {}",
                    p.display()
                )));
            }
            return Ok((cfg, p.to_path_buf()));
        }
        if p.file_name().and_then(|s| s.to_str()) == Some("config.json") {
            let parent = p.parent().unwrap_or_else(|| Path::new("."));
            let weights = parent.join("model.safetensors");
            if !weights.is_file() {
                return Err(GgufError::SafetensorsError(format!(
                    "missing sibling model.safetensors next to {}",
                    p.display()
                )));
            }
            return Ok((p.to_path_buf(), weights));
        }
        Err(GgufError::SafetensorsError(format!(
            "{} is neither a DFlash2 directory nor a .safetensors checkpoint",
            p.display()
        )))
    }

    /// Returns true if `path` looks like a DFlash2 directory or checkpoint (used for `--assistant`).
    pub fn is_dflash2_path(path: impl AsRef<Path>) -> bool {
        let Ok((cfg_path, _)) = Self::resolve_paths(path) else {
            return false;
        };
        std::fs::read_to_string(cfg_path)
            .ok()
            .and_then(|s| serde_json::from_str::<Self>(&s).ok())
            .is_some()
    }

    pub fn load(path: impl AsRef<Path>) -> Result<(Self, PathBuf)> {
        let (cfg_path, weights_path) = Self::resolve_paths(path)?;
        let raw = std::fs::read_to_string(&cfg_path)?;
        let cfg: Self = serde_json::from_str(&raw).map_err(|e| {
            GgufError::SafetensorsError(format!("failed to parse {}: {e}", cfg_path.display()))
        })?;
        Ok((cfg, weights_path))
    }

    /// Target trunk 0-based layer indices where attention inputs (`y` after `hc_attn_mix`) are captured.
    pub fn capture_layer_ids(&self) -> Vec<usize> {
        self.dflash_config
            .target_layer_ids
            .iter()
            .map(|&l| l + 1)
            .collect()
    }

    pub fn effective_sliding_window(&self) -> usize {
        self.sliding_window.unwrap_or(2048)
    }

    pub fn effective_rope_theta(&self) -> f32 {
        self.rope_theta.unwrap_or(10_000_000.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn roundtrip_safetensors_bf16() {
        let dir = std::env::temp_dir().join(format!(
            "loopy_st_test_{}_{}",
            std::process::id(),
            line!()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let st_path = dir.join("model.safetensors");
        let cfg_path = dir.join("config.json");

        let vals = [1.0f32, -2.5f32, 0.25f32, 3.0f32];
        let mut payload = Vec::new();
        for v in vals {
            let bits = (v.to_bits() >> 16) as u16;
            payload.extend_from_slice(&bits.to_le_bytes());
        }
        let header = serde_json::json!({
            "__metadata__": {"format": "pt"},
            "w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, payload.len()]}
        })
        .to_string();
        {
            let mut f = File::create(&st_path).unwrap();
            f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
            f.write_all(header.as_bytes()).unwrap();
            f.write_all(&payload).unwrap();
        }
        std::fs::write(
            &cfg_path,
            r#"{
              "hidden_size": 2048,
              "vocab_size": 248320,
              "num_hidden_layers": 5,
              "intermediate_size": 6144,
              "rms_norm_eps": 1e-6,
              "num_attention_heads": 16,
              "num_key_value_heads": 2,
              "head_dim": 128,
              "sliding_window": 2048,
              "rope_theta": 10000000,
              "architectures": ["DFlash2DraftModel"],
              "dflash_config": {
                "block_size": 8,
                "target_layer_ids": [19, 23, 27, 31, 35],
                "mask_token_id": 248077
              }
            }"#,
        )
        .unwrap();

        assert!(DFlash2Config::is_dflash2_path(&dir));
        assert!(DFlash2Config::is_dflash2_path(&st_path));
        let (cfg, wp) = DFlash2Config::load(&dir).unwrap();
        assert_eq!(wp, st_path);
        assert_eq!(cfg.capture_layer_ids(), vec![20, 24, 28, 32, 36]);
        let sf = SafetensorsFile::open(&wp).unwrap();
        let got = sf.read_bf16_as_f32("w", &[2, 2]).unwrap();
        assert_eq!(got, vals.to_vec());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
