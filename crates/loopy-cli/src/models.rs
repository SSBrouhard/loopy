//! Built-in model registry, cache resolution, `loopy pull`, and `loopy models`.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::Context;
use clap::Args;
use loopy_gguf::GgufFile;
use serde::Serialize;

use crate::sys::format_bytes;

#[derive(Debug, Clone, Copy)]
pub struct ModelSpec {
    pub name: &'static str,
    pub aliases: &'static [&'static str],
    pub filename: &'static str,
    pub url: &'static str,
    pub env_url_override: Option<&'static str>,
    pub expected_bytes: Option<u64>,
    pub expected_sha256: Option<&'static str>,
    pub description: &'static str,
}

pub const BUILTIN_MODELS: &[ModelSpec] = &[
    ModelSpec {
        name: "qwen4-35b",
        aliases: &["qwen4", "qwen4-35b-a3b", "qwen4-35b-q4_k_m"],
        filename: "Qwen4-35B-A3B-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/resolve/beca70cfdea28322e3ed11e224848936fb0ccfc6/Qwen4-35B-A3B-Q4_K_M.gguf",
        env_url_override: Some("LOOPY_QWEN4_URL"),
        expected_bytes: Some(37_308_182_816),
        expected_sha256: Some("e460b427a02773d2efb8f7c267460763333991ef46fb7e6db632894f7a2da3e7"),
        description: "Qwen4 35B Q4_K_M",
    },
    ModelSpec {
        name: "gemma4-26b",
        aliases: &["gemma4", "gemma4-26b-q4_0"],
        filename: "gemma-4-26B_q4_0-it.gguf",
        url: "https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf/resolve/d1c082be9cf3c8a514acf63b8761f4b41935842e/gemma-4-26B_q4_0-it.gguf",
        env_url_override: None,
        expected_bytes: Some(14_439_363_584),
        expected_sha256: Some("3eca3b8f6d7baf218a7dd6bba5fb59a56ee25fe2d567b6f5f589b4f697eca51d"),
        description: "Gemma 4 26B Q4_0",
    },
    ModelSpec {
        name: "gemma4-26b-q2k",
        aliases: &["gemma4-q2k"],
        filename: "google_gemma-4-26B-A4B-it-Q2_K.gguf",
        url: "https://huggingface.co/bartowski/google_gemma-4-26B-A4B-it-GGUF/resolve/10f3b41bcf8d3047f4e136e7197ffc2dd1654c9d/google_gemma-4-26B-A4B-it-Q2_K.gguf",
        env_url_override: None,
        expected_bytes: Some(10_951_927_936),
        expected_sha256: Some("c9247d1f76eef1abd14aea173df4229bb7c298bece7d13e0cf4acd893dd754e4"),
        description: "Gemma 4 26B Q2_K",
    },
    ModelSpec {
        name: "gemma4-26b-mtp",
        aliases: &["gemma4-mtp"],
        filename: "mtp-gemma-4-26B-A4B-it-Q8_0.gguf",
        url: "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841/MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf",
        env_url_override: None,
        expected_bytes: Some(461_766_816),
        expected_sha256: Some("6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b"),
        description: "Gemma 4 MTP assistant",
    },
    ModelSpec {
        name: "inkling2-mini",
        aliases: &["inkling2", "inkling2-mini-nvfp4"],
        filename: "Inkling-2-Mini-NVFP4.gguf",
        url: "https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/resolve/0bdc580634ceac4c4d921f452777bf44228de9af/Inkling-2-Mini-NVFP4.gguf",
        env_url_override: Some("LOOPY_INKLING2_URL"),
        expected_bytes: Some(17_627_963_488),
        expected_sha256: Some("d4fcaf47c7f3efbbe057bcf2e516076b7a517017308284b2032c92851edfbd37"),
        description: "Inkling 2 Mini NVFP4",
    },
    ModelSpec {
        name: "inkling2-mini-base",
        aliases: &["inkling2-base", "inkling2-mini-base-q4_k_m"],
        filename: "Inkling-2-Mini-Base-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Inkling-2-Mini-Base-GGUF/resolve/aee4648a088e059686bcc38054e3ca7477188c77/Inkling-2-Mini-Base-Q4_K_M.gguf",
        env_url_override: Some("LOOPY_INKLING2_BASE_URL"),
        expected_bytes: Some(18_313_042_240),
        expected_sha256: Some("342abda78d22e9b68591403a27b30648ec77959c737d8281be6e226a5b0f188b"),
        description: "Inkling 2 Mini Base Q4_K_M",
    },
    ModelSpec {
        name: "inkling2-mini-dspark",
        aliases: &["inkling2-dspark", "dspark-inkling2"],
        filename: "dspark-Inkling-2-Mini-Q8_0.gguf",
        url: "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/dspark-Inkling-2-Mini-Q8_0.gguf",
        env_url_override: Some("LOOPY_INKLING2_DSPARK_URL"),
        expected_bytes: Some(503_889_952),
        expected_sha256: Some("3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0"),
        description: "Mini DSpark assistant",
    },
];

/// Returns the local cache directory where Loopy stores and searches for GGUF models.
pub fn default_models_dir() -> PathBuf {
    for var in ["LOOPY_MODELS_DIR", "LOOPY_MODEL_DIR"] {
        if let Some(val) = std::env::var_os(var) {
            if !val.is_empty() {
                return PathBuf::from(val);
            }
        }
    }
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        return PathBuf::from(home).join(".cache").join("loopy").join("models");
    }
    PathBuf::from(".loopy/models")
}

/// Finds a built-in model entry by canonical name or alias (case-insensitive).
pub fn lookup_builtin_spec(name: &str) -> Option<&'static ModelSpec> {
    let key = name.trim().to_ascii_lowercase();
    BUILTIN_MODELS.iter().find(|spec| {
        spec.name == key
            || spec.aliases.iter().any(|a| *a == key)
            || spec.filename.eq_ignore_ascii_case(&key)
    })
}

/// Accept both positional names and the original -m/--model form.
#[derive(Debug, Args)]
#[group(required = true, multiple = false)]
pub struct ModelInput {
    /// Built-in name, cached filename or local GGUF path.
    #[arg(value_name = "MODEL")]
    model_pos: Option<PathBuf>,

    /// Provide the model as a flag instead.
    #[arg(short = 'm', long = "model", value_name = "MODEL")]
    model_flag: Option<PathBuf>,
}

impl ModelInput {
    pub fn raw(&self) -> &Path {
        self.model_pos
            .as_deref()
            .or(self.model_flag.as_deref())
            .expect("clap requires a model")
    }
}

pub fn resolve_assistant(assistant: Option<&Path>) -> anyhow::Result<Option<PathBuf>> {
    assistant
        .map(|path| {
            resolve_model_arg(path)
                .with_context(|| format!("Cannot load assistant '{}'", path.display()))
        })
        .transpose()
}

/// Resolves a CLI `--model` argument that may be a path, a built-in alias, or a filename inside `default_models_dir()`.
pub fn resolve_model_arg(raw: &Path) -> anyhow::Result<PathBuf> {
    if raw.exists() {
        return Ok(raw.to_path_buf());
    }

    let raw_str = raw.to_string_lossy();
    let is_bare_name = !raw_str.contains('/') && !raw_str.contains('\\');
    let models_dir = default_models_dir();

    if is_bare_name {
        if let Some(spec) = lookup_builtin_spec(&raw_str) {
            let candidate = models_dir.join(spec.filename);
            if candidate.exists() {
                return Ok(candidate);
            }
            let local_candidate = PathBuf::from(spec.filename);
            if local_candidate.exists() {
                return Ok(local_candidate);
            }
            anyhow::bail!(
                "Model '{}' ({}) was not found at {}. Run `loopy pull {}` or pass a path to a local .gguf file.",
                spec.name,
                spec.filename,
                candidate.display(),
                spec.name
            );
        }

        for candidate_name in [raw_str.as_ref(), &format!("{raw_str}.gguf")] {
            let candidate = models_dir.join(candidate_name);
            if candidate.exists() {
                return Ok(candidate);
            }
        }
    }

    anyhow::bail!("Model file not found: {}", raw.display());
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedDownload {
    pub url: String,
    pub filename: String,
    pub expected_bytes: Option<u64>,
    pub expected_sha256: Option<String>,
    pub canonical_name: Option<String>,
}

/// Parses a pull source (built-in alias, `hf://...`, or `https://...`) into a download URL and filename.
pub fn parse_pull_source(
    source: &str,
    custom_filename: Option<&str>,
) -> anyhow::Result<ResolvedDownload> {
    let trimmed = source.trim();
    if trimmed.is_empty() {
        anyhow::bail!("Model source cannot be empty");
    }

    if let Some(spec) = lookup_builtin_spec(trimmed) {
        let env_override = spec
            .env_url_override
            .and_then(|env_name| std::env::var(env_name).ok())
            .filter(|v| !v.trim().is_empty());
        let (url, expected_bytes, expected_sha256) = match env_override {
            Some(u) => (u, None, None),
            None => (
                spec.url.to_string(),
                spec.expected_bytes,
                spec.expected_sha256.map(str::to_string),
            ),
        };
        if url.is_empty() {
            anyhow::bail!(
                "Built-in model '{}' has no default download URL; set {} or place {} in {}.",
                spec.name,
                spec.env_url_override.unwrap_or("the override URL env var"),
                spec.filename,
                default_models_dir().display(),
            );
        }
        let filename = custom_filename
            .map(|f| f.trim().to_string())
            .filter(|f| !f.is_empty())
            .unwrap_or_else(|| spec.filename.to_string());
        return Ok(ResolvedDownload {
            url,
            filename,
            expected_bytes,
            expected_sha256,
            canonical_name: Some(spec.name.to_string()),
        });
    }

    if let Some(rest) = trimmed.strip_prefix("hf://") {
        // Supports:
        //   hf://owner/repo/path/to/file.gguf
        //   hf://owner/repo:path/to/file.gguf
        let (repo_and_file, explicit_colon) = if let Some((repo, file)) = rest.split_once(':') {
            (Some((repo, file)), true)
        } else {
            (None, false)
        };
        let (owner_repo, file_path) = if let Some((repo, file)) = repo_and_file {
            (repo.trim_matches('/'), file.trim_start_matches('/'))
        } else {
            let parts: Vec<&str> = rest.split('/').filter(|s| !s.is_empty()).collect();
            if parts.len() < 3 {
                anyhow::bail!(
                    "Invalid Hugging Face URI '{trimmed}'. Expected `hf://owner/repo/file.gguf` or `hf://owner/repo:file.gguf`."
                );
            }
            let prefix_len = parts[0].len() + 1 + parts[1].len() + 1;
            let trimmed_rest = rest.trim_start_matches('/');
            let repo = &trimmed_rest[..parts[0].len() + 1 + parts[1].len()];
            let file = &trimmed_rest[prefix_len..];
            (repo, file)
        };

        if owner_repo.split('/').filter(|s| !s.is_empty()).count() != 2 || file_path.is_empty() {
            let hint = if explicit_colon {
                "hf://owner/repo:file.gguf"
            } else {
                "hf://owner/repo/file.gguf"
            };
            anyhow::bail!("Invalid Hugging Face URI '{trimmed}'. Expected `{hint}`.");
        }

        let basename = Path::new(file_path)
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow::anyhow!("Cannot determine filename from '{trimmed}'"))?;
        let filename = custom_filename
            .map(|f| f.trim().to_string())
            .filter(|f| !f.is_empty())
            .unwrap_or_else(|| basename.to_string());

        return Ok(ResolvedDownload {
            url: format!("https://huggingface.co/{owner_repo}/resolve/main/{file_path}"),
            filename,
            expected_bytes: None,
            expected_sha256: None,
            canonical_name: None,
        });
    }

    if trimmed.starts_with("https://") || trimmed.starts_with("http://") {
        let without_query = trimmed.split(['?', '#']).next().unwrap_or(trimmed);
        let inferred = Path::new(without_query)
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty());
        let filename = custom_filename
            .map(|f| f.trim().to_string())
            .filter(|f| !f.is_empty())
            .or_else(|| inferred.map(|s| s.to_string()))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Cannot infer destination filename from URL '{trimmed}'. Pass `--filename <name.gguf>`."
                )
            })?;
        return Ok(ResolvedDownload {
            url: trimmed.to_string(),
            filename,
            expected_bytes: None,
            expected_sha256: None,
            canonical_name: None,
        });
    }

    let known: Vec<&str> = BUILTIN_MODELS.iter().map(|m| m.name).collect();
    anyhow::bail!(
        "Unknown model source '{trimmed}'. Pass a built-in alias ({}) or `hf://owner/repo/file.gguf` or an `https://` URL.",
        known.join(", ")
    );
}

#[derive(Debug, Args)]
pub struct PullArgs {
    /// Model alias (e.g. `qwen4-35b`, `gemma4-26b`), `hf://owner/repo/file.gguf`, or direct URL.
    pub source: String,
    /// Override destination directory (defaults to `$LOOPY_MODELS_DIR` or `~/.cache/loopy/models`).
    #[arg(long)]
    pub dir: Option<PathBuf>,
    /// Override the saved filename.
    #[arg(long)]
    pub filename: Option<String>,
    /// Re-download even if the target file already exists.
    #[arg(long)]
    pub force: bool,
    /// Print the resolved download URL and destination path without downloading.
    #[arg(long)]
    pub dry_run: bool,
    /// Expected 64-character hex SHA-256 digest to verify after downloading.
    #[arg(long)]
    pub sha256: Option<String>,
    /// Skip SHA-256 checksum verification after downloading.
    #[arg(long)]
    pub no_verify: bool,
}

/// Validates and lowercases a 64-hex-digit SHA-256 digest string.
fn normalize_sha256_hex(raw: &str) -> anyhow::Result<String> {
    let trimmed = raw.trim();
    if trimmed.len() != 64 || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        anyhow::bail!(
            "Invalid SHA-256 digest '{trimmed}': expected 64 hexadecimal characters"
        );
    }
    Ok(trimmed.to_ascii_lowercase())
}

struct Sha256 {
    state: [u32; 8],
    total_len: u64,
    buf: [u8; 64],
    buf_len: usize,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            total_len: 0,
            buf: [0u8; 64],
            buf_len: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, word) in w.iter_mut().take(16).enumerate() {
            let off = i * 4;
            *word = u32::from_be_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for (i, &wi) in w.iter().enumerate() {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len += data.len() as u64;
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress(&mut self.state, &block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: &[u8; 64] = data[..64].try_into().unwrap();
            Self::compress(&mut self.state, block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize_hex(mut self) -> String {
        let bit_len = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        if self.buf_len > 56 {
            self.buf[self.buf_len..].fill(0);
            let block = self.buf;
            Self::compress(&mut self.state, &block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        Self::compress(&mut self.state, &block);

        let mut out = String::with_capacity(64);
        for word in self.state {
            out.push_str(&format!("{word:08x}"));
        }
        out
    }
}

fn sha256_file_rust(path: &Path) -> anyhow::Result<String> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize_hex())
}

/// Computes the lowercase hex SHA-256 digest of a file, preferring fast native utilities and
/// falling back to the streaming Rust FIPS 180-4 implementation.
fn compute_file_sha256(path: &Path) -> anyhow::Result<String> {
    for (bin, args) in [("sha256sum", &[][..]), ("shasum", &["-a", "256"][..])] {
        if let Ok(output) = Command::new(bin).args(args).arg(path).output() {
            if output.status.success() {
                if let Ok(text) = std::str::from_utf8(&output.stdout) {
                    if let Some(tok) = text.split_whitespace().next() {
                        if let Ok(hex) = normalize_sha256_hex(tok) {
                            return Ok(hex);
                        }
                    }
                }
            }
        }
    }
    sha256_file_rust(path)
}

/// Returns the host of an `https://` URL in lowercase.
///
/// Returns `None` for any other scheme and for an authority with anything besides a plain
/// host name and an optional `:443`. User info, other ports, IP literals, escapes and
/// backslashes all give `None`. The caller only sends credentials on `Some`, so a URL this
/// parser and curl could read differently never gets a token.
fn https_host(url: &str) -> Option<String> {
    const SCHEME: &str = "https://";
    let scheme = url.get(..SCHEME.len())?;
    if !scheme.eq_ignore_ascii_case(SCHEME) {
        return None;
    }
    let rest = &url[SCHEME.len()..];
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host = match authority.split_once(':') {
        Some((host, "443")) => host,
        Some(_) => return None,
        None => authority,
    };
    let valid = !host.is_empty()
        && host
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-');
    valid.then(|| host.to_ascii_lowercase())
}

/// True when `url` is an `https://` URL on `huggingface.co` or one of its subdomains.
fn is_huggingface_url(url: &str) -> bool {
    match https_host(url) {
        Some(host) => host == "huggingface.co" || host.ends_with(".huggingface.co"),
        None => false,
    }
}

/// Builds the curl config text that adds the Hugging Face token header.
///
/// curl reads it from stdin (`--config -`), which keeps the token out of the process
/// arguments where other local users could see it. Tokens with characters that would
/// need escaping in a curl config file or an HTTP header are refused.
fn curl_auth_config(token: &str) -> anyhow::Result<String> {
    let ok = !token.is_empty()
        && token
            .bytes()
            .all(|b| b.is_ascii_graphic() && b != b'"' && b != b'\\');
    if !ok {
        anyhow::bail!(
            "The Hugging Face token in `HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN` has characters that are not valid in a token."
        );
    }
    Ok(format!("header = \"Authorization: Bearer {token}\"\n"))
}

fn check_gguf_magic(path: &Path) -> anyhow::Result<bool> {
    let mut file = std::fs::File::open(path)?;
    let mut magic = [0u8; 4];
    let n = file.read(&mut magic)?;
    Ok(n == 4 && &magic == b"GGUF")
}

pub fn execute_pull(args: PullArgs) -> anyhow::Result<()> {
    let resolved = parse_pull_source(&args.source, args.filename.as_deref())?;
    let cli_sha256 = args
        .sha256
        .as_deref()
        .map(normalize_sha256_hex)
        .transpose()?;
    let expected_sha256 = cli_sha256.or_else(|| resolved.expected_sha256.clone());
    let dest_dir = args.dir.unwrap_or_else(default_models_dir);
    let dest_path = dest_dir.join(&resolved.filename);
    let part_path = dest_dir.join(format!("{}.part", resolved.filename));

    if args.dry_run {
        println!("source: {}", args.source);
        println!("url: {}", resolved.url);
        println!("destination: {}", dest_path.display());
        if let Some(bytes) = resolved.expected_bytes {
            println!("expected_size: {} ({bytes} bytes)", format_bytes(bytes));
        }
        if let Some(ref hex) = expected_sha256 {
            println!("expected_sha256: {hex}");
        }
        return Ok(());
    }

    if dest_path.exists() && !args.force {
        let meta = std::fs::metadata(&dest_path)?;
        let size_ok = resolved
            .expected_bytes
            .map(|exp| meta.len() >= exp)
            .unwrap_or(meta.len() > 0);
        if size_ok {
            eprintln!(
                "Model already present at {} ({}). Pass `--force` to re-download.",
                dest_path.display(),
                format_bytes(meta.len())
            );
            return Ok(());
        }
    }

    std::fs::create_dir_all(&dest_dir)
        .with_context(|| format!("failed to create models dir {}", dest_dir.display()))?;

    if args.force && part_path.exists() {
        let _ = std::fs::remove_file(&part_path);
    }

    eprintln!("Downloading {}", resolved.url);
    eprintln!("Destination {}", dest_path.display());

    let mut cmd = Command::new("curl");
    cmd.arg("--fail")
        .arg("--location")
        .arg("--continue-at")
        .arg("-")
        .arg("--output")
        .arg(&part_path);

    // The token goes only to Hugging Face over HTTPS. curl does not forward an
    // `Authorization` header to another host when it follows a redirect.
    let mut auth_config = None;
    if let Ok(token) = std::env::var("HF_TOKEN").or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN"))
    {
        if !token.trim().is_empty() && is_huggingface_url(&resolved.url) {
            auth_config = Some(curl_auth_config(token.trim())?);
        }
    }
    if auth_config.is_some() {
        cmd.arg("--config").arg("-");
    }
    cmd.arg(&resolved.url)
        .stdin(if auth_config.is_some() { Stdio::piped() } else { Stdio::null() })
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());

    let mut child = cmd
        .spawn()
        .context("failed to spawn `curl` (install curl to use `loopy pull`)")?;
    let mut token_sent = Ok(());
    if let Some(config) = auth_config {
        // Dropping the handle closes the pipe, which ends curl's config input.
        if let Some(mut stdin) = child.stdin.take() {
            token_sent = stdin.write_all(config.as_bytes());
        }
    }
    let status = child.wait().context("failed to wait for `curl`")?;
    token_sent.context("failed to pass the Hugging Face token to `curl`")?;
    if !status.success() {
        anyhow::bail!(
            "`curl` failed with exit status {status} while downloading {}",
            resolved.url
        );
    }

    let meta = std::fs::metadata(&part_path)
        .with_context(|| format!("downloaded file missing at {}", part_path.display()))?;
    if meta.len() == 0 {
        let _ = std::fs::remove_file(&part_path);
        anyhow::bail!("Downloaded file was empty ({})", resolved.url);
    }
    if resolved
        .filename
        .to_ascii_lowercase()
        .ends_with(".gguf")
        && !check_gguf_magic(&part_path)?
    {
        let _ = std::fs::remove_file(&part_path);
        anyhow::bail!(
            "Downloaded file is not a valid GGUF binary (missing GGUF magic bytes). If the Hugging Face repository requires authentication, export `HF_TOKEN` and retry."
        );
    }
    if let Some(expected) = resolved.expected_bytes {
        if meta.len() < expected {
            anyhow::bail!(
                "Incomplete download: got {} bytes, expected {expected} bytes. Re-run `loopy pull {}` to resume.",
                meta.len(),
                args.source
            );
        }
    }
    if let Some(expected_hex) = expected_sha256 {
        if args.no_verify {
            eprintln!(
                "Warning: skipping SHA-256 verification for {} (`--no-verify`)",
                resolved.filename
            );
        } else {
            eprintln!("Verifying SHA-256...");
            let actual_hex = compute_file_sha256(&part_path)?;
            if actual_hex != expected_hex {
                let _ = std::fs::remove_file(&part_path);
                anyhow::bail!(
                    "SHA-256 mismatch for {}: expected {expected_hex}, got {actual_hex}",
                    resolved.filename
                );
            }
        }
    }

    if dest_path.exists() {
        std::fs::remove_file(&dest_path)?;
    }
    std::fs::rename(&part_path, &dest_path)?;

    eprintln!(
        "Saved {} ({}) to {}",
        resolved.filename,
        format_bytes(meta.len()),
        dest_path.display()
    );
    Ok(())
}

#[derive(Debug, Args)]
pub struct ModelsArgs {
    /// Override models cache directory (defaults to `$LOOPY_MODELS_DIR` or `~/.cache/loopy/models`).
    #[arg(long)]
    pub dir: Option<PathBuf>,
    /// Emit machine-readable JSON.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Serialize)]
pub struct LocalModelEntry {
    pub name: String,
    pub path: String,
    pub size_bytes: u64,
    pub size_human: String,
    pub format: String,
    pub architecture: Option<String>,
    pub builtin_alias: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct BuiltinModelStatus {
    pub name: String,
    pub aliases: Vec<String>,
    pub filename: String,
    pub description: String,
    pub downloaded: bool,
    pub path: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ModelsReport {
    pub models_dir: String,
    pub local_models: Vec<LocalModelEntry>,
    pub catalog: Vec<BuiltinModelStatus>,
}

pub fn collect_models_report(dir: &Path) -> ModelsReport {
    let mut local_models = Vec::new();

    if let Ok(entries) = std::fs::read_dir(dir) {
        let mut paths: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|entry| entry.path()))
            .filter(|p| {
                p.is_file()
                    && matches!(
                        p.extension().and_then(|e| e.to_str()).map(|s| s.to_ascii_lowercase()).as_deref(),
                        Some("gguf") | Some("lpack")
                    )
            })
            .collect();
        paths.sort();

        for path in paths {
            let canon = path.display().to_string();
            let size_bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("gguf")
                .to_ascii_lowercase();
            let filename = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
            let arch = if ext == "gguf" {
                GgufFile::open(&path)
                    .ok()
                    .and_then(|g| g.get_str("general.architecture").map(|s| s.to_string()))
            } else {
                None
            };
            let builtin_alias = BUILTIN_MODELS
                .iter()
                .find(|spec| spec.filename == filename)
                .map(|spec| spec.name.to_string());
            local_models.push(LocalModelEntry {
                name: filename,
                path: canon,
                size_bytes,
                size_human: format_bytes(size_bytes),
                format: ext,
                architecture: arch,
                builtin_alias,
            });
        }
    }

    let catalog = BUILTIN_MODELS
        .iter()
        .map(|spec| {
            let candidate = dir.join(spec.filename);
            let exists = candidate.exists();
            BuiltinModelStatus {
                name: spec.name.to_string(),
                aliases: spec.aliases.iter().map(|s| s.to_string()).collect(),
                filename: spec.filename.to_string(),
                description: spec.description.to_string(),
                downloaded: exists,
                path: exists.then(|| candidate.display().to_string()),
            }
        })
        .collect();

    ModelsReport {
        models_dir: dir.display().to_string(),
        local_models,
        catalog,
    }
}

pub fn execute_models(args: ModelsArgs) -> anyhow::Result<()> {
    let dir = args.dir.unwrap_or_else(default_models_dir);
    let report = collect_models_report(&dir);

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    println!("Model cache: {}\n", report.models_dir);
    println!("{:<22} {:>10}   {:<10} Model", "Name", "Download", "Status");
    for (spec, entry) in BUILTIN_MODELS.iter().zip(&report.catalog) {
        println!(
            "{:<22} {:>10}   {:<10} {}",
            entry.name,
            spec.expected_bytes.map(format_bytes).unwrap_or_default(),
            if entry.downloaded { "cached" } else { "available" },
            entry.description
        );
    }
    for item in report.local_models.iter().filter(|m| m.builtin_alias.is_none()) {
        println!(
            "{:<22} {:>10}   cached     {}",
            item.name,
            item.size_human,
            item.architecture.as_deref().unwrap_or(&item.format)
        );
    }
    println!("\nDownload with `loopy pull <name>`. Use `loopy models --json` for paths and aliases.");
    #[cfg(target_os = "macos")]
    println!("On macOS, use Gemma for `loopy serve`. Qwen4 and Inkling 2 support terminal use.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_builtin_aliases_and_urls() {
        let qwen = parse_pull_source("qwen4", None).unwrap();
        assert_eq!(qwen.canonical_name.as_deref(), Some("qwen4-35b"));
        assert_eq!(qwen.filename, "Qwen4-35B-A3B-Q4_K_M.gguf");
        assert!(qwen.url.contains("Qwen4-35B-A3B-Q4_K_M.gguf"));

        let gemma = parse_pull_source("gemma4-26b", Some("custom.gguf")).unwrap();
        assert_eq!(gemma.filename, "custom.gguf");
        assert!(gemma.url.contains("gemma-4-26B_q4_0-it.gguf"));
    }

    #[test]
    fn resolves_hf_and_https_sources() {
        let slash = parse_pull_source("hf://bartowski/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M.gguf", None)
            .unwrap();
        assert_eq!(
            slash.url,
            "https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-Q4_K_M.gguf"
        );
        assert_eq!(slash.filename, "Qwen4-35B-A3B-Q4_K_M.gguf");

        let colon = parse_pull_source("hf://unsloth/test-repo:weights/model.gguf", None).unwrap();
        assert_eq!(
            colon.url,
            "https://huggingface.co/unsloth/test-repo/resolve/main/weights/model.gguf"
        );
        assert_eq!(colon.filename, "model.gguf");

        let https = parse_pull_source("https://example.com/path/model.gguf?download=1", None).unwrap();
        assert_eq!(https.filename, "model.gguf");
    }

    #[test]
    fn token_host_check_accepts_only_huggingface_over_https() {
        for url in [
            "https://huggingface.co/x.gguf",
            "https://huggingface.co",
            "https://huggingface.co/",
            "https://huggingface.co?download=1",
            "https://huggingface.co:443/x.gguf",
            "https://cdn-lfs.huggingface.co/x",
            "https://a.b.huggingface.co/x",
            "HTTPS://HuggingFace.CO/x.gguf",
            "https://huggingface.co/owner/repo/resolve/main/a@b.gguf",
            "https://huggingface.co/evil.tld/x.gguf",
        ] {
            assert!(is_huggingface_url(url), "{url} should get the token");
        }
        for url in [
            "https://huggingface.co.evil.tld/x.gguf",
            "https://evil.tld/huggingface.co/x.gguf",
            "http://huggingface.co/x.gguf",
            "https://evilhuggingface.co/x.gguf",
            "https://evil-huggingface.co/x.gguf",
            "https://huggingface.com/x.gguf",
            "https://huggingface.co@evil.tld/x.gguf",
            "https://user:pw@huggingface.co/x.gguf",
            "https://evil.tld/x.gguf?next=https://huggingface.co/",
            "https://evil.tld/x.gguf#huggingface.co",
            "https://evil.tld?.huggingface.co/x.gguf",
            "https://evil.tld#.huggingface.co/x.gguf",
            "https://evil.tld\\.huggingface.co/x.gguf",
            "https://evil.tld%2f.huggingface.co/x.gguf",
            "https://huggingface.co:8443/x.gguf",
            "https://huggingface.co:/x.gguf",
            "https://huggingface.co./x.gguf.evil",
            "https://{huggingface.co,evil.tld}/x.gguf",
            "https://[::1]/huggingface.co",
            "https:///huggingface.co/x.gguf",
            "https://",
            "https:/huggingface.co/x.gguf",
            "ftp://huggingface.co/x.gguf",
            "hf.co/x.gguf",
            "https://hf.co/x.gguf",
            " https://huggingface.co/x.gguf",
            "https://hugging\tface.co/x.gguf",
            "https://.huggingface.co.evil.tld/",
            "",
            "huggingface.co",
        ] {
            assert!(!is_huggingface_url(url), "{url} must not get the token");
        }
        assert_eq!(https_host("https://CDN.Example.com:443/a"), Some("cdn.example.com".into()));
        assert_eq!(https_host("https://example.com:80/a"), None);
    }

    #[test]
    fn builtin_and_hf_sources_resolve_to_huggingface_urls() {
        for spec in BUILTIN_MODELS {
            assert!(is_huggingface_url(spec.url), "{}", spec.url);
        }
        let hf = parse_pull_source("hf://owner/repo/file.gguf", None).unwrap();
        assert!(is_huggingface_url(&hf.url));
        let other = parse_pull_source("https://example.com/path/model.gguf", None).unwrap();
        assert!(!is_huggingface_url(&other.url));
    }

    #[test]
    fn curl_auth_config_quotes_the_token_and_rejects_unsafe_ones() {
        assert_eq!(
            curl_auth_config("hf_AbC123-._~").unwrap(),
            "header = \"Authorization: Bearer hf_AbC123-._~\"\n"
        );
        for bad in ["", "a b", "a\"b", "a\\b", "a\nb", "a\rurl = \"https://evil.tld\"", "tok\u{e9}n"] {
            assert!(curl_auth_config(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn rejects_invalid_sources() {
        assert!(parse_pull_source("hf://only-owner", None).is_err());
        assert!(parse_pull_source("unknown-alias-xyz", None).is_err());
        assert!(parse_pull_source("", None).is_err());
    }

    #[test]
    fn resolves_local_model_from_custom_dir() {
        let uniq = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("loopy_models_test_{uniq}"));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("local-test.gguf");
        std::fs::write(&file, b"GGUFtest").unwrap();

        let direct = resolve_model_arg(&file).unwrap();
        assert_eq!(direct, file);
        assert_eq!(resolve_assistant(None).unwrap(), None);
        assert_eq!(resolve_assistant(Some(&file)).unwrap().as_ref(), Some(&file));
        assert!(resolve_assistant(Some(&dir.join("missing.gguf"))).is_err());

        let report = collect_models_report(&dir);
        assert_eq!(report.local_models.len(), 1);
        assert_eq!(report.local_models[0].name, "local-test.gguf");
        assert!(!report.catalog.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sha256_matches_nist_vectors_and_file_hasher() {
        let hash_bytes = |data: &[u8]| {
            let mut h = Sha256::new();
            h.update(data);
            h.finalize_hex()
        };
        assert_eq!(
            hash_bytes(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hash_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hash_bytes(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        let million_a = vec![b'a'; 1_000_000];
        let mut h = Sha256::new();
        for chunk in million_a.chunks(17) {
            h.update(chunk);
        }
        assert_eq!(
            h.finalize_hex(),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );

        let uniq = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("loopy_sha256_test_{uniq}.bin"));
        std::fs::write(&path, b"abc").unwrap();
        assert_eq!(
            compute_file_sha256(&path).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_file_rust(&path).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn normalize_sha256_hex_validates_format() {
        let upper = "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD";
        assert_eq!(
            normalize_sha256_hex(&format!("  {upper} \n")).unwrap(),
            upper.to_ascii_lowercase()
        );
        assert!(normalize_sha256_hex("deadbeef").is_err());
        assert!(normalize_sha256_hex(&"z".repeat(64)).is_err());
    }

    #[test]
    fn builtin_specs_are_revision_and_sha256_pinned() {
        for spec in BUILTIN_MODELS {
            assert!(is_huggingface_url(spec.url), "{}", spec.url);
            assert!(spec.expected_bytes.is_some(), "{} missing expected_bytes", spec.name);
            let sha = spec
                .expected_sha256
                .unwrap_or_else(|| panic!("{} missing expected_sha256", spec.name));
            assert_eq!(normalize_sha256_hex(sha).unwrap(), sha);
            let rev = spec
                .url
                .split("/resolve/")
                .nth(1)
                .and_then(|rest| rest.split('/').next())
                .unwrap();
            assert_eq!(rev.len(), 40, "{} revision {rev} not pinned", spec.name);
            assert!(rev.bytes().all(|b| b.is_ascii_hexdigit()));
        }
    }
}
