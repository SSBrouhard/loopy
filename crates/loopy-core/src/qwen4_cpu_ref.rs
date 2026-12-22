use std::sync::Arc;

use loopy_gguf::{dequantize_row, dot_row_f32, GgmlType, GgufFile, TensorInfo};

use crate::cpu_ref::ForwardOutput;
use crate::error::{CoreError, Result};
use crate::ops::{
    dot_f32_f64acc, matvec_quant, ref_f64_accum, ref_threads, rms_norm, rope_neox_inplace,
    softmax_inplace,
};
use crate::qwen4_config::{PleHasher, Qwen4Config};

const MOE_RENORM_EPS: f32 = 6.103_515_6e-5; // 2^-14
const PLE_GATE_EPS: f32 = 1e-6;

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// Independent `d`-dimensional RMSNorm across `hc` contiguous streams in `x [hc * d]`.
fn grouped_rms_norm(
    x: &[f32],
    weight: &[f32],
    hc: usize,
    d: usize,
    eps: f32,
    out: &mut [f32],
) {
    debug_assert_eq!(x.len(), hc * d);
    debug_assert_eq!(weight.len(), hc * d);
    debug_assert_eq!(out.len(), hc * d);
    for s in 0..hc {
        let lo = s * d;
        let hi = lo + d;
        rms_norm(&x[lo..hi], Some(&weight[lo..hi]), eps, &mut out[lo..hi]);
    }
}

#[derive(Clone, Debug)]
struct TensorRef {
    ggml_type: GgmlType,
    dims: [u64; 4],
    shard_index: usize,
    byte_offset: usize,
    byte_size: usize,
}

impl TensorRef {
    fn from_info(info: &TensorInfo) -> Self {
        Self {
            ggml_type: info.ggml_type,
            dims: info.dims,
            shard_index: info.shard_index,
            byte_offset: info.byte_offset as usize,
            byte_size: info.byte_size,
        }
    }

    #[inline]
    fn bytes<'a>(&self, gguf: &'a GgufFile) -> &'a [u8] {
        &gguf.shard_data_slice(self.shard_index)[self.byte_offset..self.byte_offset + self.byte_size]
    }

    fn check_2d(&self, name: &str, ne0: usize, ne1: usize) -> Result<()> {
        if self.dims[0] as usize != ne0 || self.dims[1] as usize != ne1 {
            return Err(CoreError::TensorShapeMismatch {
                name: name.to_string(),
                expected: format!("[{ne0}, {ne1}]"),
                got: self.dims,
            });
        }
        Ok(())
    }

    fn check_3d(&self, name: &str, ne0: usize, ne1: usize, ne2: usize) -> Result<()> {
        if self.dims[0] as usize != ne0
            || self.dims[1] as usize != ne1
            || self.dims[2] as usize != ne2
        {
            return Err(CoreError::TensorShapeMismatch {
                name: name.to_string(),
                expected: format!("[{ne0}, {ne1}, {ne2}]"),
                got: self.dims,
            });
        }
        Ok(())
    }
}

enum HcDownProj {
    Merged(TensorRef),
    Split {
        down: TensorRef,
        inject: Option<TensorRef>,
    },
}

struct HcWeights {
    norm: Vec<f32>,
    down_proj: HcDownProj,
    up: TensorRef,
}

struct PleFusionWeights {
    ple_key: TensorRef,
    ple_value: TensorRef,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    /// `[ple_conv_kernel, hc_dim]` dequantized to f32 (`w[c * kern + k]`).
    conv1d: Vec<f32>,
}

enum GdnQkvGate {
    Merged(TensorRef),
    Split { qkv: TensorRef, gate: TensorRef },
}

enum GdnBetaAlpha {
    Merged(TensorRef),
    Split { beta: TensorRef, alpha: TensorRef },
}

struct GdnWeights {
    qkv_gate: GdnQkvGate,
    beta_alpha: GdnBetaAlpha,
    /// `[d_conv, conv_channels]` (`w[c * d_conv + k]`).
    conv1d: Vec<f32>,
    dt_bias: Vec<f32>,
    ssm_a: Vec<f32>,
    ssm_norm: Vec<f32>,
    ssm_out: TensorRef,
}

struct IndexerWeights {
    q_proj: TensorRef,
    k_proj: TensorRef,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

struct QsaWeights {
    attn_q: TensorRef,
    attn_k: TensorRef,
    attn_v: TensorRef,
    attn_q_norm: Vec<f32>,
    attn_k_norm: Vec<f32>,
    attn_output: TensorRef,
    indexer: Option<IndexerWeights>,
}

enum AttentionBlock {
    Gdn(GdnWeights),
    Qsa(QsaWeights),
}

enum MoeGateUp {
    Fused(TensorRef),
    Split { gate: TensorRef, up: TensorRef },
}

struct Qwen4MoeWeights {
    router: TensorRef,
    gate_up: MoeGateUp,
    down_exps: TensorRef,
    shexp_gate_inp: Vec<f32>,
    shexp_gate: TensorRef,
    shexp_up: TensorRef,
    shexp_down: TensorRef,
}

struct Qwen4LayerWeights {
    ple: Option<PleFusionWeights>,
    hc_attn: HcWeights,
    attn: AttentionBlock,
    hc_ffn: HcWeights,
    moe: Qwen4MoeWeights,
}

struct Qwen4MtpWeights {
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    eh_proj: TensorRef,
    layer: Qwen4LayerWeights,
    hc_head: HcWeights,
}

/// Per-layer Gated DeltaNet recurrent state.
#[derive(Clone, Debug)]
pub struct GdnLayerState {
    /// `[ssm_conv_history, ssm_conv_channels]`, oldest slot at index 0.
    pub conv_state: Vec<f32>,
    /// `[H_v, head_v_dim, head_k_dim]` (`M[h][j][i] = S_h[i, j]`).
    pub ssm_state: Vec<f32>,
}

/// Diagnostic: `LOOPY_REF_KV_F16=1` rounds cached K and V to f16, as the CUDA engine stores
/// them, to measure how much of the GPU/reference gap the f16 KV cache explains.
fn kv_f16_rounding() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LOOPY_REF_KV_F16").is_ok_and(|v| v == "1"))
}

/// Round an f32 to the nearest f16 value (ties to even), returned as f32.
fn round_to_f16(x: f32) -> f32 {
    if !x.is_finite() {
        return x;
    }
    let a = x.abs();
    if a < 6.103_515_6e-5 {
        // f16 subnormal range: fixed quantum 2^-24.
        let q = 5.960_464_5e-8_f32;
        return (x / q).round_ties_even() * q;
    }
    if a >= 65520.0 {
        return f32::INFINITY.copysign(x);
    }
    let b = x.to_bits();
    let lsb = (b >> 13) & 1;
    f32::from_bits(b.wrapping_add(0x0fff + lsb) & !0x1fff)
}

/// Per-layer QSA KV cache + Lightning Indexer key caches.
#[derive(Clone, Debug)]
pub struct QsaLayerCache {
    pub positions: Vec<usize>,
    /// Each entry has length `n_kv_heads * head_dim`.
    pub k_cache: Vec<Vec<f32>>,
    /// Each entry has length `n_kv_heads * value_dim`.
    pub v_cache: Vec<Vec<f32>>,
    /// Raw pre-norm, pre-RoPE indexer keys `[indexer_head_dim]` per cached token.
    pub indexer_k_raw: Vec<Vec<f32>>,
    /// Pooled, RMSNorm'd, IMRoPE'd indexer keys `[indexer_head_dim]` per complete `kpool`-token block.
    pub indexer_k_pool: Vec<Vec<f32>>,
    pub compress_ratio: usize,
}

impl QsaLayerCache {
    fn new(compress_ratio: usize) -> Self {
        Self {
            positions: Vec::new(),
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            indexer_k_raw: Vec::new(),
            indexer_k_pool: Vec::new(),
            compress_ratio,
        }
    }

    pub fn len(&self) -> usize {
        self.positions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    pub fn clear(&mut self) {
        self.positions.clear();
        self.k_cache.clear();
        self.v_cache.clear();
        self.indexer_k_raw.clear();
        self.indexer_k_pool.clear();
    }

    /// Removes all entries with `entry_pos >= cutoff_pos` and trims pooled blocks accordingly.
    pub fn truncate_to_pos(&mut self, cutoff_pos: usize) {
        let keep = self.positions.partition_point(|&p| p < cutoff_pos);
        self.positions.truncate(keep);
        self.k_cache.truncate(keep);
        self.v_cache.truncate(keep);
        self.indexer_k_raw.truncate(keep);
        if let Some(n_keep) = keep.checked_div(self.compress_ratio) {
            self.indexer_k_pool.truncate(n_keep);
        } else {
            self.indexer_k_pool.clear();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        pos: usize,
        k: Vec<f32>,
        v: Vec<f32>,
        k_raw: Option<Vec<f32>>,
        k_norm_weight: Option<&[f32]>,
        rope_theta: f32,
        rope_dim: usize,
        eps: f32,
    ) {
        if self.positions.last().is_some_and(|&last| pos <= last) {
            self.truncate_to_pos(pos);
        }
        self.positions.push(pos);
        if kv_f16_rounding() {
            self.k_cache.push(k.iter().map(|&x| round_to_f16(x)).collect());
            self.v_cache.push(v.iter().map(|&x| round_to_f16(x)).collect());
        } else {
            self.k_cache.push(k);
            self.v_cache.push(v);
        }
        if let Some(raw) = k_raw {
            self.indexer_k_raw.push(raw);
            let kpool = self.compress_ratio;
            if kpool > 0 {
                while self.indexer_k_raw.len() >= (self.indexer_k_pool.len() + 1) * kpool {
                    let b = self.indexer_k_pool.len();
                    let start = b * kpool;
                    let dim = self.indexer_k_raw[start].len();
                    let mut mean = vec![0.0f32; dim];
                    let inv = 1.0f32 / (kpool as f32);
                    for m in 0..kpool {
                        let r = &self.indexer_k_raw[start + m];
                        for i in 0..dim {
                            mean[i] += r[i];
                        }
                    }
                    for v in &mut mean {
                        *v *= inv;
                    }
                    let mut pooled = vec![0.0f32; dim];
                    rms_norm(&mean, k_norm_weight, eps, &mut pooled);
                    let block_pos = self.positions[start];
                    rope_neox_inplace(&mut pooled, block_pos, rope_theta, rope_dim, None);
                    self.indexer_k_pool.push(pooled);
                }
            }
        }
    }
}

/// Complete mutable runtime state for `CpuQwen4Model`, supporting exact snapshot/restore rollback.
#[derive(Clone, Debug)]
pub struct CpuQwen4State {
    /// Per trunk layer (`0..n_trunk_layers`): `Some` on GDN layers, `None` on QSA layers.
    pub gdn_states: Vec<Option<GdnLayerState>>,
    /// Per trunk layer (`0..n_trunk_layers`): `Some([ple_conv_history * hc_dim])` on PLE layers.
    pub ple_conv_states: Vec<Option<Vec<f32>>>,
    /// Per trunk layer (`0..n_trunk_layers`): `Some` on QSA layers, `None` on GDN layers.
    pub qsa_caches: Vec<Option<QsaLayerCache>>,
    /// Separate QSA KV + indexer cache for built-in MTP `blk.{n_trunk_layers}`.
    pub mtp_qsa_cache: Option<QsaLayerCache>,
    /// Sequence of tokens processed by the trunk so far (used for PLE n-gram hashing).
    pub token_history: Vec<u32>,
    /// Debug taps: when `Some`, each trunk forward replaces the contents with the residual
    /// streams `res_hc [hc_dim]` after every attention and FFN block (2 per layer, in order),
    /// followed by the collapsed pre-LM-head hidden state `[hidden_size]`.
    pub taps: Option<Vec<Vec<f32>>>,
}

/// Opaque snapshot of `CpuQwen4State` for bit-exact speculative verify rollback.
#[derive(Clone, Debug)]
pub struct CpuQwen4Snapshot {
    state: CpuQwen4State,
}

impl CpuQwen4State {
    pub fn new(config: &Qwen4Config) -> Self {
        let conv_channels = config.ssm_conv_channels();
        let conv_hist = config.ssm_conv_history();
        let ssm_state_len =
            config.ssm_time_step_rank * config.ssm_state_size * config.ssm_state_size;
        let ple_state_len = config.ple_conv_history() * config.hc_dim();

        let mut gdn_states = Vec::with_capacity(config.n_trunk_layers);
        let mut ple_conv_states = Vec::with_capacity(config.n_trunk_layers);
        let mut qsa_caches = Vec::with_capacity(config.n_trunk_layers);

        for lcfg in config.layers.iter().take(config.n_trunk_layers) {
            if lcfg.is_recurrent {
                gdn_states.push(Some(GdnLayerState {
                    conv_state: vec![0.0f32; conv_hist * conv_channels],
                    ssm_state: vec![0.0f32; ssm_state_len],
                }));
                qsa_caches.push(None);
            } else {
                gdn_states.push(None);
                qsa_caches.push(Some(QsaLayerCache::new(lcfg.compress_ratio)));
            }
            if lcfg.has_ple {
                ple_conv_states.push(Some(vec![0.0f32; ple_state_len]));
            } else {
                ple_conv_states.push(None);
            }
        }

        let mtp_qsa_cache = if config.has_mtp() {
            let ratio = config.layers[config.n_trunk_layers].compress_ratio;
            Some(QsaLayerCache::new(ratio))
        } else {
            None
        };

        Self {
            gdn_states,
            ple_conv_states,
            qsa_caches,
            mtp_qsa_cache,
            token_history: Vec::new(),
            taps: None,
        }
    }

    pub fn seq_len(&self) -> usize {
        self.token_history.len()
    }

    pub fn token_history(&self) -> &[u32] {
        &self.token_history
    }

    pub fn snapshot(&self) -> CpuQwen4Snapshot {
        CpuQwen4Snapshot {
            state: self.clone(),
        }
    }

    pub fn restore(&mut self, snapshot: &CpuQwen4Snapshot) {
        *self = snapshot.state.clone();
    }

    pub fn reset(&mut self) {
        for g in self.gdn_states.iter_mut().flatten() {
            g.conv_state.fill(0.0);
            g.ssm_state.fill(0.0);
        }
        for p in self.ple_conv_states.iter_mut().flatten() {
            p.fill(0.0);
        }
        for q in self.qsa_caches.iter_mut().flatten() {
            q.clear();
        }
        if let Some(m) = &mut self.mtp_qsa_cache {
            m.clear();
        }
        self.token_history.clear();
    }

    pub fn mtp_truncate_to(&mut self, cutoff_pos: usize) {
        if let Some(m) = &mut self.mtp_qsa_cache {
            m.truncate_to_pos(cutoff_pos);
        }
    }
}

/// Bit-accurate FP32 CPU reference implementation for Qwen4-35B-A3B (`qwen4exp`).
pub struct CpuQwen4Model {
    gguf: Arc<GgufFile>,
    config: Qwen4Config,
    ple_hasher: Option<PleHasher>,
    token_embd: TensorRef,
    output_hc: HcWeights,
    output_weight: Option<TensorRef>,
    trunk_layers: Vec<Qwen4LayerWeights>,
    mtp: Option<Qwen4MtpWeights>,
}

impl CpuQwen4Model {
    pub fn from_gguf(gguf: Arc<GgufFile>) -> Result<Self> {
        let config = Qwen4Config::from_gguf(&gguf)?;
        let d = config.hidden_size;
        let hc = config.hc_count;
        let hc_dim = config.hc_dim();
        let hc_lr = config.hc_low_rank;

        let ple_hasher = if config.has_ple() {
            Some(PleHasher::from_config(&config)?)
        } else {
            None
        };

        let token_embd = TensorRef::from_info(gguf.require_tensor("token_embd.weight")?);
        token_embd.check_2d("token_embd.weight", d, config.vocab_size)?;

        let output_weight = match gguf.tensor("output.weight") {
            Some(info) => {
                let tr = TensorRef::from_info(info);
                tr.check_2d("output.weight", d, config.vocab_size)?;
                Some(tr)
            }
            None => None,
        };

        let output_hc = load_hc_weights(
            &gguf,
            "output_hc_norm.weight",
            None,
            "output_hc_down.weight",
            None,
            "output_hc_up.weight",
            hc_dim,
            hc_lr,
            hc,
        )?;

        let mut trunk_layers = Vec::with_capacity(config.n_trunk_layers);
        for i in 0..config.n_trunk_layers {
            trunk_layers.push(load_layer_weights(&gguf, &config, i)?);
        }

        let mtp = if config.has_mtp() {
            let m = config.n_trunk_layers;
            let enorm = load_1d_checked(&gguf, &format!("blk.{m}.nextn.enorm.weight"), d)?;
            let hnorm = load_1d_checked(&gguf, &format!("blk.{m}.nextn.hnorm.weight"), hc_dim)?;
            let eh_proj_name = format!("blk.{m}.nextn.eh_proj.weight");
            let eh_proj = TensorRef::from_info(gguf.require_tensor(&eh_proj_name)?);
            eh_proj.check_2d(&eh_proj_name, 2 * d, d)?;

            let layer = load_layer_weights(&gguf, &config, m)?;
            let hc_head = load_hc_weights(
                &gguf,
                &format!("blk.{m}.nextn.hc_head_norm.weight"),
                None,
                &format!("blk.{m}.nextn.hc_head_down.weight"),
                None,
                &format!("blk.{m}.nextn.hc_head_up.weight"),
                hc_dim,
                hc_lr,
                hc,
            )?;

            Some(Qwen4MtpWeights {
                enorm,
                hnorm,
                eh_proj,
                layer,
                hc_head,
            })
        } else {
            None
        };

        Ok(Self {
            gguf,
            config,
            ple_hasher,
            token_embd,
            output_hc,
            output_weight,
            trunk_layers,
            mtp,
        })
    }

    pub fn config(&self) -> &Qwen4Config {
        &self.config
    }

    pub fn gguf(&self) -> &GgufFile {
        &self.gguf
    }

    pub fn ple_hasher(&self) -> Option<&PleHasher> {
        self.ple_hasher.as_ref()
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Returns raw `token_embd[token_id]` with NO `sqrt(hidden_size)` scaling.
    pub fn embedding_vector(&self, token_id: u32) -> Result<Vec<f32>> {
        let idx = token_id as usize;
        if idx >= self.config.vocab_size {
            return Err(CoreError::TokenOutOfRange {
                token_id,
                vocab_size: self.config.vocab_size,
            });
        }
        let d = self.config.hidden_size;
        let row_bytes = self.token_embd.ggml_type.row_byte_size(d as u64)?;
        let raw = self.token_embd.bytes(&self.gguf);
        let row = &raw[idx * row_bytes..(idx + 1) * row_bytes];
        let mut emb = vec![0.0f32; d];
        dequantize_row(self.token_embd.ggml_type, row, &mut emb)?;
        Ok(emb)
    }

    /// Runs a single token through all trunk layers, updating `state` in-place.
    pub fn forward_token(
        &self,
        token_id: u32,
        pos: usize,
        state: &mut CpuQwen4State,
    ) -> Result<ForwardOutput> {
        if pos != state.token_history.len() {
            return Err(CoreError::InvalidArgument(format!(
                "Qwen4 trunk forward_token expects contiguous pos == state.seq_len() ({}), got {pos}",
                state.token_history.len()
            )));
        }
        if (token_id as usize) >= self.config.vocab_size {
            return Err(CoreError::TokenOutOfRange {
                token_id,
                vocab_size: self.config.vocab_size,
            });
        }

        state.token_history.push(token_id);

        let ple_emb = if let Some(hasher) = &self.ple_hasher {
            let mut buf = vec![0.0f32; hasher.output_dim()];
            hasher.gather_ple_rows_f32(&self.gguf, &state.token_history, pos, 1, &mut buf)?;
            Some(buf)
        } else {
            None
        };

        self.forward_token_with_ple(token_id, pos, ple_emb.as_deref(), state, true)
    }

    /// Like `forward_token`, but skips the LM head (`logits` is empty). Used to prefill long
    /// prompts in the high-precision reference without paying for 248K-row logits per token.
    pub fn forward_token_no_logits(
        &self,
        token_id: u32,
        pos: usize,
        state: &mut CpuQwen4State,
    ) -> Result<ForwardOutput> {
        if pos != state.token_history.len() {
            return Err(CoreError::InvalidArgument(format!(
                "Qwen4 trunk forward_token expects contiguous pos == state.seq_len() ({}), got {pos}",
                state.token_history.len()
            )));
        }
        if (token_id as usize) >= self.config.vocab_size {
            return Err(CoreError::TokenOutOfRange {
                token_id,
                vocab_size: self.config.vocab_size,
            });
        }
        state.token_history.push(token_id);
        let ple_emb = if let Some(hasher) = &self.ple_hasher {
            let mut buf = vec![0.0f32; hasher.output_dim()];
            hasher.gather_ple_rows_f32(&self.gguf, &state.token_history, pos, 1, &mut buf)?;
            Some(buf)
        } else {
            None
        };
        self.forward_token_with_ple(token_id, pos, ple_emb.as_deref(), state, false)
    }

    /// Runs a contiguous slice of tokens starting at `start_pos` (using batch PLE gather).
    pub fn forward_tokens(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut CpuQwen4State,
    ) -> Result<Vec<ForwardOutput>> {
        if start_pos != state.token_history.len() {
            return Err(CoreError::InvalidArgument(format!(
                "Qwen4 trunk forward_tokens expects start_pos == state.seq_len() ({}), got {start_pos}",
                state.token_history.len()
            )));
        }
        for &tok in tokens {
            if (tok as usize) >= self.config.vocab_size {
                return Err(CoreError::TokenOutOfRange {
                    token_id: tok,
                    vocab_size: self.config.vocab_size,
                });
            }
        }
        if tokens.is_empty() {
            return Ok(Vec::new());
        }

        state.token_history.extend_from_slice(tokens);

        let ple_batch = if let Some(hasher) = &self.ple_hasher {
            let ple_dim = hasher.output_dim();
            let mut buf = vec![0.0f32; tokens.len() * ple_dim];
            hasher.gather_ple_rows_f32(
                &self.gguf,
                &state.token_history,
                start_pos,
                tokens.len(),
                &mut buf,
            )?;
            Some((buf, ple_dim))
        } else {
            None
        };

        let mut outputs = Vec::with_capacity(tokens.len());
        for (i, &tok) in tokens.iter().enumerate() {
            let ple_slice = ple_batch
                .as_ref()
                .map(|(buf, dim)| &buf[i * dim..(i + 1) * dim]);
            outputs.push(self.forward_token_with_ple(tok, start_pos + i, ple_slice, state, true)?);
        }
        Ok(outputs)
    }

    /// Runs one step of the built-in MTP speculative drafter (`blk.{n_trunk_layers}`).
    pub fn forward_mtp_step(
        &self,
        token_id: u32,
        pos: usize,
        h_prev: &[f32],
        state: &mut CpuQwen4State,
    ) -> Result<ForwardOutput> {
        let mtp = self.mtp.as_ref().ok_or_else(|| {
            CoreError::InvalidConfig("model does not have built-in MTP layers".into())
        })?;
        let d = self.config.hidden_size;
        let hc = self.config.hc_count;
        let hc_dim = self.config.hc_dim();
        let eps = self.config.rms_norm_eps;

        if h_prev.len() != hc_dim {
            return Err(CoreError::InvalidArgument(format!(
                "MTP h_prev len {} != hc_dim {hc_dim}",
                h_prev.len()
            )));
        }

        let emb = self.embedding_vector(token_id)?;
        let mut e_norm = vec![0.0f32; d];
        rms_norm(&emb, Some(&mtp.enorm), eps, &mut e_norm);

        let mut h_norm = vec![0.0f32; hc_dim];
        grouped_rms_norm(h_prev, &mtp.hnorm, hc, d, eps, &mut h_norm);

        let mut res_hc = vec![0.0f32; hc_dim];
        let mut eh = vec![0.0f32; 2 * d];
        eh[0..d].copy_from_slice(&e_norm);
        for s in 0..hc {
            eh[d..2 * d].copy_from_slice(&h_norm[s * d..(s + 1) * d]);
            matvec_quant(
                mtp.eh_proj.ggml_type,
                mtp.eh_proj.bytes(&self.gguf),
                d,
                2 * d,
                &eh,
                &mut res_hc[s * d..(s + 1) * d],
            )?;
        }

        // HC attn pre-mix -> QSA -> HC attn post-combine
        let mut cur = vec![0.0f32; d];
        let mut inject = vec![0.0f32; hc];
        self.hc_pre_mix(&res_hc, &mtp.layer.hc_attn, &mut cur, Some(&mut inject))?;

        let mtp_cache = state.mtp_qsa_cache.as_mut().ok_or_else(|| {
            CoreError::InvalidConfig("CpuQwen4State missing mtp_qsa_cache".into())
        })?;
        let attn_out = match &mtp.layer.attn {
            AttentionBlock::Qsa(qsa) => self.run_qsa(qsa, &cur, pos, mtp_cache)?,
            AttentionBlock::Gdn(_) => {
                return Err(CoreError::InvalidConfig(
                    "MTP layer cannot be recurrent GDN".into(),
                ));
            }
        };
        hc_post_combine(&mut res_hc, &attn_out, &inject, hc, d);

        // HC ffn pre-mix -> MoE + Shared Expert -> HC ffn post-combine
        self.hc_pre_mix(&res_hc, &mtp.layer.hc_ffn, &mut cur, Some(&mut inject))?;
        let ffn_out = self.run_moe(&mtp.layer.moe, &cur)?;
        hc_post_combine(&mut res_hc, &ffn_out, &inject, hc, d);

        let h_nextn = res_hc.clone();
        self.hc_pre_mix(&res_hc, &mtp.hc_head, &mut cur, None)?;
        let logits = self.compute_logits(&cur)?;

        Ok(ForwardOutput { logits, h_nextn })
    }

    fn forward_token_with_ple(
        &self,
        token_id: u32,
        pos: usize,
        ple_emb: Option<&[f32]>,
        state: &mut CpuQwen4State,
        want_logits: bool,
    ) -> Result<ForwardOutput> {
        let d = self.config.hidden_size;
        let hc = self.config.hc_count;
        let hc_dim = self.config.hc_dim();
        let mut taps = state.taps.take().map(|mut t| {
            t.clear();
            t
        });

        // 4.1 Token embedding (NO sqrt(d)) -> replicate across hc streams
        let emb = self.embedding_vector(token_id)?;
        let mut res_hc = vec![0.0f32; hc_dim];
        for s in 0..hc {
            res_hc[s * d..(s + 1) * d].copy_from_slice(&emb);
        }

        let mut cur = vec![0.0f32; d];
        let mut inject = vec![0.0f32; hc];

        for (layer_idx, lw) in self.trunk_layers.iter().enumerate() {
            // 4.3 PLE fusion (only on layers in ple.layers, e.g. layer 1)
            if let Some(ple_w) = &lw.ple {
                let pe = ple_emb.ok_or_else(|| {
                    CoreError::InvalidConfig("PLE layer encountered without PLE embedding".into())
                })?;
                let ple_state = state.ple_conv_states[layer_idx].as_mut().ok_or_else(|| {
                    CoreError::InvalidConfig(format!("missing PLE conv state for layer {layer_idx}"))
                })?;
                self.run_ple_fusion(ple_w, pe, &mut res_hc, ple_state)?;
            }

            // 4.4 HC attn pre-mix
            self.hc_pre_mix(&res_hc, &lw.hc_attn, &mut cur, Some(&mut inject))?;

            // 4.5 GDN or 4.6 QSA
            let attn_out = match &lw.attn {
                AttentionBlock::Gdn(gdn) => {
                    let gdn_state = state.gdn_states[layer_idx].as_mut().ok_or_else(|| {
                        CoreError::InvalidConfig(format!("missing GDN state for layer {layer_idx}"))
                    })?;
                    self.run_gdn(gdn, &cur, gdn_state)?
                }
                AttentionBlock::Qsa(qsa) => {
                    let qsa_cache = state.qsa_caches[layer_idx].as_mut().ok_or_else(|| {
                        CoreError::InvalidConfig(format!("missing QSA cache for layer {layer_idx}"))
                    })?;
                    self.run_qsa(qsa, &cur, pos, qsa_cache)?
                }
            };

            // 4.4 HC attn post-combine
            hc_post_combine(&mut res_hc, &attn_out, &inject, hc, d);
            if let Some(t) = taps.as_mut() {
                t.push(res_hc.clone());
            }

            // 4.4 HC ffn pre-mix -> 4.7 MoE + Shared Expert -> HC ffn post-combine
            self.hc_pre_mix(&res_hc, &lw.hc_ffn, &mut cur, Some(&mut inject))?;
            let ffn_out = self.run_moe(&lw.moe, &cur)?;
            hc_post_combine(&mut res_hc, &ffn_out, &inject, hc, d);
            if let Some(t) = taps.as_mut() {
                t.push(res_hc.clone());
            }
        }

        // 4.8 Final head
        let h_nextn = res_hc.clone();
        self.hc_pre_mix(&res_hc, &self.output_hc, &mut cur, None)?;
        if let Some(mut t) = taps {
            t.push(cur.clone());
            state.taps = Some(t);
        }
        let logits = if want_logits {
            self.compute_logits(&cur)?
        } else {
            Vec::new()
        };

        Ok(ForwardOutput { logits, h_nextn })
    }

    fn run_ple_fusion(
        &self,
        pw: &PleFusionWeights,
        ple_emb: &[f32],
        res_hc: &mut [f32],
        ple_conv_state: &mut [f32],
    ) -> Result<()> {
        let d = self.config.hidden_size;
        let hc = self.config.hc_count;
        let hc_dim = self.config.hc_dim();
        let ple_dim = self.config.ple_dim();
        let eps = self.config.rms_norm_eps;

        let mut key_raw = vec![0.0f32; hc_dim];
        matvec_quant(
            pw.ple_key.ggml_type,
            pw.ple_key.bytes(&self.gguf),
            hc_dim,
            ple_dim,
            ple_emb,
            &mut key_raw,
        )?;
        let mut value = vec![0.0f32; d];
        matvec_quant(
            pw.ple_value.ggml_type,
            pw.ple_value.bytes(&self.gguf),
            d,
            ple_dim,
            ple_emb,
            &mut value,
        )?;

        let mut key = vec![0.0f32; hc_dim];
        grouped_rms_norm(&key_raw, &pw.norm_key, hc, d, eps, &mut key);
        let mut query = vec![0.0f32; hc_dim];
        grouped_rms_norm(res_hc, &pw.norm_query, hc, d, eps, &mut query);

        let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();
        let mut gated = vec![0.0f32; hc_dim];
        for s in 0..hc {
            let lo = s * d;
            let mut dot = if ref_f64_accum() {
                dot_f32_f64acc(&key[lo..lo + d], &query[lo..lo + d]) as f32
            } else {
                let mut dot = 0.0f32;
                for i in 0..d {
                    dot += key[lo + i] * query[lo + i];
                }
                dot
            };
            dot *= inv_sqrt_d;
            let sgn = if dot > 0.0 {
                1.0f32
            } else if dot < 0.0 {
                -1.0f32
            } else {
                0.0f32
            };
            let gate_s = sigmoid(sgn * dot.abs().max(PLE_GATE_EPS).sqrt());
            for i in 0..d {
                gated[lo + i] = value[i] * gate_s;
            }
        }

        let mut normed = vec![0.0f32; hc_dim];
        grouped_rms_norm(&gated, &pw.norm_conv, hc, d, eps, &mut normed);

        let kern = self.config.ple_conv_kernel;
        let dil = self.config.ple_conv_dilation();
        let hist = self.config.ple_conv_history();
        let mut conv_out = vec![0.0f32; hc_dim];

        for c in 0..hc_dim {
            let mut acc = 0.0f32;
            let w_base = c * kern;
            for k in 0..kern {
                let tap = k * dil;
                let x_val = if tap < hist {
                    ple_conv_state[tap * hc_dim + c]
                } else {
                    normed[c]
                };
                acc += pw.conv1d[w_base + k] * x_val;
            }
            conv_out[c] = silu(acc);
        }

        if hist > 0 {
            ple_conv_state.copy_within(hc_dim..hist * hc_dim, 0);
            ple_conv_state[(hist - 1) * hc_dim..hist * hc_dim].copy_from_slice(&normed);
        }

        for c in 0..hc_dim {
            res_hc[c] = res_hc[c] + gated[c] + conv_out[c];
        }
        Ok(())
    }

    fn hc_pre_mix(
        &self,
        res_hc: &[f32],
        hw: &HcWeights,
        cur_out: &mut [f32],
        inject_out: Option<&mut [f32]>,
    ) -> Result<()> {
        let d = self.config.hidden_size;
        let hc = self.config.hc_count;
        let hc_dim = self.config.hc_dim();
        let hc_lr = self.config.hc_low_rank;
        let inv_hc = 1.0f32 / (hc as f32);

        let mut xn = vec![0.0f32; hc_dim];
        grouped_rms_norm(res_hc, &hw.norm, hc, d, self.config.rms_norm_eps, &mut xn);

        let mut lo = vec![0.0f32; hc_lr];
        match &hw.down_proj {
            HcDownProj::Merged(w) => {
                let mut lo_inj = vec![0.0f32; hc_lr + hc];
                matvec_quant(
                    w.ggml_type,
                    w.bytes(&self.gguf),
                    hc_lr + hc,
                    hc_dim,
                    &xn,
                    &mut lo_inj,
                )?;
                for i in 0..hc_lr {
                    lo[i] = silu(inv_hc * lo_inj[i]);
                }
                if let Some(inj) = inject_out {
                    for s in 0..hc {
                        inj[s] = inv_hc * lo_inj[hc_lr + s];
                    }
                }
            }
            HcDownProj::Split { down, inject } => {
                matvec_quant(
                    down.ggml_type,
                    down.bytes(&self.gguf),
                    hc_lr,
                    hc_dim,
                    &xn,
                    &mut lo,
                )?;
                for v in &mut lo {
                    *v = silu(inv_hc * *v);
                }
                if let Some(inj_out) = inject_out {
                    let w_inj = inject.as_ref().ok_or_else(|| {
                        CoreError::InvalidConfig("missing hc inject weight".into())
                    })?;
                    matvec_quant(
                        w_inj.ggml_type,
                        w_inj.bytes(&self.gguf),
                        hc,
                        hc_dim,
                        &xn,
                        inj_out,
                    )?;
                    for v in inj_out.iter_mut() {
                        *v *= inv_hc;
                    }
                }
            }
        }

        let mut gate = vec![0.0f32; hc_dim];
        matvec_quant(
            hw.up.ggml_type,
            hw.up.bytes(&self.gguf),
            hc_dim,
            hc_lr,
            &lo,
            &mut gate,
        )?;

        for (j, slot) in cur_out.iter_mut().enumerate().take(d) {
            let mut sum = 0.0f32;
            for s in 0..hc {
                let idx = s * d + j;
                sum += xn[idx] * sigmoid(gate[idx]);
            }
            *slot = inv_hc * sum;
        }
        Ok(())
    }

    fn run_gdn(
        &self,
        gw: &GdnWeights,
        cur: &[f32],
        state: &mut GdnLayerState,
    ) -> Result<Vec<f32>> {
        let d = self.config.hidden_size;
        let head_dim = self.config.ssm_state_size;
        let h_k = self.config.ssm_group_count;
        let h_v = self.config.ssm_time_step_rank;
        let key_dim = self.config.ssm_key_dim();
        let value_dim = self.config.ssm_value_dim();
        let conv_channels = self.config.ssm_conv_channels();
        let d_conv = self.config.ssm_conv_kernel;
        let conv_hist = self.config.ssm_conv_history();
        let eps = self.config.rms_norm_eps;

        // 1. QKV + Z projection
        let mut qkv_mixed = vec![0.0f32; conv_channels];
        let mut z = vec![0.0f32; value_dim];
        match &gw.qkv_gate {
            GdnQkvGate::Merged(w) => {
                let mut qkvz = vec![0.0f32; conv_channels + value_dim];
                matvec_quant(
                    w.ggml_type,
                    w.bytes(&self.gguf),
                    conv_channels + value_dim,
                    d,
                    cur,
                    &mut qkvz,
                )?;
                qkv_mixed.copy_from_slice(&qkvz[0..conv_channels]);
                z.copy_from_slice(&qkvz[conv_channels..conv_channels + value_dim]);
            }
            GdnQkvGate::Split { qkv, gate } => {
                matvec_quant(
                    qkv.ggml_type,
                    qkv.bytes(&self.gguf),
                    conv_channels,
                    d,
                    cur,
                    &mut qkv_mixed,
                )?;
                matvec_quant(
                    gate.ggml_type,
                    gate.bytes(&self.gguf),
                    value_dim,
                    d,
                    cur,
                    &mut z,
                )?;
            }
        }

        // 2. Beta and decay gate g
        let mut beta_raw = vec![0.0f32; h_v];
        let mut alpha_raw = vec![0.0f32; h_v];
        match &gw.beta_alpha {
            GdnBetaAlpha::Merged(w) => {
                let mut ba = vec![0.0f32; 2 * h_v];
                matvec_quant(w.ggml_type, w.bytes(&self.gguf), 2 * h_v, d, cur, &mut ba)?;
                beta_raw.copy_from_slice(&ba[0..h_v]);
                alpha_raw.copy_from_slice(&ba[h_v..2 * h_v]);
            }
            GdnBetaAlpha::Split { beta, alpha } => {
                matvec_quant(
                    beta.ggml_type,
                    beta.bytes(&self.gguf),
                    h_v,
                    d,
                    cur,
                    &mut beta_raw,
                )?;
                matvec_quant(
                    alpha.ggml_type,
                    alpha.bytes(&self.gguf),
                    h_v,
                    d,
                    cur,
                    &mut alpha_raw,
                )?;
            }
        }

        let mut beta = vec![0.0f32; h_v];
        let mut g = vec![0.0f32; h_v];
        for h in 0..h_v {
            beta[h] = sigmoid(beta_raw[h]);
            g[h] = softplus(alpha_raw[h] + gw.dt_bias[h]) * gw.ssm_a[h];
        }

        // 3. Causal depthwise conv1d + SiLU
        let mut conv_out = vec![0.0f32; conv_channels];
        for c in 0..conv_channels {
            let w_base = c * d_conv;
            let mut acc = 0.0f32;
            for k in 0..conv_hist {
                acc += gw.conv1d[w_base + k] * state.conv_state[k * conv_channels + c];
            }
            acc += gw.conv1d[w_base + conv_hist] * qkv_mixed[c];
            conv_out[c] = silu(acc);
        }

        if conv_hist > 0 {
            state
                .conv_state
                .copy_within(conv_channels..conv_hist * conv_channels, 0);
            state.conv_state[(conv_hist - 1) * conv_channels..conv_hist * conv_channels]
                .copy_from_slice(&qkv_mixed);
        }

        // 4. Split Q, K, V and apply L2 norm (NOT RMSNorm) to Q and K
        let (q_slice, rest) = conv_out.split_at_mut(key_dim);
        let (k_slice, v_slice) = rest.split_at_mut(key_dim);

        for hk in 0..h_k {
            let qh = &mut q_slice[hk * head_dim..(hk + 1) * head_dim];
            let q_sq: f32 = qh.iter().map(|&x| x * x).sum();
            let q_inv = 1.0f32 / (q_sq + eps).sqrt();
            for x in qh.iter_mut() {
                *x *= q_inv;
            }

            let kh = &mut k_slice[hk * head_dim..(hk + 1) * head_dim];
            let k_sq: f32 = kh.iter().map(|&x| x * x).sum();
            let k_inv = 1.0f32 / (k_sq + eps).sqrt();
            for x in kh.iter_mut() {
                *x *= k_inv;
            }
        }

        // 5. Gated DeltaNet recurrence (CRITICAL: hk = hv % H_k!)
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut gdn_out = vec![0.0f32; value_dim];
        let head_state_elems = head_dim * head_dim;

        for hv in 0..h_v {
            let hk = hv % h_k;
            let decay = g[hv].exp();
            let beta_h = beta[hv];
            let q_vec = &q_slice[hk * head_dim..(hk + 1) * head_dim];
            let k_vec = &k_slice[hk * head_dim..(hk + 1) * head_dim];
            let v_vec = &v_slice[hv * head_dim..(hv + 1) * head_dim];
            let s_head =
                &mut state.ssm_state[hv * head_state_elems..(hv + 1) * head_state_elems];
            let out_h = &mut gdn_out[hv * head_dim..(hv + 1) * head_dim];

            for j in 0..head_dim {
                let row = &mut s_head[j * head_dim..(j + 1) * head_dim];
                let mut kv = 0.0f32;
                for i in 0..head_dim {
                    let decayed = row[i] * decay;
                    row[i] = decayed;
                    kv += decayed * k_vec[i];
                }
                let delta = (v_vec[j] - kv) * beta_h;
                let mut out_acc = 0.0f32;
                for i in 0..head_dim {
                    let updated = row[i] + k_vec[i] * delta;
                    row[i] = updated;
                    out_acc += updated * q_vec[i];
                }
                out_h[j] = scale * out_acc;
            }
        }

        // 6. Sigmoid-gated RMSNorm (sigmoid, NOT SiLU!)
        let mut attn_out_norm = vec![0.0f32; value_dim];
        let mut norm_tmp = vec![0.0f32; head_dim];
        for hv in 0..h_v {
            let lo = hv * head_dim;
            let hi = lo + head_dim;
            rms_norm(&gdn_out[lo..hi], Some(&gw.ssm_norm), eps, &mut norm_tmp);
            for j in 0..head_dim {
                attn_out_norm[lo + j] = norm_tmp[j] * sigmoid(z[lo + j]);
            }
        }

        // 7. Output projection
        let mut out = vec![0.0f32; d];
        matvec_quant(
            gw.ssm_out.ggml_type,
            gw.ssm_out.bytes(&self.gguf),
            d,
            value_dim,
            &attn_out_norm,
            &mut out,
        )?;
        Ok(out)
    }

    fn run_qsa(
        &self,
        qw: &QsaWeights,
        cur: &[f32],
        pos: usize,
        cache: &mut QsaLayerCache,
    ) -> Result<Vec<f32>> {
        let d = self.config.hidden_size;
        let n_heads = self.config.n_heads;
        let n_kv = self.config.n_kv_heads;
        let hd = self.config.head_dim;
        let vd = self.config.value_dim;
        let eps = self.config.rms_norm_eps;
        let rope_dim = self.config.rope_dim;
        let rope_theta = self.config.rope_theta;

        // 1. Q + Gate (interleaved per head), K, V projections
        let mut qcur_full = vec![0.0f32; n_heads * 2 * hd];
        matvec_quant(
            qw.attn_q.ggml_type,
            qw.attn_q.bytes(&self.gguf),
            n_heads * 2 * hd,
            d,
            cur,
            &mut qcur_full,
        )?;
        let mut q = vec![0.0f32; n_heads * hd];
        let mut gate = vec![0.0f32; n_heads * hd];
        for h in 0..n_heads {
            let src = h * 2 * hd;
            q[h * hd..(h + 1) * hd].copy_from_slice(&qcur_full[src..src + hd]);
            gate[h * hd..(h + 1) * hd].copy_from_slice(&qcur_full[src + hd..src + 2 * hd]);
        }

        let mut k = vec![0.0f32; n_kv * hd];
        matvec_quant(
            qw.attn_k.ggml_type,
            qw.attn_k.bytes(&self.gguf),
            n_kv * hd,
            d,
            cur,
            &mut k,
        )?;
        let mut v = vec![0.0f32; n_kv * vd];
        matvec_quant(
            qw.attn_v.ggml_type,
            qw.attn_v.bytes(&self.gguf),
            n_kv * vd,
            d,
            cur,
            &mut v,
        )?;

        // 2 & 3. Per-head Q/K RMSNorm + partial NeoX/IMRoPE
        let mut norm_tmp = vec![0.0f32; hd];
        for h in 0..n_heads {
            let qh = &mut q[h * hd..(h + 1) * hd];
            rms_norm(qh, Some(&qw.attn_q_norm), eps, &mut norm_tmp);
            qh.copy_from_slice(&norm_tmp);
            rope_neox_inplace(qh, pos, rope_theta, rope_dim, None);
        }
        for kv in 0..n_kv {
            let kh = &mut k[kv * hd..(kv + 1) * hd];
            rms_norm(kh, Some(&qw.attn_k_norm), eps, &mut norm_tmp);
            kh.copy_from_slice(&norm_tmp);
            rope_neox_inplace(kh, pos, rope_theta, rope_dim, None);
        }

        // 4. Always compute & cache raw indexer key when indexer is present
        let k_raw = if let Some(idx_w) = &qw.indexer {
            let mut kr = vec![0.0f32; self.config.indexer_head_dim];
            matvec_quant(
                idx_w.k_proj.ggml_type,
                idx_w.k_proj.bytes(&self.gguf),
                self.config.indexer_head_dim,
                d,
                cur,
                &mut kr,
            )?;
            Some(kr)
        } else {
            None
        };
        let k_norm_ref = qw.indexer.as_ref().map(|iw| iw.k_norm.as_slice());
        cache.push(pos, k, v, k_raw, k_norm_ref, rope_theta, rope_dim, eps);

        // Select causal KV indices (dense when L <= indexer_top_k + kpool - 1, else Lightning Indexer)
        let l_causal = cache.len();
        let kpool = cache.compress_ratio;
        let selected_indices: Vec<usize> = if let (Some(idx_w), true) = (&qw.indexer, kpool > 0) {
            let n_complete = l_causal / kpool;
            let n_top_pool = self.config.indexer_top_k / kpool;
            if l_causal < self.config.indexer_top_k + kpool || n_complete <= n_top_pool {
                (0..l_causal).collect()
            } else {
                let idx_nh = self.config.indexer_n_heads;
                let idx_hd = self.config.indexer_head_dim;
                let mut q_idx = vec![0.0f32; idx_nh * idx_hd];
                matvec_quant(
                    idx_w.q_proj.ggml_type,
                    idx_w.q_proj.bytes(&self.gguf),
                    idx_nh * idx_hd,
                    d,
                    cur,
                    &mut q_idx,
                )?;
                let mut q_tmp = vec![0.0f32; idx_hd];
                for ih in 0..idx_nh {
                    let qh = &mut q_idx[ih * idx_hd..(ih + 1) * idx_hd];
                    rms_norm(qh, Some(&idx_w.q_norm), eps, &mut q_tmp);
                    qh.copy_from_slice(&q_tmp);
                    rope_neox_inplace(qh, pos, rope_theta, rope_dim, None);
                }

                let idx_scale = 1.0f32 / (idx_hd as f32).sqrt();
                let mut block_scores: Vec<(usize, f32)> = Vec::with_capacity(n_complete);
                for (b, kp) in cache.indexer_k_pool.iter().enumerate().take(n_complete) {
                    let mut sum_relu = 0.0f32;
                    for ih in 0..idx_nh {
                        let qh = &q_idx[ih * idx_hd..(ih + 1) * idx_hd];
                        let mut dot = 0.0f32;
                        for i in 0..idx_hd {
                            dot += qh[i] * kp[i];
                        }
                        if dot > 0.0 {
                            sum_relu += dot;
                        }
                    }
                    block_scores.push((b, sum_relu * idx_scale));
                }

                block_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let mut top_blocks: Vec<usize> = block_scores[..n_top_pool]
                    .iter()
                    .map(|&(b, _)| b)
                    .collect();
                top_blocks.sort_unstable();

                let tail_start = n_complete * kpool;
                let mut indices = Vec::with_capacity(n_top_pool * kpool + (l_causal - tail_start));
                for b in top_blocks {
                    let base = b * kpool;
                    for m in 0..kpool {
                        indices.push(base + m);
                    }
                }
                for tail_idx in tail_start..l_causal {
                    indices.push(tail_idx);
                }
                indices
            }
        } else {
            (0..l_causal).collect()
        };

        // 5. GQA attention + sigmoid output gate + O-proj
        let group_size = n_heads / n_kv;
        let kq_scale = 1.0f32 / (hd as f32).sqrt();
        let mut attn_gated = vec![0.0f32; n_heads * vd];
        let mut scores = vec![0.0f32; selected_indices.len()];

        for h in 0..n_heads {
            let kv_h = h / group_size;
            let qh = &q[h * hd..(h + 1) * hd];
            for (si, &c_idx) in selected_indices.iter().enumerate() {
                let kh = &cache.k_cache[c_idx][kv_h * hd..(kv_h + 1) * hd];
                let mut dot = 0.0f32;
                for j in 0..hd {
                    dot += qh[j] * kh[j];
                }
                scores[si] = dot * kq_scale;
            }
            softmax_inplace(&mut scores);

            let out_h = &mut attn_gated[h * vd..(h + 1) * vd];
            for (si, &c_idx) in selected_indices.iter().enumerate() {
                let w = scores[si];
                let vh = &cache.v_cache[c_idx][kv_h * vd..(kv_h + 1) * vd];
                for j in 0..vd {
                    out_h[j] += w * vh[j];
                }
            }
            let gate_h = &gate[h * vd..(h + 1) * vd];
            for j in 0..vd {
                out_h[j] *= sigmoid(gate_h[j]);
            }
        }

        let mut out = vec![0.0f32; d];
        matvec_quant(
            qw.attn_output.ggml_type,
            qw.attn_output.bytes(&self.gguf),
            d,
            n_heads * vd,
            &attn_gated,
            &mut out,
        )?;
        Ok(out)
    }

    fn run_moe(&self, mw: &Qwen4MoeWeights, cur: &[f32]) -> Result<Vec<f32>> {
        let d = self.config.hidden_size;
        let n_exp = self.config.n_experts;
        let top_k = self.config.n_experts_used;
        let moe_ff = self.config.expert_ff;
        let sh_ff = self.config.shared_expert_ff;

        // 1. Router
        let mut router_probs = vec![0.0f32; n_exp];
        matvec_quant(
            mw.router.ggml_type,
            mw.router.bytes(&self.gguf),
            n_exp,
            d,
            cur,
            &mut router_probs,
        )?;
        softmax_inplace(&mut router_probs);

        let mut ranked: Vec<(usize, f32)> = router_probs.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let sum_top: f32 = ranked[..top_k].iter().map(|&(_, p)| p).sum();
        let denom = sum_top.max(MOE_RENORM_EPS);

        // 2. Routed SwiGLU experts (one worker thread per expert in the threaded reference mode;
        // the weighted sum is always accumulated in rank order).
        let mut ffn_out = vec![0.0f32; d];
        let down_row_bytes = mw.down_exps.ggml_type.row_byte_size(moe_ff as u64)?;
        let down_exp_bytes = down_row_bytes * d;
        let down_all = mw.down_exps.bytes(&self.gguf);

        let expert_out = |exp_id: usize| -> Result<Vec<f32>> {
            let mut exp_gate = vec![0.0f32; moe_ff];
            let mut exp_up = vec![0.0f32; moe_ff];
            let mut exp_down = vec![0.0f32; d];
            match &mw.gate_up {
                MoeGateUp::Fused(gu) => {
                    let gu_rb = gu.ggml_type.row_byte_size(d as u64)?;
                    let exp_stride = gu_rb * (2 * moe_ff);
                    let exp_slice =
                        &gu.bytes(&self.gguf)[exp_id * exp_stride..(exp_id + 1) * exp_stride];
                    let g_slice = &exp_slice[0..gu_rb * moe_ff];
                    let u_slice = &exp_slice[gu_rb * moe_ff..gu_rb * (2 * moe_ff)];
                    matvec_quant(gu.ggml_type, g_slice, moe_ff, d, cur, &mut exp_gate)?;
                    matvec_quant(gu.ggml_type, u_slice, moe_ff, d, cur, &mut exp_up)?;
                }
                MoeGateUp::Split { gate, up } => {
                    let g_rb = gate.ggml_type.row_byte_size(d as u64)?;
                    let u_rb = up.ggml_type.row_byte_size(d as u64)?;
                    let g_stride = g_rb * moe_ff;
                    let u_stride = u_rb * moe_ff;
                    let g_slice =
                        &gate.bytes(&self.gguf)[exp_id * g_stride..(exp_id + 1) * g_stride];
                    let u_slice =
                        &up.bytes(&self.gguf)[exp_id * u_stride..(exp_id + 1) * u_stride];
                    matvec_quant(gate.ggml_type, g_slice, moe_ff, d, cur, &mut exp_gate)?;
                    matvec_quant(up.ggml_type, u_slice, moe_ff, d, cur, &mut exp_up)?;
                }
            }
            for j in 0..moe_ff {
                exp_gate[j] = silu(exp_gate[j]) * exp_up[j];
            }
            let d_slice = &down_all[exp_id * down_exp_bytes..(exp_id + 1) * down_exp_bytes];
            matvec_quant(
                mw.down_exps.ggml_type,
                d_slice,
                d,
                moe_ff,
                &exp_gate,
                &mut exp_down,
            )?;
            Ok(exp_down)
        };

        let outs: Vec<Result<Vec<f32>>> = if ref_threads() > 1 {
            std::thread::scope(|sc| {
                let handles: Vec<_> = ranked[..top_k]
                    .iter()
                    .map(|&(exp_id, _)| {
                        let f = &expert_out;
                        sc.spawn(move || f(exp_id))
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().expect("moe worker")).collect()
            })
        } else {
            ranked[..top_k].iter().map(|&(exp_id, _)| expert_out(exp_id)).collect()
        };
        for (&(_, prob), out) in ranked[..top_k].iter().zip(outs) {
            let exp_down = out?;
            let w_k = prob / denom;
            for j in 0..d {
                ffn_out[j] += w_k * exp_down[j];
            }
        }

        // 3. Shared expert + scalar sigmoid gate
        let mut sh_g = vec![0.0f32; sh_ff];
        let mut sh_u = vec![0.0f32; sh_ff];
        let mut sh_out = vec![0.0f32; d];
        matvec_quant(
            mw.shexp_gate.ggml_type,
            mw.shexp_gate.bytes(&self.gguf),
            sh_ff,
            d,
            cur,
            &mut sh_g,
        )?;
        matvec_quant(
            mw.shexp_up.ggml_type,
            mw.shexp_up.bytes(&self.gguf),
            sh_ff,
            d,
            cur,
            &mut sh_u,
        )?;
        for j in 0..sh_ff {
            sh_g[j] = silu(sh_g[j]) * sh_u[j];
        }
        matvec_quant(
            mw.shexp_down.ggml_type,
            mw.shexp_down.bytes(&self.gguf),
            d,
            sh_ff,
            &sh_g,
            &mut sh_out,
        )?;

        let gate_dot = if ref_f64_accum() {
            dot_f32_f64acc(&mw.shexp_gate_inp[..d], &cur[..d]) as f32
        } else {
            let mut gate_dot = 0.0f32;
            for (&w, &c) in mw.shexp_gate_inp.iter().zip(cur.iter()).take(d) {
                gate_dot += w * c;
            }
            gate_dot
        };
        let sh_gate = sigmoid(gate_dot);
        for j in 0..d {
            ffn_out[j] += sh_gate * sh_out[j];
        }

        Ok(ffn_out)
    }

    fn compute_logits(&self, cur: &[f32]) -> Result<Vec<f32>> {
        let lm_head = self.output_weight.as_ref().unwrap_or(&self.token_embd);
        let d = self.config.hidden_size;
        let vocab = self.config.vocab_size;
        let mut logits = vec![0.0f32; vocab];
        if ref_threads() > 1 || ref_f64_accum() {
            matvec_quant(
                lm_head.ggml_type,
                lm_head.bytes(&self.gguf),
                vocab,
                d,
                cur,
                &mut logits,
            )?;
            return Ok(logits);
        }
        let row_bytes = lm_head.ggml_type.row_byte_size(d as u64)?;
        let lm_bytes = lm_head.bytes(&self.gguf);
        for (v, slot) in logits.iter_mut().enumerate().take(vocab) {
            let row = &lm_bytes[v * row_bytes..(v + 1) * row_bytes];
            *slot = dot_row_f32(lm_head.ggml_type, row, cur)?;
        }
        Ok(logits)
    }
}

fn hc_post_combine(res_hc: &mut [f32], block_out: &[f32], inject: &[f32], hc: usize, d: usize) {
    for (s, &inj) in inject.iter().enumerate().take(hc) {
        let w = 2.0f32 * sigmoid(inj);
        let base = s * d;
        for j in 0..d {
            res_hc[base + j] += w * block_out[j];
        }
    }
}

fn load_1d_checked(gguf: &GgufFile, name: &str, expected_len: usize) -> Result<Vec<f32>> {
    let info = gguf.require_tensor(name)?;
    if info.n_elements() != expected_len {
        return Err(CoreError::TensorShapeMismatch {
            name: name.to_string(),
            expected: format!("[{expected_len}]"),
            got: info.dims,
        });
    }
    Ok(gguf.dequantize_tensor(name)?)
}

#[allow(clippy::too_many_arguments)]
fn load_hc_weights(
    gguf: &GgufFile,
    norm_name: &str,
    merged_down_inject_name: Option<&str>,
    split_down_name: &str,
    split_inject_name: Option<&str>,
    up_name: &str,
    hc_dim: usize,
    hc_lr: usize,
    hc: usize,
) -> Result<HcWeights> {
    let norm = load_1d_checked(gguf, norm_name, hc_dim)?;
    let down_proj = if let Some(merged_name) = merged_down_inject_name {
        if let Some(info) = gguf.tensor(merged_name) {
            let tr = TensorRef::from_info(info);
            tr.check_2d(merged_name, hc_dim, hc_lr + hc)?;
            HcDownProj::Merged(tr)
        } else {
            let down = TensorRef::from_info(gguf.require_tensor(split_down_name)?);
            down.check_2d(split_down_name, hc_dim, hc_lr)?;
            let inject = match split_inject_name {
                Some(inj_name) => {
                    let tr = TensorRef::from_info(gguf.require_tensor(inj_name)?);
                    tr.check_2d(inj_name, hc_dim, hc)?;
                    Some(tr)
                }
                None => None,
            };
            HcDownProj::Split { down, inject }
        }
    } else {
        let down = TensorRef::from_info(gguf.require_tensor(split_down_name)?);
        down.check_2d(split_down_name, hc_dim, hc_lr)?;
        let inject = match split_inject_name {
            Some(inj_name) => {
                let tr = TensorRef::from_info(gguf.require_tensor(inj_name)?);
                tr.check_2d(inj_name, hc_dim, hc)?;
                Some(tr)
            }
            None => None,
        };
        HcDownProj::Split { down, inject }
    };

    let up = TensorRef::from_info(gguf.require_tensor(up_name)?);
    up.check_2d(up_name, hc_lr, hc_dim)?;

    Ok(HcWeights {
        norm,
        down_proj,
        up,
    })
}

fn load_layer_weights(
    gguf: &GgufFile,
    config: &Qwen4Config,
    layer_idx: usize,
) -> Result<Qwen4LayerWeights> {
    let lcfg = &config.layers[layer_idx];
    let d = config.hidden_size;
    let hc = config.hc_count;
    let hc_dim = config.hc_dim();
    let hc_lr = config.hc_low_rank;

    let ple = if lcfg.has_ple {
        let ple_dim = config.ple_dim();
        let ple_key_name = format!("blk.{layer_idx}.ple_key.weight");
        let ple_key = TensorRef::from_info(gguf.require_tensor(&ple_key_name)?);
        ple_key.check_2d(&ple_key_name, ple_dim, hc_dim)?;

        let ple_val_name = format!("blk.{layer_idx}.ple_value.weight");
        let ple_value = TensorRef::from_info(gguf.require_tensor(&ple_val_name)?);
        ple_value.check_2d(&ple_val_name, ple_dim, d)?;

        let norm_key =
            load_1d_checked(gguf, &format!("blk.{layer_idx}.ple_norm_key.weight"), hc_dim)?;
        let norm_query = load_1d_checked(
            gguf,
            &format!("blk.{layer_idx}.ple_norm_query.weight"),
            hc_dim,
        )?;
        let norm_conv = load_1d_checked(
            gguf,
            &format!("blk.{layer_idx}.ple_norm_conv.weight"),
            hc_dim,
        )?;

        let conv_name = format!("blk.{layer_idx}.ple_conv1d.weight");
        let conv_info = gguf.require_tensor(&conv_name)?;
        if conv_info.dims[0] as usize != config.ple_conv_kernel
            || conv_info.n_elements() != config.ple_conv_kernel * hc_dim
        {
            return Err(CoreError::TensorShapeMismatch {
                name: conv_name,
                expected: format!("[{}, {hc_dim}]", config.ple_conv_kernel),
                got: conv_info.dims,
            });
        }
        let conv1d = gguf.dequantize_tensor(&conv_name)?;

        Some(PleFusionWeights {
            ple_key,
            ple_value,
            norm_key,
            norm_query,
            norm_conv,
            conv1d,
        })
    } else {
        None
    };

    let hc_attn = load_hc_weights(
        gguf,
        &format!("blk.{layer_idx}.hc_attn_norm.weight"),
        Some(&format!("blk.{layer_idx}.hc_attn_down_inject.weight")),
        &format!("blk.{layer_idx}.hc_attn_down.weight"),
        Some(&format!("blk.{layer_idx}.hc_attn_inject.weight")),
        &format!("blk.{layer_idx}.hc_attn_up.weight"),
        hc_dim,
        hc_lr,
        hc,
    )?;

    let attn = if lcfg.is_recurrent {
        let conv_channels = config.ssm_conv_channels();
        let value_dim = config.ssm_value_dim();
        let h_v = config.ssm_time_step_rank;
        let head_dim = config.ssm_state_size;
        let d_conv = config.ssm_conv_kernel;

        let merged_qkvg_name = format!("blk.{layer_idx}.attn_qkv_gate.weight");
        let qkv_gate = if let Some(info) = gguf.tensor(&merged_qkvg_name) {
            let tr = TensorRef::from_info(info);
            tr.check_2d(&merged_qkvg_name, d, conv_channels + value_dim)?;
            GdnQkvGate::Merged(tr)
        } else {
            let qkv_name = format!("blk.{layer_idx}.attn_qkv.weight");
            let qkv = TensorRef::from_info(gguf.require_tensor(&qkv_name)?);
            qkv.check_2d(&qkv_name, d, conv_channels)?;
            let gate_name = format!("blk.{layer_idx}.attn_gate.weight");
            let gate = TensorRef::from_info(gguf.require_tensor(&gate_name)?);
            gate.check_2d(&gate_name, d, value_dim)?;
            GdnQkvGate::Split { qkv, gate }
        };

        let merged_ba_name = format!("blk.{layer_idx}.ssm_beta_alpha.weight");
        let beta_alpha = if let Some(info) = gguf.tensor(&merged_ba_name) {
            let tr = TensorRef::from_info(info);
            tr.check_2d(&merged_ba_name, d, 2 * h_v)?;
            GdnBetaAlpha::Merged(tr)
        } else {
            let b_name = format!("blk.{layer_idx}.ssm_beta.weight");
            let beta = TensorRef::from_info(gguf.require_tensor(&b_name)?);
            beta.check_2d(&b_name, d, h_v)?;
            let a_name = format!("blk.{layer_idx}.ssm_alpha.weight");
            let alpha = TensorRef::from_info(gguf.require_tensor(&a_name)?);
            alpha.check_2d(&a_name, d, h_v)?;
            GdnBetaAlpha::Split { beta, alpha }
        };

        let conv_name = format!("blk.{layer_idx}.ssm_conv1d.weight");
        let conv_info = gguf.require_tensor(&conv_name)?;
        if conv_info.dims[0] as usize != d_conv || conv_info.n_elements() != d_conv * conv_channels {
            return Err(CoreError::TensorShapeMismatch {
                name: conv_name,
                expected: format!("[{d_conv}, {conv_channels}]"),
                got: conv_info.dims,
            });
        }
        let conv1d = gguf.dequantize_tensor(&conv_name)?;

        let dt_bias = load_1d_checked(gguf, &format!("blk.{layer_idx}.ssm_dt.bias"), h_v)?;
        let ssm_a = load_1d_checked(gguf, &format!("blk.{layer_idx}.ssm_a"), h_v)?;
        let ssm_norm =
            load_1d_checked(gguf, &format!("blk.{layer_idx}.ssm_norm.weight"), head_dim)?;
        let out_name = format!("blk.{layer_idx}.ssm_out.weight");
        let ssm_out = TensorRef::from_info(gguf.require_tensor(&out_name)?);
        ssm_out.check_2d(&out_name, value_dim, d)?;

        AttentionBlock::Gdn(GdnWeights {
            qkv_gate,
            beta_alpha,
            conv1d,
            dt_bias,
            ssm_a,
            ssm_norm,
            ssm_out,
        })
    } else {
        let n_heads = config.n_heads;
        let n_kv = config.n_kv_heads;
        let hd = config.head_dim;
        let vd = config.value_dim;

        let q_name = format!("blk.{layer_idx}.attn_q.weight");
        let attn_q = TensorRef::from_info(gguf.require_tensor(&q_name)?);
        attn_q.check_2d(&q_name, d, n_heads * 2 * hd)?;

        let k_name = format!("blk.{layer_idx}.attn_k.weight");
        let attn_k = TensorRef::from_info(gguf.require_tensor(&k_name)?);
        attn_k.check_2d(&k_name, d, n_kv * hd)?;

        let v_name = format!("blk.{layer_idx}.attn_v.weight");
        let attn_v = TensorRef::from_info(gguf.require_tensor(&v_name)?);
        attn_v.check_2d(&v_name, d, n_kv * vd)?;

        let attn_q_norm =
            load_1d_checked(gguf, &format!("blk.{layer_idx}.attn_q_norm.weight"), hd)?;
        let attn_k_norm =
            load_1d_checked(gguf, &format!("blk.{layer_idx}.attn_k_norm.weight"), hd)?;

        let o_name = format!("blk.{layer_idx}.attn_output.weight");
        let attn_output = TensorRef::from_info(gguf.require_tensor(&o_name)?);
        attn_output.check_2d(&o_name, n_heads * vd, d)?;

        let indexer = if lcfg.compress_ratio > 0 {
            let idx_nh = config.indexer_n_heads;
            let idx_hd = config.indexer_head_dim;
            if config.rope_dim > idx_hd {
                return Err(CoreError::InvalidConfig(format!(
                    "rope_dim ({}) > indexer_head_dim ({idx_hd})",
                    config.rope_dim
                )));
            }
            let iq_name = format!("blk.{layer_idx}.indexer.q_proj.weight");
            let q_proj = TensorRef::from_info(gguf.require_tensor(&iq_name)?);
            q_proj.check_2d(&iq_name, d, idx_nh * idx_hd)?;

            let ik_name = format!("blk.{layer_idx}.indexer.k_proj.weight");
            let k_proj = TensorRef::from_info(gguf.require_tensor(&ik_name)?);
            k_proj.check_2d(&ik_name, d, idx_hd)?;

            let q_norm = load_1d_checked(
                gguf,
                &format!("blk.{layer_idx}.indexer.q_norm.weight"),
                idx_hd,
            )?;
            let k_norm = load_1d_checked(
                gguf,
                &format!("blk.{layer_idx}.indexer.k_norm.weight"),
                idx_hd,
            )?;
            Some(IndexerWeights {
                q_proj,
                k_proj,
                q_norm,
                k_norm,
            })
        } else {
            None
        };

        AttentionBlock::Qsa(QsaWeights {
            attn_q,
            attn_k,
            attn_v,
            attn_q_norm,
            attn_k_norm,
            attn_output,
            indexer,
        })
    };

    let hc_ffn = load_hc_weights(
        gguf,
        &format!("blk.{layer_idx}.hc_ffn_norm.weight"),
        Some(&format!("blk.{layer_idx}.hc_ffn_down_inject.weight")),
        &format!("blk.{layer_idx}.hc_ffn_down.weight"),
        Some(&format!("blk.{layer_idx}.hc_ffn_inject.weight")),
        &format!("blk.{layer_idx}.hc_ffn_up.weight"),
        hc_dim,
        hc_lr,
        hc,
    )?;

    let n_exp = config.n_experts;
    let moe_ff = config.expert_ff;
    let sh_ff = config.shared_expert_ff;

    let router_name = format!("blk.{layer_idx}.ffn_gate_inp.weight");
    let router = TensorRef::from_info(gguf.require_tensor(&router_name)?);
    router.check_2d(&router_name, d, n_exp)?;

    let fused_gu_name = format!("blk.{layer_idx}.ffn_gate_up_exps.weight");
    let gate_up = if let Some(info) = gguf.tensor(&fused_gu_name) {
        let tr = TensorRef::from_info(info);
        tr.check_3d(&fused_gu_name, d, 2 * moe_ff, n_exp)?;
        MoeGateUp::Fused(tr)
    } else {
        let g_name = format!("blk.{layer_idx}.ffn_gate_exps.weight");
        let gate = TensorRef::from_info(gguf.require_tensor(&g_name)?);
        gate.check_3d(&g_name, d, moe_ff, n_exp)?;
        let u_name = format!("blk.{layer_idx}.ffn_up_exps.weight");
        let up = TensorRef::from_info(gguf.require_tensor(&u_name)?);
        up.check_3d(&u_name, d, moe_ff, n_exp)?;
        MoeGateUp::Split { gate, up }
    };

    let down_name = format!("blk.{layer_idx}.ffn_down_exps.weight");
    let down_exps = TensorRef::from_info(gguf.require_tensor(&down_name)?);
    down_exps.check_3d(&down_name, moe_ff, d, n_exp)?;

    let shexp_gate_inp = load_1d_checked(
        gguf,
        &format!("blk.{layer_idx}.ffn_gate_inp_shexp.weight"),
        d,
    )?;
    let sg_name = format!("blk.{layer_idx}.ffn_gate_shexp.weight");
    let shexp_gate = TensorRef::from_info(gguf.require_tensor(&sg_name)?);
    shexp_gate.check_2d(&sg_name, d, sh_ff)?;
    let su_name = format!("blk.{layer_idx}.ffn_up_shexp.weight");
    let shexp_up = TensorRef::from_info(gguf.require_tensor(&su_name)?);
    shexp_up.check_2d(&su_name, d, sh_ff)?;
    let sd_name = format!("blk.{layer_idx}.ffn_down_shexp.weight");
    let shexp_down = TensorRef::from_info(gguf.require_tensor(&sd_name)?);
    shexp_down.check_2d(&sd_name, sh_ff, d)?;

    let moe = Qwen4MoeWeights {
        router,
        gate_up,
        down_exps,
        shexp_gate_inp,
        shexp_gate,
        shexp_up,
        shexp_down,
    };

    Ok(Qwen4LayerWeights {
        ple,
        hc_attn,
        attn,
        hc_ffn,
        moe,
    })
}

#[cfg(test)]
mod f16_round_tests {
    use super::round_to_f16;

    #[test]
    fn rounds_like_ieee_half() {
        let ulp = 2f32.powi(-10);
        assert_eq!(round_to_f16(1.0 + ulp / 2.0), 1.0); // tie -> even
        assert_eq!(round_to_f16(1.0 + 1.5 * ulp), 1.0 + 2.0 * ulp); // tie -> even
        assert_eq!(round_to_f16(1.0 + 0.6 * ulp), 1.0 + ulp);
        assert_eq!(round_to_f16(0.1), 0.099_975_586);
        assert_eq!(round_to_f16(-3.0e-6), -2.980_232_2e-6); // subnormal: 50 * 2^-24
        assert_eq!(round_to_f16(70000.0), f32::INFINITY);
    }
}
