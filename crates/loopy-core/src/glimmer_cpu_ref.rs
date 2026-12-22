//! CPU reference for Muse Glimmer (`muse-glimmer`).
//!
//! The math follows llama.cpp `src/models/muse-glimmer.cpp` op for op, one token at a time.
//! Weights stay quantized in the mapped GGUF and every product goes through `matvec_quant`, so
//! `set_ref_compute` controls threading and f64 accumulation as it does for the other
//! references.
//!
//! One layer, in order:
//! 1. `h = rms_norm(x) * attn_norm`. Q, K, V and the output gate are four projections of `h`.
//! 2. Q and K are RMS-normalized per head (`attn_q_norm` carries `qk_scale_factor`). Sliding
//!    layers then rotate Q and K with interleaved RoPE. Global layers use no position encoding.
//! 3. Causal GQA attention. A sliding layer sees keys at distance `< sliding_window`.
//! 4. `a = attn * sigmoid(gate)`, `y = attn_output . a`, `y = rms_norm(y, 1e-8) * post_attention_norm`.
//! 5. `f = x + y`, `h2 = rms_norm(f) * ffn_norm`, `s = silu(gate . h2) * (up . h2)`,
//!    `d = down . s`, `x = f + rms_norm(d, 1e-8) * post_ffw_norm`.
//!
//! The head is `logits = softcap(logit_scale * (output . (rms_norm(x) * output_norm)))`.
//!
//! `GlimmerActQuant` selects how the input of each linear layer is quantized. With `Int8` this
//! is the scheme the INT4 checkpoint was trained with. The GPU engine computes the same
//! quantized products in exact integer arithmetic.

use std::sync::Arc;

use loopy_gguf::{dequantize_row, dequantize_tensor_to_f32, GgmlType, GgufFile, TensorInfo};

use crate::cpu_ref::ForwardOutput;
use crate::error::{CoreError, Result};
use crate::glimmer_config::{glimmer_fake_quant, GlimmerActQuant, GlimmerConfig};
use crate::ops::{dot_f32_f64acc, matvec_quant, ref_f64_accum, rms_norm};
use crate::sampling::greedy_argmax;

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    if ref_f64_accum() {
        dot_f32_f64acc(a, b) as f32
    } else {
        let mut s = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            s += x * y;
        }
        s
    }
}

/// `LOOPY_REF_KV_F16=1` rounds cached K and V to f16, as the GPU engine and llama.cpp store them.
fn kv_f16_rounding() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LOOPY_REF_KV_F16").is_ok_and(|v| v == "1"))
}

#[inline]
fn round_to_f16(x: f32) -> f32 {
    half::f16::from_f32(x).to_f32()
}

/// Interleaved RoPE (`GGML_ROPE_TYPE_NORMAL`): pairs `(x[2i], x[2i + 1])` rotate by
/// `pos * theta^(-2i / n_rot)`.
pub fn glimmer_rope_inplace(head: &mut [f32], pos: usize, theta: f32, n_rot: usize) {
    debug_assert!(head.len() >= n_rot);
    let f64_mode = ref_f64_accum();
    for i in 0..n_rot / 2 {
        let (sin, cos) = if f64_mode {
            let freq = (theta as f64).powf(-2.0 * i as f64 / n_rot as f64);
            let (s, c) = (pos as f64 * freq).sin_cos();
            (s as f32, c as f32)
        } else {
            let freq = theta.powf(-2.0 * i as f32 / n_rot as f32);
            (pos as f32 * freq).sin_cos()
        };
        let x0 = head[2 * i];
        let x1 = head[2 * i + 1];
        head[2 * i] = x0 * cos - x1 * sin;
        head[2 * i + 1] = x0 * sin + x1 * cos;
    }
}

#[derive(Clone, Debug)]
struct TensorRef {
    ggml_type: GgmlType,
    shard_index: usize,
    byte_offset: usize,
    byte_size: usize,
}

impl TensorRef {
    fn from_info(info: &TensorInfo) -> Self {
        Self {
            ggml_type: info.ggml_type,
            shard_index: info.shard_index,
            byte_offset: info.byte_offset as usize,
            byte_size: info.byte_size,
        }
    }

    #[inline]
    fn bytes<'a>(&self, gguf: &'a GgufFile) -> &'a [u8] {
        &gguf.shard_data_slice(self.shard_index)[self.byte_offset..self.byte_offset + self.byte_size]
    }
}

fn shape_err(name: &str, expected: String, got: [u64; 4]) -> CoreError {
    CoreError::TensorShapeMismatch {
        name: name.to_string(),
        expected,
        got,
    }
}

/// A 2D matmul weight with GGML shape `[cols, rows]`.
#[derive(Clone, Debug)]
struct Mat {
    t: TensorRef,
    rows: usize,
    cols: usize,
}

impl Mat {
    fn load(gguf: &GgufFile, name: &str, cols: usize, rows: usize) -> Result<Self> {
        let info = gguf.require_tensor(name)?;
        if info.dims[0] as usize != cols || info.n_elements() != cols * rows {
            return Err(shape_err(name, format!("[{cols}, {rows}]"), info.dims));
        }
        Ok(Self {
            t: TensorRef::from_info(info),
            rows,
            cols,
        })
    }

    fn matvec(&self, gguf: &GgufFile, x: &[f32], out: &mut [f32]) -> Result<()> {
        matvec_quant(self.t.ggml_type, self.t.bytes(gguf), self.rows, self.cols, x, out)
    }
}

fn load_vec(gguf: &GgufFile, name: &str, len: usize) -> Result<Vec<f32>> {
    let info = gguf.require_tensor(name)?;
    if info.n_elements() != len {
        return Err(shape_err(name, format!("[{len}]"), info.dims));
    }
    Ok(dequantize_tensor_to_f32(
        info.ggml_type,
        gguf.tensor_data(info),
        len,
    )?)
}

#[derive(Clone, Debug)]
struct Layer {
    attn_norm: Vec<f32>,
    attn_post_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_post_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    wq: Mat,
    wk: Mat,
    wv: Mat,
    wgate: Mat,
    wo: Mat,
    ffn_gate: Mat,
    ffn_up: Mat,
    ffn_down: Mat,
}

/// KV cache of one sequence: per layer, K and V rows of `kv_dim` floats by position.
#[derive(Clone, Debug)]
pub struct CpuGlimmerState {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    kv_dim: usize,
    seq_len: usize,
    tokens: Vec<u32>,
}

impl CpuGlimmerState {
    pub fn new(config: &GlimmerConfig) -> Self {
        Self {
            k: vec![Vec::new(); config.n_layers],
            v: vec![Vec::new(); config.n_layers],
            kv_dim: config.kv_dim(),
            seq_len: 0,
            tokens: Vec::new(),
        }
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn token_history(&self) -> &[u32] {
        &self.tokens
    }

    /// Drops every position at or after `len` (speculative rollback).
    pub fn truncate(&mut self, len: usize) {
        if len >= self.seq_len {
            return;
        }
        for c in self.k.iter_mut().chain(self.v.iter_mut()) {
            c.truncate(len * self.kv_dim);
        }
        self.tokens.truncate(len);
        self.seq_len = len;
    }

    pub fn reset(&mut self) {
        self.truncate(0);
    }
}

/// What a forward pass can hand to a drafter besides the logits.
#[derive(Clone, Debug, Default)]
pub struct GlimmerTaps {
    /// The residual stream entering each requested layer, in request order. A request equal to
    /// `n_layers` returns the stream after the last layer.
    pub layer_inputs: Vec<Vec<f32>>,
}

pub struct CpuGlimmerModel {
    gguf: Arc<GgufFile>,
    config: GlimmerConfig,
    act_quant: GlimmerActQuant,
    token_embd: TensorRef,
    output: Mat,
    output_norm: Vec<f32>,
    layers: Vec<Layer>,
}

impl CpuGlimmerModel {
    /// Loads with the activation mode from `LOOPY_GLIMMER_ACT`, `int8` when unset.
    pub fn from_gguf(gguf: Arc<GgufFile>) -> Result<Self> {
        Self::from_gguf_with(gguf, GlimmerActQuant::from_env_or(GlimmerActQuant::Int8))
    }

    pub fn from_gguf_with(gguf: Arc<GgufFile>, act_quant: GlimmerActQuant) -> Result<Self> {
        let config = GlimmerConfig::from_gguf(&gguf)?;
        let d = config.hidden_size;
        let ff = config.ff_dim;
        let hd = config.head_dim;
        let q_dim = config.q_dim();
        let kv_dim = config.kv_dim();

        let embd_info = gguf.require_tensor("token_embd.weight")?;
        if embd_info.dims[0] as usize != d || embd_info.n_elements() != d * config.vocab_size {
            return Err(shape_err(
                "token_embd.weight",
                format!("[{d}, {}]", config.vocab_size),
                embd_info.dims,
            ));
        }
        let token_embd = TensorRef::from_info(embd_info);
        let output = Mat::load(&gguf, "output.weight", d, config.vocab_size)?;
        let output_norm = load_vec(&gguf, "output_norm.weight", d)?;

        let mut layers = Vec::with_capacity(config.n_layers);
        for il in 0..config.n_layers {
            let n = |s: &str| format!("blk.{il}.{s}.weight");
            layers.push(Layer {
                attn_norm: load_vec(&gguf, &n("attn_norm"), d)?,
                attn_post_norm: load_vec(&gguf, &n("post_attention_norm"), d)?,
                ffn_norm: load_vec(&gguf, &n("ffn_norm"), d)?,
                ffn_post_norm: load_vec(&gguf, &n("post_ffw_norm"), d)?,
                q_norm: load_vec(&gguf, &n("attn_q_norm"), hd)?,
                k_norm: load_vec(&gguf, &n("attn_k_norm"), hd)?,
                wq: Mat::load(&gguf, &n("attn_q"), d, q_dim)?,
                wk: Mat::load(&gguf, &n("attn_k"), d, kv_dim)?,
                wv: Mat::load(&gguf, &n("attn_v"), d, kv_dim)?,
                wgate: Mat::load(&gguf, &n("attn_gate"), d, q_dim)?,
                wo: Mat::load(&gguf, &n("attn_output"), q_dim, d)?,
                ffn_gate: Mat::load(&gguf, &n("ffn_gate"), d, ff)?,
                ffn_up: Mat::load(&gguf, &n("ffn_up"), d, ff)?,
                ffn_down: Mat::load(&gguf, &n("ffn_down"), ff, d)?,
            });
        }

        Ok(Self {
            gguf,
            config,
            act_quant,
            token_embd,
            output,
            output_norm,
            layers,
        })
    }

    pub fn config(&self) -> &GlimmerConfig {
        &self.config
    }

    pub fn gguf(&self) -> &GgufFile {
        &self.gguf
    }

    pub fn act_quant(&self) -> GlimmerActQuant {
        self.act_quant
    }

    pub fn new_state(&self) -> CpuGlimmerState {
        CpuGlimmerState::new(&self.config)
    }

    /// Raw embedding row of a token, before the embedding norm.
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
        let mut emb = vec![0.0f32; d];
        dequantize_row(
            self.token_embd.ggml_type,
            &raw[idx * row_bytes..(idx + 1) * row_bytes],
            &mut emb,
        )?;
        Ok(emb)
    }

    /// LM head on an already normalized hidden state (`h_nextn` of a forward pass): quantizes
    /// the input like every other linear layer, then applies the logit scale and soft cap.
    pub fn lm_head(&self, normed: &[f32]) -> Result<Vec<f32>> {
        let mut x = normed.to_vec();
        glimmer_fake_quant(&mut x, self.act_quant);
        let mut logits = vec![0.0f32; self.config.vocab_size];
        self.output.matvec(&self.gguf, &x, &mut logits)?;
        let scale = self.config.logit_scale;
        let cap = self.config.final_logit_softcap;
        for v in logits.iter_mut() {
            *v *= scale;
            if cap > 0.0 {
                *v = cap * (*v / cap).tanh();
            }
        }
        Ok(logits)
    }

    /// Raw LM head product `output . x` with no activation quantization, scale or cap. The
    /// DFlash drafter shares the target's LM head this way.
    pub fn lm_head_raw(&self, x: &[f32]) -> Result<Vec<f32>> {
        let mut logits = vec![0.0f32; self.config.vocab_size];
        self.output.matvec(&self.gguf, x, &mut logits)?;
        Ok(logits)
    }

    /// Runs one token and returns the soft-capped logits. `h_nextn` holds the final norm output.
    pub fn forward_token(
        &self,
        token_id: u32,
        pos: usize,
        state: &mut CpuGlimmerState,
    ) -> Result<ForwardOutput> {
        self.forward_inner(token_id, pos, state, true, &[], None)
    }

    /// Like `forward_token` but skips the LM head. `logits` comes back empty.
    pub fn forward_token_no_logits(
        &self,
        token_id: u32,
        pos: usize,
        state: &mut CpuGlimmerState,
    ) -> Result<ForwardOutput> {
        self.forward_inner(token_id, pos, state, false, &[], None)
    }

    /// Runs one token and also returns the residual stream entering each layer in `tap_layers`.
    pub fn forward_token_taps(
        &self,
        token_id: u32,
        pos: usize,
        state: &mut CpuGlimmerState,
        want_logits: bool,
        tap_layers: &[usize],
    ) -> Result<(ForwardOutput, GlimmerTaps)> {
        let mut taps = GlimmerTaps::default();
        let out = self.forward_inner(token_id, pos, state, want_logits, tap_layers, Some(&mut taps))?;
        Ok((out, taps))
    }

    /// Runs a contiguous run of tokens starting at `start_pos` and appends them to `state`.
    pub fn forward(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut CpuGlimmerState,
    ) -> Result<Vec<ForwardOutput>> {
        let mut outputs = Vec::with_capacity(tokens.len());
        for (i, &tok) in tokens.iter().enumerate() {
            outputs.push(self.forward_inner(tok, start_pos + i, state, true, &[], None)?);
        }
        Ok(outputs)
    }

    /// Feeds `prompt` (continuing from `state`), then decodes greedily until `max_new_tokens`
    /// or a token in `stop_ids`. Returns the generated tokens, including the stop token.
    pub fn generate_greedy(
        &self,
        prompt: &[u32],
        max_new_tokens: usize,
        stop_ids: &[u32],
        state: &mut CpuGlimmerState,
    ) -> Result<Vec<u32>> {
        if prompt.is_empty() {
            return Err(CoreError::InvalidArgument(
                "generate_greedy needs at least one prompt token".into(),
            ));
        }
        let mut pos = state.seq_len();
        for &tok in &prompt[..prompt.len() - 1] {
            self.forward_inner(tok, pos, state, false, &[], None)?;
            pos += 1;
        }
        let mut logits = self
            .forward_inner(prompt[prompt.len() - 1], pos, state, true, &[], None)?
            .logits;
        pos += 1;
        let mut out = Vec::with_capacity(max_new_tokens);
        while out.len() < max_new_tokens {
            let tok = greedy_argmax(&logits);
            out.push(tok);
            if stop_ids.contains(&tok) || out.len() == max_new_tokens {
                break;
            }
            logits = self.forward_inner(tok, pos, state, true, &[], None)?.logits;
            pos += 1;
        }
        Ok(out)
    }

    fn forward_inner(
        &self,
        token_id: u32,
        pos: usize,
        state: &mut CpuGlimmerState,
        want_logits: bool,
        tap_layers: &[usize],
        mut taps: Option<&mut GlimmerTaps>,
    ) -> Result<ForwardOutput> {
        let cfg = &self.config;
        if pos != state.seq_len {
            return Err(CoreError::PositionOutOfRange {
                pos,
                len: state.seq_len,
            });
        }
        let d = cfg.hidden_size;
        let hd = cfg.head_dim;
        let nh = cfg.n_heads;
        let n_kv = cfg.n_kv_heads;
        let group = cfg.gqa_group();
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let ff = cfg.ff_dim;
        let kq_scale = 1.0f32 / (hd as f32).sqrt();
        let f64_mode = ref_f64_accum();
        let kv_f16 = kv_f16_rounding();
        let gguf = &*self.gguf;

        if let Some(t) = taps.as_deref_mut() {
            t.layer_inputs = vec![Vec::new(); tap_layers.len()];
        }

        // Embedding, then a weightless RMS norm.
        let emb = self.embedding_vector(token_id)?;
        let mut x = vec![0.0f32; d];
        rms_norm(&emb, None, cfg.rms_norm_eps, &mut x);

        let mut h = vec![0.0f32; d];
        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut gate = vec![0.0f32; q_dim];
        let mut attn = vec![0.0f32; q_dim];
        let mut y = vec![0.0f32; d];
        let mut yn = vec![0.0f32; d];
        let mut f = vec![0.0f32; d];
        let mut g = vec![0.0f32; ff];
        let mut u = vec![0.0f32; ff];
        let mut tmp_head = vec![0.0f32; hd];
        let mut scores: Vec<f32> = Vec::new();

        for (il, layer) in self.layers.iter().enumerate() {
            if let Some(t) = taps.as_deref_mut() {
                for (slot, &want) in tap_layers.iter().enumerate() {
                    if want == il {
                        t.layer_inputs[slot] = x.clone();
                    }
                }
            }

            // Attention input, shared by Q, K, V and the output gate.
            rms_norm(&x, Some(&layer.attn_norm), cfg.rms_norm_eps, &mut h);
            glimmer_fake_quant(&mut h, self.act_quant);
            layer.wq.matvec(gguf, &h, &mut q)?;
            layer.wk.matvec(gguf, &h, &mut k)?;
            layer.wv.matvec(gguf, &h, &mut v)?;
            layer.wgate.matvec(gguf, &h, &mut gate)?;

            // QK norm per head, then RoPE on sliding layers.
            let is_swa = cfg.layer_is_swa[il];
            for hh in 0..nh {
                let s = &mut q[hh * hd..(hh + 1) * hd];
                rms_norm(s, Some(&layer.q_norm), cfg.rms_norm_eps, &mut tmp_head);
                s.copy_from_slice(&tmp_head);
                if is_swa {
                    glimmer_rope_inplace(s, pos, cfg.rope_theta, cfg.rope_dim);
                }
            }
            for c in 0..n_kv {
                let s = &mut k[c * hd..(c + 1) * hd];
                rms_norm(s, Some(&layer.k_norm), cfg.rms_norm_eps, &mut tmp_head);
                s.copy_from_slice(&tmp_head);
                if is_swa {
                    glimmer_rope_inplace(s, pos, cfg.rope_theta, cfg.rope_dim);
                }
            }
            if kv_f16 {
                for e in k.iter_mut().chain(v.iter_mut()) {
                    *e = round_to_f16(*e);
                }
            }
            state.k[il].extend_from_slice(&k);
            state.v[il].extend_from_slice(&v);

            // Causal GQA attention over the visible keys.
            let first = cfg.first_visible(il, pos);
            let n_keys = pos + 1 - first;
            scores.resize(n_keys, 0.0);
            let kc = &state.k[il];
            let vc = &state.v[il];
            for hh in 0..nh {
                let c = hh / group;
                let qh = &q[hh * hd..(hh + 1) * hd];
                let mut max_s = f32::NEG_INFINITY;
                for (j, sc) in scores.iter_mut().enumerate() {
                    let off = (first + j) * kv_dim + c * hd;
                    *sc = dot(qh, &kc[off..off + hd]) * kq_scale;
                    if *sc > max_s {
                        max_s = *sc;
                    }
                }
                let out = &mut attn[hh * hd..(hh + 1) * hd];
                if f64_mode {
                    let mut sum = 0.0f64;
                    let mut acc = vec![0.0f64; hd];
                    for (j, &sc) in scores.iter().enumerate() {
                        let p = ((sc - max_s) as f64).exp();
                        sum += p;
                        let off = (first + j) * kv_dim + c * hd;
                        for (a, &vv) in acc.iter_mut().zip(&vc[off..off + hd]) {
                            *a += p * vv as f64;
                        }
                    }
                    for (o, a) in out.iter_mut().zip(&acc) {
                        *o = (a / sum) as f32;
                    }
                } else {
                    let mut sum = 0.0f32;
                    out.fill(0.0);
                    for (j, &sc) in scores.iter().enumerate() {
                        let p = (sc - max_s).exp();
                        sum += p;
                        let off = (first + j) * kv_dim + c * hd;
                        for (o, &vv) in out.iter_mut().zip(&vc[off..off + hd]) {
                            *o += p * vv;
                        }
                    }
                    let inv = 1.0 / sum;
                    for o in out.iter_mut() {
                        *o *= inv;
                    }
                }
            }

            // Output gate, output projection, post norm, residual.
            for (a, &gt) in attn.iter_mut().zip(&gate) {
                *a *= sigmoid(gt);
            }
            glimmer_fake_quant(&mut attn, self.act_quant);
            layer.wo.matvec(gguf, &attn, &mut y)?;
            rms_norm(&y, Some(&layer.attn_post_norm), cfg.post_norm_eps, &mut yn);
            for i in 0..d {
                f[i] = x[i] + yn[i];
            }

            // SwiGLU FFN, post norm, residual.
            rms_norm(&f, Some(&layer.ffn_norm), cfg.rms_norm_eps, &mut h);
            glimmer_fake_quant(&mut h, self.act_quant);
            layer.ffn_gate.matvec(gguf, &h, &mut g)?;
            layer.ffn_up.matvec(gguf, &h, &mut u)?;
            for (gv, &uv) in g.iter_mut().zip(&u) {
                *gv = silu(*gv) * uv;
            }
            glimmer_fake_quant(&mut g, self.act_quant);
            layer.ffn_down.matvec(gguf, &g, &mut y)?;
            rms_norm(&y, Some(&layer.ffn_post_norm), cfg.post_norm_eps, &mut yn);
            for i in 0..d {
                x[i] = f[i] + yn[i];
            }
        }

        if let Some(t) = taps {
            for (slot, &want) in tap_layers.iter().enumerate() {
                if want == cfg.n_layers {
                    t.layer_inputs[slot] = x.clone();
                }
            }
        }

        state.tokens.push(token_id);
        state.seq_len += 1;

        let mut normed = vec![0.0f32; d];
        rms_norm(&x, Some(&self.output_norm), cfg.rms_norm_eps, &mut normed);
        let logits = if want_logits {
            self.lm_head(&normed)?
        } else {
            Vec::new()
        };
        Ok(ForwardOutput {
            logits,
            h_nextn: normed,
        })
    }
}
