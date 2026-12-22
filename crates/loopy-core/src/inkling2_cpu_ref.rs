//! Exact CPU reference for Inkling 2 (`inkling2`, `inkling2_loop`).
//!
//! The math follows llama.cpp `src/models/inkling2.cpp` and `inkling2-loop.cpp` op for op. One
//! token runs at a time. Weights stay quantized in the mapped GGUF and every product goes
//! through `matvec_quant`, so `set_ref_compute` controls threading and f64 accumulation the same
//! way it does for the Qwen4 reference.
//!
//! What one layer visit does, in order:
//! 1. `mix` builds the attention inputs from the block list and the current stream (one query on
//!    sliding-window layers, three on full layers, none on layer 0).
//! 2. On loop passes after the first, a low-rank controller rewrites each input with a message
//!    from the previous pass.
//! 3. Q, K, V, the relative-position query, the sink logit and the output gate come from the
//!    normed inputs. K and V pass through a causal short conv first.
//! 4. Attention adds a learned bias per distance and one extra zero logit (the sink) to the
//!    softmax denominator.
//! 5. The attention output passes a short conv, then either starts a new residual block or adds
//!    to the stream.
//! 6. The MoE input is mixed and (on loop passes) controlled the same way, then routed to
//!    `n_experts_used` experts with sigmoid gating and the SiTU activation.
//!
//! `.scale` tensors multiply a matmul result. `.input_scale` tensors are a quantization hint for
//! the activation and cancel out in exact arithmetic, so this reference ignores them.

use std::sync::Arc;

use loopy_gguf::{dequantize_row, GgmlType, GgufFile, TensorInfo};

use crate::cpu_ref::ForwardOutput;
use crate::error::{CoreError, Result};
use crate::inkling2_config::{
    Inkling2Config, Inkling2Visit, INKLING2_CTRL_COUNT, INKLING2_CTRL_FFN, INKLING2_CTRL_NAMES,
    INKLING2_ROUTER_NORM_EPS,
};
use crate::ops::{dot_f32_f64acc, matvec_quant, ref_f64_accum, ref_threads, rms_norm};
use crate::sampling::greedy_argmax;

/// `mix` and `control` normalize with this fixed epsilon, independent of `rms_norm_eps`.
const MIX_EPS: f32 = 1e-6;

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Dense f32 dot product. Sequential f32 sum by default, f64 in the high-precision mode.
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

/// Diagnostic: `LOOPY_REF_KV_F16=1` rounds cached K and V to f16, as the GPU engines store them.
fn kv_f16_rounding() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LOOPY_REF_KV_F16").is_ok_and(|v| v == "1"))
}

#[inline]
fn round_to_f16(x: f32) -> f32 {
    half::f16::from_f32(x).to_f32()
}

/// Scales `x` so its L2 norm is at most `threshold`: `x * (1 / max(|x|, t)) * t`.
/// The sum of squares accumulates in f64 like `ggml_l2_norm`.
fn l2_clip_inplace(x: &mut [f32], threshold: f32) {
    let mut sum = 0.0f64;
    for &v in x.iter() {
        sum += (v * v) as f64;
    }
    let scale = 1.0f32 / (sum as f32).sqrt().max(threshold);
    for v in x.iter_mut() {
        *v = *v * scale * threshold;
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

/// A 2D matmul weight with GGML shape `[cols, rows]` and its optional `.scale` tensor.
#[derive(Clone, Debug)]
struct Mat {
    t: TensorRef,
    rows: usize,
    cols: usize,
    /// One value (whole tensor) or one value per output row.
    scale: Option<Vec<f32>>,
}

impl Mat {
    /// `base` is the tensor name without the `.weight` suffix.
    fn load(gguf: &GgufFile, base: &str, cols: usize, rows: usize) -> Result<Self> {
        let name = format!("{base}.weight");
        let info = gguf.require_tensor(&name)?;
        if info.dims[0] as usize != cols || info.n_elements() != cols * rows {
            return Err(shape_err(&name, format!("[{cols}, {rows}]"), info.dims));
        }
        let scale_name = format!("{base}.scale");
        let scale = match gguf.tensor(&scale_name) {
            Some(s) => {
                let v = gguf.dequantize_tensor(&scale_name)?;
                if v.len() != 1 && v.len() != rows {
                    return Err(shape_err(&scale_name, format!("[1] or [{rows}]"), s.dims));
                }
                Some(v)
            }
            None => None,
        };
        Ok(Self {
            t: TensorRef::from_info(info),
            rows,
            cols,
            scale,
        })
    }

    fn apply(&self, gguf: &GgufFile, x: &[f32]) -> Result<Vec<f32>> {
        self.apply_rows(gguf, x, self.rows)
    }

    /// Computes only the first `n_rows` output rows.
    fn apply_rows(&self, gguf: &GgufFile, x: &[f32], n_rows: usize) -> Result<Vec<f32>> {
        debug_assert!(n_rows <= self.rows);
        let row_bytes = self.t.ggml_type.row_byte_size(self.cols as u64)?;
        let mut out = vec![0.0f32; n_rows];
        matvec_quant(
            self.t.ggml_type,
            &self.t.bytes(gguf)[..n_rows * row_bytes],
            n_rows,
            self.cols,
            x,
            &mut out,
        )?;
        if let Some(s) = &self.scale {
            if s.len() == 1 {
                for o in out.iter_mut() {
                    *o *= s[0];
                }
            } else {
                for (o, &sv) in out.iter_mut().zip(s.iter()) {
                    *o *= sv;
                }
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Debug)]
enum ExpertScale {
    None,
    PerTensor(f32),
    PerExpert(Vec<f32>),
    /// `[rows, n_experts]`, value at `expert * rows + row`.
    PerRowExpert(Vec<f32>),
}

/// A stack of per-expert matrices with GGML shape `[cols, rows, n_experts]`.
#[derive(Clone, Debug)]
struct ExpertMat {
    t: TensorRef,
    rows: usize,
    cols: usize,
    scale: ExpertScale,
}

impl ExpertMat {
    fn load(gguf: &GgufFile, base: &str, cols: usize, rows: usize, n_exp: usize) -> Result<Self> {
        let name = format!("{base}.weight");
        let info = gguf.require_tensor(&name)?;
        if info.dims[0] as usize != cols
            || info.dims[1] as usize != rows
            || info.dims[2] as usize != n_exp
        {
            return Err(shape_err(&name, format!("[{cols}, {rows}, {n_exp}]"), info.dims));
        }
        let scale_name = format!("{base}.scale");
        let scale = match gguf.tensor(&scale_name) {
            Some(s) => {
                let v = gguf.dequantize_tensor(&scale_name)?;
                if v.len() == 1 {
                    ExpertScale::PerTensor(v[0])
                } else if s.dims[0] as usize == rows && s.dims[1] as usize == n_exp {
                    ExpertScale::PerRowExpert(v)
                } else if v.len() == n_exp {
                    ExpertScale::PerExpert(v)
                } else {
                    return Err(shape_err(
                        &scale_name,
                        format!("[1], [{n_exp}] or [{rows}, {n_exp}]"),
                        s.dims,
                    ));
                }
            }
            None => ExpertScale::None,
        };
        Ok(Self {
            t: TensorRef::from_info(info),
            rows,
            cols,
            scale,
        })
    }

    /// `out = W[expert] @ x` with the `.scale` tensor applied.
    fn apply(&self, gguf: &GgufFile, expert: usize, x: &[f32]) -> Result<Vec<f32>> {
        let row_bytes = self.t.ggml_type.row_byte_size(self.cols as u64)?;
        let stride = row_bytes * self.rows;
        let data = &self.t.bytes(gguf)[expert * stride..(expert + 1) * stride];
        let mut out = vec![0.0f32; self.rows];
        matvec_quant(self.t.ggml_type, data, self.rows, self.cols, x, &mut out)?;
        match &self.scale {
            ExpertScale::None => {}
            ExpertScale::PerTensor(s) => out.iter_mut().for_each(|o| *o *= *s),
            ExpertScale::PerExpert(s) => {
                let sv = s[expert];
                out.iter_mut().for_each(|o| *o *= sv);
            }
            ExpertScale::PerRowExpert(s) => {
                let sv = &s[expert * self.rows..(expert + 1) * self.rows];
                for (o, &v) in out.iter_mut().zip(sv.iter()) {
                    *o *= v;
                }
            }
        }
        Ok(out)
    }
}

fn load_vec(gguf: &GgufFile, name: &str, expected_len: usize) -> Result<Vec<f32>> {
    let info = gguf.require_tensor(name)?;
    if info.n_elements() != expected_len {
        return Err(shape_err(name, format!("{expected_len} elements"), info.dims));
    }
    Ok(gguf.dequantize_tensor(name)?)
}

/// Loads a 2D tensor `[ne0, ne1]` as `ne1` rows of `ne0` values.
fn load_2d(gguf: &GgufFile, name: &str, ne0: usize, ne1: usize) -> Result<Vec<f32>> {
    let info = gguf.require_tensor(name)?;
    if info.dims[0] as usize != ne0 || info.n_elements() != ne0 * ne1 {
        return Err(shape_err(name, format!("[{ne0}, {ne1}]"), info.dims));
    }
    Ok(gguf.dequantize_tensor(name)?)
}

struct LayerWeights {
    is_swa: bool,
    wq: Mat,
    wk: Mat,
    wv: Mat,
    wo: Mat,
    w_gate: Mat,
    /// `[n_heads, head_dim]`
    q_clip: Vec<f32>,
    sink_proj: Mat,
    rel: Mat,
    /// `[rel_extent, rel_dim]`: row `d` holds the features of distance `d`.
    rel_bias: Vec<f32>,
    /// Distances covered by `rel_bias` on this layer.
    rel_extent: usize,
    /// `[n_heads, rel_dim]`
    rel_clip: Vec<f32>,
    /// `[kv_dim, conv_kernel]`
    k_conv: Vec<f32>,
    v_conv: Vec<f32>,
    /// `[hidden, conv_kernel]`
    attn_post_conv: Vec<f32>,
    ffn_post_conv: Vec<f32>,
    /// Sliding-window layers: one shared input norm.
    attn_norm: Option<Vec<f32>>,
    /// Full layers: Q, K, V input norms.
    qkv_inp_norm: Option<[Vec<f32>; 3]>,
    /// Full layers: dynamic conv tap projections for K and V.
    k_conv_proj: Option<Mat>,
    v_conv_proj: Option<Mat>,
    /// `[n_queries, hidden]`, absent on layer 0.
    attn_res_query: Option<Vec<f32>>,
    ffn_res_query: Vec<f32>,
    ffn_norm: Vec<f32>,
    router: Mat,
    exp_probs_b: Option<Vec<f32>>,
    gate_up: ExpertMat,
    down: ExpertMat,
}

struct LoopWeights {
    /// `[4, hidden]`: Q, K, V, FFN message queries.
    msg_query: Vec<f32>,
    ctrl_down: Vec<Mat>,
    ctrl_gain: Vec<Mat>,
    ctrl_forget: Vec<Mat>,
}

/// KV cache and short-conv state of one cache slot.
#[derive(Clone, Debug)]
pub struct Inkling2SlotState {
    /// Position of the first cached key. Sliding-window slots drop keys that left the window.
    pub base_pos: usize,
    /// `[n_cached, kv_dim]`, clipped keys.
    pub keys: Vec<f32>,
    /// `[n_cached, kv_dim]`, per-head normalized values.
    pub values: Vec<f32>,
    /// `[conv_channels, conv_history]`, oldest input first. Channel order: K, V, attention
    /// output, FFN output (see `Inkling2Config::conv_offsets`).
    pub conv: Vec<f32>,
}

/// Mutable sequence state for `CpuInkling2Model`.
#[derive(Clone, Debug)]
pub struct CpuInkling2State {
    /// One entry per cache slot (`Inkling2Config::n_slots`).
    pub slots: Vec<Inkling2SlotState>,
    pub token_history: Vec<u32>,
    /// Debug taps. When `Some`, each forward replaces the contents with two vectors per layer
    /// visit in execution order (the stream after the attention block, then the layer output),
    /// followed by the final norm output. All have `hidden_size` elements.
    pub taps: Option<Vec<Vec<f32>>>,
}

/// Snapshot of `CpuInkling2State` for exact rollback.
#[derive(Clone, Debug)]
pub struct CpuInkling2Snapshot {
    state: CpuInkling2State,
}

impl CpuInkling2State {
    pub fn new(config: &Inkling2Config) -> Self {
        let conv_len = config.conv_channels() * config.conv_history();
        let slots = (0..config.n_slots())
            .map(|_| Inkling2SlotState {
                base_pos: 0,
                keys: Vec::new(),
                values: Vec::new(),
                conv: vec![0.0f32; conv_len],
            })
            .collect();
        Self {
            slots,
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

    pub fn snapshot(&self) -> CpuInkling2Snapshot {
        CpuInkling2Snapshot {
            state: self.clone(),
        }
    }

    pub fn restore(&mut self, snapshot: &CpuInkling2Snapshot) {
        *self = snapshot.state.clone();
    }

    pub fn reset(&mut self) {
        for s in self.slots.iter_mut() {
            s.base_pos = 0;
            s.keys.clear();
            s.values.clear();
            s.conv.fill(0.0);
        }
        self.token_history.clear();
    }
}

/// FP32 CPU reference for Inkling 2.
pub struct CpuInkling2Model {
    gguf: Arc<GgufFile>,
    config: Inkling2Config,
    schedule: Vec<Inkling2Visit>,
    token_embd: TensorRef,
    token_norm: Vec<f32>,
    output: Mat,
    output_norm: Vec<f32>,
    output_res_query: Vec<f32>,
    layers: Vec<LayerWeights>,
    /// Indexed by `phys - loop_start`. Empty without a loop.
    loops: Vec<LoopWeights>,
}

impl CpuInkling2Model {
    pub fn from_gguf(gguf: Arc<GgufFile>) -> Result<Self> {
        let config = Inkling2Config::from_gguf(&gguf)?;
        // Hadamard-folded weights read a rotated input. This reference does not rotate.
        if gguf.metadata().keys().any(|k| k.starts_with("prism.hadamard.")) {
            return Err(CoreError::InvalidConfig(
                "inkling2: Hadamard-folded weights (prism.hadamard.*) are not supported".into(),
            ));
        }
        let d = config.hidden_size;
        let hd = config.head_dim;
        let nh = config.n_heads;
        let q_dim = config.q_dim();
        let kv_dim = config.kv_dim();
        let nc = config.conv_kernel;
        let n_exp = config.n_experts;
        let ff = config.expert_ff_dim;

        let tok = gguf.require_tensor("token_embd.weight")?;
        if tok.dims[0] as usize != d || tok.dims[1] as usize != config.vocab_size {
            return Err(shape_err(
                "token_embd.weight",
                format!("[{d}, {}]", config.vocab_size),
                tok.dims,
            ));
        }
        let token_embd = TensorRef::from_info(tok);
        let token_norm = load_vec(&gguf, "token_embd_norm.weight", d)?;
        let output = Mat::load(&gguf, "output", d, config.vocab_size)?;
        let output_norm = load_vec(&gguf, "output_norm.weight", d)?;
        let output_res_query = load_vec(&gguf, "output_res_query.weight", d)?;

        let mut layers = Vec::with_capacity(config.n_phys_layers);
        for il in 0..config.n_phys_layers {
            let p = format!("blk.{il}");
            let is_swa = config.layer_is_swa[il];
            // llama.cpp sizes the bias table by the window on sliding layers and by
            // `relative_extent` on full layers.
            let rel_extent = if is_swa {
                config.sliding_window
            } else {
                config.rel_extent
            };
            let (attn_norm, qkv_inp_norm, k_conv_proj, v_conv_proj) = if is_swa {
                (
                    Some(load_vec(&gguf, &format!("{p}.attn_norm.weight"), d)?),
                    None,
                    None,
                    None,
                )
            } else {
                (
                    None,
                    Some([
                        load_vec(&gguf, &format!("{p}.attn_q_inp_norm.weight"), d)?,
                        load_vec(&gguf, &format!("{p}.attn_k_inp_norm.weight"), d)?,
                        load_vec(&gguf, &format!("{p}.attn_v_inp_norm.weight"), d)?,
                    ]),
                    Some(Mat::load(
                        &gguf,
                        &format!("{p}.attn_k_conv_proj"),
                        d,
                        config.conv_proj_dim(),
                    )?),
                    Some(Mat::load(
                        &gguf,
                        &format!("{p}.attn_v_conv_proj"),
                        d,
                        config.conv_proj_dim(),
                    )?),
                )
            };
            let n_res = config.attn_res_queries(il);
            let attn_res_query = if n_res > 0 {
                Some(load_2d(&gguf, &format!("{p}.attn_res_query.weight"), d, n_res)?)
            } else {
                None
            };
            let exp_b_name = format!("{p}.exp_probs_b.bias");
            let exp_probs_b = if gguf.tensor(&exp_b_name).is_some() {
                Some(load_vec(&gguf, &exp_b_name, n_exp)?)
            } else {
                None
            };
            layers.push(LayerWeights {
                is_swa,
                wq: Mat::load(&gguf, &format!("{p}.attn_q"), d, q_dim)?,
                wk: Mat::load(&gguf, &format!("{p}.attn_k"), d, kv_dim)?,
                wv: Mat::load(&gguf, &format!("{p}.attn_v"), d, kv_dim)?,
                wo: Mat::load(&gguf, &format!("{p}.attn_output"), q_dim, d)?,
                w_gate: Mat::load(&gguf, &format!("{p}.attn_gate"), d, q_dim)?,
                q_clip: load_2d(&gguf, &format!("{p}.attn_q_clip.weight"), hd, nh)?,
                sink_proj: Mat::load(&gguf, &format!("{p}.attn_sink_proj"), d, nh)?,
                rel: Mat::load(&gguf, &format!("{p}.attn_rel"), d, config.rel_proj_dim())?,
                rel_bias: load_2d(
                    &gguf,
                    &format!("{p}.attn_rel_bias.weight"),
                    config.rel_dim,
                    rel_extent,
                )?,
                rel_extent,
                rel_clip: load_2d(&gguf, &format!("{p}.attn_rel_clip.weight"), config.rel_dim, nh)?,
                k_conv: load_2d(&gguf, &format!("{p}.attn_k_conv.weight"), nc, kv_dim)?,
                v_conv: load_2d(&gguf, &format!("{p}.attn_v_conv.weight"), nc, kv_dim)?,
                attn_post_conv: load_2d(&gguf, &format!("{p}.attn_post_conv.weight"), nc, d)?,
                ffn_post_conv: load_2d(&gguf, &format!("{p}.ffn_post_conv.weight"), nc, d)?,
                attn_norm,
                qkv_inp_norm,
                k_conv_proj,
                v_conv_proj,
                attn_res_query,
                ffn_res_query: load_vec(&gguf, &format!("{p}.ffn_res_query.weight"), d)?,
                ffn_norm: load_vec(&gguf, &format!("{p}.ffn_norm.weight"), d)?,
                router: Mat::load(&gguf, &format!("{p}.ffn_gate_inp"), d, n_exp)?,
                exp_probs_b,
                gate_up: ExpertMat::load(&gguf, &format!("{p}.ffn_gate_up_exps"), d, 2 * ff, n_exp)?,
                down: ExpertMat::load(&gguf, &format!("{p}.ffn_down_exps"), ff, d, n_exp)?,
            });
        }

        let mut loops = Vec::new();
        if config.has_loop() {
            let rank = config.loop_gate_rank;
            for il in config.loop_start..config.loop_end {
                let p = format!("blk.{il}");
                let mut ctrl_down = Vec::with_capacity(INKLING2_CTRL_COUNT);
                let mut ctrl_gain = Vec::with_capacity(INKLING2_CTRL_COUNT);
                let mut ctrl_forget = Vec::with_capacity(INKLING2_CTRL_COUNT);
                for c in INKLING2_CTRL_NAMES {
                    ctrl_down.push(Mat::load(&gguf, &format!("{p}.loop_{c}_ctrl_down"), 2 * d, rank)?);
                    ctrl_gain.push(Mat::load(&gguf, &format!("{p}.loop_{c}_ctrl_gain"), rank, d)?);
                    ctrl_forget.push(Mat::load(
                        &gguf,
                        &format!("{p}.loop_{c}_ctrl_forget"),
                        rank,
                        d,
                    )?);
                }
                loops.push(LoopWeights {
                    msg_query: load_2d(
                        &gguf,
                        &format!("{p}.loop_msg_query.weight"),
                        d,
                        INKLING2_CTRL_COUNT,
                    )?,
                    ctrl_down,
                    ctrl_gain,
                    ctrl_forget,
                });
            }
        }

        let schedule = config.visit_schedule();
        Ok(Self {
            gguf,
            config,
            schedule,
            token_embd,
            token_norm,
            output,
            output_norm,
            output_res_query,
            layers,
            loops,
        })
    }

    pub fn config(&self) -> &Inkling2Config {
        &self.config
    }

    pub fn gguf(&self) -> &GgufFile {
        &self.gguf
    }

    pub fn new_state(&self) -> CpuInkling2State {
        CpuInkling2State::new(&self.config)
    }

    /// Raw embedding row of a token, before `token_embd_norm`.
    pub fn embedding_vector(&self, token_id: u32) -> Result<Vec<f32>> {
        let idx = token_id as usize;
        if idx >= self.config.vocab_size_unpadded {
            return Err(CoreError::TokenOutOfRange {
                token_id,
                vocab_size: self.config.vocab_size_unpadded,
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

    /// Runs one token and returns logits over the unpadded vocabulary with the soft cap applied.
    /// `h_nextn` holds the final norm output (the LM head input).
    pub fn forward_token(
        &self,
        token_id: u32,
        pos: usize,
        state: &mut CpuInkling2State,
    ) -> Result<ForwardOutput> {
        self.forward_inner(token_id, pos, state, true)
    }

    /// Like `forward_token` but skips the LM head. `logits` comes back empty.
    pub fn forward_token_no_logits(
        &self,
        token_id: u32,
        pos: usize,
        state: &mut CpuInkling2State,
    ) -> Result<ForwardOutput> {
        self.forward_inner(token_id, pos, state, false)
    }

    /// Runs a contiguous run of tokens starting at `start_pos` and appends them to `state`.
    pub fn forward(
        &self,
        tokens: &[u32],
        start_pos: usize,
        state: &mut CpuInkling2State,
    ) -> Result<Vec<ForwardOutput>> {
        let mut outputs = Vec::with_capacity(tokens.len());
        for (i, &tok) in tokens.iter().enumerate() {
            outputs.push(self.forward_inner(tok, start_pos + i, state, true)?);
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
        state: &mut CpuInkling2State,
    ) -> Result<Vec<u32>> {
        if prompt.is_empty() {
            return Err(CoreError::InvalidArgument(
                "generate_greedy needs at least one prompt token".into(),
            ));
        }
        let mut pos = state.seq_len();
        for &tok in &prompt[..prompt.len() - 1] {
            self.forward_inner(tok, pos, state, false)?;
            pos += 1;
        }
        let mut logits = self
            .forward_inner(prompt[prompt.len() - 1], pos, state, true)?
            .logits;
        pos += 1;
        let mut out = Vec::with_capacity(max_new_tokens);
        while out.len() < max_new_tokens {
            let tok = greedy_argmax(&logits);
            out.push(tok);
            if stop_ids.contains(&tok) || out.len() == max_new_tokens {
                break;
            }
            logits = self.forward_inner(tok, pos, state, true)?.logits;
            pos += 1;
        }
        Ok(out)
    }

    fn forward_inner(
        &self,
        token_id: u32,
        pos: usize,
        state: &mut CpuInkling2State,
        want_logits: bool,
    ) -> Result<ForwardOutput> {
        let cfg = &self.config;
        if pos != state.token_history.len() {
            return Err(CoreError::InvalidArgument(format!(
                "inkling2 forward expects contiguous pos == state.seq_len() ({}), got {pos}",
                state.token_history.len()
            )));
        }
        if state.slots.len() != cfg.n_slots() {
            return Err(CoreError::InvalidArgument(format!(
                "inkling2 state has {} slots, model needs {}",
                state.slots.len(),
                cfg.n_slots()
            )));
        }
        let d = cfg.hidden_size;
        let emb = self.embedding_vector(token_id)?;
        state.token_history.push(token_id);

        let mut cur = vec![0.0f32; d];
        rms_norm(&emb, Some(&self.token_norm), cfg.rms_norm_eps, &mut cur);
        let tau = cfg.tau(pos);

        let mut taps: Option<Vec<Vec<f32>>> = state.taps.as_ref().map(|_| Vec::new());

        // The block list, already normalized the way `mix` reads it, in push order.
        let mut blocks: Vec<Vec<f32>> = Vec::new();
        let mut prelude: Vec<f32> = Vec::new();
        let mut prelude_blocks = 0usize;
        // Bank of the previous pass: its blocks after the first core block, and its output.
        let mut bank: Vec<Vec<f32>> = Vec::new();
        let mut bank_out: Vec<f32> = Vec::new();

        for v in &self.schedule {
            if cfg.has_loop() && v.phys == cfg.loop_start {
                if v.pass == 0 {
                    prelude = cur.clone();
                    prelude_blocks = blocks.len();
                } else {
                    bank = blocks[prelude_blocks + 1..].to_vec();
                    bank_out = std::mem::replace(&mut cur, prelude.clone());
                    blocks.truncate(prelude_blocks);
                }
            }
            let messages = if v.has_messages {
                let lw = &self.loops[v.phys - cfg.loop_start];
                Some(mix(&bank, &bank_out, &lw.msg_query, INKLING2_CTRL_COUNT))
            } else {
                None
            };
            cur = self.run_layer(
                v,
                pos,
                tau,
                cur,
                &mut blocks,
                messages.as_deref(),
                &mut state.slots[v.slot],
                taps.as_mut(),
            )?;
        }

        // Output: mix, norm, LM head, soft cap, drop the padded vocabulary.
        let mixed = mix(&blocks, &cur, &self.output_res_query, 1)
            .pop()
            .expect("one query");
        let mut hidden = vec![0.0f32; d];
        rms_norm(&mixed, Some(&self.output_norm), cfg.rms_norm_eps, &mut hidden);
        if let Some(t) = taps.as_mut() {
            t.push(hidden.clone());
        }
        if let Some(t) = taps {
            state.taps = Some(t);
        }

        let logits = if want_logits {
            let mut logits = self
                .output
                .apply_rows(&self.gguf, &hidden, cfg.vocab_size_unpadded)?;
            let cap = cfg.final_logit_softcap;
            if cap != 0.0 {
                let inv = 1.0f32 / cap;
                for l in logits.iter_mut() {
                    *l = (*l * inv).tanh() * cap;
                }
            }
            logits
        } else {
            Vec::new()
        };
        Ok(ForwardOutput {
            logits,
            h_nextn: hidden,
        })
    }

    /// Loop controller: `(cur - forget * cur) + gain * message`, with `gain` and `forget` from a
    /// low-rank projection of `[rms(cur); rms(message)]`.
    fn control(&self, lw: &LoopWeights, ctrl: usize, cur: &[f32], message: &[f32]) -> Result<Vec<f32>> {
        let d = cur.len();
        let mut gate_in = vec![0.0f32; 2 * d];
        {
            let (a, b) = gate_in.split_at_mut(d);
            rms_norm(cur, None, MIX_EPS, a);
            rms_norm(message, None, MIX_EPS, b);
        }
        let g = lw.ctrl_down[ctrl].apply(&self.gguf, &gate_in)?;
        let gain = lw.ctrl_gain[ctrl].apply(&self.gguf, &g)?;
        let forget = lw.ctrl_forget[ctrl].apply(&self.gguf, &g)?;
        let mut out = vec![0.0f32; d];
        for i in 0..d {
            out[i] = (cur[i] - forget[i].tanh() * cur[i]) + gain[i].tanh() * message[i];
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer(
        &self,
        v: &Inkling2Visit,
        pos: usize,
        tau: f32,
        cur: Vec<f32>,
        blocks: &mut Vec<Vec<f32>>,
        messages: Option<&[Vec<f32>]>,
        slot: &mut Inkling2SlotState,
        mut taps: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<Vec<f32>> {
        let cfg = &self.config;
        let lw = &self.layers[v.phys];
        let loop_w = if messages.is_some() {
            Some(&self.loops[v.phys - cfg.loop_start])
        } else {
            None
        };
        let d = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        let inp_sa = cur;

        // Attention inputs for Q, K, V.
        let mut inputs: Vec<Vec<f32>> = match &lw.attn_res_query {
            Some(q) => {
                let nq = q.len() / d;
                let mixed = mix(blocks, &inp_sa, q, nq);
                (0..3)
                    .map(|j| mixed[if lw.is_swa { 0 } else { j }].clone())
                    .collect()
            }
            None => vec![inp_sa.clone(), inp_sa.clone(), inp_sa.clone()],
        };
        if let (Some(msgs), Some(lpw)) = (messages, loop_w) {
            for j in 0..3 {
                inputs[j] = self.control(lpw, j, &inputs[j], &msgs[j])?;
            }
        }
        let mut normed = vec![vec![0.0f32; d]; 3];
        if lw.is_swa {
            let w = lw.attn_norm.as_deref().expect("swa layer has attn_norm");
            if messages.is_some() {
                for j in 0..3 {
                    rms_norm(&inputs[j], Some(w), eps, &mut normed[j]);
                }
            } else {
                rms_norm(&inputs[0], Some(w), eps, &mut normed[0]);
                normed[1] = normed[0].clone();
                normed[2] = normed[0].clone();
            }
        } else {
            let w = lw.qkv_inp_norm.as_ref().expect("full layer has q/k/v input norms");
            for j in 0..3 {
                rms_norm(&inputs[j], Some(&w[j]), eps, &mut normed[j]);
            }
        }

        let attn = self.attention(lw, pos, tau, &normed, slot)?;
        let attn_proj = lw.wo.apply(&self.gguf, &attn)?;
        let offs = cfg.conv_offsets();
        let attn_out = convolve(cfg, &attn_proj, &lw.attn_post_conv, None, &mut slot.conv, offs[2]);

        // The first layer of a block starts a new residual stream. The old stream joins the
        // block list.
        let ffn_inp = if v.starts_block {
            let mut b = vec![0.0f32; d];
            rms_norm(&inp_sa, None, MIX_EPS, &mut b);
            blocks.push(b);
            attn_out
        } else {
            let mut s = inp_sa;
            for i in 0..d {
                s[i] += attn_out[i];
            }
            s
        };
        if let Some(t) = taps.as_deref_mut() {
            t.push(ffn_inp.clone());
        }

        // MoE input.
        let mut x = mix(blocks, &ffn_inp, &lw.ffn_res_query, 1)
            .pop()
            .expect("one query");
        if let (Some(msgs), Some(lpw)) = (messages, loop_w) {
            x = self.control(lpw, INKLING2_CTRL_FFN, &x, &msgs[INKLING2_CTRL_FFN])?;
        }
        let mut xn = vec![0.0f32; d];
        rms_norm(&x, Some(&lw.ffn_norm), eps, &mut xn);

        let moe = self.run_moe(lw, &xn)?;
        let ffn_out = convolve(cfg, &moe, &lw.ffn_post_conv, None, &mut slot.conv, offs[3]);

        let mut out = ffn_inp;
        for i in 0..d {
            out[i] += ffn_out[i];
        }
        if let Some(t) = taps {
            t.push(out.clone());
        }
        Ok(out)
    }

    /// Self-attention for one token. Appends this token's K and V to the slot, then returns the
    /// gated attention output `[n_heads * head_dim]` (before `attn_output`).
    fn attention(
        &self,
        lw: &LayerWeights,
        pos: usize,
        tau: f32,
        inputs: &[Vec<f32>],
        slot: &mut Inkling2SlotState,
    ) -> Result<Vec<f32>> {
        let cfg = &self.config;
        let hd = cfg.head_dim;
        let nh = cfg.n_heads;
        let n_kv = cfg.n_kv_heads;
        let kv_dim = cfg.kv_dim();
        let rd = cfg.rel_dim;
        let offs = cfg.conv_offsets();
        let (in_q, in_k, in_v) = (&inputs[0], &inputs[1], &inputs[2]);

        let mut q = lw.wq.apply(&self.gguf, in_q)?;
        let k_raw = lw.wk.apply(&self.gguf, in_k)?;
        let k_dyn = match &lw.k_conv_proj {
            Some(m) => Some(m.apply(&self.gguf, in_k)?),
            None => None,
        };
        let mut k = convolve(cfg, &k_raw, &lw.k_conv, k_dyn.as_deref(), &mut slot.conv, offs[0]);
        let v_raw = lw.wv.apply(&self.gguf, in_v)?;
        let v_dyn = match &lw.v_conv_proj {
            Some(m) => Some(m.apply(&self.gguf, in_v)?),
            None => None,
        };
        let v_conv = convolve(cfg, &v_raw, &lw.v_conv, v_dyn.as_deref(), &mut slot.conv, offs[1]);
        let mut r = lw.rel.apply(&self.gguf, in_q)?;

        // Per head: Q and R get a learned per-channel scale, then an L2 clip. K gets the clip
        // alone. V gets a weightless RMS norm.
        for h in 0..nh {
            let qh = &mut q[h * hd..(h + 1) * hd];
            for (x, &s) in qh.iter_mut().zip(&lw.q_clip[h * hd..(h + 1) * hd]) {
                *x *= s;
            }
            l2_clip_inplace(qh, cfg.qk_clip);
            let rh = &mut r[h * rd..(h + 1) * rd];
            for (x, &s) in rh.iter_mut().zip(&lw.rel_clip[h * rd..(h + 1) * rd]) {
                *x *= s;
            }
            l2_clip_inplace(rh, cfg.rel_clip);
        }
        let mut v = vec![0.0f32; kv_dim];
        for h in 0..n_kv {
            l2_clip_inplace(&mut k[h * hd..(h + 1) * hd], cfg.qk_clip);
            rms_norm(
                &v_conv[h * hd..(h + 1) * hd],
                None,
                cfg.rms_norm_eps,
                &mut v[h * hd..(h + 1) * hd],
            );
        }
        if !lw.is_swa {
            q.iter_mut().for_each(|x| *x *= tau);
            r.iter_mut().for_each(|x| *x *= tau);
        }
        let sinks = lw.sink_proj.apply(&self.gguf, in_q)?;

        // Store this token's K and V, then drop keys that left the sliding window for good.
        if kv_f16_rounding() {
            k.iter_mut().for_each(|x| *x = round_to_f16(*x));
            v.iter_mut().for_each(|x| *x = round_to_f16(*x));
        }
        slot.keys.extend_from_slice(&k);
        slot.values.extend_from_slice(&v);
        if lw.is_swa {
            let keep = cfg.sliding_window;
            let n = slot.keys.len() / kv_dim;
            if n >= keep + 256 {
                let drop = n - keep;
                slot.keys.drain(..drop * kv_dim);
                slot.values.drain(..drop * kv_dim);
                slot.base_pos += drop;
            }
        }
        let n_cached = slot.keys.len() / kv_dim;
        debug_assert_eq!(slot.base_pos + n_cached, pos + 1);
        // Visible keys: all of them on full layers, distance < window on sliding layers.
        let first = if lw.is_swa {
            n_cached.saturating_sub(cfg.sliding_window)
        } else {
            0
        };

        let group = cfg.gqa_group();
        let kq_scale = 1.0f32 / (hd as f32).sqrt();
        let ext = lw.rel_extent;
        let mut out = vec![0.0f32; nh * hd];
        let mut bias = vec![0.0f32; ext];
        let mut logits = vec![0.0f32; n_cached - first];
        for h in 0..nh {
            let kv_h = h / group;
            let qh = &q[h * hd..(h + 1) * hd];
            let rh = &r[h * rd..(h + 1) * rd];
            for (dist, b) in bias.iter_mut().enumerate() {
                let row = &lw.rel_bias[dist * rd..(dist + 1) * rd];
                let mut s = 0.0f32;
                for i in 0..rd {
                    s += row[i] * rh[i];
                }
                *b = s;
            }
            let sink = sinks[h];
            let mut max = 0.0f32; // the zero sink logit takes part in the max
            for (li, j) in (first..n_cached).enumerate() {
                let dist = n_cached - 1 - j;
                let kh = &slot.keys[j * kv_dim + kv_h * hd..j * kv_dim + (kv_h + 1) * hd];
                let mut s = 0.0f32;
                for i in 0..hd {
                    s += kh[i] * qh[i];
                }
                let b = if dist < ext { bias[dist] } else { 0.0 };
                let l = s * kq_scale + (b - sink);
                logits[li] = l;
                if l > max {
                    max = l;
                }
            }
            // softmax with one extra zero logit: p_j = exp(l_j) / (1 + sum_i exp(l_i))
            let mut sum = 0.0f64;
            for l in logits.iter_mut() {
                let e = (*l - max).exp();
                *l = e;
                sum += e as f64;
            }
            sum += (0.0f32 - max).exp() as f64;
            let inv = (1.0f64 / sum) as f32;
            let oh = &mut out[h * hd..(h + 1) * hd];
            for (li, j) in (first..n_cached).enumerate() {
                let p = logits[li] * inv;
                let vh = &slot.values[j * kv_dim + kv_h * hd..j * kv_dim + (kv_h + 1) * hd];
                for i in 0..hd {
                    oh[i] += p * vh[i];
                }
            }
        }

        let gate = lw.w_gate.apply(&self.gguf, in_q)?;
        for (o, &g) in out.iter_mut().zip(gate.iter()) {
            *o *= sigmoid(g);
        }
        Ok(out)
    }

    /// Sigmoid-gated MoE with the SiTU activation. Returns the weighted sum of the selected
    /// experts, added in selection order (highest selection score first).
    fn run_moe(&self, lw: &LayerWeights, x: &[f32]) -> Result<Vec<f32>> {
        let cfg = &self.config;
        let d = cfg.hidden_size;
        let ff = cfg.expert_ff_dim;
        let top_k = cfg.n_experts_used;

        let logits = lw.router.apply(&self.gguf, x)?;
        let probs: Vec<f32> = logits.iter().map(|&l| sigmoid(l)).collect();
        let mut ranked: Vec<(usize, f32)> = match &lw.exp_probs_b {
            Some(b) => probs.iter().zip(b.iter()).map(|(&p, &bb)| p + bb).enumerate().collect(),
            None => probs.iter().copied().enumerate().collect(),
        };
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let selected: Vec<usize> = ranked[..top_k].iter().map(|&(e, _)| e).collect();

        // Weights come from the unbiased probabilities.
        let mut sum = 0.0f32;
        for &e in &selected {
            sum += probs[e];
        }
        let denom = sum + INKLING2_ROUTER_NORM_EPS;
        let w_scale = cfg.expert_weights_scale;
        let weights: Vec<f32> = selected
            .iter()
            .map(|&e| {
                let w = probs[e] / denom;
                if w_scale != 0.0 && w_scale != 1.0 {
                    w * w_scale
                } else {
                    w
                }
            })
            .collect();

        let beta = cfg.situ_beta;
        let lb = cfg.situ_linear_beta;
        let expert_out = |e: usize| -> Result<Vec<f32>> {
            let gate_up = lw.gate_up.apply(&self.gguf, e, x)?;
            let mut act = vec![0.0f32; ff];
            for j in 0..ff {
                let g = gate_up[j];
                let u = gate_up[ff + j];
                let a = ((g * (1.0 / beta)).tanh() * beta) * sigmoid(g);
                let u = if lb > 0.0 { (u * (1.0 / lb)).tanh() * lb } else { u };
                act[j] = a * u;
            }
            lw.down.apply(&self.gguf, e, &act)
        };
        let outs: Vec<Result<Vec<f32>>> = if ref_threads() > 1 {
            std::thread::scope(|sc| {
                let handles: Vec<_> = selected
                    .iter()
                    .map(|&e| {
                        let f = &expert_out;
                        sc.spawn(move || f(e))
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().expect("moe worker")).collect()
            })
        } else {
            selected.iter().map(|&e| expert_out(e)).collect()
        };

        let mut out = vec![0.0f32; d];
        for (i, (o, &w)) in outs.into_iter().zip(weights.iter()).enumerate() {
            let y = o?;
            if i == 0 {
                for j in 0..d {
                    out[j] = y[j] * w;
                }
            } else {
                for j in 0..d {
                    out[j] += y[j] * w;
                }
            }
        }
        Ok(out)
    }
}

/// Attention over depth. `blocks` holds the normalized block states in push order and `cur` is
/// the raw current stream. States are read newest block first with `cur` last, as llama.cpp
/// stacks them. Returns one mixed vector per query row.
fn mix(blocks: &[Vec<f32>], cur: &[f32], queries: &[f32], n_queries: usize) -> Vec<Vec<f32>> {
    let d = cur.len();
    debug_assert_eq!(queries.len(), n_queries * d);
    let mut cur_n = vec![0.0f32; d];
    rms_norm(cur, None, MIX_EPS, &mut cur_n);
    let mut states: Vec<&[f32]> = Vec::with_capacity(blocks.len() + 1);
    for b in blocks.iter().rev() {
        states.push(b);
    }
    states.push(&cur_n);

    let scale = 1.0f32 / (d as f32).sqrt();
    let mut out = Vec::with_capacity(n_queries);
    let mut scores = vec![0.0f32; states.len()];
    for qi in 0..n_queries {
        let q = &queries[qi * d..(qi + 1) * d];
        let mut max = f32::NEG_INFINITY;
        for (s, st) in scores.iter_mut().zip(states.iter()) {
            *s = dot(st, q) * scale;
            if *s > max {
                max = *s;
            }
        }
        let mut sum = 0.0f64;
        for s in scores.iter_mut() {
            let e = (*s - max).exp();
            *s = e;
            sum += e as f64;
        }
        let inv = (1.0f64 / sum) as f32;
        let mut o = vec![0.0f32; d];
        for (s, st) in scores.iter().zip(states.iter()) {
            let p = *s * inv;
            for i in 0..d {
                o[i] += p * st[i];
            }
        }
        out.push(o);
    }
    out
}

/// Causal short conv with a residual, then the state update.
///
/// `weight` is `[channels, conv_kernel]` with the last tap on the current input. `dynamic`
/// holds `[n_heads, conv_kernel]` extra taps where tap `lag` multiplies the input `lag` steps
/// back. The result is `(x + conv) / sqrt(taps + 1)`.
fn convolve(
    cfg: &Inkling2Config,
    x: &[f32],
    weight: &[f32],
    dynamic: Option<&[f32]>,
    conv_state: &mut [f32],
    offset: usize,
) -> Vec<f32> {
    let nc = cfg.conv_kernel;
    let hist = nc - 1;
    let n = x.len();
    debug_assert_eq!(weight.len(), n * nc);
    let scale = cfg.conv_out_scale(dynamic.is_some());
    let per_head = dynamic.map(|dv| n / (dv.len() / nc));
    let mut out = vec![0.0f32; n];
    for c in 0..n {
        let st = &mut conv_state[(offset + c) * hist..(offset + c + 1) * hist];
        let w = &weight[c * nc..(c + 1) * nc];
        let mut sum = 0.0f32;
        for i in 0..hist {
            sum += st[i] * w[i];
        }
        sum += x[c] * w[hist];
        if let (Some(dv), Some(per)) = (dynamic, per_head) {
            let head = c / per;
            for lag in 0..nc {
                let xv = if lag == 0 { x[c] } else { st[hist - lag] };
                sum += xv * dv[head * nc + lag];
            }
        }
        out[c] = (x[c] + sum) * scale;
        st.copy_within(1.., 0);
        st[hist - 1] = x[c];
    }
    out
}
