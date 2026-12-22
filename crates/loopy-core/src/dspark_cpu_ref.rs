//! Exact CPU reference for the DSpark block drafter of Inkling 2 Mini.
//!
//! The math follows llama.cpp `src/models/dflash.cpp` (`build_inject_ctx_mix`, `build_layers`,
//! `build_logits`) and `src/models/dspark.cpp` (`graph_dspark`, `build_dspark_markov_head` on
//! the RNN path with the softcap after the bias).
//!
//! Context injection, once per committed target position `p` with tapped features `f_0..f_3`:
//! 1. Per drafter layer, `c = rms(sum_i ctx_mix[i] * f_i) * ctx_norm`.
//! 2. `K = wk_ctx c`, per-head RMS norm with `attn_k_ctx_norm`, NEOX RoPE at `p`. `V = wv_ctx c`.
//!    Both go to the drafter cache at position `p`.
//! 3. `f_rnn(p) = rms(sum_i markov_ctx_mix[i] * f_i) * markov_ctx_norm`.
//!
//! Drafting at `n` context positions, with the anchor (last committed token, not yet run by the
//! target) at position `n` and `k` mask slots at `n + 1 ..= n + k`:
//! 1. Slot 0 is `rms(target token_embd[anchor]) * token_embd_norm`, slot `j > 0` is
//!    `mask_embd[j - 1]`.
//! 2. Three pre-norm layers. Q and K get per-head RMS norms and RoPE, V does not. Attention is
//!    not causal: every slot sees all context keys and all block keys. Sliding-window layers
//!    hide context keys with `n - p >= n_swa`, judged from the anchor for the whole block.
//! 3. `h_j = rms(x_j) * output_norm` and `base_j = output_target h_j` over the tokenizer
//!    vocabulary, no softcap yet.
//! 4. The RNN Markov head walks slots `1..=k`: `joint = [s, w1[prev], h_j, f_rnn(n - 1)]`,
//!    `g, c, m = split(joint_proj joint + b)`, `s = tanh(c) + sigmoid(g) (s - tanh(c))`,
//!    `col = softcap(base_j + w2 tanh(m) + w2_b)`, draft `j` is `argmax(col)` and becomes `prev`.
//!
//! The target verifies the drafts. Block K/V never enter the cache, so after a verify only the
//! accepted positions are injected and nothing needs rolling back. `CpuDSparkState::truncate`
//! exists for callers that inject ahead.

use std::sync::Arc;

use loopy_gguf::{dequantize_row, GgmlType, GgufFile, TensorInfo};

use crate::dspark_config::DSparkConfig;
use crate::error::{CoreError, Result};
use crate::inkling2_config::{Inkling2Config, Inkling2Visit};
use crate::inkling2_cpu_ref::{CpuInkling2Model, CpuInkling2State};
use crate::ops::{dot_f32_f64acc, matvec_quant, ref_f64_accum, rms_norm, rope_neox_inplace};
use crate::sampling::greedy_argmax;

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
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

fn shape_err(name: &str, expected: String, got: [u64; 4]) -> CoreError {
    CoreError::TensorShapeMismatch {
        name: name.to_string(),
        expected,
        got,
    }
}

/// A 2D weight `[cols, rows]` inside one of the two GGUF files.
#[derive(Clone, Debug)]
struct Mat {
    ggml_type: GgmlType,
    shard_index: usize,
    byte_offset: usize,
    byte_size: usize,
    rows: usize,
    cols: usize,
}

impl Mat {
    fn from_info(info: &TensorInfo, cols: usize, rows: usize) -> Self {
        Self {
            ggml_type: info.ggml_type,
            shard_index: info.shard_index,
            byte_offset: info.byte_offset as usize,
            byte_size: info.byte_size,
            rows,
            cols,
        }
    }

    /// `name` is the full tensor name. `rows_at_least` allows a padded row count.
    fn load(
        g: &GgufFile,
        name: &str,
        cols: usize,
        rows: usize,
        rows_at_least: bool,
    ) -> Result<Self> {
        let info = g.require_tensor(name)?;
        let got_rows = info.dims[1] as usize;
        let rows_ok = if rows_at_least {
            got_rows >= rows
        } else {
            got_rows == rows
        };
        if info.dims[0] as usize != cols || !rows_ok || info.dims[2] > 1 || info.dims[3] > 1 {
            return Err(shape_err(name, format!("[{cols}, {rows}]"), info.dims));
        }
        Ok(Self::from_info(info, cols, got_rows))
    }

    #[inline]
    fn bytes<'a>(&self, g: &'a GgufFile) -> &'a [u8] {
        &g.shard_data_slice(self.shard_index)[self.byte_offset..self.byte_offset + self.byte_size]
    }

    fn apply_rows(&self, g: &GgufFile, x: &[f32], n_rows: usize) -> Result<Vec<f32>> {
        let row_bytes = self.ggml_type.row_byte_size(self.cols as u64)?;
        let mut out = vec![0.0f32; n_rows];
        matvec_quant(
            self.ggml_type,
            &self.bytes(g)[..n_rows * row_bytes],
            n_rows,
            self.cols,
            x,
            &mut out,
        )?;
        Ok(out)
    }

    fn apply(&self, g: &GgufFile, x: &[f32]) -> Result<Vec<f32>> {
        self.apply_rows(g, x, self.rows)
    }

    fn row(&self, g: &GgufFile, r: usize) -> Result<Vec<f32>> {
        let row_bytes = self.ggml_type.row_byte_size(self.cols as u64)?;
        let mut out = vec![0.0f32; self.cols];
        dequantize_row(
            self.ggml_type,
            &self.bytes(g)[r * row_bytes..(r + 1) * row_bytes],
            &mut out,
        )?;
        Ok(out)
    }
}

fn load_vec(g: &GgufFile, name: &str, len: usize) -> Result<Vec<f32>> {
    let info = g.require_tensor(name)?;
    if info.n_elements() != len {
        return Err(shape_err(name, format!("{len} elements"), info.dims));
    }
    Ok(g.dequantize_tensor(name)?)
}

struct DLayer {
    attn_norm: Vec<f32>,
    wq: Mat,
    wk: Mat,
    wv: Mat,
    wo: Mat,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    ctx_mix: Vec<f32>,
    ctx_norm: Vec<f32>,
    wk_ctx: Mat,
    wv_ctx: Mat,
    k_ctx_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate: Mat,
    up: Mat,
    down: Mat,
}

/// Drafter cache: context K/V per layer and Markov context rows, all indexed by position.
#[derive(Clone, Debug, Default)]
pub struct CpuDSparkState {
    /// Per layer, `[n_ctx, kv_dim]` keys after the norm and RoPE.
    pub ctx_k: Vec<Vec<f32>>,
    /// Per layer, `[n_ctx, kv_dim]` values.
    pub ctx_v: Vec<Vec<f32>>,
    /// `[n_ctx, hidden]`
    pub f_rnn: Vec<f32>,
    n_ctx: usize,
}

impl CpuDSparkState {
    /// Committed positions with injected context.
    pub fn len(&self) -> usize {
        self.n_ctx
    }

    pub fn is_empty(&self) -> bool {
        self.n_ctx == 0
    }

    /// Drops every position at or past `n`.
    pub fn truncate(&mut self, n: usize) {
        if n >= self.n_ctx {
            return;
        }
        let kv = self
            .ctx_k
            .first()
            .map_or(0, |k| k.len() / self.n_ctx.max(1));
        let d = self.f_rnn.len() / self.n_ctx.max(1);
        for k in self.ctx_k.iter_mut() {
            k.truncate(n * kv);
        }
        for v in self.ctx_v.iter_mut() {
            v.truncate(n * kv);
        }
        self.f_rnn.truncate(n * d);
        self.n_ctx = n;
    }

    pub fn reset(&mut self) {
        self.truncate(0);
    }
}

/// One drafted block.
#[derive(Clone, Debug)]
pub struct DSparkDraft {
    /// Drafted tokens for positions `n + 1 ..= n + k`.
    pub tokens: Vec<u32>,
    /// Softmax probability of each drafted token under its final column.
    pub confidence: Vec<f32>,
    /// `[k + 1][hidden]` final hidden states of all block slots, anchor first.
    pub hidden: Vec<Vec<f32>>,
    /// `[k][vocab]` final columns (base plus Markov bias, soft capped) of the drafted slots.
    pub logits: Vec<Vec<f32>>,
}

/// FP32 CPU reference for the DSpark drafter. Borrows `token_embd` and `output` from the target.
pub struct CpuDSparkDrafter {
    gguf: Arc<GgufFile>,
    target: Arc<GgufFile>,
    config: DSparkConfig,
    target_embd: Mat,
    target_output: Mat,
    /// The target's own `token_embd_norm`, for a tap at visit 0.
    target_token_norm: Vec<f32>,
    target_eps: f32,
    token_embd_norm: Vec<f32>,
    output_norm: Vec<f32>,
    /// `[block_size - 1, hidden]`
    mask_embd: Vec<f32>,
    markov_ctx_mix: Vec<f32>,
    markov_ctx_norm: Vec<f32>,
    markov_w1: Mat,
    markov_w2: Mat,
    markov_w2_b: Option<Vec<f32>>,
    joint_proj: Mat,
    joint_b: Vec<f32>,
    layers: Vec<DLayer>,
}

impl CpuDSparkDrafter {
    /// `gguf` is the drafter, `target` the Inkling 2 model it drafts for.
    pub fn from_gguf(gguf: Arc<GgufFile>, target: Arc<GgufFile>) -> Result<Self> {
        let config = DSparkConfig::from_gguf(&gguf)?;
        let target_cfg = Inkling2Config::from_gguf(&target)?;
        config.check_target(&target_cfg)?;
        let d = config.hidden_size;
        let hd = config.head_dim;
        let nf = config.n_feats();
        let r = config.markov_rank;
        let v = config.vocab_size;

        let target_embd = Mat::load(&target, "token_embd.weight", d, v, true)?;
        let target_output = Mat::load(&target, "output.weight", d, v, true)?;
        let target_token_norm = load_vec(&target, "token_embd_norm.weight", d)?;

        let mask_info = gguf.require_tensor("mask_embd.weight")?;
        if mask_info.dims[0] as usize != d || (mask_info.dims[1] as usize) < config.max_draft() {
            return Err(shape_err(
                "mask_embd.weight",
                format!("[{d}, >= {}]", config.max_draft()),
                mask_info.dims,
            ));
        }
        let mask_embd = gguf.dequantize_tensor("mask_embd.weight")?;

        let markov_w2_b = if gguf.tensor("markov_w2.bias").is_some() {
            Some(load_vec(&gguf, "markov_w2.bias", v)?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(config.n_layers);
        for il in 0..config.n_layers {
            let p = format!("blk.{il}");
            let q_dim = config.q_dim();
            let kv_dim = config.kv_dim();
            let ff = config.ff_dim;
            layers.push(DLayer {
                attn_norm: load_vec(&gguf, &format!("{p}.attn_norm.weight"), d)?,
                wq: Mat::load(&gguf, &format!("{p}.attn_q.weight"), d, q_dim, false)?,
                wk: Mat::load(&gguf, &format!("{p}.attn_k.weight"), d, kv_dim, false)?,
                wv: Mat::load(&gguf, &format!("{p}.attn_v.weight"), d, kv_dim, false)?,
                wo: Mat::load(&gguf, &format!("{p}.attn_output.weight"), q_dim, d, false)?,
                q_norm: load_vec(&gguf, &format!("{p}.attn_q_norm.weight"), hd)?,
                k_norm: load_vec(&gguf, &format!("{p}.attn_k_norm.weight"), hd)?,
                ctx_mix: load_vec(&gguf, &format!("{p}.ctx_mix.weight"), nf)?,
                ctx_norm: load_vec(&gguf, &format!("{p}.ctx_norm.weight"), d)?,
                wk_ctx: Mat::load(&gguf, &format!("{p}.attn_k_ctx.weight"), d, kv_dim, false)?,
                wv_ctx: Mat::load(&gguf, &format!("{p}.attn_v_ctx.weight"), d, kv_dim, false)?,
                k_ctx_norm: load_vec(&gguf, &format!("{p}.attn_k_ctx_norm.weight"), hd)?,
                ffn_norm: load_vec(&gguf, &format!("{p}.ffn_norm.weight"), d)?,
                gate: Mat::load(&gguf, &format!("{p}.ffn_gate.weight"), d, ff, false)?,
                up: Mat::load(&gguf, &format!("{p}.ffn_up.weight"), d, ff, false)?,
                down: Mat::load(&gguf, &format!("{p}.ffn_down.weight"), ff, d, false)?,
            });
        }

        Ok(Self {
            token_embd_norm: load_vec(&gguf, "token_embd_norm.weight", d)?,
            output_norm: load_vec(&gguf, "output_norm.weight", d)?,
            mask_embd,
            markov_ctx_mix: load_vec(&gguf, "markov_ctx_mix.weight", nf)?,
            markov_ctx_norm: load_vec(&gguf, "markov_ctx_norm.weight", d)?,
            markov_w1: Mat::load(&gguf, "markov_w1.weight", r, v, false)?,
            markov_w2: Mat::load(&gguf, "markov_w2.weight", r, v, false)?,
            markov_w2_b,
            joint_proj: Mat::load(&gguf, "joint_proj.weight", config.joint_dim(), 3 * r, false)?,
            joint_b: load_vec(&gguf, "joint_proj.bias", 3 * r)?,
            layers,
            target_embd,
            target_output,
            target_token_norm,
            target_eps: target_cfg.rms_norm_eps,
            gguf,
            target,
            config,
        })
    }

    pub fn config(&self) -> &DSparkConfig {
        &self.config
    }

    pub fn gguf(&self) -> &GgufFile {
        &self.gguf
    }

    pub fn new_state(&self) -> CpuDSparkState {
        CpuDSparkState {
            ctx_k: vec![Vec::new(); self.config.n_layers],
            ctx_v: vec![Vec::new(); self.config.n_layers],
            f_rnn: Vec::new(),
            n_ctx: 0,
        }
    }

    /// The drafter's features for one target token, read from `CpuInkling2State::taps` right
    /// after that token's forward. `token_id` is only used for a tap at visit 0.
    pub fn features_from_taps(
        &self,
        target_cfg: &Inkling2Config,
        schedule: &[Inkling2Visit],
        taps: &[Vec<f32>],
        token_id: u32,
    ) -> Result<Vec<Vec<f32>>> {
        let n_visits = target_cfg.n_visits();
        if taps.len() != 2 * n_visits + 1 {
            return Err(CoreError::InvalidArgument(format!(
                "dspark: expected {} target taps, got {} (enable CpuInkling2State::taps)",
                2 * n_visits + 1,
                taps.len()
            )));
        }
        let layer_out = |v: usize| taps[2 * v + 1].clone();
        let mut out = Vec::with_capacity(self.config.n_feats());
        for &l in &self.config.target_layers {
            let f = if l == n_visits {
                taps[2 * n_visits].clone()
            } else if schedule[l].resets_to_prelude {
                // Every loop pass restarts from the prelude output.
                layer_out(target_cfg.loop_start - 1)
            } else if l == 0 {
                let emb = self.target_embedding_row(token_id)?;
                let mut x = vec![0.0f32; emb.len()];
                rms_norm(&emb, Some(&self.target_token_norm), self.target_eps, &mut x);
                x
            } else {
                layer_out(l - 1)
            };
            out.push(f);
        }
        Ok(out)
    }

    fn target_embedding_row(&self, token: u32) -> Result<Vec<f32>> {
        if token as usize >= self.config.vocab_size {
            return Err(CoreError::TokenOutOfRange {
                token_id: token,
                vocab_size: self.config.vocab_size,
            });
        }
        self.target_embd.row(&self.target, token as usize)
    }

    /// `rms(sum_i mix[i] * feats[i]) * norm`.
    fn mix_norm(&self, mix: &[f32], norm: &[f32], feats: &[&[f32]]) -> Vec<f32> {
        let d = self.config.hidden_size;
        let mut acc = vec![0.0f32; d];
        for (i, f) in feats.iter().enumerate() {
            let w = mix[i];
            for j in 0..d {
                acc[j] += w * f[j];
            }
        }
        let mut out = vec![0.0f32; d];
        rms_norm(&acc, Some(norm), self.config.rms_norm_eps, &mut out);
        out
    }

    /// Per-head RMS norm, then optional NEOX RoPE at `pos`.
    fn head_norm_rope(&self, x: &mut [f32], n_heads: usize, w: &[f32], pos: Option<usize>) {
        let hd = self.config.head_dim;
        let mut tmp = vec![0.0f32; hd];
        for h in 0..n_heads {
            let head = &mut x[h * hd..(h + 1) * hd];
            rms_norm(head, Some(w), self.config.rms_norm_eps, &mut tmp);
            head.copy_from_slice(&tmp);
            if let Some(p) = pos {
                rope_neox_inplace(head, p, self.config.rope_theta, self.config.rope_dim, None);
            }
        }
    }

    /// Writes the context K/V and the Markov context row of position `pos`, which must equal
    /// `state.len()`. `feats` holds one vector per `target_layers` entry.
    pub fn inject(&self, state: &mut CpuDSparkState, pos: usize, feats: &[&[f32]]) -> Result<()> {
        let cfg = &self.config;
        if pos != state.n_ctx {
            return Err(CoreError::InvalidArgument(format!(
                "dspark inject expects pos == state.len() ({}), got {pos}",
                state.n_ctx
            )));
        }
        if feats.len() != cfg.n_feats() || feats.iter().any(|f| f.len() != cfg.hidden_size) {
            return Err(CoreError::InvalidArgument(format!(
                "dspark inject needs {} feature vectors of {} values",
                cfg.n_feats(),
                cfg.hidden_size
            )));
        }
        for (il, lw) in self.layers.iter().enumerate() {
            let c = self.mix_norm(&lw.ctx_mix, &lw.ctx_norm, feats);
            let mut k = lw.wk_ctx.apply(&self.gguf, &c)?;
            self.head_norm_rope(&mut k, cfg.n_kv_heads, &lw.k_ctx_norm, Some(pos));
            let v = lw.wv_ctx.apply(&self.gguf, &c)?;
            state.ctx_k[il].extend_from_slice(&k);
            state.ctx_v[il].extend_from_slice(&v);
        }
        let f = self.mix_norm(&self.markov_ctx_mix, &self.markov_ctx_norm, feats);
        state.f_rnn.extend_from_slice(&f);
        state.n_ctx += 1;
        Ok(())
    }

    /// Final hidden states of a block `[anchor, mask * n_draft]` at positions `n ..= n + n_draft`.
    pub fn block_hidden(
        &self,
        state: &CpuDSparkState,
        anchor: u32,
        n_draft: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let cfg = &self.config;
        let n = state.n_ctx;
        let len = n_draft + 1;
        if n_draft == 0 || n_draft > cfg.max_draft() {
            return Err(CoreError::InvalidArgument(format!(
                "dspark draft length {n_draft} outside 1..={}",
                cfg.max_draft()
            )));
        }
        let d = cfg.hidden_size;
        let hd = cfg.head_dim;
        let nh = cfg.n_heads;
        let nkv = cfg.n_kv_heads;
        let kv_dim = cfg.kv_dim();
        let group = nh / nkv;
        let eps = cfg.rms_norm_eps;

        let mut x: Vec<Vec<f32>> = Vec::with_capacity(len);
        let emb = self.target_embedding_row(anchor)?;
        let mut a = vec![0.0f32; d];
        rms_norm(&emb, Some(&self.token_embd_norm), eps, &mut a);
        x.push(a);
        for j in 1..len {
            x.push(self.mask_embd[(j - 1) * d..j * d].to_vec());
        }
        if cfg.embedding_scale != 0.0 {
            for row in x.iter_mut() {
                row.iter_mut().for_each(|v| *v *= cfg.embedding_scale);
            }
        }

        for (il, lw) in self.layers.iter().enumerate() {
            let mut qs = Vec::with_capacity(len);
            let mut ks = Vec::with_capacity(len);
            let mut vs = Vec::with_capacity(len);
            for (t, xt) in x.iter().enumerate() {
                let mut nn = vec![0.0f32; d];
                rms_norm(xt, Some(&lw.attn_norm), eps, &mut nn);
                let mut q = lw.wq.apply(&self.gguf, &nn)?;
                let mut k = lw.wk.apply(&self.gguf, &nn)?;
                let v = lw.wv.apply(&self.gguf, &nn)?;
                self.head_norm_rope(&mut q, nh, &lw.q_norm, Some(n + t));
                self.head_norm_rope(&mut k, nkv, &lw.k_norm, Some(n + t));
                qs.push(q);
                ks.push(k);
                vs.push(v);
            }
            // Visible context keys for the whole block.
            let ctx_pos: Vec<usize> = (0..n).filter(|&p| !cfg.key_masked(il, n, p)).collect();
            let ck = &state.ctx_k[il];
            let cv = &state.ctx_v[il];
            let n_keys = ctx_pos.len() + len;

            let mut new_x = Vec::with_capacity(len);
            for t in 0..len {
                let mut attn = vec![0.0f32; nh * hd];
                let mut scores = vec![0.0f32; n_keys];
                for h in 0..nh {
                    let kvh = h / group;
                    let q = &qs[t][h * hd..(h + 1) * hd];
                    let key = |i: usize| -> &[f32] {
                        if i < ctx_pos.len() {
                            let p = ctx_pos[i];
                            &ck[p * kv_dim + kvh * hd..p * kv_dim + (kvh + 1) * hd]
                        } else {
                            &ks[i - ctx_pos.len()][kvh * hd..(kvh + 1) * hd]
                        }
                    };
                    let val = |i: usize| -> &[f32] {
                        if i < ctx_pos.len() {
                            let p = ctx_pos[i];
                            &cv[p * kv_dim + kvh * hd..p * kv_dim + (kvh + 1) * hd]
                        } else {
                            &vs[i - ctx_pos.len()][kvh * hd..(kvh + 1) * hd]
                        }
                    };
                    let mut max = f32::NEG_INFINITY;
                    for (i, s) in scores.iter_mut().enumerate() {
                        *s = dot(q, key(i)) * cfg.attn_scale;
                        max = max.max(*s);
                    }
                    let mut sum = 0.0f64;
                    for s in scores.iter_mut() {
                        let e = (*s - max).exp();
                        *s = e;
                        sum += e as f64;
                    }
                    let inv = (1.0f64 / sum) as f32;
                    let o = &mut attn[h * hd..(h + 1) * hd];
                    for (i, &s) in scores.iter().enumerate() {
                        let p = s * inv;
                        for (oj, &vj) in o.iter_mut().zip(val(i).iter()) {
                            *oj += p * vj;
                        }
                    }
                }
                let out = lw.wo.apply(&self.gguf, &attn)?;
                let mut ffn_inp = out;
                for (fi, &xi) in ffn_inp.iter_mut().zip(x[t].iter()) {
                    *fi += xi;
                }
                let mut hn = vec![0.0f32; d];
                rms_norm(&ffn_inp, Some(&lw.ffn_norm), eps, &mut hn);
                let g = lw.gate.apply(&self.gguf, &hn)?;
                let u = lw.up.apply(&self.gguf, &hn)?;
                let act: Vec<f32> = g.iter().zip(u.iter()).map(|(&g, &u)| silu(g) * u).collect();
                let ffn = lw.down.apply(&self.gguf, &act)?;
                let mut y = ffn;
                for (yi, &fi) in y.iter_mut().zip(ffn_inp.iter()) {
                    *yi += fi;
                }
                new_x.push(y);
            }
            x = new_x;
        }

        Ok(x.iter()
            .map(|xt| {
                let mut h = vec![0.0f32; d];
                rms_norm(xt, Some(&self.output_norm), eps, &mut h);
                h
            })
            .collect())
    }

    /// Uncapped target LM head over the tokenizer vocabulary.
    pub fn base_logits(&self, h: &[f32]) -> Result<Vec<f32>> {
        self.target_output
            .apply_rows(&self.target, h, self.config.vocab_size)
    }

    /// Drafts `n_draft` tokens after `anchor`. Needs at least one injected position, since the
    /// Markov head reads `f_rnn` of position `n - 1`.
    pub fn draft(
        &self,
        state: &CpuDSparkState,
        anchor: u32,
        n_draft: usize,
    ) -> Result<DSparkDraft> {
        let cfg = &self.config;
        let n = state.n_ctx;
        if n == 0 {
            return Err(CoreError::InvalidArgument(
                "dspark draft needs at least one injected context position".into(),
            ));
        }
        let hidden = self.block_hidden(state, anchor, n_draft)?;
        let d = cfg.hidden_size;
        let r = cfg.markov_rank;
        let f_rnn = &state.f_rnn[(n - 1) * d..n * d];

        let mut s = vec![0.0f32; r];
        let mut prev = anchor;
        let mut tokens = Vec::with_capacity(n_draft);
        let mut confidence = Vec::with_capacity(n_draft);
        let mut logits = Vec::with_capacity(n_draft);
        let mut joint = vec![0.0f32; cfg.joint_dim()];
        for h in hidden.iter().skip(1) {
            let w1p = self.markov_w1.row(&self.gguf, prev as usize)?;
            joint[..r].copy_from_slice(&s);
            joint[r..2 * r].copy_from_slice(&w1p);
            joint[2 * r..2 * r + d].copy_from_slice(h);
            joint[2 * r + d..].copy_from_slice(f_rnn);
            let mut j = self.joint_proj.apply(&self.gguf, &joint)?;
            for (ji, &bi) in j.iter_mut().zip(self.joint_b.iter()) {
                *ji += bi;
            }
            for i in 0..r {
                let gate = sigmoid(j[i]);
                let cand = j[r + i].tanh();
                s[i] = cand + gate * (s[i] - cand);
            }
            let markov: Vec<f32> = j[2 * r..3 * r].iter().map(|v| v.tanh()).collect();
            let mut col = self.markov_w2.apply(&self.gguf, &markov)?;
            if let Some(b) = &self.markov_w2_b {
                for (c, &bv) in col.iter_mut().zip(b.iter()) {
                    *c += bv;
                }
            }
            let base = self.base_logits(h)?;
            for (c, &bv) in col.iter_mut().zip(base.iter()) {
                *c += bv;
            }
            let cap = cfg.final_logit_softcap;
            if cap > 0.0 {
                let inv = 1.0f32 / cap;
                for c in col.iter_mut() {
                    *c = (*c * inv).tanh() * cap;
                }
            }
            let tok = greedy_argmax(&col);
            let max = col[tok as usize];
            let sum: f64 = col.iter().map(|&c| ((c - max) as f64).exp()).sum();
            tokens.push(tok);
            confidence.push((1.0 / sum) as f32);
            logits.push(col);
            prev = tok;
        }
        Ok(DSparkDraft {
            tokens,
            confidence,
            hidden,
            logits,
        })
    }
}

/// Acceptance counters of a speculative run.
#[derive(Clone, Debug, Default)]
pub struct DSparkSpecStats {
    /// Verify steps that carried a draft.
    pub steps: usize,
    /// Plain target steps without a draft (the last token of a budget).
    pub plain_steps: usize,
    pub drafted: usize,
    pub accepted: usize,
    /// `hist[a]` counts steps that accepted `a` drafts.
    pub hist: Vec<usize>,
}

impl DSparkSpecStats {
    /// Tokens committed per drafted verify step: accepted drafts plus the target's own token.
    pub fn mean_accepted_len(&self) -> f64 {
        if self.steps == 0 {
            return 0.0;
        }
        (self.accepted + self.steps) as f64 / self.steps as f64
    }

    pub fn acceptance_rate(&self) -> f64 {
        if self.drafted == 0 {
            return 0.0;
        }
        self.accepted as f64 / self.drafted as f64
    }
}

/// Greedy speculative decoding on the CPU: the drafter proposes up to `n_draft` tokens, the
/// target checks them one by one and stops at the first miss. Emits exactly the tokens of
/// `CpuInkling2Model::generate_greedy`, stop token included. `edit_draft(step, committed,
/// draft)` sees each draft before the verify, where `committed` counts the tokens generated so
/// far, and may rewrite it. Tests use it to force long accepted runs.
#[allow(clippy::too_many_arguments)]
pub fn generate_greedy_dspark_with(
    target: &CpuInkling2Model,
    drafter: &CpuDSparkDrafter,
    prompt: &[u32],
    max_new_tokens: usize,
    stop_ids: &[u32],
    n_draft: usize,
    mut edit_draft: impl FnMut(usize, usize, &mut Vec<u32>),
) -> Result<(Vec<u32>, DSparkSpecStats)> {
    if prompt.is_empty() {
        return Err(CoreError::InvalidArgument(
            "dspark generate needs at least one prompt token".into(),
        ));
    }
    let n_draft = n_draft.clamp(1, drafter.config().max_draft());
    let tcfg = target.config().clone();
    let schedule = tcfg.visit_schedule();
    let mut tstate: CpuInkling2State = target.new_state();
    tstate.taps = Some(Vec::new());
    let mut dstate = drafter.new_state();
    let mut stats = DSparkSpecStats {
        hist: vec![0; n_draft + 1],
        ..Default::default()
    };

    // Runs one target token, injects its features, returns its logits.
    let step = |tok: u32,
                want_logits: bool,
                tstate: &mut CpuInkling2State,
                dstate: &mut CpuDSparkState|
     -> Result<Vec<f32>> {
        let pos = tstate.seq_len();
        let out = if want_logits {
            target.forward_token(tok, pos, tstate)?
        } else {
            target.forward_token_no_logits(tok, pos, tstate)?
        };
        let taps = tstate.taps.as_ref().expect("taps enabled");
        let feats = drafter.features_from_taps(&tcfg, &schedule, taps, tok)?;
        let refs: Vec<&[f32]> = feats.iter().map(Vec::as_slice).collect();
        drafter.inject(dstate, pos, &refs)?;
        Ok(out.logits)
    };

    for &tok in &prompt[..prompt.len() - 1] {
        step(tok, false, &mut tstate, &mut dstate)?;
    }
    let logits = step(prompt[prompt.len() - 1], true, &mut tstate, &mut dstate)?;
    let mut out = Vec::with_capacity(max_new_tokens);
    if max_new_tokens == 0 {
        return Ok((out, stats));
    }
    let mut anchor = greedy_argmax(&logits);
    out.push(anchor);
    if stop_ids.contains(&anchor) {
        return Ok((out, stats));
    }
    while out.len() < max_new_tokens {
        let k = n_draft.min(max_new_tokens - out.len() - 1);
        if k == 0 {
            let logits = step(anchor, true, &mut tstate, &mut dstate)?;
            stats.plain_steps += 1;
            anchor = greedy_argmax(&logits);
            out.push(anchor);
            if stop_ids.contains(&anchor) {
                break;
            }
            continue;
        }
        let mut draft = drafter.draft(&dstate, anchor, k)?.tokens;
        edit_draft(stats.steps, out.len(), &mut draft);
        draft.truncate(k);
        stats.steps += 1;
        stats.drafted += draft.len();

        let mut cur = anchor;
        let mut accepted = 0usize;
        let mut stop = false;
        for j in 0..=draft.len() {
            let logits = step(cur, true, &mut tstate, &mut dstate)?;
            let g = greedy_argmax(&logits);
            out.push(g);
            if stop_ids.contains(&g) || out.len() >= max_new_tokens {
                stop = true;
                if j < draft.len() && g == draft[j] {
                    accepted += 1;
                }
                break;
            }
            if j < draft.len() && g == draft[j] {
                accepted += 1;
                cur = g;
            } else {
                anchor = g;
                break;
            }
        }
        stats.accepted += accepted;
        stats.hist[accepted] += 1;
        if stop {
            break;
        }
    }
    Ok((out, stats))
}

/// `generate_greedy_dspark_with` without draft edits.
pub fn generate_greedy_dspark(
    target: &CpuInkling2Model,
    drafter: &CpuDSparkDrafter,
    prompt: &[u32],
    max_new_tokens: usize,
    stop_ids: &[u32],
    n_draft: usize,
) -> Result<(Vec<u32>, DSparkSpecStats)> {
    generate_greedy_dspark_with(
        target,
        drafter,
        prompt,
        max_new_tokens,
        stop_ids,
        n_draft,
        |_, _, _| {},
    )
}

/// Default confidence floor of the first draft (below this, skip verifying any draft).
pub const DSPARK_DEFAULT_FIRST_GATE: f32 = 0.55;

/// Draft length and confidence gate for DSpark speculative decoding. Shared by the CPU loop and
/// the CUDA engine so both are tested on the host.
///
/// Block length runs between `min_draft + 1` and `max_draft + 1` slots (4 to 8 by default). It
/// follows an exponential average of accepted drafts per step: two slots of headroom over what
/// recent steps accepted, so a good streak grows the block and a bad one shrinks it. `first_gate`
/// skips the verify window altogether when the first draft's confidence falls below `first_gate`
/// (`0` disables), and `gate` cuts later drafts where the running product of draft confidences
/// drops below `gate`. DSpark has no confidence head, so the confidence is the softmax
/// probability of the drafted token under its final column.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DSparkPolicyConfig {
    pub min_draft: usize,
    pub max_draft: usize,
    /// Running confidence product below which drafts are not verified. `0` verifies all.
    pub gate: f32,
    /// Confidence floor for draft 0; if `conf[0] < first_gate` (`> 0`), return `0`.
    pub first_gate: f32,
    /// Weight of the newest step in the acceptance average.
    pub ema_alpha: f32,
    /// Slots of headroom over the average.
    pub headroom: usize,
}

/// Default confidence product floor of the gate.
pub const DSPARK_DEFAULT_GATE: f32 = 0.02;

impl Default for DSparkPolicyConfig {
    fn default() -> Self {
        Self {
            min_draft: 3,
            max_draft: 7,
            gate: DSPARK_DEFAULT_GATE,
            first_gate: 0.0,
            ema_alpha: 0.25,
            headroom: 2,
        }
    }
}

/// Expected-throughput cost model for DSpark verification steps, normalized to a plain
/// single-token target decode step (`1.0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DSparkTimingModel {
    /// Relative cost of one drafter forward pass compared with a plain single-token step (`1.0`).
    pub draft_cost: f32,
    /// Fixed relative cost of entering a verify step compared with a plain single-token step.
    pub verify_base: f32,
    /// Marginal relative cost per verified draft token.
    pub verify_per_tok: f32,
}

impl Default for DSparkTimingModel {
    fn default() -> Self {
        Self {
            draft_cost: 0.0,
            verify_base: 1.35,
            verify_per_tok: 0.50,
        }
    }
}

#[derive(Clone, Debug)]
pub struct DSparkPolicy {
    cfg: DSparkPolicyConfig,
    ema_accepted: f32,
    n_draft: usize,
}

impl DSparkPolicy {
    /// `trained_max` is `DSparkConfig::max_draft`, which caps `max_draft`.
    pub fn new(mut cfg: DSparkPolicyConfig, trained_max: usize) -> Self {
        cfg.max_draft = cfg.max_draft.clamp(1, trained_max.max(1));
        cfg.min_draft = cfg.min_draft.clamp(1, cfg.max_draft);
        Self {
            cfg,
            ema_accepted: cfg.max_draft as f32,
            n_draft: cfg.max_draft,
        }
    }

    pub fn config(&self) -> &DSparkPolicyConfig {
        &self.cfg
    }

    /// Lowers the draft ceiling to `k` (at least 1), for a user set `--draft-len`.
    pub fn cap_max_draft(&mut self, k: usize) {
        self.cfg.max_draft = self.cfg.max_draft.min(k.max(1));
        self.cfg.min_draft = self.cfg.min_draft.min(self.cfg.max_draft);
        self.n_draft = self.n_draft.clamp(self.cfg.min_draft, self.cfg.max_draft);
        self.ema_accepted = self.ema_accepted.min(self.cfg.max_draft as f32);
    }

    /// Current block drafts (block length minus one).
    pub fn n_draft(&self) -> usize {
        self.n_draft
    }

    pub fn ema_accepted(&self) -> f32 {
        self.ema_accepted
    }

    /// Drafts for the next step given `remaining` tokens of budget. `0` means a plain step:
    /// with one token left a draft cannot pay off.
    pub fn next_len(&self, remaining: usize) -> usize {
        if remaining <= 1 {
            0
        } else {
            self.n_draft.min(remaining - 1)
        }
    }

    /// How many leading drafts to verify.
    pub fn gate(&self, confidence: &[f32]) -> usize {
        if confidence.is_empty() {
            return 0;
        }
        if self.cfg.first_gate > 0.0 && confidence[0] < self.cfg.first_gate {
            return 0;
        }
        if self.cfg.gate <= 0.0 {
            return confidence.len();
        }
        let mut p = 1.0f32;
        for (i, &c) in confidence.iter().enumerate() {
            p *= c;
            if i > 0 && p < self.cfg.gate {
                return i;
            }
        }
        confidence.len()
    }

    /// Picks the prefix length `m` in `0..=confidence.len()` maximizing expected accepted
    /// throughput `(1 + sum_{j=1..=m} prod_{t<j} conf[t]) / cost(m)` under `timing`.
    pub fn gate_expected_throughput(&self, confidence: &[f32], timing: &DSparkTimingModel) -> usize {
        if confidence.is_empty() {
            return 0;
        }
        if self.cfg.first_gate > 0.0 && confidence[0] < self.cfg.first_gate {
            return 0;
        }
        if self.cfg.gate <= 0.0 {
            return confidence.len();
        }
        let draft = timing.draft_cost.max(0.0);
        let mut best_m = 0usize;
        let mut best_tps = 1.0f32 / (draft + 1.0f32);
        let mut expected_toks = 1.0f32;
        let mut cum_p = 1.0f32;
        let base = timing.verify_base.max(0.1);
        let per = timing.verify_per_tok.max(0.01);
        for (i, &c) in confidence.iter().enumerate() {
            cum_p *= c.clamp(0.0, 1.0);
            expected_toks += cum_p;
            let m = i + 1;
            let cost = draft + base + per * (m as f32);
            let tps = expected_toks / cost;
            if tps > best_tps {
                best_tps = tps;
                best_m = m;
            }
        }
        best_m
    }

    /// Records one verify step: `verified` drafts went to the target, `accepted` matched.
    pub fn observe(&mut self, verified: usize, accepted: usize) {
        let _ = verified;
        let a = self.cfg.ema_alpha.clamp(0.0, 1.0);
        self.ema_accepted = (1.0 - a) * self.ema_accepted + a * accepted as f32;
        let target = self.ema_accepted.ceil() as usize + self.cfg.headroom;
        self.n_draft = target.clamp(self.cfg.min_draft, self.cfg.max_draft);
    }
}

#[cfg(test)]
mod policy_tests {
    use super::*;

    #[test]
    fn block_length_follows_acceptance() {
        let mut p = DSparkPolicy::new(DSparkPolicyConfig::default(), 7);
        assert_eq!(p.n_draft(), 7);
        assert_eq!(p.next_len(1), 0);
        assert_eq!(p.next_len(3), 2);
        for _ in 0..20 {
            p.observe(7, 0);
        }
        assert_eq!(p.n_draft(), 3, "floor at block length 4");
        for _ in 0..20 {
            p.observe(p.n_draft(), p.n_draft());
        }
        assert_eq!(p.n_draft(), 7, "ceiling at block length 8");
        p.cap_max_draft(2);
        assert_eq!((p.n_draft(), p.config().min_draft), (2, 2));
        // A drafter trained on shorter blocks caps the length.
        assert_eq!(
            DSparkPolicy::new(DSparkPolicyConfig::default(), 4).n_draft(),
            4
        );
    }

    #[test]
    fn gate_cuts_unlikely_tails() {
        let p = DSparkPolicy::new(DSparkPolicyConfig::default(), 7);
        assert_eq!(p.gate(&[]), 0);
        assert_eq!(p.gate(&[0.001]), 1, "the first draft is always verified");
        assert_eq!(p.gate(&[0.9, 0.9, 0.9]), 3);
        assert_eq!(p.gate(&[0.5, 0.2, 0.1, 0.9]), 2);
        let off = DSparkPolicy::new(
            DSparkPolicyConfig {
                gate: 0.0,
                first_gate: 0.0,
                ..Default::default()
            },
            7,
        );
        assert_eq!(off.gate(&[0.01, 0.01]), 2);
        let first_gated = DSparkPolicy::new(
            DSparkPolicyConfig {
                first_gate: DSPARK_DEFAULT_FIRST_GATE,
                ..Default::default()
            },
            7,
        );
        assert_eq!(first_gated.gate(&[0.50, 0.99]), 0);
        assert_eq!(first_gated.gate(&[0.60, 0.99]), 2);
    }

    #[test]
    fn expected_throughput_gate_scales_with_confidence() {
        let p = DSparkPolicy::new(DSparkPolicyConfig::default(), 7);
        let t = DSparkTimingModel::default();
        assert_eq!(p.gate_expected_throughput(&[], &t), 0);
        // Low first-draft probability falls below plain step throughput.
        assert_eq!(p.gate_expected_throughput(&[0.10, 0.95, 0.95], &t), 0);
        // High streak accepts prefixes while marginal gain outweighs verify_per_tok.
        assert_eq!(
            p.gate_expected_throughput(&[0.95, 0.90, 0.85, 0.70, 0.50, 0.30], &t),
            3
        );
        // Below single-draft breakeven (~0.85) skips verification; above it verifies 1 draft.
        assert_eq!(p.gate_expected_throughput(&[0.70, 0.10], &t), 0);
        assert_eq!(p.gate_expected_throughput(&[0.90, 0.10], &t), 1);
        // Non-zero draft_cost lowers the baseline plain-step rate 1 / (1 + draft_cost), so a
        // slightly lower first-draft confidence can pay off once drafting is already paid for.
        let with_draft = DSparkTimingModel {
            draft_cost: 0.25,
            ..t
        };
        assert_eq!(p.gate_expected_throughput(&[0.70, 0.10], &with_draft), 1);
    }
}
