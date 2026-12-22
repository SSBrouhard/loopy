//! CPU reference for the DFlash-2 drafter and greedy speculative decoding with a Muse Glimmer
//! target. The math follows llama.cpp `src/models/dflash.cpp`, `dflash2.cpp` and the
//! `draft-dflash2` driver in `common/speculative.cpp`.
//!
//! Context: each committed position contributes one K/V row per drafter layer. The target's
//! residual stream entering `target_layers` is concatenated, projected by `fc` and normalized;
//! every layer projects that vector with its own `attn_k` / `attn_v`.
//!
//! Draft pass: the block `[anchor, <mask>, ...]` sits at positions `n ..`, where `n` is the
//! number of committed positions. Block tokens are embedded with the target's raw embedding
//! rows. One layer:
//! 1. `h = rms_norm(x) * attn_norm`, `dyn = attn_conv_proj . h`, `c = conv(h, dyn, side 0)`.
//! 2. Q, K, V from `c`, QK norm per head, rotate-half RoPE, non-causal attention over the
//!    context rows and the whole block, `y = conv(attn_output . attn, dyn, side 1)`.
//! 3. `f = x + y`, then the same conv / SwiGLU / conv pattern with `ffn_conv_*`, `x = f + d`.
//!
//! The block's final hidden states go through the target's LM head. The selector takes the
//! top-k candidates of every slot and scores each candidate against each candidate of the
//! slot before it: `score = logit + sum_r successor[cand][r] * gate[r] * predecessor[prev][r]`.
//! A greedy walk over those scores gives the draft.

use std::sync::Arc;

use loopy_gguf::{dequantize_row, dequantize_tensor_to_f32, GgmlType, GgufFile, TensorInfo};

use crate::dflash2_config::DFlash2Config;
use crate::dspark_cpu_ref::DSparkSpecStats;
use crate::error::{CoreError, Result};
use crate::glimmer_config::{glimmer_fake_quant, GlimmerActQuant};
use crate::glimmer_cpu_ref::{CpuGlimmerModel, CpuGlimmerState};
use crate::ops::{dot_f32_f64acc, matvec_quant, ref_f64_accum, rms_norm, rope_neox_inplace};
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
    fn load(g: &GgufFile, name: &str, cols: usize, rows: usize) -> Result<Self> {
        let info: &TensorInfo = g.require_tensor(name)?;
        if info.dims[0] as usize != cols || info.n_elements() != cols * rows {
            return Err(shape_err(name, format!("[{cols}, {rows}]"), info.dims));
        }
        Ok(Self {
            ggml_type: info.ggml_type,
            shard_index: info.shard_index,
            byte_offset: info.byte_offset as usize,
            byte_size: info.byte_size,
            rows,
            cols,
        })
    }

    #[inline]
    fn bytes<'a>(&self, g: &'a GgufFile) -> &'a [u8] {
        &g.shard_data_slice(self.shard_index)[self.byte_offset..self.byte_offset + self.byte_size]
    }

    fn apply(&self, g: &GgufFile, x: &[f32]) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; self.rows];
        matvec_quant(self.ggml_type, self.bytes(g), self.rows, self.cols, x, &mut out)?;
        Ok(out)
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
        return Err(shape_err(name, format!("[{len}]"), info.dims));
    }
    Ok(dequantize_tensor_to_f32(info.ggml_type, g.tensor_data(info), len)?)
}

#[derive(Clone, Debug)]
struct DLayer {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    wq: Mat,
    wk: Mat,
    wv: Mat,
    wo: Mat,
    gate: Mat,
    up: Mat,
    down: Mat,
    /// `[side][tap][channel]`
    attn_conv_base: Vec<f32>,
    attn_conv_proj: Mat,
    ffn_conv_base: Vec<f32>,
    ffn_conv_proj: Mat,
}

/// Drafter context: per layer, K (after the norm and RoPE) and V of every committed position.
#[derive(Clone, Debug, Default)]
pub struct CpuDFlash2State {
    ctx_k: Vec<Vec<f32>>,
    ctx_v: Vec<Vec<f32>>,
    kv_dim: usize,
    n_ctx: usize,
}

impl CpuDFlash2State {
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
        for c in self.ctx_k.iter_mut().chain(self.ctx_v.iter_mut()) {
            c.truncate(n * self.kv_dim);
        }
        self.n_ctx = n;
    }

    pub fn reset(&mut self) {
        self.truncate(0);
    }
}

/// Selector inputs and scores of one draft pass.
#[derive(Clone, Debug)]
pub struct DFlash2Block {
    /// `[n_block][hidden]` final normalized hidden states, anchor first.
    pub hidden: Vec<Vec<f32>>,
    /// `[n_block][top_k]` candidate tokens by descending logit. Slot 0 is empty.
    pub candidates: Vec<Vec<u32>>,
    /// `[n_block][top_k]` block logits of the candidates. Slot 0 is empty.
    pub unary: Vec<Vec<f32>>,
    /// `[n_block][top_k * top_k]`: `scores[slot][i + top_k * j]` rates candidate `i` of `slot`
    /// after candidate `j` of `slot - 1`. In slot 1 the predecessor is the anchor and every
    /// column `j` is the same. Slot 0 is empty.
    pub scores: Vec<Vec<f32>>,
}

/// One drafted block.
#[derive(Clone, Debug, Default)]
pub struct DFlash2Draft {
    /// Drafted tokens for positions `n + 1 ..`.
    pub tokens: Vec<u32>,
    /// Softmax probability of each drafted token among its slot's candidates.
    pub confidence: Vec<f32>,
}

/// CPU reference of a DFlash-2 drafter. Borrows `token_embd` and `output` from the target.
pub struct CpuDFlash2Drafter {
    gguf: Arc<GgufFile>,
    target: Arc<GgufFile>,
    config: DFlash2Config,
    act_quant: GlimmerActQuant,
    target_embd: Mat,
    target_output: Mat,
    fc: Mat,
    enc_norm: Vec<f32>,
    output_norm: Vec<f32>,
    selector_hidden: Mat,
    selector_prev: Mat,
    selector_next: Mat,
    layers: Vec<DLayer>,
}

impl CpuDFlash2Drafter {
    /// Loads with float activations, as llama.cpp runs the drafter.
    pub fn from_gguf(gguf: Arc<GgufFile>, target: Arc<GgufFile>) -> Result<Self> {
        Self::from_gguf_with(gguf, target, GlimmerActQuant::None)
    }

    /// `act_quant` quantizes the input of every 4-bit matrix (`fc`, the layer projections and
    /// the LM head), which is how the GPU engine runs them. The small BF16 matrices always see
    /// float inputs.
    pub fn from_gguf_with(
        gguf: Arc<GgufFile>,
        target: Arc<GgufFile>,
        act_quant: GlimmerActQuant,
    ) -> Result<Self> {
        let config = DFlash2Config::from_gguf(&gguf)?;
        let d = config.hidden_size;
        let hd = config.head_dim;
        let ff = config.ff_dim;
        let q_dim = config.q_dim();
        let kv_dim = config.kv_dim();
        let rank = config.selector_rank;

        let embd_info = target.require_tensor("token_embd.weight")?;
        let vocab = embd_info.dims[1] as usize;
        if embd_info.dims[0] as usize != d {
            return Err(shape_err("token_embd.weight", format!("[{d}, vocab]"), embd_info.dims));
        }
        if config.mask_token_id as usize >= vocab {
            return Err(CoreError::InvalidConfig(format!(
                "dflash: mask token {} is outside the target vocabulary of {vocab}",
                config.mask_token_id
            )));
        }
        if config.selector_top_k > vocab {
            return Err(CoreError::InvalidConfig(
                "dflash: selector top-k exceeds the vocabulary".into(),
            ));
        }
        let target_embd = Mat::load(&target, "token_embd.weight", d, vocab)?;
        let target_output = Mat::load(&target, "output.weight", d, vocab)?;

        let conv_base = |name: String| -> Result<Vec<f32>> {
            let info = gguf.require_tensor(&name)?;
            let want = [d as u64, config.conv_kernel as u64, 2];
            if info.dims[..3] != want {
                return Err(shape_err(&name, format!("{want:?}"), info.dims));
            }
            load_vec(&gguf, &name, d * config.conv_kernel * 2)
        };

        let mut layers = Vec::with_capacity(config.n_layers);
        for il in 0..config.n_layers {
            let n = |s: &str| format!("blk.{il}.{s}.weight");
            layers.push(DLayer {
                attn_norm: load_vec(&gguf, &n("attn_norm"), d)?,
                ffn_norm: load_vec(&gguf, &n("ffn_norm"), d)?,
                q_norm: load_vec(&gguf, &n("attn_q_norm"), hd)?,
                k_norm: load_vec(&gguf, &n("attn_k_norm"), hd)?,
                wq: Mat::load(&gguf, &n("attn_q"), d, q_dim)?,
                wk: Mat::load(&gguf, &n("attn_k"), d, kv_dim)?,
                wv: Mat::load(&gguf, &n("attn_v"), d, kv_dim)?,
                wo: Mat::load(&gguf, &n("attn_output"), q_dim, d)?,
                gate: Mat::load(&gguf, &n("ffn_gate"), d, ff)?,
                up: Mat::load(&gguf, &n("ffn_up"), d, ff)?,
                down: Mat::load(&gguf, &n("ffn_down"), ff, d)?,
                attn_conv_base: conv_base(format!("blk.{il}.attn_conv_base"))?,
                attn_conv_proj: Mat::load(&gguf, &n("attn_conv_proj"), d, config.conv_proj_dim())?,
                ffn_conv_base: conv_base(format!("blk.{il}.ffn_conv_base"))?,
                ffn_conv_proj: Mat::load(&gguf, &n("ffn_conv_proj"), d, config.conv_proj_dim())?,
            });
        }

        Ok(Self {
            fc: Mat::load(&gguf, "fc.weight", config.fc_in(), d)?,
            enc_norm: load_vec(&gguf, "enc.output_norm.weight", d)?,
            output_norm: load_vec(&gguf, "output_norm.weight", d)?,
            selector_hidden: Mat::load(&gguf, "selector_hidden.weight", d, rank)?,
            selector_prev: Mat::load(&gguf, "selector_predecessor.weight", rank, vocab)?,
            selector_next: Mat::load(&gguf, "selector_successor.weight", rank, vocab)?,
            target_embd,
            target_output,
            layers,
            gguf,
            target,
            config,
            act_quant,
        })
    }

    pub fn config(&self) -> &DFlash2Config {
        &self.config
    }

    pub fn gguf(&self) -> &GgufFile {
        &self.gguf
    }

    pub fn act_quant(&self) -> GlimmerActQuant {
        self.act_quant
    }

    pub fn new_state(&self) -> CpuDFlash2State {
        CpuDFlash2State {
            ctx_k: vec![Vec::new(); self.config.n_layers],
            ctx_v: vec![Vec::new(); self.config.n_layers],
            kv_dim: self.config.kv_dim(),
            n_ctx: 0,
        }
    }

    fn quant(&self, x: &[f32]) -> Vec<f32> {
        let mut v = x.to_vec();
        glimmer_fake_quant(&mut v, self.act_quant);
        v
    }

    /// The fused context vector of one position: `rms_norm(fc . concat(feats)) * enc_norm`.
    /// `feats` holds one target hidden state per entry of `target_layers`.
    pub fn fuse(&self, feats: &[&[f32]]) -> Result<Vec<f32>> {
        let cfg = &self.config;
        let d = cfg.hidden_size;
        if feats.len() != cfg.target_layers.len() || feats.iter().any(|f| f.len() != d) {
            return Err(CoreError::InvalidArgument(format!(
                "dflash inject needs {} features of width {d}",
                cfg.target_layers.len()
            )));
        }
        let mut cat = Vec::with_capacity(cfg.fc_in());
        for f in feats {
            cat.extend_from_slice(f);
        }
        let g = self.fc.apply(&self.gguf, &self.quant(&cat))?;
        let mut out = vec![0.0f32; d];
        rms_norm(&g, Some(&self.enc_norm), cfg.rms_norm_eps, &mut out);
        Ok(out)
    }

    /// Appends the context K/V of position `pos`, which must be the next position.
    pub fn inject(&self, state: &mut CpuDFlash2State, pos: usize, feats: &[&[f32]]) -> Result<()> {
        if pos != state.n_ctx {
            return Err(CoreError::PositionOutOfRange {
                pos,
                len: state.n_ctx,
            });
        }
        let cfg = &self.config;
        let hd = cfg.head_dim;
        let g = self.quant(&self.fuse(feats)?);
        let mut tmp = vec![0.0f32; hd];
        for (il, layer) in self.layers.iter().enumerate() {
            let mut k = layer.wk.apply(&self.gguf, &g)?;
            let v = layer.wv.apply(&self.gguf, &g)?;
            for head in k.chunks_exact_mut(hd) {
                rms_norm(head, Some(&layer.k_norm), cfg.rms_norm_eps, &mut tmp);
                head.copy_from_slice(&tmp);
                rope_neox_inplace(head, pos, cfg.rope_theta, cfg.rope_dim, None);
            }
            state.ctx_k[il].extend_from_slice(&k);
            state.ctx_v[il].extend_from_slice(&v);
        }
        state.n_ctx += 1;
        Ok(())
    }

    /// The dynamic block convolution. `dynamic[t]` is `conv_proj . h[t]`, laid out as
    /// `[side][tap][group]`. Output channel `c` at block slot `t` is
    /// `sum_tap (dynamic[t][side][tap][c / group_size] + base[side][tap][c]) * x[t - tap][c]`,
    /// with slots before the block reading zero.
    fn conv(&self, x: &[Vec<f32>], dynamic: &[Vec<f32>], base: &[f32], side: usize) -> Vec<Vec<f32>> {
        let cfg = &self.config;
        let d = cfg.hidden_size;
        let groups = cfg.conv_groups();
        let gs = cfg.conv_group_size;
        let kernel = cfg.conv_kernel;
        let n_taps = kernel.min(x.len());
        let mut out = vec![vec![0.0f32; d]; x.len()];
        for (t, o) in out.iter_mut().enumerate() {
            for tap in 0..n_taps.min(t + 1) {
                let src = &x[t - tap];
                let coeff = &dynamic[t][(side * kernel + tap) * groups..][..groups];
                let b = &base[(side * kernel + tap) * d..][..d];
                for c in 0..d {
                    o[c] += (coeff[c / gs] + b[c]) * src[c];
                }
            }
        }
        out
    }

    /// Runs the block `[anchor, <mask> * (n_block - 1)]` after the committed context and
    /// builds the selector lattice.
    pub fn block(&self, state: &CpuDFlash2State, anchor: u32, n_block: usize) -> Result<DFlash2Block> {
        let cfg = &self.config;
        if n_block < 2 || n_block > cfg.block_size {
            return Err(CoreError::InvalidArgument(format!(
                "dflash block of {n_block} tokens is outside 2..={}",
                cfg.block_size
            )));
        }
        if anchor as usize >= self.target_embd.rows {
            return Err(CoreError::TokenOutOfRange {
                token_id: anchor,
                vocab_size: self.target_embd.rows,
            });
        }
        let g = &*self.gguf;
        let d = cfg.hidden_size;
        let hd = cfg.head_dim;
        let nh = cfg.n_heads;
        let group = cfg.gqa_group();
        let kv_dim = cfg.kv_dim();
        let n = state.n_ctx;
        let kq_scale = 1.0f32 / (hd as f32).sqrt();
        let eps = cfg.rms_norm_eps;

        let mask_row = self.target_embd.row(&self.target, cfg.mask_token_id as usize)?;
        let mut x: Vec<Vec<f32>> = Vec::with_capacity(n_block);
        x.push(self.target_embd.row(&self.target, anchor as usize)?);
        for _ in 1..n_block {
            x.push(mask_row.clone());
        }

        let mut tmp = vec![0.0f32; hd];
        for (il, layer) in self.layers.iter().enumerate() {
            // Attention input with the input-side convolution.
            let mut hn = Vec::with_capacity(n_block);
            let mut dyn_a = Vec::with_capacity(n_block);
            for xt in &x {
                let mut h = vec![0.0f32; d];
                rms_norm(xt, Some(&layer.attn_norm), eps, &mut h);
                dyn_a.push(layer.attn_conv_proj.apply(g, &h)?);
                hn.push(h);
            }
            let conv_in = self.conv(&hn, &dyn_a, &layer.attn_conv_base, 0);

            let mut qs = Vec::with_capacity(n_block);
            let mut ks = Vec::with_capacity(n_block);
            let mut vs = Vec::with_capacity(n_block);
            for (i, c) in conv_in.iter().enumerate() {
                let c = self.quant(c);
                let mut q = layer.wq.apply(g, &c)?;
                let mut k = layer.wk.apply(g, &c)?;
                let pos = n + i;
                for head in q.chunks_exact_mut(hd) {
                    rms_norm(head, Some(&layer.q_norm), eps, &mut tmp);
                    head.copy_from_slice(&tmp);
                    rope_neox_inplace(head, pos, cfg.rope_theta, cfg.rope_dim, None);
                }
                for head in k.chunks_exact_mut(hd) {
                    rms_norm(head, Some(&layer.k_norm), eps, &mut tmp);
                    head.copy_from_slice(&tmp);
                    rope_neox_inplace(head, pos, cfg.rope_theta, cfg.rope_dim, None);
                }
                qs.push(q);
                ks.push(k);
                vs.push(layer.wv.apply(g, &c)?);
            }

            // Non-causal attention: visible context rows, then every block token in range.
            let ctx_k = &state.ctx_k[il];
            let ctx_v = &state.ctx_v[il];
            let swa = cfg.sliding_window > 0 && cfg.layer_is_swa[il];
            let mut ys = Vec::with_capacity(n_block);
            #[allow(clippy::needless_range_loop)]
            for i in 0..n_block {
                let pos = n + i;
                let first = cfg.first_visible(il, pos).min(n);
                let block_vis: Vec<usize> = (0..n_block)
                    .filter(|&b| !swa || i < b || i - b < cfg.sliding_window)
                    .collect();
                let mut attn = vec![0.0f32; nh * hd];
                let mut scores = vec![0.0f32; n - first + block_vis.len()];
                for h in 0..nh {
                    let c = h / group;
                    let q = &qs[i][h * hd..(h + 1) * hd];
                    let key = |s: usize| -> (&[f32], &[f32]) {
                        if s < n - first {
                            let off = (first + s) * kv_dim + c * hd;
                            (&ctx_k[off..off + hd], &ctx_v[off..off + hd])
                        } else {
                            let b = block_vis[s - (n - first)];
                            (&ks[b][c * hd..(c + 1) * hd], &vs[b][c * hd..(c + 1) * hd])
                        }
                    };
                    let mut mx = f32::NEG_INFINITY;
                    for (s, sc) in scores.iter_mut().enumerate() {
                        *sc = dot(q, key(s).0) * kq_scale;
                        mx = mx.max(*sc);
                    }
                    let mut sum = 0.0f64;
                    let mut acc = vec![0.0f64; hd];
                    for (s, &sc) in scores.iter().enumerate() {
                        let p = ((sc - mx) as f64).exp();
                        sum += p;
                        for (a, &v) in acc.iter_mut().zip(key(s).1) {
                            *a += p * v as f64;
                        }
                    }
                    for (o, a) in attn[h * hd..(h + 1) * hd].iter_mut().zip(&acc) {
                        *o = (a / sum) as f32;
                    }
                }
                ys.push(layer.wo.apply(g, &self.quant(&attn))?);
            }
            let ys = self.conv(&ys, &dyn_a, &layer.attn_conv_base, 1);
            let f: Vec<Vec<f32>> = x
                .iter()
                .zip(&ys)
                .map(|(a, b)| a.iter().zip(b).map(|(p, q)| p + q).collect())
                .collect();

            // FFN with its own convolution pair.
            let mut hn = Vec::with_capacity(n_block);
            let mut dyn_f = Vec::with_capacity(n_block);
            for ft in &f {
                let mut h = vec![0.0f32; d];
                rms_norm(ft, Some(&layer.ffn_norm), eps, &mut h);
                dyn_f.push(layer.ffn_conv_proj.apply(g, &h)?);
                hn.push(h);
            }
            let conv_in = self.conv(&hn, &dyn_f, &layer.ffn_conv_base, 0);
            let mut ds = Vec::with_capacity(n_block);
            for c in &conv_in {
                let c = self.quant(c);
                let mut s = layer.gate.apply(g, &c)?;
                let up = layer.up.apply(g, &c)?;
                for (sv, &uv) in s.iter_mut().zip(&up) {
                    *sv = silu(*sv) * uv;
                }
                ds.push(layer.down.apply(g, &self.quant(&s))?);
            }
            let ds = self.conv(&ds, &dyn_f, &layer.ffn_conv_base, 1);
            x = f
                .iter()
                .zip(&ds)
                .map(|(a, b)| a.iter().zip(b).map(|(p, q)| p + q).collect())
                .collect();
        }

        // Final norm, shared LM head, top-k candidates and the selector scores.
        let top_k = cfg.selector_top_k;
        let cap = cfg.final_logit_softcap;
        let mut hidden = Vec::with_capacity(n_block);
        let mut candidates = vec![Vec::new(); n_block];
        let mut unary = vec![Vec::new(); n_block];
        let mut scores = vec![Vec::new(); n_block];
        for (i, xt) in x.iter().enumerate() {
            let mut h = vec![0.0f32; d];
            rms_norm(xt, Some(&self.output_norm), eps, &mut h);
            if i > 0 {
                let mut logits = self.target_output.apply(&self.target, &self.quant(&h))?;
                for l in logits.iter_mut() {
                    if cfg.logit_scale != 0.0 {
                        *l *= cfg.logit_scale;
                    }
                    if cap > 0.0 && !cfg.softcap_after_correction {
                        *l = cap * (*l / cap).tanh();
                    }
                }
                let cand = top_k_desc(&logits, top_k);
                unary[i] = cand.iter().map(|&t| logits[t as usize]).collect();
                candidates[i] = cand;
            }
            hidden.push(h);
        }
        for i in 1..n_block {
            let gate = self.selector_hidden.apply(g, &hidden[i])?;
            let preds: Vec<u32> = if i == 1 { vec![anchor] } else { candidates[i - 1].clone() };
            let pred_rows: Vec<Vec<f32>> = preds
                .iter()
                .map(|&t| {
                    let mut r = self.selector_prev.row(g, t as usize)?;
                    for (v, &gt) in r.iter_mut().zip(&gate) {
                        *v *= gt;
                    }
                    Ok(r)
                })
                .collect::<Result<_>>()?;
            let mut sc = vec![0.0f32; top_k * top_k];
            for (ci, &tok) in candidates[i].iter().enumerate() {
                let succ = self.selector_next.row(g, tok as usize)?;
                for j in 0..top_k {
                    let pr = &pred_rows[if i == 1 { 0 } else { j }];
                    let mut s = unary[i][ci] + dot(&succ, pr);
                    if cap > 0.0 && cfg.softcap_after_correction {
                        s = cap * (s / cap).tanh();
                    }
                    sc[ci + top_k * j] = s;
                }
            }
            scores[i] = sc;
        }

        Ok(DFlash2Block {
            hidden,
            candidates,
            unary,
            scores,
        })
    }

    /// Greedy walk over the selector scores: each slot takes its best candidate given the
    /// candidate chosen for the slot before. Stops early when a choice has probability below
    /// `p_min` among its slot's candidates.
    pub fn walk(&self, block: &DFlash2Block, p_min: f32) -> DFlash2Draft {
        let top_k = self.config.selector_top_k;
        let mut draft = DFlash2Draft::default();
        let mut pred = 0usize;
        for i in 1..block.scores.len() {
            let col = &block.scores[i][pred * top_k..(pred + 1) * top_k];
            let mut best = 0usize;
            for (k, &s) in col.iter().enumerate() {
                if s > col[best] {
                    best = k;
                }
            }
            let sum: f32 = col.iter().map(|&s| (s - col[best]).exp()).sum();
            let p = 1.0 / sum;
            if p < p_min {
                break;
            }
            pred = best;
            draft.tokens.push(block.candidates[i][best]);
            draft.confidence.push(p);
        }
        draft
    }

    /// Drafts up to `k` tokens after `anchor`.
    pub fn draft(&self, state: &CpuDFlash2State, anchor: u32, k: usize) -> Result<DFlash2Draft> {
        let k = k.clamp(1, self.config.max_draft());
        Ok(self.walk(&self.block(state, anchor, k + 1)?, 0.0))
    }
}

/// Indexes of the `k` largest values, largest first, lower index first among equals.
fn top_k_desc(v: &[f32], k: usize) -> Vec<u32> {
    let mut idx: Vec<u32> = (0..v.len() as u32).collect();
    let cmp = |a: &u32, b: &u32| {
        v[*b as usize]
            .partial_cmp(&v[*a as usize])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(b))
    };
    let k = k.min(idx.len());
    if k < idx.len() {
        idx.select_nth_unstable_by(k, cmp);
        idx.truncate(k);
    }
    idx.sort_by(cmp);
    idx
}

/// Greedy speculative decoding on the CPU: the drafter proposes up to `n_draft` tokens, the
/// target checks them one by one and stops at the first miss. Emits exactly the tokens of
/// `CpuGlimmerModel::generate_greedy`, stop token included. `edit_draft(step, committed,
/// draft)` sees each draft before the verify, where `committed` counts the tokens generated so
/// far, and may rewrite it. Tests use it to force long accepted runs.
#[allow(clippy::too_many_arguments)]
pub fn generate_greedy_dflash2_with(
    target: &CpuGlimmerModel,
    drafter: &CpuDFlash2Drafter,
    prompt: &[u32],
    max_new_tokens: usize,
    stop_ids: &[u32],
    n_draft: usize,
    mut edit_draft: impl FnMut(usize, usize, &mut Vec<u32>),
) -> Result<(Vec<u32>, DSparkSpecStats)> {
    if prompt.is_empty() {
        return Err(CoreError::InvalidArgument(
            "dflash generate needs at least one prompt token".into(),
        ));
    }
    let dcfg = drafter.config();
    if dcfg.hidden_size != target.config().hidden_size {
        return Err(CoreError::InvalidConfig(format!(
            "dflash drafter width {} does not match the target width {}",
            dcfg.hidden_size,
            target.config().hidden_size
        )));
    }
    if let Some(&l) = dcfg.target_layers.iter().find(|&&l| l > target.config().n_layers) {
        return Err(CoreError::InvalidConfig(format!(
            "dflash drafter taps layer {l} but the target has {} layers",
            target.config().n_layers
        )));
    }
    let n_draft = n_draft.clamp(1, dcfg.max_draft());
    let tap_layers = dcfg.target_layers.clone();
    let mut tstate: CpuGlimmerState = target.new_state();
    let mut dstate = drafter.new_state();
    let mut stats = DSparkSpecStats {
        hist: vec![0; n_draft + 1],
        ..Default::default()
    };

    // Runs one target token, injects its features, returns its logits.
    let step = |tok: u32,
                want_logits: bool,
                tstate: &mut CpuGlimmerState,
                dstate: &mut CpuDFlash2State|
     -> Result<Vec<f32>> {
        let pos = tstate.seq_len();
        let (out, taps) = target.forward_token_taps(tok, pos, tstate, want_logits, &tap_layers)?;
        let refs: Vec<&[f32]> = taps.layer_inputs.iter().map(Vec::as_slice).collect();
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

/// `generate_greedy_dflash2_with` without draft edits.
pub fn generate_greedy_dflash2(
    target: &CpuGlimmerModel,
    drafter: &CpuDFlash2Drafter,
    prompt: &[u32],
    max_new_tokens: usize,
    stop_ids: &[u32],
    n_draft: usize,
) -> Result<(Vec<u32>, DSparkSpecStats)> {
    generate_greedy_dflash2_with(target, drafter, prompt, max_new_tokens, stop_ids, n_draft, |_, _, _| {})
}
