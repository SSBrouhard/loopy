use std::sync::Arc;

use loopy_gguf::{dequantize_row, dot_row_f32, GgmlType, GgufFile, TensorInfo};

use crate::config::GemmaConfig;
use crate::error::{CoreError, Result};
use crate::kv_cache::CpuKvCache;
use crate::ops::{gelu_tanh, matvec_quant, rms_norm, rope_neox_inplace, softmax_inplace};

const MOE_RENORM_EPS: f32 = 6.103_515_6e-5; // 2^-14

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
}

enum MoeGateUp {
    Fused(TensorRef),
    Split { gate: TensorRef, up: TensorRef },
}

struct MoeLayerWeights {
    gate_inp_scale: Vec<f32>,
    gate_inp_weight: TensorRef,
    pre_ffw_norm_2: Vec<f32>,
    gate_up: MoeGateUp,
    down_exps: TensorRef,
    down_exps_scale: Vec<f32>,
    post_ffw_norm_2: Vec<f32>,
}

struct MainLayerWeights {
    attn_norm: Vec<f32>,
    attn_q: TensorRef,
    attn_q_norm: Option<Vec<f32>>,
    attn_k: Option<TensorRef>,
    attn_k_norm: Option<Vec<f32>>,
    attn_v: Option<TensorRef>,
    attn_output: TensorRef,
    post_attention_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_gate: TensorRef,
    ffn_up: TensorRef,
    ffn_down: TensorRef,
    post_ffw_norm_1: Option<Vec<f32>>,
    moe: Option<MoeLayerWeights>,
    post_ffw_norm: Vec<f32>,
    layer_output_scale: f32,
}

#[derive(Clone, Debug)]
pub struct ForwardOutput {
    pub logits: Vec<f32>,
    pub h_nextn: Vec<f32>,
}

/// Exact CPU FP32 reference model for Gemma 4 (MoE / Dense) and Gemma 3.
pub struct CpuGemma4Model {
    gguf: Arc<GgufFile>,
    config: GemmaConfig,
    token_embd: TensorRef,
    output_weight: Option<TensorRef>,
    output_norm: Vec<f32>,
    rope_freqs: Option<Vec<f32>>,
    layers: Vec<MainLayerWeights>,
}

impl CpuGemma4Model {
    pub fn from_gguf(gguf: Arc<GgufFile>) -> Result<Self> {
        let config = GemmaConfig::from_gguf(&gguf)?;
        if config.is_assistant() {
            return Err(CoreError::InvalidConfig(
                "use CpuGemma4Assistant for gemma4-assistant models".into(),
            ));
        }

        let token_embd = TensorRef::from_info(gguf.require_tensor("token_embd.weight")?);
        token_embd.check_2d("token_embd.weight", config.hidden_size, config.vocab_size)?;
        let output_weight = gguf.tensor("output.weight").map(TensorRef::from_info);
        let output_norm = gguf.dequantize_tensor("output_norm.weight")?;
        let rope_freqs = gguf
            .tensor("rope_freqs.weight")
            .map(|_| gguf.dequantize_tensor("rope_freqs.weight"))
            .transpose()?;

        let mut layers = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            let lcfg = &config.layers[i];
            let attn_norm = gguf.dequantize_tensor(&format!("blk.{i}.attn_norm.weight"))?;
            let attn_q = TensorRef::from_info(gguf.require_tensor(&format!("blk.{i}.attn_q.weight"))?);
            let attn_q_norm = gguf
                .tensor(&format!("blk.{i}.attn_q_norm.weight"))
                .map(|t| gguf.dequantize_tensor(&t.name))
                .transpose()?;

            let (attn_k, attn_k_norm, attn_v) = if lcfg.kv_source_layer.is_some() {
                (None, None, None)
            } else {
                let ak = TensorRef::from_info(gguf.require_tensor(&format!("blk.{i}.attn_k.weight"))?);
                let akn = gguf
                    .tensor(&format!("blk.{i}.attn_k_norm.weight"))
                    .map(|t| gguf.dequantize_tensor(&t.name))
                    .transpose()?;
                let av = if lcfg.k_eq_v {
                    None
                } else {
                    Some(TensorRef::from_info(
                        gguf.require_tensor(&format!("blk.{i}.attn_v.weight"))?,
                    ))
                };
                (Some(ak), akn, av)
            };

            let attn_output =
                TensorRef::from_info(gguf.require_tensor(&format!("blk.{i}.attn_output.weight"))?);
            let post_attention_norm =
                gguf.dequantize_tensor(&format!("blk.{i}.post_attention_norm.weight"))?;

            let ffn_norm = gguf.dequantize_tensor(&format!("blk.{i}.ffn_norm.weight"))?;
            let ffn_gate =
                TensorRef::from_info(gguf.require_tensor(&format!("blk.{i}.ffn_gate.weight"))?);
            let ffn_up =
                TensorRef::from_info(gguf.require_tensor(&format!("blk.{i}.ffn_up.weight"))?);
            let ffn_down =
                TensorRef::from_info(gguf.require_tensor(&format!("blk.{i}.ffn_down.weight"))?);
            let post_ffw_norm_1 = gguf
                .tensor(&format!("blk.{i}.post_ffw_norm_1.weight"))
                .map(|t| gguf.dequantize_tensor(&t.name))
                .transpose()?;
            let post_ffw_norm =
                gguf.dequantize_tensor(&format!("blk.{i}.post_ffw_norm.weight"))?;

            let moe = if config.is_moe() {
                let gate_inp_scale =
                    gguf.dequantize_tensor(&format!("blk.{i}.ffn_gate_inp.scale"))?;
                let gate_inp_weight = TensorRef::from_info(
                    gguf.require_tensor(&format!("blk.{i}.ffn_gate_inp.weight"))?,
                );
                let pre_ffw_norm_2 =
                    gguf.dequantize_tensor(&format!("blk.{i}.pre_ffw_norm_2.weight"))?;
                let gate_up = if let Some(fused) =
                    gguf.tensor(&format!("blk.{i}.ffn_gate_up_exps.weight"))
                {
                    MoeGateUp::Fused(TensorRef::from_info(fused))
                } else {
                    let gate = TensorRef::from_info(
                        gguf.require_tensor(&format!("blk.{i}.ffn_gate_exps.weight"))?,
                    );
                    let up = TensorRef::from_info(
                        gguf.require_tensor(&format!("blk.{i}.ffn_up_exps.weight"))?,
                    );
                    MoeGateUp::Split { gate, up }
                };
                let down_exps = TensorRef::from_info(
                    gguf.require_tensor(&format!("blk.{i}.ffn_down_exps.weight"))?,
                );
                let down_exps_scale =
                    gguf.dequantize_tensor(&format!("blk.{i}.ffn_down_exps.scale"))?;
                let post_ffw_norm_2 =
                    gguf.dequantize_tensor(&format!("blk.{i}.post_ffw_norm_2.weight"))?;
                Some(MoeLayerWeights {
                    gate_inp_scale,
                    gate_inp_weight,
                    pre_ffw_norm_2,
                    gate_up,
                    down_exps,
                    down_exps_scale,
                    post_ffw_norm_2,
                })
            } else {
                None
            };

            let layer_output_scale = if let Some(t) =
                gguf.tensor(&format!("blk.{i}.layer_output_scale.weight"))
            {
                let v = gguf.dequantize_tensor(&t.name)?;
                v[0]
            } else {
                1.0
            };

            layers.push(MainLayerWeights {
                attn_norm,
                attn_q,
                attn_q_norm,
                attn_k,
                attn_k_norm,
                attn_v,
                attn_output,
                post_attention_norm,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
                post_ffw_norm_1,
                moe,
                post_ffw_norm,
                layer_output_scale,
            });
        }

        Ok(Self {
            gguf,
            config,
            token_embd,
            output_weight,
            output_norm,
            rope_freqs,
            layers,
        })
    }

    pub fn config(&self) -> &GemmaConfig {
        &self.config
    }

    pub fn gguf(&self) -> &GgufFile {
        &self.gguf
    }

    /// Returns `token_embd[token_id] * sqrt(hidden_size as f32)`.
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
        let scale = (d as f32).sqrt();
        for v in &mut emb {
            *v *= scale;
        }
        Ok(emb)
    }

    pub fn forward_token(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut CpuKvCache,
    ) -> Result<ForwardOutput> {
        let d = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        let mut inp_l = self.embedding_vector(token_id)?;

        let mut normed = vec![0.0f32; d];
        let mut attn_proj_out = vec![0.0f32; d];
        let mut attn_out = vec![0.0f32; d];
        let mut ffn_in = vec![0.0f32; d];
        let mut mlp_gate = vec![0.0f32; self.config.feed_forward_length];
        let mut mlp_up = vec![0.0f32; self.config.feed_forward_length];
        let mut mlp_down = vec![0.0f32; d];
        let mut h_mlp = vec![0.0f32; d];

        for (layer_idx, lw) in self.layers.iter().enumerate() {
            let lcfg = &self.config.layers[layer_idx];
            let hd = lcfg.head_dim;
            let vd = lcfg.value_dim;
            let n_heads = lcfg.n_heads;
            let n_kv = lcfg.n_kv_heads;

            // 1. Attention
            rms_norm(&inp_l, Some(&lw.attn_norm), eps, &mut normed);

            let q_len = n_heads * hd;
            let mut q = vec![0.0f32; q_len];
            matvec_quant(
                lw.attn_q.ggml_type,
                lw.attn_q.bytes(&self.gguf),
                q_len,
                d,
                &normed,
                &mut q,
            )?;

            let rope_freqs_slice = if lcfg.uses_rope_freqs {
                self.rope_freqs.as_deref()
            } else {
                None
            };

            for h in 0..n_heads {
                let qh = &mut q[h * hd..(h + 1) * hd];
                if let Some(qn) = &lw.attn_q_norm {
                    let mut tmp = qh.to_vec();
                    rms_norm(&tmp, Some(qn), eps, qh);
                    tmp.clear();
                }
                rope_neox_inplace(qh, pos, lcfg.rope_theta, lcfg.rope_dim, rope_freqs_slice);
            }

            if lcfg.kv_source_layer.is_none() {
                let wk = lw.attn_k.as_ref().expect("attn_k present");
                let kv_len = n_kv * hd;
                let mut k_raw = vec![0.0f32; kv_len];
                matvec_quant(
                    wk.ggml_type,
                    wk.bytes(&self.gguf),
                    kv_len,
                    d,
                    &normed,
                    &mut k_raw,
                )?;

                let v_raw = if let Some(wv) = &lw.attn_v {
                    let v_len = n_kv * vd;
                    let mut vr = vec![0.0f32; v_len];
                    matvec_quant(
                        wv.ggml_type,
                        wv.bytes(&self.gguf),
                        v_len,
                        d,
                        &normed,
                        &mut vr,
                    )?;
                    vr
                } else {
                    // k_eq_v: V starts from raw K BEFORE attn_k_norm.
                    k_raw.clone()
                };

                let mut k_normed = k_raw;
                for h in 0..n_kv {
                    let kh = &mut k_normed[h * hd..(h + 1) * hd];
                    if let Some(kn) = &lw.attn_k_norm {
                        let tmp = kh.to_vec();
                        rms_norm(&tmp, Some(kn), eps, kh);
                    }
                    rope_neox_inplace(kh, pos, lcfg.rope_theta, lcfg.rope_dim, rope_freqs_slice);
                }

                let mut v_normed = v_raw;
                for h in 0..n_kv {
                    let vh = &mut v_normed[h * vd..(h + 1) * vd];
                    let tmp = vh.to_vec();
                    rms_norm(&tmp, None, eps, vh);
                }

                kv.push_kv(layer_idx, pos, &k_normed, &v_normed)?;
            }

            // GQA causal/SWA attention
            let mut attn_concat = vec![0.0f32; n_heads * vd];
            let group_size = n_heads / n_kv;
            let range = kv.window_range(layer_idx, pos);
            let win_len = range.end() - range.start() + 1;
            let mut scores = vec![0.0f32; win_len];

            for h in 0..n_heads {
                let kv_h = h / group_size;
                let qh = &q[h * hd..(h + 1) * hd];
                for (si, t) in range.clone().enumerate() {
                    let kh = kv.k_head(layer_idx, t, kv_h);
                    let mut dot = 0.0f32;
                    for j in 0..hd {
                        dot += qh[j] * kh[j];
                    }
                    let mut s = dot * self.config.attn_scale;
                    if let Some(cap) = self.config.attn_logit_softcap {
                        s = cap * (s / cap).tanh();
                    }
                    scores[si] = s;
                }
                softmax_inplace(&mut scores);

                let out_h = &mut attn_concat[h * vd..(h + 1) * vd];
                for (si, t) in range.clone().enumerate() {
                    let w = scores[si];
                    let vh = kv.v_head(layer_idx, t, kv_h);
                    for j in 0..vd {
                        out_h[j] += w * vh[j];
                    }
                }
            }

            matvec_quant(
                lw.attn_output.ggml_type,
                lw.attn_output.bytes(&self.gguf),
                d,
                n_heads * vd,
                &attn_concat,
                &mut attn_proj_out,
            )?;
            rms_norm(
                &attn_proj_out,
                Some(&lw.post_attention_norm),
                eps,
                &mut attn_out,
            );
            for i in 0..d {
                attn_out[i] += inp_l[i];
            }

            // 2. Shared MLP
            rms_norm(&attn_out, Some(&lw.ffn_norm), eps, &mut ffn_in);
            let ff = self.config.feed_forward_length;
            matvec_quant(
                lw.ffn_gate.ggml_type,
                lw.ffn_gate.bytes(&self.gguf),
                ff,
                d,
                &ffn_in,
                &mut mlp_gate,
            )?;
            matvec_quant(
                lw.ffn_up.ggml_type,
                lw.ffn_up.bytes(&self.gguf),
                ff,
                d,
                &ffn_in,
                &mut mlp_up,
            )?;
            for i in 0..ff {
                mlp_gate[i] = gelu_tanh(mlp_gate[i]) * mlp_up[i];
            }
            matvec_quant(
                lw.ffn_down.ggml_type,
                lw.ffn_down.bytes(&self.gguf),
                d,
                ff,
                &mlp_gate,
                &mut mlp_down,
            )?;

            if let Some(moe) = &lw.moe {
                let p1 = lw
                    .post_ffw_norm_1
                    .as_deref()
                    .ok_or_else(|| CoreError::InvalidConfig("missing post_ffw_norm_1".into()))?;
                rms_norm(&mlp_down, Some(p1), eps, &mut h_mlp);

                // 3. Router (from attn_out)
                let mut tmp_router = vec![0.0f32; d];
                rms_norm(&attn_out, None, eps, &mut tmp_router);
                let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();
                for (tr, &sc) in tmp_router.iter_mut().zip(moe.gate_inp_scale.iter()) {
                    *tr *= inv_sqrt_d * sc;
                }

                let n_exp = self.config.n_experts;
                let mut router_logits = vec![0.0f32; n_exp];
                matvec_quant(
                    moe.gate_inp_weight.ggml_type,
                    moe.gate_inp_weight.bytes(&self.gguf),
                    n_exp,
                    d,
                    &tmp_router,
                    &mut router_logits,
                )?;
                softmax_inplace(&mut router_logits);

                let mut ranked: Vec<(usize, f32)> =
                    router_logits.iter().copied().enumerate().collect();
                ranked.sort_by(|a, b| {
                    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                });
                let top_k = self.config.n_experts_used;
                let sum_top: f32 = ranked[..top_k].iter().map(|&(_, p)| p).sum();
                let denom = sum_top.max(MOE_RENORM_EPS);

                // 4. Routed MoE
                let mut x_moe = vec![0.0f32; d];
                rms_norm(&attn_out, Some(&moe.pre_ffw_norm_2), eps, &mut x_moe);

                let moe_ff = self.config.expert_feed_forward_length;
                let mut moe_acc = vec![0.0f32; d];
                let mut exp_gate = vec![0.0f32; moe_ff];
                let mut exp_up = vec![0.0f32; moe_ff];
                let mut exp_down = vec![0.0f32; d];

                let down_row_bytes = moe.down_exps.ggml_type.row_byte_size(moe_ff as u64)?;
                let down_exp_bytes = down_row_bytes * d;
                let down_all = moe.down_exps.bytes(&self.gguf);

                for &(exp_id, prob) in &ranked[..top_k] {
                    let w_k = (prob / denom) * moe.down_exps_scale[exp_id];
                    match &moe.gate_up {
                        MoeGateUp::Fused(gu) => {
                            let gu_row_bytes = gu.ggml_type.row_byte_size(d as u64)?;
                            let exp_stride = gu_row_bytes * (2 * moe_ff);
                            let exp_slice = &gu.bytes(&self.gguf)
                                [exp_id * exp_stride..(exp_id + 1) * exp_stride];
                            let gate_slice = &exp_slice[0..gu_row_bytes * moe_ff];
                            let up_slice =
                                &exp_slice[gu_row_bytes * moe_ff..gu_row_bytes * (2 * moe_ff)];
                            matvec_quant(
                                gu.ggml_type,
                                gate_slice,
                                moe_ff,
                                d,
                                &x_moe,
                                &mut exp_gate,
                            )?;
                            matvec_quant(
                                gu.ggml_type,
                                up_slice,
                                moe_ff,
                                d,
                                &x_moe,
                                &mut exp_up,
                            )?;
                        }
                        MoeGateUp::Split { gate, up } => {
                            let g_rb = gate.ggml_type.row_byte_size(d as u64)?;
                            let u_rb = up.ggml_type.row_byte_size(d as u64)?;
                            let g_stride = g_rb * moe_ff;
                            let u_stride = u_rb * moe_ff;
                            let g_slice = &gate.bytes(&self.gguf)
                                [exp_id * g_stride..(exp_id + 1) * g_stride];
                            let u_slice =
                                &up.bytes(&self.gguf)[exp_id * u_stride..(exp_id + 1) * u_stride];
                            matvec_quant(
                                gate.ggml_type,
                                g_slice,
                                moe_ff,
                                d,
                                &x_moe,
                                &mut exp_gate,
                            )?;
                            matvec_quant(up.ggml_type, u_slice, moe_ff, d, &x_moe, &mut exp_up)?;
                        }
                    }

                    for j in 0..moe_ff {
                        exp_gate[j] = gelu_tanh(exp_gate[j]) * exp_up[j];
                    }
                    let d_slice =
                        &down_all[exp_id * down_exp_bytes..(exp_id + 1) * down_exp_bytes];
                    matvec_quant(
                        moe.down_exps.ggml_type,
                        d_slice,
                        d,
                        moe_ff,
                        &exp_gate,
                        &mut exp_down,
                    )?;
                    for j in 0..d {
                        moe_acc[j] += w_k * exp_down[j];
                    }
                }

                let mut h_moe = vec![0.0f32; d];
                rms_norm(&moe_acc, Some(&moe.post_ffw_norm_2), eps, &mut h_moe);

                let mut sum_ffn = vec![0.0f32; d];
                for i in 0..d {
                    sum_ffn[i] = h_mlp[i] + h_moe[i];
                }
                rms_norm(&sum_ffn, Some(&lw.post_ffw_norm), eps, &mut inp_l);
            } else {
                rms_norm(&mlp_down, Some(&lw.post_ffw_norm), eps, &mut inp_l);
            }

            for i in 0..d {
                inp_l[i] = (inp_l[i] + attn_out[i]) * lw.layer_output_scale;
            }
        }

        let mut h_final = vec![0.0f32; d];
        rms_norm(&inp_l, Some(&self.output_norm), eps, &mut h_final);

        let lm_head = self.output_weight.as_ref().unwrap_or(&self.token_embd);
        let vocab = self.config.vocab_size;
        let mut logits = vec![0.0f32; vocab];
        let row_bytes = lm_head.ggml_type.row_byte_size(d as u64)?;
        let lm_bytes = lm_head.bytes(&self.gguf);
        for v in 0..vocab {
            let row = &lm_bytes[v * row_bytes..(v + 1) * row_bytes];
            let mut val = dot_row_f32(lm_head.ggml_type, row, &h_final)?;
            if let Some(cap) = self.config.final_logit_softcap {
                val = cap * (val / cap).tanh();
            }
            logits[v] = val;
        }

        Ok(ForwardOutput {
            logits,
            h_nextn: h_final,
        })
    }

    pub fn forward_tokens(
        &self,
        tokens: &[u32],
        start_pos: usize,
        kv: &mut CpuKvCache,
    ) -> Result<Vec<ForwardOutput>> {
        let mut out = Vec::with_capacity(tokens.len());
        for (i, &tok) in tokens.iter().enumerate() {
            out.push(self.forward_token(tok, start_pos + i, kv)?);
        }
        Ok(out)
    }
}

struct AssistantLayerWeights {
    attn_norm: Vec<f32>,
    attn_q: TensorRef,
    attn_q_norm: Vec<f32>,
    attn_output: TensorRef,
    post_attention_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_gate: TensorRef,
    ffn_up: TensorRef,
    ffn_down: TensorRef,
    post_ffw_norm: Vec<f32>,
    layer_output_scale: f32,
}

#[derive(Clone, Debug)]
pub struct AssistantStepOutput {
    pub logits: Vec<f32>,
    pub h_next: Vec<f32>,
}

/// Exact CPU FP32 reference for `gemma4-assistant` Multi-Token Prediction (MTP) drafter.
pub struct CpuGemma4Assistant {
    gguf: Arc<GgufFile>,
    config: GemmaConfig,
    token_embd: TensorRef,
    pre_projection: TensorRef,
    post_projection: TensorRef,
    output_norm: Vec<f32>,
    rope_freqs: Option<Vec<f32>>,
    layers: Vec<AssistantLayerWeights>,
}

impl CpuGemma4Assistant {
    pub fn from_gguf(gguf: Arc<GgufFile>) -> Result<Self> {
        let config = GemmaConfig::from_gguf(&gguf)?;
        if !config.is_assistant() {
            return Err(CoreError::InvalidConfig(
                "CpuGemma4Assistant requires general.architecture = 'gemma4-assistant'".into(),
            ));
        }

        let token_embd = TensorRef::from_info(gguf.require_tensor("token_embd.weight")?);
        token_embd.check_2d("token_embd.weight", config.hidden_size, config.vocab_size)?;
        let pre_projection =
            TensorRef::from_info(gguf.require_tensor("nextn.pre_projection.weight")?);
        pre_projection.check_2d(
            "nextn.pre_projection.weight",
            config.hidden_size_out * 2,
            config.hidden_size,
        )?;
        let post_projection =
            TensorRef::from_info(gguf.require_tensor("nextn.post_projection.weight")?);
        post_projection.check_2d(
            "nextn.post_projection.weight",
            config.hidden_size,
            config.hidden_size_out,
        )?;
        let output_norm = gguf.dequantize_tensor("output_norm.weight")?;
        let rope_freqs = gguf
            .tensor("rope_freqs.weight")
            .map(|_| gguf.dequantize_tensor("rope_freqs.weight"))
            .transpose()?;

        let mut layers = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            let attn_norm = gguf.dequantize_tensor(&format!("blk.{i}.attn_norm.weight"))?;
            let attn_q =
                TensorRef::from_info(gguf.require_tensor(&format!("blk.{i}.attn_q.weight"))?);
            let attn_q_norm = gguf.dequantize_tensor(&format!("blk.{i}.attn_q_norm.weight"))?;
            let attn_output =
                TensorRef::from_info(gguf.require_tensor(&format!("blk.{i}.attn_output.weight"))?);
            let post_attention_norm =
                gguf.dequantize_tensor(&format!("blk.{i}.post_attention_norm.weight"))?;
            let ffn_norm = gguf.dequantize_tensor(&format!("blk.{i}.ffn_norm.weight"))?;
            let ffn_gate =
                TensorRef::from_info(gguf.require_tensor(&format!("blk.{i}.ffn_gate.weight"))?);
            let ffn_up =
                TensorRef::from_info(gguf.require_tensor(&format!("blk.{i}.ffn_up.weight"))?);
            let ffn_down =
                TensorRef::from_info(gguf.require_tensor(&format!("blk.{i}.ffn_down.weight"))?);
            let post_ffw_norm =
                gguf.dequantize_tensor(&format!("blk.{i}.post_ffw_norm.weight"))?;
            let layer_output_scale = if let Some(t) =
                gguf.tensor(&format!("blk.{i}.layer_output_scale.weight"))
            {
                gguf.dequantize_tensor(&t.name)?[0]
            } else {
                1.0
            };

            layers.push(AssistantLayerWeights {
                attn_norm,
                attn_q,
                attn_q_norm,
                attn_output,
                post_attention_norm,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
                post_ffw_norm,
                layer_output_scale,
            });
        }

        Ok(Self {
            gguf,
            config,
            token_embd,
            pre_projection,
            post_projection,
            output_norm,
            rope_freqs,
            layers,
        })
    }

    pub fn config(&self) -> &GemmaConfig {
        &self.config
    }

    pub fn forward_step(
        &self,
        main_tok_embd_scaled: &[f32],
        pos: usize,
        h_nextn: &[f32],
        main_kv: &CpuKvCache,
        main_swa_layer: usize,
        main_full_layer: usize,
    ) -> Result<AssistantStepOutput> {
        let d_out = self.config.hidden_size_out;
        let d = self.config.hidden_size;
        if main_tok_embd_scaled.len() != d_out || h_nextn.len() != d_out {
            return Err(CoreError::InvalidArgument(format!(
                "assistant input widths ({}, {}) must equal hidden_size_out ({d_out})",
                main_tok_embd_scaled.len(),
                h_nextn.len()
            )));
        }

        let mut xh = Vec::with_capacity(2 * d_out);
        xh.extend_from_slice(main_tok_embd_scaled);
        xh.extend_from_slice(h_nextn);

        let mut cur = vec![0.0f32; d];
        matvec_quant(
            self.pre_projection.ggml_type,
            self.pre_projection.bytes(&self.gguf),
            d,
            2 * d_out,
            &xh,
            &mut cur,
        )?;

        let eps = self.config.rms_norm_eps;
        let ff = self.config.feed_forward_length;
        let mut normed = vec![0.0f32; d];
        let mut attn_proj = vec![0.0f32; d];
        let mut attn_out = vec![0.0f32; d];
        let mut ffn_in = vec![0.0f32; d];
        let mut gate = vec![0.0f32; ff];
        let mut up = vec![0.0f32; ff];
        let mut down = vec![0.0f32; d];

        for (layer_idx, lw) in self.layers.iter().enumerate() {
            let lcfg = &self.config.layers[layer_idx];
            let hd = lcfg.head_dim;
            let vd = lcfg.value_dim;
            let n_heads = lcfg.n_heads;
            let n_kv = lcfg.n_kv_heads;
            let main_kv_layer = if lcfg.is_swa {
                main_swa_layer
            } else {
                main_full_layer
            };

            rms_norm(&cur, Some(&lw.attn_norm), eps, &mut normed);

            let q_len = n_heads * hd;
            let mut q = vec![0.0f32; q_len];
            matvec_quant(
                lw.attn_q.ggml_type,
                lw.attn_q.bytes(&self.gguf),
                q_len,
                d,
                &normed,
                &mut q,
            )?;

            let rope_freqs_slice = if lcfg.uses_rope_freqs {
                self.rope_freqs.as_deref()
            } else {
                None
            };

            for h in 0..n_heads {
                let qh = &mut q[h * hd..(h + 1) * hd];
                let tmp = qh.to_vec();
                rms_norm(&tmp, Some(&lw.attn_q_norm), eps, qh);
                rope_neox_inplace(qh, pos, lcfg.rope_theta, lcfg.rope_dim, rope_freqs_slice);
            }

            let mut attn_concat = vec![0.0f32; n_heads * vd];
            let kv_end = main_kv.len().saturating_sub(1).min(pos);
            let kv_start = if lcfg.is_swa && self.config.sliding_window > 0 {
                (pos + 1).saturating_sub(self.config.sliding_window)
            } else {
                0
            };

            if kv_start <= kv_end && !main_kv.is_empty() {
                let win_len = kv_end - kv_start + 1;
                let mut scores = vec![0.0f32; win_len];
                let group_size = n_heads / n_kv;
                for h in 0..n_heads {
                    let kv_h = h / group_size;
                    let qh = &q[h * hd..(h + 1) * hd];
                    for (si, t) in (kv_start..=kv_end).enumerate() {
                        let kh = main_kv.k_head(main_kv_layer, t, kv_h);
                        let mut dot = 0.0f32;
                        for j in 0..hd {
                            dot += qh[j] * kh[j];
                        }
                        scores[si] = dot * self.config.attn_scale;
                    }
                    softmax_inplace(&mut scores);

                    let out_h = &mut attn_concat[h * vd..(h + 1) * vd];
                    for (si, t) in (kv_start..=kv_end).enumerate() {
                        let w = scores[si];
                        let vh = main_kv.v_head(main_kv_layer, t, kv_h);
                        for j in 0..vd {
                            out_h[j] += w * vh[j];
                        }
                    }
                }
            }

            matvec_quant(
                lw.attn_output.ggml_type,
                lw.attn_output.bytes(&self.gguf),
                d,
                n_heads * vd,
                &attn_concat,
                &mut attn_proj,
            )?;
            rms_norm(
                &attn_proj,
                Some(&lw.post_attention_norm),
                eps,
                &mut attn_out,
            );
            for i in 0..d {
                attn_out[i] += cur[i];
            }

            rms_norm(&attn_out, Some(&lw.ffn_norm), eps, &mut ffn_in);
            matvec_quant(
                lw.ffn_gate.ggml_type,
                lw.ffn_gate.bytes(&self.gguf),
                ff,
                d,
                &ffn_in,
                &mut gate,
            )?;
            matvec_quant(
                lw.ffn_up.ggml_type,
                lw.ffn_up.bytes(&self.gguf),
                ff,
                d,
                &ffn_in,
                &mut up,
            )?;
            for i in 0..ff {
                gate[i] = gelu_tanh(gate[i]) * up[i];
            }
            matvec_quant(
                lw.ffn_down.ggml_type,
                lw.ffn_down.bytes(&self.gguf),
                d,
                ff,
                &gate,
                &mut down,
            )?;
            rms_norm(&down, Some(&lw.post_ffw_norm), eps, &mut cur);
            for i in 0..d {
                cur[i] = (cur[i] + attn_out[i]) * lw.layer_output_scale;
            }
        }

        let mut out_norm = vec![0.0f32; d];
        rms_norm(&cur, Some(&self.output_norm), eps, &mut out_norm);

        let vocab = self.config.vocab_size;
        let mut logits = vec![0.0f32; vocab];
        matvec_quant(
            self.token_embd.ggml_type,
            self.token_embd.bytes(&self.gguf),
            vocab,
            d,
            &out_norm,
            &mut logits,
        )?;

        let mut h_next = vec![0.0f32; d_out];
        matvec_quant(
            self.post_projection.ggml_type,
            self.post_projection.bytes(&self.gguf),
            d_out,
            d,
            &out_norm,
            &mut h_next,
        )?;

        Ok(AssistantStepOutput { logits, h_next })
    }
}
