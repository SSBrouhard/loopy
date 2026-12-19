//! Muse Glimmer config and CPU reference tests.
//!
//! `seq_reference` is a second implementation of the forward pass. It shares no code with
//! `CpuGlimmerModel`: it reads hyperparameters straight from the metadata, dequantizes every
//! tensor to dense f64 and runs each layer over the whole sequence with an explicit attention
//! mask instead of one token at a time with a KV cache.

use std::sync::Arc;

use loopy_core::{
    detect_architecture, glimmer_quantize_act_i16, glimmer_quantize_act_i8, greedy_argmax,
    CpuGlimmerModel, GlimmerActQuant, GlimmerConfig, ModelArch,
};
use loopy_gguf::{
    build_mini_glimmer_gguf, dequantize_row_q4_k, q4_k_block_codes, q4_k_g256_block,
    q4_k_is_g256, quantize_row_q4_k, quantize_row_q4_k_g256, GgmlType, GgufArray, GgufBuilder,
    GgufFile, MiniGlimmerSpec, Tokenizer, MINI_GLIMMER_BOS, MINI_GLIMMER_EOT,
};

fn open(spec: &MiniGlimmerSpec) -> Arc<GgufFile> {
    Arc::new(GgufFile::from_bytes(build_mini_glimmer_gguf(spec)).expect("valid mini gguf"))
}

fn test_tokens(n: usize, vocab: usize) -> Vec<u32> {
    let mut s = 0x9E37_79B9u32;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 8) % vocab as u32
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Independent sequence-level reference
// ---------------------------------------------------------------------------------------------

type Seq = Vec<Vec<f64>>;

fn dense(g: &GgufFile, name: &str) -> Vec<f64> {
    g.dequantize_tensor(name)
        .unwrap_or_else(|e| panic!("tensor {name}: {e}"))
        .iter()
        .map(|&x| x as f64)
        .collect()
}

fn rms(x: &[f64], w: Option<&[f64]>, eps: f64) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let s = 1.0 / (ms + eps).sqrt();
    match w {
        Some(w) => x.iter().zip(w).map(|(v, w)| v * s * w).collect(),
        None => x.iter().map(|v| v * s).collect(),
    }
}

fn matvec(w: &[f64], cols: usize, x: &[f64]) -> Vec<f64> {
    assert_eq!(x.len(), cols);
    w.chunks_exact(cols)
        .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

/// The activation quantizer of the trained recipe, written out again in f64.
fn fake_quant(x: &[f64], mode: GlimmerActQuant) -> Vec<f64> {
    let amax = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    match mode {
        GlimmerActQuant::None => x.to_vec(),
        GlimmerActQuant::Int8 => {
            let raw = ((amax as f32) / 127.0).max(2.0f32.powi(-24));
            let scale = half::f16::from_f32(raw).to_f32();
            x.iter()
                .map(|&v| {
                    let q = ((v as f32) / scale).round_ties_even().clamp(-127.0, 127.0);
                    (q * scale) as f64
                })
                .collect()
        }
        GlimmerActQuant::Int16 => {
            let scale = ((amax as f32) / 32639.0).max(2.0f32.powi(-24));
            x.iter()
                .map(|&v| {
                    let q = ((v as f32) / scale).round_ties_even().clamp(-32639.0, 32639.0);
                    (q * scale) as f64
                })
                .collect()
        }
    }
}

struct Ref {
    logits: Seq,
    /// Residual stream entering each layer, plus the final one: `[n_layers + 1][n_tokens]`.
    layer_inputs: Vec<Seq>,
}

fn seq_reference(g: &GgufFile, tokens: &[u32], mode: GlimmerActQuant) -> Ref {
    let key = |s: &str| format!("muse-glimmer.{s}");
    let u = |s: &str| g.get_u32(&key(s)).unwrap_or_else(|| panic!("missing {s}")) as usize;
    let f = |s: &str| g.get_f32(&key(s)).unwrap_or_else(|| panic!("missing {s}")) as f64;
    let n_layers = u("block_count");
    let d = u("embedding_length");
    let ff = u("feed_forward_length");
    let nh = u("attention.head_count");
    let n_kv = u("attention.head_count_kv");
    let hd = u("attention.key_length");
    let window = u("attention.sliding_window");
    let eps = f("attention.layer_norm_rms_epsilon");
    let theta = f("rope.freq_base_swa");
    let logit_scale = f("logit_scale");
    let cap = g.get_f32(&key("final_logit_softcapping")).unwrap_or(0.0) as f64;
    let pattern = g
        .get_metadata(&key("attention.sliding_window_pattern"))
        .and_then(|v| v.as_bool_vec())
        .expect("pattern");
    let q_dim = nh * hd;
    let n = tokens.len();

    let embd = dense(g, "token_embd.weight");
    let mut x: Seq = tokens
        .iter()
        .map(|&t| rms(&embd[t as usize * d..(t as usize + 1) * d], None, eps))
        .collect();

    let rope = |v: &mut [f64], pos: usize| {
        for h in v.chunks_exact_mut(hd) {
            for i in 0..hd / 2 {
                let ang = pos as f64 * theta.powf(-2.0 * i as f64 / hd as f64);
                let (s, c) = ang.sin_cos();
                let (a, b) = (h[2 * i], h[2 * i + 1]);
                h[2 * i] = a * c - b * s;
                h[2 * i + 1] = a * s + b * c;
            }
        }
    };

    let mut layer_inputs = Vec::with_capacity(n_layers + 1);
    #[allow(clippy::needless_range_loop)]
    for il in 0..n_layers {
        layer_inputs.push(x.clone());
        let t = |s: &str| dense(g, &format!("blk.{il}.{s}.weight"));
        let (attn_norm, post_attn, ffn_norm, post_ffn) =
            (t("attn_norm"), t("post_attention_norm"), t("ffn_norm"), t("post_ffw_norm"));
        let (q_norm, k_norm) = (t("attn_q_norm"), t("attn_k_norm"));
        let (wq, wk, wv, wg, wo) =
            (t("attn_q"), t("attn_k"), t("attn_v"), t("attn_gate"), t("attn_output"));
        let (w_gate, w_up, w_down) = (t("ffn_gate"), t("ffn_up"), t("ffn_down"));
        let swa = pattern[il];

        let mut qs: Seq = Vec::new();
        let mut ks: Seq = Vec::new();
        let mut vs: Seq = Vec::new();
        let mut gates: Seq = Vec::new();
        for (pos, xt) in x.iter().enumerate() {
            let h = fake_quant(&rms(xt, Some(&attn_norm), eps), mode);
            let mut q = matvec(&wq, d, &h);
            let mut k = matvec(&wk, d, &h);
            for c in q.chunks_exact_mut(hd) {
                let nrm = rms(c, Some(&q_norm), eps);
                c.copy_from_slice(&nrm);
            }
            for c in k.chunks_exact_mut(hd) {
                let nrm = rms(c, Some(&k_norm), eps);
                c.copy_from_slice(&nrm);
            }
            if swa {
                rope(&mut q, pos);
                rope(&mut k, pos);
            }
            qs.push(q);
            ks.push(k);
            vs.push(matvec(&wv, d, &h));
            gates.push(matvec(&wg, d, &h));
        }

        let mut next: Seq = Vec::with_capacity(n);
        for i in 0..n {
            let mut attn = vec![0.0f64; q_dim];
            for h in 0..nh {
                let c = h / (nh / n_kv);
                let q = &qs[i][h * hd..(h + 1) * hd];
                let mut sc = vec![f64::NEG_INFINITY; n];
                for (j, s) in sc.iter_mut().enumerate().take(i + 1) {
                    if swa && i - j >= window {
                        continue;
                    }
                    let k = &ks[j][c * hd..(c + 1) * hd];
                    *s = q.iter().zip(k).map(|(a, b)| a * b).sum::<f64>() / (hd as f64).sqrt();
                }
                let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let p: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                let sum: f64 = p.iter().sum();
                for (j, pj) in p.iter().enumerate() {
                    if *pj == 0.0 {
                        continue;
                    }
                    let v = &vs[j][c * hd..(c + 1) * hd];
                    for e in 0..hd {
                        attn[h * hd + e] += pj / sum * v[e];
                    }
                }
            }
            for (a, gt) in attn.iter_mut().zip(&gates[i]) {
                *a *= 1.0 / (1.0 + (-gt).exp());
            }
            let y = matvec(&wo, q_dim, &fake_quant(&attn, mode));
            let y = rms(&y, Some(&post_attn), 1e-8);
            let fres: Vec<f64> = x[i].iter().zip(&y).map(|(a, b)| a + b).collect();

            let h2 = fake_quant(&rms(&fres, Some(&ffn_norm), eps), mode);
            let gate = matvec(&w_gate, d, &h2);
            let up = matvec(&w_up, d, &h2);
            let s: Vec<f64> = gate
                .iter()
                .zip(&up)
                .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                .collect();
            assert_eq!(s.len(), ff);
            let dn = matvec(&w_down, ff, &fake_quant(&s, mode));
            let dn = rms(&dn, Some(&post_ffn), 1e-8);
            next.push(fres.iter().zip(&dn).map(|(a, b)| a + b).collect());
        }
        x = next;
    }
    layer_inputs.push(x.clone());

    let out_norm = dense(g, "output_norm.weight");
    let w_out = dense(g, "output.weight");
    let logits = x
        .iter()
        .map(|xt| {
            let h = fake_quant(&rms(xt, Some(&out_norm), eps), mode);
            matvec(&w_out, d, &h)
                .into_iter()
                .map(|l| {
                    let l = l * logit_scale;
                    if cap > 0.0 {
                        cap * (l / cap).tanh()
                    } else {
                        l
                    }
                })
                .collect()
        })
        .collect();
    Ref {
        logits,
        layer_inputs,
    }
}

fn max_abs_diff(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (*x as f64 - y).abs()).fold(0.0, f64::max)
}

fn run_model(g: &Arc<GgufFile>, tokens: &[u32], mode: GlimmerActQuant) -> Vec<Vec<f32>> {
    let model = CpuGlimmerModel::from_gguf_with(Arc::clone(g), mode).unwrap();
    let mut state = model.new_state();
    tokens
        .iter()
        .enumerate()
        .map(|(pos, &t)| model.forward_token(t, pos, &mut state).unwrap().logits)
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------------------------

/// Metadata of `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` with one tiny tensor.
fn real_model_metadata() -> GgufFile {
    let pattern: Vec<bool> = (0..52).map(|i| i % 4 != 3).collect();
    let mut b = GgufBuilder::new()
        .kv_str("general.architecture", "muse-glimmer")
        .kv_str("general.name", "Muse Glimmer 1.5 30B INT4 (Q4_K)")
        .kv_u32("muse-glimmer.block_count", 52)
        .kv_u32("muse-glimmer.embedding_length", 6656)
        .kv_u32("muse-glimmer.feed_forward_length", 19968)
        .kv_u32("muse-glimmer.attention.head_count", 32)
        .kv_u32("muse-glimmer.attention.head_count_kv", 2)
        .kv_f32("muse-glimmer.rope.freq_base", 500_000.0)
        .kv_f32("muse-glimmer.rope.freq_base_swa", 500_000.0)
        .kv_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5)
        .kv_u32("muse-glimmer.attention.key_length", 128)
        .kv_u32("muse-glimmer.attention.value_length", 128)
        .kv_f32("muse-glimmer.final_logit_softcapping", 20.0)
        .kv_f32("muse-glimmer.logit_scale", 0.196_116_13)
        .kv_u32("muse-glimmer.attention.sliding_window", 2048)
        .kv_array(
            "muse-glimmer.attention.sliding_window_pattern",
            GgufArray::Bool(pattern),
        )
        .kv_u32("muse-glimmer.rope.dimension_count", 128)
        .kv_u32("muse-glimmer.vocab_size", 202_048)
        .kv_u32("muse-glimmer.context_length", 1_048_576)
        .kv_u32("tokenizer.ggml.bos_token_id", 200_000)
        .kv_u32("tokenizer.ggml.eos_token_id", 200_001)
        .kv_u32("tokenizer.ggml.eot_token_id", 200_008)
        .kv_bool("tokenizer.ggml.add_bos_token", true);
    b.add_f32_tensor("output_norm.weight", &[4], &[1.0; 4]);
    GgufFile::from_bytes(b.build()).unwrap()
}

#[test]
fn real_model_config() {
    let g = real_model_metadata();
    assert_eq!(detect_architecture(&g).unwrap(), ModelArch::Glimmer);
    let cfg = GlimmerConfig::from_gguf(&g).unwrap();
    assert_eq!(cfg.n_layers, 52);
    assert_eq!((cfg.hidden_size, cfg.ff_dim), (6656, 19968));
    assert_eq!((cfg.n_heads, cfg.n_kv_heads, cfg.head_dim), (32, 2, 128));
    assert_eq!((cfg.q_dim(), cfg.kv_dim(), cfg.gqa_group()), (4096, 256, 16));
    assert_eq!(cfg.vocab_size, 202_048);
    assert_eq!(cfg.n_swa_layers(), 39);
    assert!(cfg.layer_is_swa[0] && cfg.layer_is_swa[2] && !cfg.layer_is_swa[3]);
    assert!(!cfg.layer_is_swa[51]);
    assert_eq!(cfg.rope_dim, 128);
    assert_eq!(cfg.rope_theta, 500_000.0);
    assert_eq!(cfg.final_logit_softcap, 20.0);
    assert!((cfg.logit_scale - 0.196_116_13).abs() < 1e-7);
    assert_eq!(cfg.post_norm_eps, 1e-8);
    assert_eq!(cfg.bos_token_id, Some(200_000));
    assert_eq!(cfg.eot_token_id, Some(200_008));
    assert!(cfg.add_bos);
    // A sliding layer sees the last 2048 keys, itself included. A global layer sees all.
    assert_eq!(cfg.first_visible(0, 2047), 0);
    assert_eq!(cfg.first_visible(0, 2048), 1);
    assert_eq!(cfg.first_visible(3, 100_000), 0);
}

#[test]
fn config_rejects_bad_shapes() {
    let mut cfg = GlimmerConfig::from_gguf(&real_model_metadata()).unwrap();
    cfg.n_kv_heads = 3;
    assert!(cfg.validate().is_err());
    cfg.n_kv_heads = 2;
    cfg.layer_is_swa.truncate(10);
    assert!(cfg.validate().is_err());
    let mut cfg = GlimmerConfig::from_gguf(&real_model_metadata()).unwrap();
    cfg.rope_dim = 127;
    assert!(cfg.validate().is_err());
}

#[test]
fn mini_gguf_has_expected_layout() {
    let spec = MiniGlimmerSpec::default();
    let bytes = build_mini_glimmer_gguf(&spec);
    assert_eq!(bytes, build_mini_glimmer_gguf(&spec), "builder must be deterministic");
    let g = GgufFile::from_bytes(bytes).unwrap();
    assert_eq!(detect_architecture(&g).unwrap(), ModelArch::Glimmer);
    let cfg = GlimmerConfig::from_gguf(&g).unwrap();
    assert_eq!(cfg.n_layers, 8);
    assert_eq!(cfg.n_swa_layers(), 6);
    assert_eq!((cfg.q_dim(), cfg.kv_dim()), (256, 128));
    // 3 global tensors and 14 per layer, like the real file (731 = 3 + 52 * 14).
    assert_eq!(g.tensors().len(), 3 + 8 * 14);
    for t in g.tensors() {
        if t.dims[1] > 1 {
            assert_eq!(t.ggml_type, GgmlType::Q4_K, "{}", t.name);
            assert!(q4_k_is_g256(g.tensor_data(t)), "{} is not in G256 form", t.name);
        } else {
            assert_eq!(t.ggml_type, GgmlType::F32, "{}", t.name);
        }
    }
    let tok = Tokenizer::from_gguf(&g).unwrap();
    assert_eq!(tok.vocab_size(), 320);
    assert_eq!(tok.bos_token_id(), MINI_GLIMMER_BOS);
    assert!(tok.add_bos_token());
    let ids = tok.encode("<|start|>user<|message|>hello<|eot|>", true).unwrap();
    assert_eq!(ids[0], MINI_GLIMMER_BOS);
    assert_eq!(*ids.last().unwrap(), MINI_GLIMMER_EOT);

    // Ordinary Q4_K is not G256.
    let plain = MiniGlimmerSpec {
        g256: false,
        n_layers: 1,
        layer_is_swa: vec![true],
        ..MiniGlimmerSpec::default()
    };
    let g = GgufFile::from_bytes(build_mini_glimmer_gguf(&plain)).unwrap();
    let t = g.tensor("blk.0.attn_q.weight").unwrap();
    assert!(!q4_k_is_g256(g.tensor_data(t)));
}

#[test]
fn g256_blocks_decode_as_one_affine_group() {
    let vals: Vec<f32> = (0..512).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013).collect();
    let bytes = quantize_row_q4_k_g256(&vals, 21).unwrap();
    assert_eq!(bytes.len(), 2 * 144);
    let mut deq = vec![0.0f32; 512];
    dequantize_row_q4_k(&bytes, &mut deq).unwrap();
    for (b, blk) in bytes.as_chunks::<144>().0.iter().enumerate() {
        let p = q4_k_g256_block(blk).expect("G256 block");
        assert_eq!(p.m, 21);
        let mut codes = [0u8; 256];
        q4_k_block_codes(blk, &mut codes);
        for i in 0..256 {
            // Bit-equal to the generic Q4_K decode: `d * 1 * q - dmin * m`.
            let w = p.scale * codes[i] as f32 - p.offset();
            assert_eq!(w.to_bits(), deq[b * 256 + i].to_bits());
            assert!((w - vals[b * 256 + i]).abs() <= p.scale * 0.51 + 1e-3);
        }
    }
    assert!(q4_k_g256_block(&quantize_row_q4_k(&vals).unwrap()[..144]).is_none());
    assert!(quantize_row_q4_k_g256(&vals, 0).is_err());
    assert!(quantize_row_q4_k_g256(&vals[..100], 5).is_err());
}

#[test]
fn activation_quantizers_follow_the_recipe() {
    let x: Vec<f32> = (0..64).map(|i| (i as f32 - 31.5) * 0.071).collect();
    let mut q8 = vec![0i8; 64];
    let s8 = glimmer_quantize_act_i8(&x, &mut q8);
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert_eq!(s8, half::f16::from_f32(amax / 127.0).to_f32());
    assert!(q8.iter().all(|&c| (-127..=127).contains(&c)));
    assert_eq!(q8.iter().map(|c| c.unsigned_abs()).max(), Some(127));
    for (v, c) in x.iter().zip(&q8) {
        assert!((v - *c as f32 * s8).abs() <= s8 * 0.5 + s8 * 1e-3);
    }
    let mut q16 = vec![0i16; 64];
    let s16 = glimmer_quantize_act_i16(&x, &mut q16);
    assert_eq!(q16.iter().map(|c| c.unsigned_abs()).max(), Some(32639));
    for (v, c) in x.iter().zip(&q16) {
        assert!((v - *c as f32 * s16).abs() <= s16 * 0.51);
        // Both bytes fit in int8 with the low byte read as signed.
        let lo = *c as i8 as i32;
        let hi = (*c as i32 - lo) >> 8;
        assert!((-128..=127).contains(&hi));
        assert_eq!(hi * 256 + lo, *c as i32);
    }
    // Zero input: scale floor, zero codes, finite values.
    let mut z = vec![0i8; 8];
    assert_eq!(glimmer_quantize_act_i8(&[0.0; 8], &mut z), 2.0f32.powi(-24));
    assert!(z.iter().all(|&c| c == 0));
}

// ---------------------------------------------------------------------------------------------
// Forward pass
// ---------------------------------------------------------------------------------------------

#[test]
fn model_matches_independent_reference() {
    let spec = MiniGlimmerSpec::default();
    let g = open(&spec);
    // Longer than the sliding window (6) so the mask and RoPE positions matter.
    let tokens = test_tokens(14, spec.vocab_size);
    for mode in [GlimmerActQuant::None, GlimmerActQuant::Int8, GlimmerActQuant::Int16] {
        let got = run_model(&g, &tokens, mode);
        let want = seq_reference(&g, &tokens, mode);
        let mut worst = 0.0f64;
        let mut flips = 0;
        for (a, b) in got.iter().zip(&want.logits) {
            worst = worst.max(max_abs_diff(a, b));
            let bf: Vec<f32> = b.iter().map(|&v| v as f32).collect();
            if greedy_argmax(a) != greedy_argmax(&bf) {
                flips += 1;
            }
        }
        // The f32 model and the f64 reference can round an activation to different codes, so
        // the quantized modes get a wider bound than the float mode.
        let bound = if mode == GlimmerActQuant::Int8 { 0.2 } else { 2e-2 };
        assert!(worst < bound, "{mode:?}: max logit diff {worst}");
        assert!(flips <= 1, "{mode:?}: {flips} argmax flips");
        let spread = want.logits[0].iter().cloned().fold(f64::NEG_INFINITY, f64::max)
            - want.logits[0].iter().cloned().fold(f64::INFINITY, f64::min);
        assert!(spread > 1.0, "{mode:?}: logits are too flat to test anything ({spread})");
    }
}

#[test]
fn activation_modes_differ_but_agree_roughly() {
    let spec = MiniGlimmerSpec::default();
    let g = open(&spec);
    let tokens = test_tokens(8, spec.vocab_size);
    let f = run_model(&g, &tokens, GlimmerActQuant::None);
    let a8 = run_model(&g, &tokens, GlimmerActQuant::Int8);
    let a16 = run_model(&g, &tokens, GlimmerActQuant::Int16);
    let diff = |a: &[Vec<f32>], b: &[Vec<f32>]| {
        a.iter()
            .zip(b)
            .flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs()))
            .fold(0.0f32, f32::max)
    };
    let d8 = diff(&f, &a8);
    let d16 = diff(&f, &a16);
    assert!(d8 > 1e-4, "int8 activations changed nothing ({d8})");
    assert!(d16 < d8, "int16 ({d16}) should be closer to float than int8 ({d8})");
    assert!(d16 < 2e-2, "int16 too far from float: {d16}");
}

#[test]
fn sliding_window_and_pattern_matter() {
    let spec = MiniGlimmerSpec::default();
    let wide = MiniGlimmerSpec {
        sliding_window: 64,
        ..spec.clone()
    };
    let all_global = MiniGlimmerSpec {
        layer_is_swa: vec![false; 8],
        ..spec.clone()
    };
    let tokens = test_tokens(10, spec.vocab_size);
    let base = run_model(&open(&spec), &tokens, GlimmerActQuant::None);
    let w = run_model(&open(&wide), &tokens, GlimmerActQuant::None);
    let gl = run_model(&open(&all_global), &tokens, GlimmerActQuant::None);
    let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max);
    // Inside the window both specs see the same keys.
    for pos in 0..6 {
        assert_eq!(base[pos], w[pos], "pos {pos} is inside the window");
    }
    assert!(diff(&base[9], &w[9]) > 1e-4, "window had no effect past its length");
    // Without RoPE only token 0 (one key, no position) is unchanged.
    assert_eq!(base[0], gl[0]);
    assert!(diff(&base[3], &gl[3]) > 1e-4, "RoPE had no effect");
}

#[test]
fn rollback_replays_exactly() {
    let spec = MiniGlimmerSpec::default();
    let g = open(&spec);
    let model = CpuGlimmerModel::from_gguf_with(Arc::clone(&g), GlimmerActQuant::Int8).unwrap();
    let tokens = test_tokens(12, spec.vocab_size);
    let mut state = model.new_state();
    let mut full = Vec::new();
    for (pos, &t) in tokens.iter().enumerate() {
        full.push(model.forward_token(t, pos, &mut state).unwrap().logits);
    }
    // Roll back past the window edge, feed different tokens, roll back again, replay.
    state.truncate(5);
    assert_eq!(state.seq_len(), 5);
    assert_eq!(state.token_history(), &tokens[..5]);
    for (i, t) in [7u32, 8, 9].into_iter().enumerate() {
        model.forward_token(t, 5 + i, &mut state).unwrap();
    }
    state.truncate(5);
    for pos in 5..12 {
        let l = model.forward_token(tokens[pos], pos, &mut state).unwrap().logits;
        assert_eq!(l, full[pos], "pos {pos} differs after rollback");
    }
    assert!(model.forward_token(1, 3, &mut state).is_err(), "position must equal the length");
    assert!(model.forward_token(spec.vocab_size as u32, 12, &mut state).is_err());
}

#[test]
fn taps_no_logits_and_greedy() {
    let spec = MiniGlimmerSpec::default();
    let g = open(&spec);
    // Taps are compared in float mode, where the f32 model and the f64 reference cannot round
    // an activation to different codes.
    let mode = GlimmerActQuant::None;
    let model = CpuGlimmerModel::from_gguf_with(Arc::clone(&g), mode).unwrap();
    let tokens = test_tokens(9, spec.vocab_size);
    let want = seq_reference(&g, &tokens, mode);

    let tap_layers = [0usize, 2, 5, 8];
    let mut state = model.new_state();
    let mut plain = model.new_state();
    for (pos, &t) in tokens.iter().enumerate() {
        let (out, taps) = model
            .forward_token_taps(t, pos, &mut state, pos % 2 == 0, &tap_layers)
            .unwrap();
        let full = model.forward_token(t, pos, &mut plain).unwrap();
        assert_eq!(out.h_nextn, full.h_nextn);
        if pos % 2 == 0 {
            assert_eq!(out.logits, full.logits);
        } else {
            assert!(out.logits.is_empty());
        }
        // The LM head on the returned hidden state reproduces the logits.
        assert_eq!(model.lm_head(&full.h_nextn).unwrap(), full.logits);
        assert_eq!(taps.layer_inputs.len(), tap_layers.len());
        for (slot, &il) in tap_layers.iter().enumerate() {
            let d = max_abs_diff(&taps.layer_inputs[slot], &want.layer_inputs[il][pos]);
            assert!(d < 2e-3, "tap of layer {il} at pos {pos} differs by {d}");
        }
    }
    let model = CpuGlimmerModel::from_gguf_with(Arc::clone(&g), GlimmerActQuant::Int8).unwrap();

    // Greedy generation equals stepping by hand, and the state continues from where it left.
    let prompt = &tokens[..4];
    let mut st = model.new_state();
    let gen = model.generate_greedy(prompt, 6, &[], &mut st).unwrap();
    assert_eq!(gen.len(), 6);
    let mut hand = model.new_state();
    let mut logits = Vec::new();
    for (pos, &t) in prompt.iter().enumerate() {
        logits = model.forward_token(t, pos, &mut hand).unwrap().logits;
    }
    for (i, &want_tok) in gen.iter().enumerate() {
        assert_eq!(greedy_argmax(&logits), want_tok);
        if i + 1 < gen.len() {
            logits = model.forward_token(want_tok, 4 + i, &mut hand).unwrap().logits;
        }
    }
    assert_eq!(st.seq_len(), 4 + 5);
    // A stop token ends generation and is returned.
    let mut st = model.new_state();
    let stopped = model.generate_greedy(prompt, 6, &[gen[2]], &mut st).unwrap();
    let cut = gen.iter().position(|&t| t == gen[2]).unwrap();
    assert_eq!(stopped, gen[..=cut]);
}
