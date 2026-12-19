//! DFlash-2 drafter config, CPU reference and CPU speculative loop tests.
//!
//! `straight_block` below is a second implementation of a draft pass. It shares no code with
//! `CpuDFlash2Drafter`: it reads hyperparameters straight from the metadata, dequantizes every
//! tensor to dense f64, recomputes the context K/V of every position on each draft, writes the
//! sliding-window mask as its own inequality, indexes the convolution tensors with the flat
//! ggml offsets of llama.cpp's reshapes, and packs the selector output into llama.cpp's
//! lattice row (`[top_k candidates, top_k * top_k scores]`) before walking it.

use std::sync::Arc;

use loopy_core::{
    generate_greedy_dflash2, generate_greedy_dflash2_with, CpuDFlash2Drafter, CpuGlimmerModel,
    DFlash2Config, GlimmerActQuant,
};
use loopy_gguf::{
    build_mini_dflash2_gguf, build_mini_glimmer_gguf, q4_k_is_g256, GgmlType, GgufFile,
    MiniDFlash2Spec, MiniGlimmerSpec,
};

fn open_target() -> Arc<GgufFile> {
    Arc::new(GgufFile::from_bytes(build_mini_glimmer_gguf(&MiniGlimmerSpec::default())).unwrap())
}

fn open_drafter(spec: &MiniDFlash2Spec) -> Arc<GgufFile> {
    Arc::new(GgufFile::from_bytes(build_mini_dflash2_gguf(spec)).unwrap())
}

fn test_tokens(n: usize, vocab: usize, seed: u32) -> Vec<u32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 8) % vocab as u32
        })
        .collect()
}

fn rand_vec(n: usize, seed: &mut u64, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((*seed >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

/// `[n_positions][n_taps][hidden]` random target features.
fn random_ctx(n: usize, nf: usize, d: usize, seed: u64) -> Vec<Vec<Vec<f32>>> {
    let mut s = seed;
    (0..n)
        .map(|_| (0..nf).map(|_| rand_vec(d, &mut s, 1.0)).collect())
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------------------------

#[test]
fn mini_config_parses_and_fits_target() {
    let spec = MiniDFlash2Spec::default();
    let g = open_drafter(&spec);
    assert!(DFlash2Config::matches(&g));
    assert!(!DFlash2Config::matches(&open_target()));
    let cfg = DFlash2Config::from_gguf(&g).unwrap();
    assert_eq!(cfg.n_layers, 2);
    assert_eq!((cfg.hidden_size, cfg.ff_dim), (256, 512));
    assert_eq!((cfg.n_heads, cfg.n_kv_heads, cfg.head_dim), (4, 2, 64));
    assert_eq!((cfg.block_size, cfg.max_draft()), (6, 5));
    assert_eq!((cfg.conv_kernel, cfg.conv_group_size, cfg.conv_groups()), (2, 16, 16));
    assert_eq!(cfg.conv_proj_dim(), 64);
    assert_eq!((cfg.selector_rank, cfg.selector_top_k), (8, 4));
    assert_eq!(cfg.target_layers, vec![1, 4, 7]);
    assert_eq!(cfg.fc_in(), 768);
    assert_eq!(cfg.sliding_window, 6);
    assert_eq!(cfg.mask_token_id, 318);
    assert_eq!(cfg.logit_scale, 0.0);
    assert_eq!(cfg.final_logit_softcap, 0.0);
    // Like the real file: 4 global tensors, fc, 2 norms, 15 per layer, no embeddings or head.
    assert_eq!(g.tensors().len(), 6 + 2 * 15);
    assert!(g.tensor("token_embd.weight").is_none() && g.tensor("output.weight").is_none());
    let fc = g.tensor("fc.weight").unwrap();
    assert_eq!(fc.ggml_type, GgmlType::Q4_K);
    assert!(q4_k_is_g256(g.tensor_data(fc)));
    assert_eq!(g.tensor("blk.0.attn_conv_base").unwrap().dims[..3], [256, 2, 2]);
    assert_eq!(
        g.tensor("selector_successor.weight").unwrap().ggml_type,
        GgmlType::BF16
    );

    let drafter = CpuDFlash2Drafter::from_gguf(Arc::clone(&g), open_target()).unwrap();
    assert_eq!(drafter.act_quant(), GlimmerActQuant::None);
    assert!(drafter.new_state().is_empty());
}

#[test]
fn config_rejects_bad_values() {
    let g = open_drafter(&MiniDFlash2Spec::default());
    let mut cfg = DFlash2Config::from_gguf(&g).unwrap();
    cfg.block_size = 1;
    assert!(cfg.validate().is_err());
    let mut cfg = DFlash2Config::from_gguf(&g).unwrap();
    cfg.conv_group_size = 24;
    assert!(cfg.validate().is_err());
    let mut cfg = DFlash2Config::from_gguf(&g).unwrap();
    cfg.target_layers.clear();
    assert!(cfg.validate().is_err());
    // A target that is too narrow for the drafter.
    let narrow = MiniDFlash2Spec {
        hidden_size: 512,
        ..MiniDFlash2Spec::default()
    };
    assert!(CpuDFlash2Drafter::from_gguf(open_drafter(&narrow), open_target()).is_err());
}

// ---------------------------------------------------------------------------------------------
// Straight-line reference
// ---------------------------------------------------------------------------------------------

fn dense(g: &GgufFile, name: &str) -> Vec<f64> {
    g.dequantize_tensor(name)
        .unwrap_or_else(|e| panic!("tensor {name}: {e}"))
        .iter()
        .map(|&x| x as f64)
        .collect()
}

fn rms(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let s = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w).map(|(v, w)| v * s * w).collect()
}

fn matvec(w: &[f64], cols: usize, x: &[f64]) -> Vec<f64> {
    assert_eq!(x.len(), cols);
    w.chunks_exact(cols)
        .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

/// Rotate-half RoPE on every head of `v`.
fn rope(v: &mut [f64], hd: usize, pos: usize, theta: f64) {
    let half = hd / 2;
    for h in v.chunks_exact_mut(hd) {
        for i in 0..half {
            let ang = pos as f64 * theta.powf(-2.0 * i as f64 / hd as f64);
            let (s, c) = ang.sin_cos();
            let (a, b) = (h[i], h[i + half]);
            h[i] = a * c - b * s;
            h[i + half] = a * s + b * c;
        }
    }
}

struct Lattice {
    /// `[n_block][hidden-like row]`: `top_k` candidate ids as floats, then `top_k * top_k` scores.
    rows: Vec<Vec<f64>>,
    hidden: Vec<Vec<f64>>,
    top_k: usize,
}

impl Lattice {
    /// llama.cpp's greedy walk over the packed rows.
    fn walk(&self) -> Vec<u32> {
        let k = self.top_k;
        let mut pred = 0usize;
        let mut out = Vec::new();
        for row in &self.rows[1..] {
            let scores = &row[k + pred * k..k + (pred + 1) * k];
            let mut best = 0;
            for (i, s) in scores.iter().enumerate() {
                if *s > scores[best] {
                    best = i;
                }
            }
            pred = best;
            out.push(row[best] as u32);
        }
        out
    }
}

/// One draft pass from raw context features.
fn straight_block(
    g: &GgufFile,
    target: &GgufFile,
    feats: &[Vec<Vec<f32>>],
    anchor: u32,
    n_block: usize,
) -> Lattice {
    let u = |s: &str| g.get_u32(&format!("dflash.{s}")).unwrap_or_else(|| panic!("missing {s}")) as usize;
    let n_layers = u("block_count");
    let d = u("embedding_length");
    let nh = u("attention.head_count");
    let n_kv = u("attention.head_count_kv");
    let hd = u("attention.key_length");
    let kernel = u("conv_kernel_size");
    let group_size = u("conv_group_size");
    let rank = u("selector_rank");
    let top_k = u("selector_top_k");
    let window = g.get_u32("dflash.attention.sliding_window").unwrap_or(0) as i64;
    let eps = g.get_f32("dflash.attention.layer_norm_rms_epsilon").unwrap() as f64;
    let theta = g.get_f32("dflash.rope.freq_base").unwrap() as f64;
    let mask = g.get_u32("tokenizer.ggml.mask_token_id").unwrap() as usize;
    let n_groups = d / group_size;
    let n = feats.len();

    // Context: fused features of every committed position.
    let fc = dense(g, "fc.weight");
    let enc_norm = dense(g, "enc.output_norm.weight");
    let fused: Vec<Vec<f64>> = feats
        .iter()
        .map(|taps| {
            let cat: Vec<f64> = taps.iter().flat_map(|t| t.iter().map(|&v| v as f64)).collect();
            rms(&matvec(&fc, cat.len(), &cat), &enc_norm, eps)
        })
        .collect();

    let embd = dense(target, "token_embd.weight");
    let row = |t: usize| embd[t * d..(t + 1) * d].to_vec();
    let mut x: Vec<Vec<f64>> = (0..n_block)
        .map(|i| if i == 0 { row(anchor as usize) } else { row(mask) })
        .collect();

    // out[c] at slot t = sum_tap (dyn[g + n_groups * (tap + kernel * side)] + base[c + d * (tap + kernel * side)]) * x[t - tap][c]
    let conv = |x: &[Vec<f64>], dynamic: &[Vec<f64>], base: &[f64], side: usize| -> Vec<Vec<f64>> {
        (0..x.len())
            .map(|t| {
                (0..d)
                    .map(|c| {
                        let mut s = 0.0;
                        for tap in 0..kernel {
                            if tap > t {
                                continue;
                            }
                            let w = dynamic[t][c / group_size + n_groups * (tap + kernel * side)]
                                + base[c + d * (tap + kernel * side)];
                            s += w * x[t - tap][c];
                        }
                        s
                    })
                    .collect()
            })
            .collect()
    };

    for il in 0..n_layers {
        let t = |s: &str| dense(g, &format!("blk.{il}.{s}.weight"));
        let (attn_norm, ffn_norm, q_norm, k_norm) =
            (t("attn_norm"), t("ffn_norm"), t("attn_q_norm"), t("attn_k_norm"));
        let (wq, wk, wv, wo) = (t("attn_q"), t("attn_k"), t("attn_v"), t("attn_output"));
        let (w_gate, w_up, w_down) = (t("ffn_gate"), t("ffn_up"), t("ffn_down"));
        let (a_proj, f_proj) = (t("attn_conv_proj"), t("ffn_conv_proj"));
        let a_base = dense(g, &format!("blk.{il}.attn_conv_base"));
        let f_base = dense(g, &format!("blk.{il}.ffn_conv_base"));
        let head_norm = |v: &mut [f64], w: &[f64]| {
            for h in v.chunks_exact_mut(hd) {
                let r = rms(h, w, eps);
                h.copy_from_slice(&r);
            }
        };

        // Keys and values of all positions: context first, then the block.
        let mut keys: Vec<Vec<f64>> = Vec::new();
        let mut vals: Vec<Vec<f64>> = Vec::new();
        for (pos, f) in fused.iter().enumerate() {
            let mut k = matvec(&wk, d, f);
            head_norm(&mut k, &k_norm);
            rope(&mut k, hd, pos, theta);
            keys.push(k);
            vals.push(matvec(&wv, d, f));
        }

        let hn: Vec<Vec<f64>> = x.iter().map(|xt| rms(xt, &attn_norm, eps)).collect();
        let dyn_a: Vec<Vec<f64>> = hn.iter().map(|h| matvec(&a_proj, d, h)).collect();
        let cin = conv(&hn, &dyn_a, &a_base, 0);
        let mut qs = Vec::new();
        for (i, c) in cin.iter().enumerate() {
            let mut q = matvec(&wq, d, c);
            head_norm(&mut q, &q_norm);
            rope(&mut q, hd, n + i, theta);
            qs.push(q);
            let mut k = matvec(&wk, d, c);
            head_norm(&mut k, &k_norm);
            rope(&mut k, hd, n + i, theta);
            keys.push(k);
            vals.push(matvec(&wv, d, c));
        }

        let mut ys = Vec::new();
        for (i, q) in qs.iter().enumerate() {
            let pi = (n + i) as i64;
            let mut attn = vec![0.0f64; nh * hd];
            for h in 0..nh {
                let c = h / (nh / n_kv);
                let qh = &q[h * hd..(h + 1) * hd];
                let sc: Vec<f64> = keys
                    .iter()
                    .enumerate()
                    .map(|(pj, k)| {
                        if window > 0 && pi - pj as i64 >= window {
                            return f64::NEG_INFINITY;
                        }
                        qh.iter().zip(&k[c * hd..(c + 1) * hd]).map(|(a, b)| a * b).sum::<f64>()
                            / (hd as f64).sqrt()
                    })
                    .collect();
                let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let p: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                let sum: f64 = p.iter().sum();
                for (pj, pv) in p.iter().enumerate() {
                    for e in 0..hd {
                        attn[h * hd + e] += pv / sum * vals[pj][c * hd + e];
                    }
                }
            }
            ys.push(matvec(&wo, nh * hd, &attn));
        }
        let ys = conv(&ys, &dyn_a, &a_base, 1);
        let f: Vec<Vec<f64>> = x
            .iter()
            .zip(&ys)
            .map(|(a, b)| a.iter().zip(b).map(|(p, q)| p + q).collect())
            .collect();

        let hn: Vec<Vec<f64>> = f.iter().map(|ft| rms(ft, &ffn_norm, eps)).collect();
        let dyn_f: Vec<Vec<f64>> = hn.iter().map(|h| matvec(&f_proj, d, h)).collect();
        let cin = conv(&hn, &dyn_f, &f_base, 0);
        let ds: Vec<Vec<f64>> = cin
            .iter()
            .map(|c| {
                let gate = matvec(&w_gate, d, c);
                let up = matvec(&w_up, d, c);
                let s: Vec<f64> = gate
                    .iter()
                    .zip(&up)
                    .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                    .collect();
                matvec(&w_down, s.len(), &s)
            })
            .collect();
        let ds = conv(&ds, &dyn_f, &f_base, 1);
        x = f
            .iter()
            .zip(&ds)
            .map(|(a, b)| a.iter().zip(b).map(|(p, q)| p + q).collect())
            .collect();
    }

    let out_norm = dense(g, "output_norm.weight");
    let head = dense(target, "output.weight");
    let sel_h = dense(g, "selector_hidden.weight");
    let sel_prev = dense(g, "selector_predecessor.weight");
    let sel_next = dense(g, "selector_successor.weight");
    let hidden: Vec<Vec<f64>> = x.iter().map(|xt| rms(xt, &out_norm, eps)).collect();

    let mut rows = vec![vec![0.0f64; top_k + top_k * top_k]; n_block];
    let mut prev_cands: Vec<usize> = vec![anchor as usize];
    for i in 1..n_block {
        let logits = matvec(&head, d, &hidden[i]);
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|a, b| logits[*b].partial_cmp(&logits[*a]).unwrap().then(a.cmp(b)));
        let cands = order[..top_k].to_vec();
        let gate = matvec(&sel_h, d, &hidden[i]);
        for (ci, &tok) in cands.iter().enumerate() {
            rows[i][ci] = tok as f64;
            for j in 0..top_k {
                let pred = prev_cands[if prev_cands.len() == 1 { 0 } else { j }];
                let mut s = logits[tok];
                for r in 0..rank {
                    s += sel_next[tok * rank + r] * gate[r] * sel_prev[pred * rank + r];
                }
                rows[i][top_k + ci + top_k * j] = s;
            }
        }
        prev_cands = cands;
    }
    Lattice { rows, hidden, top_k }
}

fn inject_all(drafter: &CpuDFlash2Drafter, feats: &[Vec<Vec<f32>>]) -> loopy_core::CpuDFlash2State {
    let mut st = drafter.new_state();
    for (pos, taps) in feats.iter().enumerate() {
        let refs: Vec<&[f32]> = taps.iter().map(Vec::as_slice).collect();
        drafter.inject(&mut st, pos, &refs).unwrap();
    }
    st
}

// ---------------------------------------------------------------------------------------------
// Drafter
// ---------------------------------------------------------------------------------------------

#[test]
fn cpu_drafter_matches_straight_line_reference() {
    let target = open_target();
    for (spec, n_ctx) in [
        (MiniDFlash2Spec::default(), 9usize),
        // No sliding window, a longer kernel than the default and a block of one draft slot.
        (
            MiniDFlash2Spec {
                sliding_window: 0,
                conv_kernel: 3,
                ..MiniDFlash2Spec::default()
            },
            4,
        ),
    ] {
        let g = open_drafter(&spec);
        let drafter = CpuDFlash2Drafter::from_gguf(Arc::clone(&g), Arc::clone(&target)).unwrap();
        let feats = random_ctx(n_ctx, spec.target_layers.len(), spec.hidden_size, 0xC0FFEE);
        let st = inject_all(&drafter, &feats);
        assert_eq!(st.len(), n_ctx);
        for (anchor, n_block) in [(17u32, spec.block_size), (201, 2), (5, 4)] {
            let got = drafter.block(&st, anchor, n_block).unwrap();
            let want = straight_block(&g, &target, &feats, anchor, n_block);
            let k = want.top_k;
            for i in 0..n_block {
                let dh = got.hidden[i]
                    .iter()
                    .zip(&want.hidden[i])
                    .map(|(a, b)| (*a as f64 - b).abs())
                    .fold(0.0, f64::max);
                assert!(dh < 2e-3, "hidden of slot {i} differs by {dh}");
                if i == 0 {
                    assert!(got.candidates[0].is_empty() && got.scores[0].is_empty());
                    continue;
                }
                let want_c: Vec<u32> = want.rows[i][..k].iter().map(|&v| v as u32).collect();
                assert_eq!(got.candidates[i], want_c, "candidates of slot {i}");
                let ds = got.scores[i]
                    .iter()
                    .zip(&want.rows[i][k..])
                    .map(|(a, b)| (*a as f64 - b).abs())
                    .fold(0.0, f64::max);
                assert!(ds < 5e-3, "scores of slot {i} differ by {ds}");
            }
            let draft = drafter.walk(&got, 0.0);
            assert_eq!(draft.tokens, want.walk());
            assert_eq!(draft.tokens.len(), n_block - 1);
            assert!(draft.confidence.iter().all(|&p| p > 0.0 && p <= 1.0));
            assert_eq!(drafter.draft(&st, anchor, n_block - 1).unwrap().tokens, draft.tokens);
        }
        assert!(drafter.block(&st, 1, 1).is_err());
        assert!(drafter.block(&st, 1, spec.block_size + 1).is_err());
    }
}

#[test]
fn selector_convolution_and_context_all_matter() {
    let target = open_target();
    let spec = MiniDFlash2Spec::default();
    let g = open_drafter(&spec);
    let drafter = CpuDFlash2Drafter::from_gguf(Arc::clone(&g), Arc::clone(&target)).unwrap();
    let feats = random_ctx(8, 3, 256, 7);
    let st = inject_all(&drafter, &feats);
    let base = drafter.block(&st, 40, 6).unwrap();

    // Non-causal block: a shorter block changes the hidden state of slot 1.
    let short = drafter.block(&st, 40, 3).unwrap();
    assert_ne!(base.hidden[1], short.hidden[1]);

    // Context: different features change the draft pass, and so does dropping positions.
    let other = inject_all(&drafter, &random_ctx(8, 3, 256, 8));
    assert_ne!(drafter.block(&other, 40, 6).unwrap().hidden[1], base.hidden[1]);
    let mut cut = st.clone();
    cut.truncate(5);
    assert_eq!(cut.len(), 5);
    assert_ne!(drafter.block(&cut, 40, 6).unwrap().hidden[1], base.hidden[1]);
    // Re-injecting the dropped positions restores the state exactly.
    for (pos, taps) in feats.iter().enumerate().skip(5) {
        let refs: Vec<&[f32]> = taps.iter().map(Vec::as_slice).collect();
        drafter.inject(&mut cut, pos, &refs).unwrap();
    }
    let again = drafter.block(&cut, 40, 6).unwrap();
    assert_eq!(again.hidden, base.hidden);
    assert_eq!(again.scores, base.scores);
    assert!(drafter.inject(&mut cut, 3, &[]).is_err(), "position must be the next one");

    // Selector: the pairwise term makes the columns of a slot past the first differ, and the
    // first slot's columns are all the same (its predecessor is the anchor).
    let k = spec.selector_top_k;
    assert_eq!(base.scores[1][..k], base.scores[1][k..2 * k]);
    assert_ne!(base.scores[2][..k], base.scores[2][k..2 * k]);
    let pair = base.scores[2][0] - base.unary[2][0];
    assert!(pair.abs() > 1e-4, "selector correction is zero");

    // Convolution: the previous-slot tap makes slot 2 depend on what sits in slot 1 even on
    // the first layer's input side. With a kernel of 1 the model still runs.
    let k1 = MiniDFlash2Spec {
        conv_kernel: 1,
        ..spec.clone()
    };
    let d1 = CpuDFlash2Drafter::from_gguf(open_drafter(&k1), Arc::clone(&target)).unwrap();
    let st1 = inject_all(&d1, &feats);
    assert_eq!(d1.block(&st1, 40, 6).unwrap().hidden.len(), 6);

    // p_min cuts the walk short.
    let full = drafter.walk(&base, 0.0);
    let cut_at = full.confidence.iter().cloned().fold(f32::INFINITY, f32::min);
    let gated = drafter.walk(&base, cut_at + 1e-6);
    assert!(gated.tokens.len() < full.tokens.len());
    assert_eq!(gated.tokens[..], full.tokens[..gated.tokens.len()]);
}

#[test]
fn quantized_activation_mode_stays_close() {
    let target = open_target();
    let g = open_drafter(&MiniDFlash2Spec::default());
    let f = CpuDFlash2Drafter::from_gguf(Arc::clone(&g), Arc::clone(&target)).unwrap();
    let q = CpuDFlash2Drafter::from_gguf_with(Arc::clone(&g), Arc::clone(&target), GlimmerActQuant::Int16)
        .unwrap();
    let feats = random_ctx(6, 3, 256, 99);
    let (sf, sq) = (inject_all(&f, &feats), inject_all(&q, &feats));
    let (bf, bq) = (f.block(&sf, 12, 6).unwrap(), q.block(&sq, 12, 6).unwrap());
    let mut worst = 0.0f32;
    for (a, b) in bf.hidden.iter().zip(&bq.hidden) {
        for (x, y) in a.iter().zip(b) {
            worst = worst.max((x - y).abs());
        }
    }
    assert!(worst > 0.0, "int16 mode changed nothing");
    assert!(worst < 5e-3, "int16 activations moved the hidden state by {worst}");
    assert_eq!(f.walk(&bf, 0.0).tokens, q.walk(&bq, 0.0).tokens);
}

// ---------------------------------------------------------------------------------------------
// Speculative loop
// ---------------------------------------------------------------------------------------------

#[test]
fn spec_loop_matches_plain_greedy() {
    let tg = open_target();
    let target = CpuGlimmerModel::from_gguf_with(Arc::clone(&tg), GlimmerActQuant::Int8).unwrap();
    let drafter =
        CpuDFlash2Drafter::from_gguf(open_drafter(&MiniDFlash2Spec::default()), Arc::clone(&tg)).unwrap();
    let prompt = test_tokens(5, 256, 0xABCD);
    let max_new = 14;
    let mut st = target.new_state();
    let plain = target.generate_greedy(&prompt, max_new, &[], &mut st).unwrap();
    assert_eq!(plain.len(), max_new);

    // A random drafter is almost never right. Whatever it drafts, the output is unchanged.
    for n_draft in [1usize, 3, 5, 9] {
        let (out, stats) = generate_greedy_dflash2(&target, &drafter, &prompt, max_new, &[], n_draft).unwrap();
        assert_eq!(out, plain, "n_draft {n_draft}");
        assert!(stats.steps > 0);
        assert_eq!(stats.hist.iter().sum::<usize>(), stats.steps);
    }

    // Oracle drafts: fully right, right then wrong, and empty. All give the same tokens.
    let oracle = |wrong_at: Option<usize>| {
        let plain = plain.clone();
        move |_step: usize, committed: usize, draft: &mut Vec<u32>| {
            let n = draft.len();
            draft.clear();
            for j in 0..n {
                let Some(&t) = plain.get(committed + j) else { break };
                draft.push(if wrong_at == Some(j) { t ^ 1 } else { t });
            }
        }
    };
    let (out, full) =
        generate_greedy_dflash2_with(&target, &drafter, &prompt, max_new, &[], 5, oracle(None)).unwrap();
    assert_eq!(out, plain);
    assert_eq!(full.accepted, full.drafted, "every oracle token must be accepted");
    assert!(full.mean_accepted_len() > 3.0);
    let (out, part) =
        generate_greedy_dflash2_with(&target, &drafter, &prompt, max_new, &[], 5, oracle(Some(2))).unwrap();
    assert_eq!(out, plain);
    assert!(part.accepted < part.drafted);
    assert!(part.hist[2] > 0, "drafts that are wrong at slot 2 accept exactly 2");
    let (out, _) = generate_greedy_dflash2_with(&target, &drafter, &prompt, max_new, &[], 5, |_, _, d| d.clear())
        .unwrap();
    assert_eq!(out, plain);

    // A stop token inside an accepted run ends generation there and is returned.
    let stop = plain[6];
    let cut = plain.iter().position(|&t| t == stop).unwrap();
    let (out, _) =
        generate_greedy_dflash2_with(&target, &drafter, &prompt, max_new, &[stop], 5, oracle(None)).unwrap();
    assert_eq!(out, plain[..=cut]);
    let mut st = target.new_state();
    assert_eq!(target.generate_greedy(&prompt, max_new, &[stop], &mut st).unwrap(), out);

    assert!(generate_greedy_dflash2(&target, &drafter, &[], 4, &[], 3).is_err());
}
