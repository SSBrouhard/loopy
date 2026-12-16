#![cfg(not(target_os = "macos"))]
//! Inkling 2 CUDA engine tests. They need a CUDA device, so they only run on the GPU box.
//!
//! The synthetic tests build a small `inkling2_loop` model in memory (Q8_0 dense weights, NVFP4
//! and Q8_0 experts, `.scale` tensors of every accepted shape, one F8_E4M3 weight). The
//! `kernels` module checks single launches against host math: the NVFP4 v2 and Q8_0 device
//! layouts, BF16 against F32 storage, and the LM head tie rule.
//! The real-model test is ignored by default. Point `LOOPY_INKLING2_GGUF` at the file and run
//! `cargo test -p loopy-engine --test inkling2_cuda_tests -- --ignored --nocapture`.

use std::sync::Arc;

use loopy_core::{greedy_argmax, CpuInkling2Model, SamplingParams};
use loopy_engine::{
    CudaInkling2Engine, Device, EngineConfig, GenerateConfig, Inkling2RepackMode, Inkling2Weights,
    SamplingMode, SpecMode, INKLING2_MAX_WINDOW,
};
use loopy_gguf::{build_mini_inkling2_gguf, GgufFile, MiniInkling2Spec};

const LOGIT_TOL: f32 = 5e-2;
const HIDDEN_TOL: f32 = 2e-2;

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The engine stores K and V as f16. Make the CPU reference round the same way. Tests run on
/// several threads and the kernels' launchers call getenv, so the variable is set once, before
/// any test creates an engine.
fn ref_kv_f16() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| std::env::set_var("LOOPY_REF_KV_F16", "1"));
}

fn synthetic(spec: &MiniInkling2Spec) -> (Arc<GgufFile>, CudaInkling2Engine) {
    ref_kv_f16();
    let gguf = Arc::new(GgufFile::from_bytes(build_mini_inkling2_gguf(spec)).expect("parse synthetic gguf"));
    let device = Device::system_default().expect("cuda device");
    let weights = Arc::new(Inkling2Weights::load_from_gguf_file(device, Arc::clone(&gguf)).expect("load weights"));
    let engine = CudaInkling2Engine::new(weights, EngineConfig::default()).expect("engine");
    (gguf, engine)
}

fn test_tokens(n: usize, seed: usize, vocab: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 7 + 3 + seed * 13) % (vocab - 8)) as u32).collect()
}

fn greedy_cfg(max_tokens: usize, spec_mode: SpecMode) -> GenerateConfig {
    GenerateConfig {
        max_tokens,
        sampling: SamplingParams::greedy(),
        spec_mode,
        stop_token_ids: Vec::new(),
        eos_token_id: None,
        ..GenerateConfig::default()
    }
}

/// GPU against the CPU reference: prefill logits, per-layer outputs of a decode step, then
/// logits and greedy tokens over several decode steps.
fn cpu_parity_case(spec: &MiniInkling2Spec) {
    let (gguf, mut engine) = synthetic(spec);
    engine.fast_prefill.set_enabled(false);
    let cpu = CpuInkling2Model::from_gguf(Arc::clone(&gguf)).expect("cpu model");
    let vocab = spec.vocab_size_unpadded;

    // 20 tokens: longer than the sliding window (8) and than one 16-token prefill chunk.
    let prompt = test_tokens(20, 0, vocab);
    let mut cpu_state = cpu.new_state();
    let cpu_outs = cpu.forward(&prompt, 0, &mut cpu_state).expect("cpu prefill");
    let cpu_last = cpu_outs.last().unwrap();

    let pf = engine.prefill(&prompt, SamplingMode::Logits).expect("gpu prefill");
    let gpu_logits = pf.logits.as_ref().expect("prefill logits");
    let diff = max_abs_diff(&cpu_last.logits, gpu_logits);
    assert!(diff < LOGIT_TOL, "prefill logits max_abs_diff {diff}");
    assert_eq!(greedy_argmax(&cpu_last.logits), pf.next_token_id, "prefill greedy token");

    let mut cur = pf.next_token_id;
    for step in 0..8 {
        let pos = prompt.len() + step;
        cpu_state.taps = Some(Vec::new());
        let cpu_step = cpu.forward_token(cur, pos, &mut cpu_state).expect("cpu decode");
        let taps = cpu_state.taps.take().expect("cpu taps");
        let gpu_step = engine.forward_window(&[cur], SamplingMode::Logits).expect("gpu decode");

        // Layer outputs first, so a failure names the first visit that went wrong.
        let layers = engine.read_layer_outputs(0).expect("layer outputs");
        assert_eq!(taps.len(), 2 * layers.len() + 1, "cpu tap count");
        for (v, gpu_x) in layers.iter().enumerate() {
            let d = max_abs_diff(&taps[2 * v + 1], gpu_x);
            assert!(d < HIDDEN_TOL, "step {step} visit {v}: layer output max_abs_diff {d}");
        }
        let h = engine.read_final_hidden(0).expect("final hidden");
        let dh = max_abs_diff(&cpu_step.h_nextn, &h);
        assert!(dh < HIDDEN_TOL, "step {step}: final hidden max_abs_diff {dh}");

        let logits = gpu_step.logits.as_ref().expect("step logits");
        let dl = max_abs_diff(&cpu_step.logits, logits);
        assert!(dl < LOGIT_TOL, "step {step} (pos {pos}): logits max_abs_diff {dl}");
        let cpu_tok = greedy_argmax(&cpu_step.logits);
        assert_eq!(cpu_tok, gpu_step.token_ids[0], "step {step}: greedy token");
        cur = cpu_tok;
    }

    // Greedy generation end to end against the CPU reference.
    let mut cpu_state = cpu.new_state();
    let cpu_gen = cpu.generate_greedy(&prompt, 12, &[], &mut cpu_state).expect("cpu generate");
    let out = engine
        .generate_with_callback(&prompt, &greedy_cfg(12, SpecMode::Off), |_| true)
        .expect("gpu generate");
    assert_eq!(cpu_gen, out.token_ids, "greedy generation tokens");
}

#[test]
fn test_cuda_synthetic_inkling2_loop_cpu_ref_parity() {
    cpu_parity_case(&MiniInkling2Spec::default());
}

#[test]
fn test_cuda_synthetic_inkling2_no_loop_cpu_ref_parity() {
    cpu_parity_case(&MiniInkling2Spec::no_loop());
}

/// A window of T tokens must give the same bits as T single steps: final hidden state of every
/// window token, logits after the last one, and every greedy token.
#[test]
fn test_cuda_inkling2_window_matches_single_step_bitwise() {
    check_window_bits(&MiniInkling2Spec::default(), INKLING2_MAX_WINDOW);
}

#[test]
fn test_cuda_inkling2_eight_expert_down_bitwise() {
    // T=1..4 uses one warp per expert. T=5 exercises the generic fallback.
    let spec = MiniInkling2Spec {
        n_experts: 32,
        n_experts_used: 8,
        expert_ff: 1152,
        ..MiniInkling2Spec::default()
    };
    check_window_bits(&spec, 5);
}

fn check_window_bits(spec: &MiniInkling2Spec, max_window: usize) {
    let (_gguf, mut engine) = synthetic(spec);
    let vocab = spec.vocab_size_unpadded;
    let base = test_tokens(11, 1, vocab);

    for t in 1..=max_window {
        let window = test_tokens(t, 2 + t, vocab);

        // Single steps.
        engine.prefill(&base, SamplingMode::Greedy).expect("prefill");
        let mut ref_hidden = Vec::with_capacity(t);
        let mut ref_tokens = Vec::with_capacity(t);
        let mut ref_logits = Vec::new();
        for &tok in &window {
            let out = engine.forward_window(&[tok], SamplingMode::Logits).expect("single step");
            ref_hidden.push(bits(&engine.read_final_hidden(0).expect("hidden")));
            ref_tokens.push(out.token_ids[0]);
            ref_logits = bits(out.logits.as_ref().expect("logits"));
        }

        // One window, logits path.
        engine.prefill(&base, SamplingMode::Greedy).expect("prefill");
        let out = engine.forward_window(&window, SamplingMode::Logits).expect("window");
        for (i, want_h) in ref_hidden.iter().enumerate().take(t) {
            let h = bits(&engine.read_final_hidden(i).expect("hidden"));
            assert_eq!(h, *want_h, "T={t}: final hidden of window token {i} differs");
        }
        assert_eq!(out.token_ids, ref_tokens, "T={t}: window tokens (logits path)");
        assert_eq!(bits(out.logits.as_ref().expect("logits")), ref_logits, "T={t}: last logits");

        // One window, device argmax path (graph when enabled).
        engine.prefill(&base, SamplingMode::Greedy).expect("prefill");
        let out = engine.forward_window(&window, SamplingMode::Greedy).expect("window greedy");
        assert_eq!(out.token_ids, ref_tokens, "T={t}: window tokens (argmax path)");
    }
}

/// Reject part of a verify window, keep decoding, and compare with a run that never saw the
/// rejected tokens.
#[test]
fn test_cuda_inkling2_rollback_then_replay_bitwise() {
    let spec = MiniInkling2Spec::default();
    let (_gguf, mut engine) = synthetic(&spec);
    let vocab = spec.vocab_size_unpadded;
    let base = test_tokens(13, 3, vocab);
    let window = test_tokens(INKLING2_MAX_WINDOW, 4, vocab);
    let tail = test_tokens(12, 5, vocab);

    for keep in [1usize, 3, 9, INKLING2_MAX_WINDOW] {
        // Reference: only the kept tokens ever run.
        engine.prefill(&base, SamplingMode::Greedy).expect("prefill");
        let mut ref_logits = Vec::new();
        for &tok in window[..keep].iter().chain(tail.iter()) {
            let out = engine.forward_window(&[tok], SamplingMode::Logits).expect("step");
            ref_logits.push(bits(out.logits.as_ref().expect("logits")));
        }

        // Full window, trim to `keep`, then the tail one token at a time.
        engine.prefill(&base, SamplingMode::Greedy).expect("prefill");
        let start = engine.seq_len();
        engine.forward_verify_with_replay(&window, SamplingMode::Greedy).expect("verify");
        engine
            .commit_verify_replay(start, window.len(), keep, &window[1..keep], false)
            .expect("commit");
        assert_eq!(engine.seq_len(), start + keep);
        for (i, &tok) in tail.iter().enumerate() {
            let out = engine.forward_window(&[tok], SamplingMode::Logits).expect("step");
            assert_eq!(
                bits(out.logits.as_ref().expect("logits")),
                ref_logits[keep + i],
                "keep={keep}: logits of tail token {i} differ after rollback"
            );
        }
    }
}

/// Graph launches, direct launches and suffix-draft windows all give the same greedy tokens.
#[test]
fn test_cuda_inkling2_graph_and_spec_modes_equal() {
    let spec = MiniInkling2Spec::default();
    let (_gguf, mut engine) = synthetic(&spec);
    let vocab = spec.vocab_size_unpadded;
    // A repeating prompt gives the suffix drafter something to match.
    let unit = test_tokens(6, 6, vocab);
    let prompt: Vec<u32> = unit.iter().cycle().take(30).copied().collect();
    let n_gen = 40;

    engine.set_graph_enabled(true);
    let graph_off = engine
        .generate_with_callback(&prompt, &greedy_cfg(n_gen, SpecMode::Off), |_| true)
        .expect("graph generate");
    assert_eq!(graph_off.token_ids.len(), n_gen);

    engine.set_graph_enabled(false);
    let direct = engine
        .generate_with_callback(&prompt, &greedy_cfg(n_gen, SpecMode::Off), |_| true)
        .expect("direct generate");
    assert_eq!(graph_off.token_ids, direct.token_ids, "graph on vs off");

    for graph in [true, false] {
        engine.set_graph_enabled(graph);
        let suffix = engine
            .generate_with_callback(&prompt, &greedy_cfg(n_gen, SpecMode::Suffix), |_| true)
            .expect("suffix generate");
        assert_eq!(graph_off.token_ids, suffix.token_ids, "suffix vs off (graph={graph})");
        let auto = engine
            .generate_with_callback(&prompt, &greedy_cfg(n_gen, SpecMode::Auto), |_| true)
            .expect("auto generate");
        assert_eq!(graph_off.token_ids, auto.token_ids, "auto vs off (graph={graph})");
    }

    // No draft head: MTP must fail with a clear error instead of silently doing something else.
    let err = engine
        .generate_with_callback(&prompt, &greedy_cfg(4, SpecMode::Mtp { draft_len: 1 }), |_| true)
        .expect_err("mtp must be rejected");
    assert!(err.to_string().contains("MTP"), "unexpected error: {err}");

    // Stop tokens end the run and are not emitted.
    let stop = graph_off.token_ids[5];
    let first_hit = graph_off.token_ids.iter().position(|&t| t == stop).unwrap();
    let mut cfg = greedy_cfg(n_gen, SpecMode::Off);
    cfg.stop_token_ids = vec![stop];
    engine.set_graph_enabled(true);
    let stopped = engine.generate_with_callback(&prompt, &cfg, |_| true).expect("stop generate");
    assert_eq!(stopped.token_ids, graph_off.token_ids[..first_hit]);
}

/// Fused launches (mix + controller projections, mix + router) against one launch per stage.
/// The fused rows sum with 256 threads and the unfused ones with other reduction trees, so the
/// two agree to rounding, not bit for bit.
fn fuse_case(spec: &MiniInkling2Spec) {
    let (_gguf, mut engine) = synthetic(spec);
    let vocab = spec.vocab_size_unpadded;
    let base = test_tokens(14, 8, vocab);
    let steps = test_tokens(6, 9, vocab);

    let mut run = |fuse: bool| {
        engine.set_fuse_enabled(fuse);
        engine.prefill(&base, SamplingMode::Greedy).expect("prefill");
        let mut hidden = Vec::new();
        let mut logits = Vec::new();
        for &tok in &steps {
            let out = engine.forward_window(&[tok], SamplingMode::Logits).expect("step");
            hidden.push(engine.read_final_hidden(0).expect("hidden"));
            logits.push(out.logits.expect("logits"));
        }
        (hidden, logits)
    };
    let (h_on, l_on) = run(true);
    let (h_off, l_off) = run(false);
    for i in 0..steps.len() {
        let dh = max_abs_diff(&h_on[i], &h_off[i]);
        assert!(dh < HIDDEN_TOL, "step {i}: fused vs unfused hidden max_abs_diff {dh}");
        let dl = max_abs_diff(&l_on[i], &l_off[i]);
        assert!(dl < LOGIT_TOL, "step {i}: fused vs unfused logits max_abs_diff {dl}");
    }
}

#[test]
fn test_cuda_inkling2_fused_matches_unfused() {
    fuse_case(&MiniInkling2Spec::default());
    fuse_case(&MiniInkling2Spec::no_loop());
}

/// The QKV mix fold, the LM head fold and the router top-k run the same arithmetic as the
/// launches they replace, so each switch gives the same bits. Windows of 1 to 16 tokens run the
/// expert-grouped MoE (8 experts, top 2: window tokens share experts).
#[test]
fn test_cuda_inkling2_fusion_switches_bitwise() {
    for spec in [MiniInkling2Spec::default(), MiniInkling2Spec::no_loop()] {
        let (_gguf, mut engine) = synthetic(&spec);
        let vocab = spec.vocab_size_unpadded;
        let base = test_tokens(12, 10, vocab);
        let window = test_tokens(INKLING2_MAX_WINDOW, 11, vocab);
        let all_on = engine.fusion();

        let run = |engine: &mut CudaInkling2Engine| {
            engine.prefill(&base, SamplingMode::Greedy).expect("prefill");
            let mut out = Vec::new();
            for &tok in &window[..3] {
                let o = engine.forward_window(&[tok], SamplingMode::Logits).expect("step");
                out.push(bits(&engine.read_final_hidden(0).expect("hidden")));
                out.push(bits(o.logits.as_ref().expect("logits")));
            }
            let o = engine.forward_window(&window[3..], SamplingMode::Greedy).expect("window");
            out.push(o.token_ids.clone());
            for i in 0..window.len() - 3 {
                out.push(bits(&engine.read_final_hidden(i).expect("hidden")));
            }
            out
        };
        let want = run(&mut engine);
        for (name, f) in [
            ("qkv_mix off", { let mut f = all_on; f.qkv_mix = false; f }),
            ("head off", { let mut f = all_on; f.head = false; f }),
            ("topk_once off", { let mut f = all_on; f.topk_once = false; f }),
        ] {
            engine.set_fusion(f);
            let got = run(&mut engine);
            assert_eq!(got, want, "looped={}: {name} changes the bits", spec.looped);
        }
        engine.set_fusion(all_on);
    }
}

/// Device kernels against host math, without a model.
mod kernels {
    use loopy_cuda::inkling2::{
        self as k, Ink2GemvArgs, Ink2Mat, Ink2Seg, Ink2Step, INK2_FMT_BF16, INK2_FMT_F32, INK2_FMT_NVFP4,
        INK2_FMT_Q8_0, INK2_POST_ARGMAX, INK2_POST_NONE,
    };
    use loopy_cuda::inkling2_layout::{
        f32_to_bf16_bits, repack_q8_0_to_nvfp4_v2, NVFP4_RAW_BLOCK_BYTES,
    };
    use loopy_cuda::{CudaBuffer, CudaDevice};
    use std::sync::Arc;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }

    fn dev() -> CudaDevice {
        let d = CudaDevice::system_default().expect("cuda device");
        k::init().expect("ink2 init");
        d
    }

    fn up(d: &CudaDevice, bytes: &[u8]) -> Arc<CudaBuffer> {
        d.alloc_shared_init(bytes, Some("test")).expect("upload")
    }

    fn up_f32(d: &CudaDevice, v: &[f32]) -> Arc<CudaBuffer> {
        d.alloc_f32_init(v, Some("test")).expect("upload")
    }

    /// Repacks raw blocks on the device and decodes them with the device decoder.
    fn device_rows(d: &CudaDevice, fmt: u32, raw: &[u8], rows: usize, cols: usize) -> (Vec<f32>, u32) {
        let s = d.default_stream();
        let raw_buf = up(d, raw);
        let (qs, sc) = if fmt == INK2_FMT_NVFP4 {
            (rows * cols / 2, rows * cols / 16)
        } else {
            (rows * cols, rows * cols / 32 * 2)
        };
        let qs = d.alloc_zeroed(qs + 64, None).unwrap();
        let sc = d.alloc_zeroed(sc + 64, None).unwrap();
        let bad = d.alloc_zeroed(64, None).unwrap();
        if fmt == INK2_FMT_NVFP4 {
            k::repack_nvfp4(s, raw_buf.dev_ptr(), qs.dev_ptr(), sc.dev_ptr(), (rows * cols / 64) as u64, bad.dev_ptr())
                .unwrap();
        } else {
            k::repack_q8_0(s, raw_buf.dev_ptr(), qs.dev_ptr(), sc.dev_ptr(), (rows * cols / 32) as u64).unwrap();
        }
        let m = Ink2Mat {
            qs: qs.dev_ptr(),
            scales: sc.dev_ptr(),
            fmt,
            n_rows: rows as u32,
            n_cols: cols as u32,
            ..Ink2Mat::default()
        };
        let out = d.alloc_zeroed(rows * cols * 4 + 64, None).unwrap();
        k::dequant_rows(s, &m, 0, rows as u32, out.dev_ptr()).unwrap();
        let got = out.read_f32(s, rows * cols).unwrap();
        let n_bad = bad.read_u32(s, 1).unwrap()[0];
        (got, n_bad)
    }

    /// NVFP4 layout v2 and the hardware E2M1 decode give ggml's values bit for bit. Same for the
    /// Q8_0 split.
    #[test]
    fn test_cuda_inkling2_weight_layouts_decode_like_ggml() {
        let d = dev();
        let (rows, cols) = (7usize, 256usize);
        let mut seed = 3u64;
        let src: Vec<f32> = (0..rows * cols).map(|i| lcg(&mut seed) * (1.0 + (i % 29) as f32)).collect();

        let raw = loopy_gguf::quantize_row_nvfp4(&src).unwrap();
        let mut want = vec![0.0f32; src.len()];
        loopy_gguf::dequantize_row_nvfp4(&raw, &mut want).unwrap();
        let (got, bad) = device_rows(&d, INK2_FMT_NVFP4, &raw, rows, cols);
        assert_eq!(bad, 0);
        for i in 0..got.len() {
            assert_eq!(got[i].to_bits(), want[i].to_bits(), "nvfp4 element {i}");
        }

        // Every scale byte ggml accepts, including the 0x7F zero and bit 7 set.
        let mut raw2 = raw.clone();
        for (b, blk) in raw2.chunks_mut(NVFP4_RAW_BLOCK_BYTES).enumerate() {
            for (s, slot) in blk.iter_mut().enumerate().take(4) {
                *slot = ((b * 4 + s) * 37 % 255) as u8;
            }
        }
        let mut want2 = vec![0.0f32; src.len()];
        loopy_gguf::dequantize_row_nvfp4(&raw2, &mut want2).unwrap();
        let (got2, bad2) = device_rows(&d, INK2_FMT_NVFP4, &raw2, rows, cols);
        assert_eq!(bad2, 0);
        for i in 0..got2.len() {
            assert_eq!(got2[i].to_bits(), want2[i].to_bits(), "nvfp4 (all scales) element {i}");
        }

        // A 0xFF scale is counted so the loader can reject the tensor.
        let mut raw3 = raw.clone();
        raw3[0] = 0xFF;
        raw3[NVFP4_RAW_BLOCK_BYTES + 2] = 0xFF;
        let (_, bad3) = device_rows(&d, INK2_FMT_NVFP4, &raw3, rows, cols);
        assert_eq!(bad3, 2);

        let raw_q8 = loopy_gguf::quantize_row_q8_0(&src).unwrap();
        let mut want_q8 = vec![0.0f32; src.len()];
        loopy_gguf::dequantize_row_q8_0(&raw_q8, &mut want_q8).unwrap();
        let (got_q8, _) = device_rows(&d, INK2_FMT_Q8_0, &raw_q8, rows, cols);
        for i in 0..got_q8.len() {
            assert_eq!(got_q8[i].to_bits(), want_q8[i].to_bits(), "q8_0 element {i}");
        }
    }

    fn gemv_out(d: &CudaDevice, w: Ink2Mat, x: &CudaBuffer, n_tok: u32) -> Vec<f32> {
        let s = d.default_stream();
        let out = d.alloc_zeroed(n_tok as usize * w.n_rows as usize * 4 + 64, None).unwrap();
        let mut a = Ink2GemvArgs {
            n_seg: 1,
            n_tok,
            x_stride: w.n_cols,
            post: INK2_POST_NONE,
            ..Ink2GemvArgs::default()
        };
        a.seg[0] = Ink2Seg {
            w,
            x: x.dev_ptr(),
            out: out.dev_ptr(),
            out_stride: w.n_rows,
            ..Ink2Seg::default()
        };
        k::gemv(s, &a).unwrap();
        out.read_f32(s, n_tok as usize * w.n_rows as usize).unwrap()
    }

    /// A matrix exact in BF16 gives the same bits stored as BF16 or as F32, for 1 and 5 tokens.
    #[test]
    fn test_cuda_inkling2_bf16_storage_matches_f32() {
        let d = dev();
        for (rows, cols) in [(128usize, 4608usize), (300, 64), (64, 2304)] {
            let mut seed = rows as u64;
            let w: Vec<f32> = (0..rows * cols)
                .map(|_| f32::from_bits(lcg(&mut seed).to_bits() & 0xFFFF_0000))
                .collect();
            let x: Vec<f32> = (0..5 * cols).map(|_| lcg(&mut seed)).collect();
            let xb = up_f32(&d, &x);
            let wf = up_f32(&d, &w);
            let bits = f32_to_bf16_bits(&w);
            let wb = up(&d, unsafe { std::slice::from_raw_parts(bits.as_ptr() as *const u8, bits.len() * 2) });
            for n_tok in [1u32, 5] {
                let mf = Ink2Mat { qs: wf.dev_ptr(), fmt: INK2_FMT_F32, n_rows: rows as u32, n_cols: cols as u32, ..Ink2Mat::default() };
                let mb = Ink2Mat { qs: wb.dev_ptr(), fmt: INK2_FMT_BF16, ..mf };
                let yf = gemv_out(&d, mf, &xb, n_tok);
                let yb = gemv_out(&d, mb, &xb, n_tok);
                assert_eq!(
                    yf.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    yb.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{rows}x{cols}, {n_tok} tokens"
                );
                // Token 0 of a window equals the single-token launch.
                if n_tok == 5 {
                    let y1 = gemv_out(&d, mf, &xb, 1);
                    for r in 0..rows {
                        assert_eq!(y1[r].to_bits(), yf[r].to_bits(), "row {r}: window token 0 vs single");
                    }
                }
            }
        }
    }

    #[test]
    fn test_cuda_q8_to_nvfp4_repack_matches_host() {
        let d = dev();
        let s = d.default_stream();
        let rows = 16usize;
        let cols = 128usize;
        let mut seed = 99u64;
        let src: Vec<f32> = (0..rows * cols).map(|i| lcg(&mut seed) * (0.5 + (i % 17) as f32)).collect();
        let raw_q8 = loopy_gguf::quantize_row_q8_0(&src).unwrap();
        let (host_qs, host_sc) = repack_q8_0_to_nvfp4_v2(&raw_q8).unwrap();

        let raw_buf = up(&d, &raw_q8);
        let qs_buf = d.alloc_zeroed(host_qs.len() + 64, None).unwrap();
        let sc_buf = d.alloc_zeroed(host_sc.len() + 64, None).unwrap();
        k::q8_to_nvfp4(s, raw_buf.dev_ptr(), qs_buf.dev_ptr(), sc_buf.dev_ptr(), (rows * cols / 32) as u64)
            .unwrap();

        let gpu_m = Ink2Mat {
            qs: qs_buf.dev_ptr(),
            scales: sc_buf.dev_ptr(),
            fmt: INK2_FMT_NVFP4,
            n_rows: rows as u32,
            n_cols: cols as u32,
            ..Ink2Mat::default()
        };
        let gpu_out = d.alloc_zeroed(rows * cols * 4 + 64, None).unwrap();
        k::dequant_rows(s, &gpu_m, 0, rows as u32, gpu_out.dev_ptr()).unwrap();
        let got_gpu = gpu_out.read_f32(s, rows * cols).unwrap();

        let host_qs_buf = up(&d, &host_qs);
        let host_sc_buf = up(&d, &host_sc);
        let host_m = Ink2Mat {
            qs: host_qs_buf.dev_ptr(),
            scales: host_sc_buf.dev_ptr(),
            fmt: INK2_FMT_NVFP4,
            n_rows: rows as u32,
            n_cols: cols as u32,
            ..Ink2Mat::default()
        };
        let host_out = d.alloc_zeroed(rows * cols * 4 + 64, None).unwrap();
        k::dequant_rows(s, &host_m, 0, rows as u32, host_out.dev_ptr()).unwrap();
        let got_host = host_out.read_f32(s, rows * cols).unwrap();

        let mut max_diff = 0.0f32;
        for (a, b) in got_gpu.iter().zip(got_host.iter()) {
            max_diff = max_diff.max((a - b).abs());
        }
        assert!(max_diff < 1e-4, "gpu vs host q8->nvfp4 dequant max_diff {max_diff}");
    }

    /// Greedy LM head: rows whose soft-capped logits tie must resolve to the lowest id, also
    /// when a later row has the larger raw logit. Fused (last CTA) and two-stage argmax agree.
    #[test]
    fn test_cuda_inkling2_lm_head_tie_rule() {
        let d = dev();
        let s = d.default_stream();
        let (rows, cols) = (8192usize, 64usize);
        let mut w = vec![0.0f32; rows * cols];
        let mut seed = 11u64;
        for r in 0..rows {
            w[r * cols] = lcg(&mut seed) * 4.0;
        }
        // Capped at 30, these all give 30.0 exactly. Row 900 must win over 5000 and 7777.
        for (r, v) in [(900usize, 1000.0f32), (5000, 4000.0), (7777, 900.0)] {
            w[r * cols] = v;
        }
        let mut x = vec![0.0f32; cols];
        x[0] = 1.0;
        let wb = up_f32(&d, &w);
        let xb = up_f32(&d, &x);
        let part_stride = rows / 8 + 8;
        let pv = d.alloc_zeroed(part_stride * 4 + 64, None).unwrap();
        let pi = d.alloc_zeroed(part_stride * 4 + 64, None).unwrap();
        let counter = d.alloc_zeroed(64, None).unwrap();
        let step = d.alloc_zeroed(std::mem::size_of::<Ink2Step>() + 64, None).unwrap();
        let mut a = Ink2GemvArgs {
            n_seg: 1,
            n_tok: 1,
            x_stride: cols as u32,
            post: INK2_POST_ARGMAX,
            part_val: pv.dev_ptr(),
            part_idx: pi.dev_ptr(),
            part_stride: part_stride as u32,
            softcap: 30.0,
            st: step.dev_ptr(),
            counter: counter.dev_ptr(),
            ..Ink2GemvArgs::default()
        };
        a.seg[0] = Ink2Seg {
            w: Ink2Mat { qs: wb.dev_ptr(), fmt: INK2_FMT_F32, n_rows: rows as u32, n_cols: cols as u32, ..Ink2Mat::default() },
            x: xb.dev_ptr(),
            out_stride: rows as u32,
            ..Ink2Seg::default()
        };
        let n_part = k::gemv(s, &a).unwrap();
        let st = step.read_pod::<Ink2Step>(s).unwrap();
        assert_eq!(st.out_tok[0], 900, "fused argmax");
        assert_eq!(st.out_val[0], 30.0);
        assert_eq!(counter.read_u32(s, 1).unwrap()[0], 0, "last CTA resets the counter");

        a.counter = 0;
        let n_part2 = k::gemv(s, &a).unwrap();
        assert_eq!(n_part, n_part2);
        let am = k::Ink2ArgmaxArgs {
            st: step.dev_ptr(),
            part_val: pv.dev_ptr(),
            part_idx: pi.dev_ptr(),
            n_tok: 1,
            n_part: n_part2,
            part_stride: part_stride as u32,
            advance: 0,
        };
        k::argmax_stage2(s, &am).unwrap();
        let st = step.read_pod::<Ink2Step>(s).unwrap();
        assert_eq!(st.out_tok[0], 900, "two-stage argmax");
    }
}

/// Full-attention slots grow on demand. Tokens must not change across a growth.
#[test]
fn test_cuda_inkling2_kv_growth_keeps_tokens() {
    let spec = MiniInkling2Spec::default();
    let vocab = spec.vocab_size_unpadded;
    let prompt = test_tokens(40, 7, vocab);
    let n_gen = 120;

    let (_gguf, mut big) = synthetic(&spec);
    let want = big
        .generate_with_callback(&prompt, &greedy_cfg(n_gen, SpecMode::Off), |_| true)
        .expect("generate");

    let gguf = Arc::new(GgufFile::from_bytes(build_mini_inkling2_gguf(&spec)).expect("gguf"));
    let device = Device::system_default().expect("cuda device");
    let weights = Arc::new(Inkling2Weights::load_from_gguf_file(device, gguf).expect("weights"));
    let small_cfg = EngineConfig {
        initial_full_kv_capacity: 32,
        ..EngineConfig::default()
    };
    let mut small = CudaInkling2Engine::new(weights, small_cfg).expect("engine");
    let got = small
        .generate_with_callback(&prompt, &greedy_cfg(n_gen, SpecMode::Off), |_| true)
        .expect("generate with growth");
    assert_eq!(want.token_ids, got.token_ids);

    // Loading Q8_0 matrices repacked to NVFP4 converts eligible weights and decodes cleanly.
    let dev2 = Device::system_default().expect("cuda device");
    let gguf2 = Arc::new(GgufFile::from_bytes(build_mini_inkling2_gguf(&spec)).expect("gguf"));
    let w_rep = Arc::new(
        Inkling2Weights::load_from_gguf_file_with_repack(dev2, gguf2, Inkling2RepackMode::All)
            .expect("weights repack"),
    );
    assert_eq!(w_rep.layers[0].wq.fmt, loopy_cuda::inkling2::INK2_FMT_NVFP4);
    assert_eq!(w_rep.output.fmt, loopy_cuda::inkling2::INK2_FMT_NVFP4);
    assert!(w_rep.active_bytes_per_token() < big.weights().active_bytes_per_token());
    let mut rep_engine = CudaInkling2Engine::new(w_rep, EngineConfig::default()).expect("repack engine");
    let rep_out = rep_engine
        .generate_with_callback(&prompt, &greedy_cfg(16, SpecMode::Off), |_| true)
        .expect("repack generate");
    assert_eq!(rep_out.token_ids.len(), 16);
}

#[test]
fn test_inkling2_mega_parity() {
    for spec in [MiniInkling2Spec::default(), MiniInkling2Spec::no_loop()] {
        let (_gguf, mut engine) = synthetic(&spec);
        let vocab = spec.vocab_size_unpadded;
        let prompt = test_tokens(20, 12, vocab);
        let steps = test_tokens(8, 13, vocab);

        engine.set_mega_enabled(false);
        engine.set_graph_enabled(true);
        let ref_gen = engine
            .generate_with_callback(&prompt, &greedy_cfg(24, SpecMode::Off), |_| true)
            .expect("ref generate");
        engine.prefill(&prompt, SamplingMode::Greedy).expect("prefill ref");
        let mut ref_step_toks = Vec::new();
        for &tok in &steps {
            ref_step_toks.push(engine.forward_window(&[tok], SamplingMode::Greedy).expect("ref step").token_ids[0]);
        }

        engine.set_mega_enabled(true);
        assert!(engine.mega_enabled(), "mega should activate on synthetic config");
        for graph in [false, true] {
            engine.set_graph_enabled(graph);
            let got_gen = engine
                .generate_with_callback(&prompt, &greedy_cfg(24, SpecMode::Off), |_| true)
                .expect("mega generate");
            assert_eq!(
                got_gen.token_ids, ref_gen.token_ids,
                "mega parity failed (looped={}, graph={graph})",
                spec.looped
            );
            engine.prefill(&prompt, SamplingMode::Greedy).expect("prefill mega");
            let mut got_step_toks = Vec::new();
            for &tok in &steps {
                got_step_toks.push(engine.forward_window(&[tok], SamplingMode::Greedy).expect("mega step").token_ids[0]);
            }
            assert_eq!(
                got_step_toks, ref_step_toks,
                "mega forward_window parity failed (looped={}, graph={graph})",
                spec.looped
            );
        }
    }
}

/// Real model smoke test. Checks the window and graph invariants on real weights and prints
/// decode and prefill speed. Set `LOOPY_INKLING2_REAL_CPU=1` to also compare the first decode
/// step with the CPU reference (slow: the reference reads about 4 GB of weights per token).
#[test]
#[ignore]
fn test_real_inkling2_mini_cuda() {
    let Ok(path) = std::env::var("LOOPY_INKLING2_GGUF") else {
        eprintln!("LOOPY_INKLING2_GGUF is not set, skipping");
        return;
    };
    ref_kv_f16();
    let gguf = Arc::new(GgufFile::open(&path).expect("open gguf"));
    let device = Device::system_default().expect("cuda device");
    let weights = Arc::new(Inkling2Weights::load_from_gguf_file(device, Arc::clone(&gguf)).expect("load weights"));
    eprintln!(
        "loaded {} ({:.2} GiB on device, {:.2} GB read per token)",
        path,
        weights.vram_bytes() as f64 / (1u64 << 30) as f64,
        weights.active_bytes_per_token() as f64 / 1e9
    );
    let mut engine = CudaInkling2Engine::new(Arc::clone(&weights), EngineConfig::default()).expect("engine");
    let vocab = weights.config().vocab_size_unpadded;
    let prompt = test_tokens(48, 8, vocab);

    // Window against single steps on real weights.
    for t in [2usize, 5, 8, 16] {
        let window = test_tokens(t, 9 + t, vocab);
        engine.prefill(&prompt, SamplingMode::Greedy).expect("prefill");
        let mut ref_tokens = Vec::new();
        let mut ref_hidden = Vec::new();
        for &tok in &window {
            let out = engine.forward_window(&[tok], SamplingMode::Greedy).expect("step");
            ref_tokens.push(out.token_ids[0]);
            ref_hidden.push(bits(&engine.read_final_hidden(0).expect("hidden")));
        }
        engine.prefill(&prompt, SamplingMode::Greedy).expect("prefill");
        let out = engine.forward_window(&window, SamplingMode::Greedy).expect("window");
        assert_eq!(out.token_ids, ref_tokens, "T={t}: window tokens");
        for (i, want_h) in ref_hidden.iter().enumerate().take(t) {
            let h = bits(&engine.read_final_hidden(i).expect("hidden"));
            assert_eq!(h, *want_h, "T={t}: final hidden of window token {i}");
        }
    }

    // Graph on against graph off, and decode speed.
    let n_gen = 128;
    engine.set_graph_enabled(true);
    let fast = engine
        .generate_with_callback(&prompt, &greedy_cfg(n_gen, SpecMode::Off), |_| true)
        .expect("generate");
    eprintln!(
        "graph decode: {:.1} tok/s ({:.0} GB/s), prefill {:.1} tok/s",
        fast.decode_tok_s, fast.decode_eff_gb_s, fast.prefill_tok_s
    );
    engine.set_graph_enabled(false);
    let direct = engine
        .generate_with_callback(&prompt, &greedy_cfg(n_gen, SpecMode::Off), |_| true)
        .expect("generate direct");
    eprintln!("direct decode: {:.1} tok/s", direct.decode_tok_s);
    assert_eq!(fast.token_ids, direct.token_ids, "graph on vs off");

    // Where the time goes, one synced launch at a time.
    engine.set_profile(true);
    engine.reset_profile();
    engine
        .generate_with_callback(&prompt, &greedy_cfg(16, SpecMode::Off), |_| true)
        .expect("profiled generate");
    eprintln!("{}", engine.profile_table());
    engine.set_profile(false);

    if std::env::var("LOOPY_INKLING2_REAL_CPU").is_ok_and(|v| v == "1") {
        let cpu = CpuInkling2Model::from_gguf(Arc::clone(&gguf)).expect("cpu model");
        let short = &prompt[..4];
        let mut state = cpu.new_state();
        let mut last = None;
        for (pos, &tok) in short.iter().enumerate() {
            state.taps = Some(Vec::new());
            last = Some(cpu.forward_token(tok, pos, &mut state).expect("cpu forward"));
        }
        let cpu_out = last.unwrap();
        let taps = state.taps.take().unwrap();
        engine.reset().expect("reset");
        for &tok in &short[..3] {
            engine.forward_window(&[tok], SamplingMode::Greedy).expect("step");
        }
        let out = engine.forward_window(&[short[3]], SamplingMode::Logits).expect("step");
        let layers = engine.read_layer_outputs(0).expect("layer outputs");
        for (v, gpu_x) in layers.iter().enumerate() {
            eprintln!("visit {v:2}: layer output max_abs_diff {:.3e}", max_abs_diff(&taps[2 * v + 1], gpu_x));
        }
        let dl = max_abs_diff(&cpu_out.logits, out.logits.as_ref().unwrap());
        eprintln!("logits max_abs_diff {dl:.3e}");
        assert_eq!(greedy_argmax(&cpu_out.logits), out.token_ids[0], "greedy token vs CPU reference");
    }
}

/// Diagnostic: measures hidden-state convergence across loop passes (0->2 and 1->2) on the
/// real model when `LOOPY_INKLING2_GGUF` is set.
#[test]
#[ignore]
fn test_real_inkling2_loop_exit_agreement() {
    let Ok(path) = std::env::var("LOOPY_INKLING2_GGUF") else {
        eprintln!("LOOPY_INKLING2_GGUF is not set, skipping");
        return;
    };
    ref_kv_f16();
    let gguf = Arc::new(GgufFile::open(&path).expect("open gguf"));
    let device = Device::system_default().expect("cuda device");
    let weights = Arc::new(Inkling2Weights::load_from_gguf_file(device, gguf).expect("load weights"));
    let cfg = weights.config().clone();
    assert!(cfg.has_loop(), "model has no loop");
    let sched = cfg.visit_schedule();
    let pass_exits: Vec<usize> = (0..cfg.loop_count)
        .filter_map(|p| {
            sched
                .iter()
                .rposition(|v| v.pass == p && v.phys >= cfg.loop_start && v.phys < cfg.loop_end)
        })
        .collect();
    assert_eq!(pass_exits.len(), cfg.loop_count, "missing pass exits in schedule");

    let mut engine = CudaInkling2Engine::new(weights, EngineConfig::default()).expect("engine");
    let prompt = test_tokens(16, 42, cfg.vocab_size_unpadded);
    let mut cos02_sum = 0.0f64;
    let mut cos12_sum = 0.0f64;
    let mut rel02_sum = 0.0f64;
    let mut rel12_sum = 0.0f64;
    for &tok in &prompt {
        let _ = engine.forward_window(&[tok], SamplingMode::Greedy).expect("step");
        let layers = engine.read_layer_outputs(0).expect("layer outputs");
        let h0 = &layers[pass_exits[0]];
        let h1 = &layers[pass_exits[1]];
        let h2 = &layers[pass_exits[cfg.loop_count - 1]];
        let stats = |a: &[f32], b: &[f32]| -> (f64, f64) {
            let (mut ab, mut aa, mut bb, mut diff2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b.iter()) {
                let (xf, yf) = (x as f64, y as f64);
                ab += xf * yf;
                aa += xf * xf;
                bb += yf * yf;
                let d = xf - yf;
                diff2 += d * d;
            }
            let cos = ab / (aa.sqrt() * bb.sqrt()).max(1e-12);
            let rel = diff2.sqrt() / bb.sqrt().max(1e-12);
            (cos, rel)
        };
        let (c02, r02) = stats(h0, h2);
        let (c12, r12) = stats(h1, h2);
        cos02_sum += c02;
        cos12_sum += c12;
        rel02_sum += r02;
        rel12_sum += r12;
    }
    let n = prompt.len() as f64;
    eprintln!(
        "loop exit agreement over {} tokens (exits {:?}): pass 0->last cos={:.5} rel_l2={:.4}, pass 1->last cos={:.5} rel_l2={:.4}",
        prompt.len(),
        pass_exits,
        cos02_sum / n,
        rel02_sum / n,
        cos12_sum / n,
        rel12_sum / n
    );
}
