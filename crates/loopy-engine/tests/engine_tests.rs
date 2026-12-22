#![cfg(target_os = "macos")]

use std::sync::Arc;

use loopy_core::{
    greedy_argmax, CpuGemma4Assistant, CpuGemma4Model, CpuKvCache, SamplingParams,
};
use loopy_engine::{
    generate_with_callback, AssistantWeights, BatchEngineConfig, BatchGemma4Engine, EngineConfig,
    Gemma4Assistant, Gemma4Engine, GenerateConfig, KvCache, LoadOptions, ModelWeights,
    SamplingMode, SpecMode, DEFAULT_MTP_DRAFT_CONF, DEFAULT_MTP_K_MAX, DEFAULT_SWA_SLACK,
};
use loopy_gguf::{
    build_mini_gemma4_assistant_gguf, build_mini_gemma4_moe_gguf, GgufArray, GgufBuilder,
    GgufFile, GgmlType, MiniGemma4AssistantSpec, MiniGemma4MoeSpec,
};
use loopy_metal::{MetalDevice, QuantType};

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn cpu_greedy_run(
    model: &CpuGemma4Model,
    prompt: &[u32],
    max_tokens: usize,
) -> (Vec<f32>, Vec<f32>, Vec<u32>) {
    let mut cpu_kv = CpuKvCache::new(model.config());
    let outs = model.forward_tokens(prompt, 0, &mut cpu_kv).unwrap();
    let last = outs.last().unwrap();
    let prompt_logits = last.logits.clone();
    let prompt_h_nextn = last.h_nextn.clone();

    let mut generated = Vec::with_capacity(max_tokens);
    let mut cur_tok = greedy_argmax(&last.logits);
    generated.push(cur_tok);
    let mut pos = prompt.len();

    while generated.len() < max_tokens {
        let out = model.forward_token(cur_tok, pos, &mut cpu_kv).unwrap();
        cur_tok = greedy_argmax(&out.logits);
        generated.push(cur_tok);
        pos += 1;
    }
    (prompt_logits, prompt_h_nextn, generated)
}

#[test]
fn test_kv_cache_swa_ring_bound_growth_and_shared_resolution() {
    let dev = MetalDevice::system_default().expect("Metal device required");
    let mut b = GgufBuilder::new()
        .kv_str("general.architecture", "gemma4")
        .kv_u32("gemma4.block_count", 4)
        .kv_u32("gemma4.context_length", 131_072)
        .kv_u32("gemma4.embedding_length", 128)
        .kv_u32("gemma4.feed_forward_length", 256)
        .kv_u32("gemma4.attention.head_count", 4)
        .kv_u32("gemma4.attention.head_count_kv", 2)
        .kv_u32("gemma4.attention.key_length", 32)
        .kv_u32("gemma4.attention.value_length", 32)
        .kv_u32("gemma4.attention.key_length_swa", 32)
        .kv_u32("gemma4.attention.value_length_swa", 32)
        .kv_u32("gemma4.attention.sliding_window", 1024)
        .kv_u32("gemma4.attention.shared_kv_layers", 2)
        .kv_array(
            "gemma4.attention.sliding_window_pattern",
            GgufArray::Bool(vec![true, false, true, false]),
        );
    b.add_f32_tensor("token_embd.weight", &[128, 32], &vec![0.0; 128 * 32]);
    let gguf = GgufFile::from_bytes(b.build()).unwrap();
    let cfg = loopy_core::GemmaConfig::from_gguf(&gguf).unwrap();

    let mut kv = KvCache::new(dev, &cfg, 256, DEFAULT_SWA_SLACK).unwrap();
    assert_eq!(kv.swa_capacity(), 1024 + DEFAULT_SWA_SLACK);
    assert_eq!(kv.full_capacity(), 256);
    assert!(kv.has_own_kv(0));
    assert!(kv.has_own_kv(1));
    assert!(!kv.has_own_kv(2));
    assert!(!kv.has_own_kv(3));
    assert_eq!(kv.resolve_layer(2), 0);
    assert_eq!(kv.resolve_layer(3), 1);

    let swa_bytes_before = kv.swa_allocated_bytes();
    let full_bytes_before = kv.full_allocated_bytes();
    // Even though context_length = 131072, SWA allocates only 1024 + slack slots!
    assert_eq!(
        swa_bytes_before,
        (1024 + DEFAULT_SWA_SLACK) * 2 * 32 * 2 * 2
    );

    kv.set_len(200);
    kv.ensure_capacity(600).unwrap();
    assert_eq!(kv.swa_allocated_bytes(), swa_bytes_before);
    assert!(kv.full_capacity() >= 600);
    assert!(kv.full_allocated_bytes() > full_bytes_before);

    kv.truncate_to(120);
    assert_eq!(kv.len(), 120);
}

#[test]
fn test_e2e_synthetic_moe_cpu_ref_and_all_spec_modes() {
    let dev = MetalDevice::system_default().expect("Metal device required");
    let moe_spec = MiniGemma4MoeSpec::default();
    let moe_bytes = build_mini_gemma4_moe_gguf(&moe_spec);
    let asst_spec = MiniGemma4AssistantSpec::for_main(&moe_spec);
    let asst_bytes = build_mini_gemma4_assistant_gguf(&asst_spec);

    // Write temp files so GgufFile::open exercises zero-copy page-aligned mmap + MTLResidencySet.
    let tmp_dir = std::env::temp_dir().join("loopy_engine_test_mmap");
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let main_path = tmp_dir.join("mini_moe.gguf");
    let asst_path = tmp_dir.join("mini_asst.gguf");
    std::fs::write(&main_path, &moe_bytes).unwrap();
    std::fs::write(&asst_path, &asst_bytes).unwrap();

    let moe_gguf = Arc::new(GgufFile::open(&main_path).unwrap());
    let asst_gguf = Arc::new(GgufFile::open(&asst_path).unwrap());

    let cpu_model = CpuGemma4Model::from_gguf(Arc::clone(&moe_gguf)).unwrap();
    let cpu_asst = CpuGemma4Assistant::from_gguf(Arc::clone(&asst_gguf)).unwrap();

    let main_weights = ModelWeights::from_gguf(dev.clone(), Arc::clone(&moe_gguf)).unwrap();
    assert!(main_weights.is_zero_copy_mmap());
    if main_weights.residency_set().raw().is_some() {
        assert!(main_weights.pinned_bytes() > 0);
    }

    let asst_weights = AssistantWeights::from_gguf(dev.clone(), Arc::clone(&asst_gguf)).unwrap();
    assert!(asst_weights.is_zero_copy_mmap());

    let mut engine = Gemma4Engine::from_weights(
        main_weights,
        EngineConfig {
            profile: false,
            ..EngineConfig::default()
        },
    )
    .unwrap();
    let mut assistant = Gemma4Assistant::from_weights(
        asst_weights,
        engine.model_config(),
        Arc::clone(engine.pipeline_cache()),
        false,
    )
    .unwrap();

    // Prompt with > 8 tokens (20 tokens) and repeated n-gram so both prefill.metal and Suffix are exercised.
    let prompt = vec![
        2u32, 105, 120, 121, 122, 123, 124, 125, 126, 120, 121, 122, 123, 124, 125, 126, 106,
        107, 105, 120,
    ];
    let gen_len = 24usize;
    let (cpu_logits, cpu_hn, cpu_tokens) = cpu_greedy_run(&cpu_model, &prompt, gen_len);

    // 1. Single-token decode step-by-step via forward_window
    engine.reset();
    for (pos, &tok) in prompt.iter().enumerate() {
        let mode = if pos + 1 == prompt.len() {
            SamplingMode::Logits
        } else {
            SamplingMode::Greedy
        };
        let out = engine.forward_window(&[tok], pos, mode).unwrap();
        if pos + 1 == prompt.len() {
            let gpu_logits = out.logits.as_ref().unwrap();
            let err = max_abs_diff(gpu_logits, &cpu_logits);
            assert!(err < 1.5e-2, "single-token logits max_abs_err={err}");
            assert_eq!(out.token_ids[0], cpu_tokens[0]);
        }
    }
    let gpu_hn = engine.read_h_nextn();
    assert!(max_abs_diff(&gpu_hn, &cpu_hn) < 1e-2);

    // Verify assistant single-step logits parity against CpuGemma4Assistant
    let mut cpu_kv_for_asst = CpuKvCache::new(cpu_model.config());
    let cpu_outs = cpu_model
        .forward_tokens(&prompt, 0, &mut cpu_kv_for_asst)
        .unwrap();
    let cpu_last = cpu_outs.last().unwrap();
    let cpu_emb = cpu_model.embedding_vector(cpu_tokens[0]).unwrap();
    let cpu_asst_out = cpu_asst
        .forward_step(
            &cpu_emb,
            prompt.len(),
            &cpu_last.h_nextn,
            &cpu_kv_for_asst,
            cpu_model.config().last_swa_layer().unwrap(),
            cpu_model.config().last_full_layer().unwrap(),
        )
        .unwrap();
    let h_view = engine.h_nextn_view();
    let gpu_asst_out = assistant
        .forward_step_logits(
            engine.weights(),
            engine.kv_cache(),
            &h_view,
            cpu_tokens[0],
            prompt.len(),
        )
        .unwrap();
    let asst_logits_err = max_abs_diff(&gpu_asst_out.logits, &cpu_asst_out.logits);
    let asst_hn_err = max_abs_diff(&gpu_asst_out.h_next, &cpu_asst_out.h_next);
    assert!(asst_logits_err < 1.5e-2, "assistant logits err={asst_logits_err}");
    assert!(asst_hn_err < 1.5e-2, "assistant h_next err={asst_hn_err}");
    assert_eq!(
        greedy_argmax(&gpu_asst_out.logits),
        greedy_argmax(&cpu_asst_out.logits)
    );

    // Continue single-token generation for all gen_len tokens
    let mut single_toks = vec![cpu_tokens[0]];
    let mut cur_tok = cpu_tokens[0];
    let mut pos = prompt.len();
    while single_toks.len() < gen_len {
        let out = engine
            .forward_window(&[cur_tok], pos, SamplingMode::Greedy)
            .unwrap();
        cur_tok = out.token_ids[0];
        single_toks.push(cur_tok);
        pos += 1;
    }
    assert_eq!(
        single_toks, cpu_tokens,
        "Single-token Metal decode must match CPU FP32 reference 100%"
    );

    // 2. Chunked batched prefill (chunk_size = 9 -> triggers prefill.metal + moe_prefill + FlashAttention)
    engine.reset();
    let pre = engine.prefill(&prompt, 9, SamplingMode::Logits).unwrap();
    let pre_err = max_abs_diff(pre.logits.as_ref().unwrap(), &cpu_logits);
    assert!(pre_err < 2e-2, "chunked prefill logits err={pre_err}");
    assert_eq!(pre.next_token_id, cpu_tokens[0]);
    assert!(max_abs_diff(&engine.read_h_nextn(), &cpu_hn) < 1e-2);

    // 3. SpecMode::Off
    let off_out = generate_with_callback(
        &mut engine,
        None,
        &prompt,
        GenerateConfig {
            max_tokens: gen_len,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Off,
            chunk_size: 12,
            ..Default::default()
        },
        |_| {},
    )
    .unwrap();
    assert_eq!(off_out.token_ids, cpu_tokens, "SpecMode::Off mismatch");

    // 4. SpecMode::Suffix
    let suffix_out = generate_with_callback(
        &mut engine,
        None,
        &prompt,
        GenerateConfig {
            max_tokens: gen_len,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Suffix,
            chunk_size: 12,
            ..Default::default()
        },
        |_| {},
    )
    .unwrap();
    assert_eq!(suffix_out.token_ids, cpu_tokens, "SpecMode::Suffix mismatch");

    // 5. SpecMode::Mtp { draft_len: 3 }
    let mtp_out = generate_with_callback(
        &mut engine,
        Some(&mut assistant),
        &prompt,
        GenerateConfig {
            max_tokens: gen_len,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Mtp { draft_len: 3 },
            draft_conf: 0.0,
            chunk_size: 12,
            ..Default::default()
        },
        |_| {},
    )
    .unwrap();
    assert_eq!(mtp_out.token_ids, cpu_tokens, "SpecMode::Mtp mismatch");
    assert!(mtp_out.spec_stats.drafted > 0);
    assert!(mtp_out.spec_stats.mtp_steps > 0);

    // 6. SpecMode::Auto
    let auto_out = generate_with_callback(
        &mut engine,
        Some(&mut assistant),
        &prompt,
        GenerateConfig {
            max_tokens: gen_len,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Auto,
            chunk_size: 12,
            ..Default::default()
        },
        |_| {},
    )
    .unwrap();
    assert_eq!(auto_out.token_ids, cpu_tokens, "SpecMode::Auto mismatch");

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_split_moe_q4k_and_dense_variants_and_swa_wrap_and_profiler() {
    let dev = MetalDevice::system_default().expect("Metal device required");

    // A. Split ffn_gate_exps + ffn_up_exps + Q4_K + small sliding_window=12 to test ring wraparound
    {
        let spec = MiniGemma4MoeSpec {
            sliding_window: 12,
            weight_type: GgmlType::Q4_0,
            ..MiniGemma4MoeSpec::default()
        };
        let fused_gguf = GgufFile::from_bytes(build_mini_gemma4_moe_gguf(&spec)).unwrap();

        // Rebuild with split Q4_K ffn_gate_exps / ffn_up_exps (ne0=256) and mixed Q4_K / Q4_0 weights
        let d = spec.hidden_size;
        let moe_ff = spec.expert_feed_forward_length;
        let n_exp = spec.n_experts;
        let mut b = GgufBuilder::new()
            .kv_str("general.architecture", "gemma4")
            .kv_u32("gemma4.block_count", spec.is_swa.len() as u32)
            .kv_u32("gemma4.context_length", spec.context_length as u32)
            .kv_u32("gemma4.embedding_length", d as u32)
            .kv_u32("gemma4.feed_forward_length", spec.feed_forward_length as u32)
            .kv_u32("gemma4.expert_feed_forward_length", moe_ff as u32)
            .kv_u32("gemma4.expert_count", n_exp as u32)
            .kv_u32("gemma4.expert_used_count", spec.n_experts_used as u32)
            .kv_u32("gemma4.attention.head_count", spec.n_heads as u32)
            .kv_array(
                "gemma4.attention.head_count_kv",
                GgufArray::I32(vec![spec.n_kv_swa as i32, spec.n_kv_full as i32]),
            )
            .kv_u32("gemma4.attention.key_length", spec.head_dim_full as u32)
            .kv_u32("gemma4.attention.value_length", spec.head_dim_full as u32)
            .kv_u32("gemma4.attention.key_length_swa", spec.head_dim_swa as u32)
            .kv_u32("gemma4.attention.value_length_swa", spec.head_dim_swa as u32)
            .kv_u32("gemma4.rope.dimension_count", spec.head_dim_full as u32)
            .kv_u32("gemma4.rope.dimension_count_swa", spec.head_dim_swa as u32)
            .kv_f32("gemma4.rope.freq_base", 1_000_000.0)
            .kv_f32("gemma4.rope.freq_base_swa", 10_000.0)
            .kv_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6)
            .kv_f32("gemma4.final_logit_softcapping", 30.0)
            .kv_u32("gemma4.attention.sliding_window", spec.sliding_window as u32)
            .kv_array(
                "gemma4.attention.sliding_window_pattern",
                GgufArray::Bool(spec.is_swa.clone()),
            );

        for t in fused_gguf.tensors() {
            if let Some(layer_str) = t.name.strip_prefix("blk.").and_then(|s| s.strip_suffix(".ffn_gate_up_exps.weight")) {
                let all_f32 = fused_gguf.dequantize_tensor(&t.name).unwrap();
                let mut gate_f32 = Vec::with_capacity(n_exp * moe_ff * d);
                let mut up_f32 = Vec::with_capacity(n_exp * moe_ff * d);
                for e in 0..n_exp {
                    let base = e * 2 * moe_ff * d;
                    gate_f32.extend_from_slice(&all_f32[base..base + moe_ff * d]);
                    up_f32.extend_from_slice(&all_f32[base + moe_ff * d..base + 2 * moe_ff * d]);
                }
                b.add_quantized_tensor(
                    format!("blk.{layer_str}.ffn_gate_exps.weight"),
                    &[d as u64, moe_ff as u64, n_exp as u64],
                    GgmlType::Q4_K,
                    &gate_f32,
                );
                b.add_quantized_tensor(
                    format!("blk.{layer_str}.ffn_up_exps.weight"),
                    &[d as u64, moe_ff as u64, n_exp as u64],
                    GgmlType::Q4_K,
                    &up_f32,
                );
            } else if t.ggml_type == GgmlType::F32 {
                let vals = fused_gguf.dequantize_tensor(&t.name).unwrap();
                b.add_f32_tensor(&t.name, t.dims_slice(), &vals);
            } else {
                let vals = fused_gguf.dequantize_tensor(&t.name).unwrap();
                let target_ty = if t.dims[0] % 256 == 0 && t.name != "token_embd.weight" {
                    GgmlType::Q4_K
                } else {
                    t.ggml_type
                };
                b.add_quantized_tensor(&t.name, t.dims_slice(), target_ty, &vals);
            }
        }
        let split_gguf = Arc::new(GgufFile::from_bytes(b.build()).unwrap());
        let cpu_model = CpuGemma4Model::from_gguf(Arc::clone(&split_gguf)).unwrap();
        let weights = ModelWeights::from_gguf(dev.clone(), Arc::clone(&split_gguf)).unwrap();
        let mut engine = Gemma4Engine::from_weights(
            weights,
            EngineConfig {
                profile: true,
                swa_slack: 32,
                max_batch_tokens: 32,
                ..EngineConfig::default()
            },
        )
        .unwrap();

        // Prompt of 18 tokens (> sliding_window=12) + 12 generated tokens -> crosses SWA wrap twice!
        let prompt: Vec<u32> = (0..18).map(|i| 120 + (i % 7)).collect();
        let (_, _, cpu_tokens) = cpu_greedy_run(&cpu_model, &prompt, 12);

        let gpu_out = generate_with_callback(
            &mut engine,
            None,
            &prompt,
            GenerateConfig {
                max_tokens: 12,
                sampling: SamplingParams::greedy(),
                spec_mode: SpecMode::Off,
                chunk_size: 10,
                ..Default::default()
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(gpu_out.token_ids, cpu_tokens, "split Q4_K MoE + SWA wrap mismatch");

        let prof = engine.profile();
        assert!(prof.total_gpu_ms > 0.0);
        assert!(prof.stages.contains_key("QKV"));
        assert!(prof.stages.contains_key("Attention"));
        assert!(prof.stages.contains_key("O-proj"));
        assert!(prof.stages.contains_key("Shared MLP"));
        assert!(prof.stages.contains_key("Router+Plan"));
        assert!(prof.stages.contains_key("MoE GateUp"));
        assert!(prof.stages.contains_key("MoE Down"));
        assert!(prof.stages.contains_key("LM Head"));
        let table = prof.format_table();
        assert!(table.contains("LM Head"));

        // Prefix cache test:
        // 1) Long LCP inside swa_slack (kv_len=30, swa_capacity=44 -> hasn't wrapped yet, then grow > 44)
        let mut extended_prompt = prompt.clone();
        extended_prompt.extend_from_slice(&[121, 122]);
        let (cpu_ext_logits, _, cpu_ext_toks) = cpu_greedy_run(&cpu_model, &extended_prompt, 4);

        let (pre_cached, reused) = engine
            .prefill_with_prefix_cache(&extended_prompt, 10, SamplingMode::Logits)
            .unwrap();
        assert!(reused >= prompt.len());
        assert_eq!(pre_cached.next_token_id, cpu_ext_toks[0]);
        assert!(max_abs_diff(pre_cached.logits.as_ref().unwrap(), &cpu_ext_logits) < 2e-2);

        // 2) Advance past swa_capacity (44 tokens) and test both short LCP (must invalidate to 0)
        //    and recent LCP within swa_slack (reuses safely).
        let long_prompt: Vec<u32> = (0..52).map(|i| 120 + (i % 9)).collect();
        let _ = engine
            .prefill_with_prefix_cache(&long_prompt, 16, SamplingMode::Greedy)
            .unwrap();
        assert!(engine.kv_len() > engine.kv_cache().swa_capacity());

        // Short shared prefix (only 5 tokens, < kv_len - swa_slack = 52 - 32 = 20): must reset to 0!
        let mut short_overlap: Vec<u32> = long_prompt[..5].to_vec();
        short_overlap.extend((0..15).map(|i| 130 + (i % 5)));
        let (cpu_short_logits, _, cpu_short_toks) = cpu_greedy_run(&cpu_model, &short_overlap, 4);
        let (gpu_short_pre, reused_short) = engine
            .prefill_with_prefix_cache(&short_overlap, 16, SamplingMode::Logits)
            .unwrap();
        assert_eq!(reused_short, 0, "short LCP across wrapped SWA ring must invalidate to 0");
        assert_eq!(gpu_short_pre.next_token_id, cpu_short_toks[0]);
        assert!(max_abs_diff(gpu_short_pre.logits.as_ref().unwrap(), &cpu_short_logits) < 2e-2);

        // Refill long_prompt (> swa_capacity), then append 2 tokens so LCP = 52 >= 52 - 32 = 20: reuses!
        let _ = engine
            .prefill_with_prefix_cache(&long_prompt, 16, SamplingMode::Greedy)
            .unwrap();
        let mut long_ext = long_prompt.clone();
        long_ext.extend_from_slice(&[121, 122]);
        let (cpu_long_ext_logits, _, cpu_long_ext_toks) = cpu_greedy_run(&cpu_model, &long_ext, 4);
        let (gpu_long_ext, reused_long) = engine
            .prefill_with_prefix_cache(&long_ext, 16, SamplingMode::Logits)
            .unwrap();
        assert_eq!(reused_long, long_prompt.len());
        assert_eq!(gpu_long_ext.next_token_id, cpu_long_ext_toks[0]);
        assert!(max_abs_diff(gpu_long_ext.logits.as_ref().unwrap(), &cpu_long_ext_logits) < 2e-2);
    }

    // B. Gemma4Dense variant parity check (n_experts = 0)
    {
        let d = 128usize;
        let ff = 128usize;
        let hd = 32usize;
        let mut b = GgufBuilder::new()
            .kv_str("general.architecture", "gemma4")
            .kv_u32("gemma4.block_count", 2)
            .kv_u32("gemma4.embedding_length", d as u32)
            .kv_u32("gemma4.feed_forward_length", ff as u32)
            .kv_u32("gemma4.attention.head_count", 4)
            .kv_u32("gemma4.attention.head_count_kv", 2)
            .kv_u32("gemma4.attention.key_length", hd as u32)
            .kv_u32("gemma4.attention.value_length", hd as u32)
            .kv_u32("gemma4.attention.key_length_swa", hd as u32)
            .kv_u32("gemma4.attention.value_length_swa", hd as u32)
            .kv_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6)
            .kv_f32("gemma4.final_logit_softcapping", 30.0)
            .kv_array("gemma4.attention.sliding_window_pattern", GgufArray::Bool(vec![true, false]));

        let mk = |n: usize, seed: usize, s: f32| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 1103515245 + seed * 12345) % 1000) as f32 / 500.0 - 1.0) * s)
                .collect()
        };
        let norm = |n: usize| vec![1.05f32; n];

        b.add_f32_tensor("output_norm.weight", &[d as u64], &norm(d));
        b.add_quantized_tensor("token_embd.weight", &[d as u64, 64], GgmlType::Q8_0, &mk(d * 64, 1, 0.2));
        for i in 0..2 {
            b.add_f32_tensor(format!("blk.{i}.attn_norm.weight"), &[d as u64], &norm(d));
            b.add_quantized_tensor(format!("blk.{i}.attn_q.weight"), &[d as u64, d as u64], GgmlType::Q4_0, &mk(d * d, 10 + i, 0.1));
            b.add_f32_tensor(format!("blk.{i}.attn_q_norm.weight"), &[hd as u64], &norm(hd));
            b.add_quantized_tensor(format!("blk.{i}.attn_k.weight"), &[d as u64, (2 * hd) as u64], GgmlType::Q4_0, &mk(d * 2 * hd, 20 + i, 0.1));
            b.add_f32_tensor(format!("blk.{i}.attn_k_norm.weight"), &[hd as u64], &norm(hd));
            if i == 0 {
                b.add_quantized_tensor(format!("blk.{i}.attn_v.weight"), &[d as u64, (2 * hd) as u64], GgmlType::Q4_0, &mk(d * 2 * hd, 30 + i, 0.1));
            }
            b.add_quantized_tensor(format!("blk.{i}.attn_output.weight"), &[d as u64, d as u64], GgmlType::Q4_0, &mk(d * d, 40 + i, 0.1));
            b.add_f32_tensor(format!("blk.{i}.post_attention_norm.weight"), &[d as u64], &norm(d));
            b.add_f32_tensor(format!("blk.{i}.ffn_norm.weight"), &[d as u64], &norm(d));
            b.add_quantized_tensor(format!("blk.{i}.ffn_gate.weight"), &[d as u64, ff as u64], GgmlType::Q4_0, &mk(d * ff, 50 + i, 0.1));
            b.add_quantized_tensor(format!("blk.{i}.ffn_up.weight"), &[d as u64, ff as u64], GgmlType::Q4_0, &mk(d * ff, 60 + i, 0.1));
            b.add_quantized_tensor(format!("blk.{i}.ffn_down.weight"), &[ff as u64, d as u64], GgmlType::Q4_0, &mk(ff * d, 70 + i, 0.1));
            b.add_f32_tensor(format!("blk.{i}.post_ffw_norm.weight"), &[d as u64], &norm(d));
            b.add_f32_tensor(format!("blk.{i}.layer_output_scale.weight"), &[1], &[0.8]);
        }

        let dense_gguf = Arc::new(GgufFile::from_bytes(b.build()).unwrap());
        let cpu_dense = CpuGemma4Model::from_gguf(Arc::clone(&dense_gguf)).unwrap();
        let weights = ModelWeights::from_gguf(dev, Arc::clone(&dense_gguf)).unwrap();
        let mut engine = Gemma4Engine::from_weights(weights, EngineConfig::default()).unwrap();

        let prompt = [2u32, 5, 9, 13, 17, 21, 25, 29, 33, 37];
        let (cpu_logits, _, cpu_tokens) = cpu_greedy_run(&cpu_dense, &prompt, 8);
        let pre = engine.prefill(&prompt, 16, SamplingMode::Logits).unwrap();
        assert!(max_abs_diff(pre.logits.as_ref().unwrap(), &cpu_logits) < 1.5e-2);
        assert_eq!(pre.next_token_id, cpu_tokens[0]);

        let out = generate_with_callback(
            &mut engine,
            None,
            &prompt,
            GenerateConfig {
                max_tokens: 8,
                sampling: SamplingParams::greedy(),
                spec_mode: SpecMode::Off,
                chunk_size: 16,
                ..Default::default()
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(out.token_ids, cpu_tokens);
    }
}

#[test]
fn test_shared_kv_layers_d128_mtp5_stochastic_and_stops() {
    let dev = MetalDevice::system_default().expect("Metal device required");

    // 1. Shared-KV 4-layer dense model (layers 2 & 3 reuse layers 0 & 1 KV caches)
    {
        let d = 128usize;
        let ff = 128usize;
        let hd = 32usize;
        let mut b = GgufBuilder::new()
            .kv_str("general.architecture", "gemma4")
            .kv_u32("gemma4.block_count", 4)
            .kv_u32("gemma4.embedding_length", d as u32)
            .kv_u32("gemma4.feed_forward_length", ff as u32)
            .kv_u32("gemma4.attention.head_count", 4)
            .kv_u32("gemma4.attention.head_count_kv", 2)
            .kv_u32("gemma4.attention.key_length", hd as u32)
            .kv_u32("gemma4.attention.value_length", hd as u32)
            .kv_u32("gemma4.attention.key_length_swa", hd as u32)
            .kv_u32("gemma4.attention.value_length_swa", hd as u32)
            .kv_u32("gemma4.attention.shared_kv_layers", 2)
            .kv_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6)
            .kv_f32("gemma4.final_logit_softcapping", 30.0)
            .kv_array(
                "gemma4.attention.sliding_window_pattern",
                GgufArray::Bool(vec![true, false, true, false]),
            );

        let mk = |n: usize, seed: usize, s: f32| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 1103515245 + seed * 12345) % 1000) as f32 / 500.0 - 1.0) * s)
                .collect()
        };
        let norm = |n: usize| vec![1.05f32; n];

        b.add_f32_tensor("output_norm.weight", &[d as u64], &norm(d));
        b.add_quantized_tensor("token_embd.weight", &[d as u64, 64], GgmlType::Q8_0, &mk(d * 64, 3, 0.2));
        for i in 0..4 {
            b.add_f32_tensor(format!("blk.{i}.attn_norm.weight"), &[d as u64], &norm(d));
            b.add_quantized_tensor(format!("blk.{i}.attn_q.weight"), &[d as u64, d as u64], GgmlType::Q4_0, &mk(d * d, 10 + i, 0.1));
            b.add_f32_tensor(format!("blk.{i}.attn_q_norm.weight"), &[hd as u64], &norm(hd));
            if i < 2 {
                b.add_quantized_tensor(format!("blk.{i}.attn_k.weight"), &[d as u64, (2 * hd) as u64], GgmlType::Q4_0, &mk(d * 2 * hd, 20 + i, 0.1));
                b.add_f32_tensor(format!("blk.{i}.attn_k_norm.weight"), &[hd as u64], &norm(hd));
                if i == 0 {
                    b.add_quantized_tensor(format!("blk.{i}.attn_v.weight"), &[d as u64, (2 * hd) as u64], GgmlType::Q4_0, &mk(d * 2 * hd, 30 + i, 0.1));
                }
            }
            b.add_quantized_tensor(format!("blk.{i}.attn_output.weight"), &[d as u64, d as u64], GgmlType::Q4_0, &mk(d * d, 40 + i, 0.1));
            b.add_f32_tensor(format!("blk.{i}.post_attention_norm.weight"), &[d as u64], &norm(d));
            b.add_f32_tensor(format!("blk.{i}.ffn_norm.weight"), &[d as u64], &norm(d));
            b.add_quantized_tensor(format!("blk.{i}.ffn_gate.weight"), &[d as u64, ff as u64], GgmlType::Q4_0, &mk(d * ff, 50 + i, 0.1));
            b.add_quantized_tensor(format!("blk.{i}.ffn_up.weight"), &[d as u64, ff as u64], GgmlType::Q4_0, &mk(d * ff, 60 + i, 0.1));
            b.add_quantized_tensor(format!("blk.{i}.ffn_down.weight"), &[ff as u64, d as u64], GgmlType::Q4_0, &mk(ff * d, 70 + i, 0.1));
            b.add_f32_tensor(format!("blk.{i}.post_ffw_norm.weight"), &[d as u64], &norm(d));
            b.add_f32_tensor(format!("blk.{i}.layer_output_scale.weight"), &[1], &[0.8]);
        }

        let gguf = Arc::new(GgufFile::from_bytes(b.build()).unwrap());
        let cpu_model = CpuGemma4Model::from_gguf(Arc::clone(&gguf)).unwrap();
        let weights = ModelWeights::from_gguf(dev.clone(), Arc::clone(&gguf)).unwrap();
        let mut engine = Gemma4Engine::from_weights(weights, EngineConfig::default()).unwrap();
        assert!(!engine.kv_cache().has_own_kv(2));
        assert_eq!(engine.kv_cache().resolve_layer(2), 0);
        assert_eq!(engine.kv_cache().resolve_layer(3), 1);

        let prompt = [2u32, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        let (cpu_logits, _, cpu_tokens) = cpu_greedy_run(&cpu_model, &prompt, 8);
        let pre = engine.prefill(&prompt, 16, SamplingMode::Logits).unwrap();
        assert!(max_abs_diff(pre.logits.as_ref().unwrap(), &cpu_logits) < 1.5e-2);
        assert_eq!(pre.next_token_id, cpu_tokens[0]);

        let out = generate_with_callback(
            &mut engine,
            None,
            &prompt,
            GenerateConfig {
                max_tokens: 8,
                sampling: SamplingParams::greedy(),
                spec_mode: SpecMode::Off,
                chunk_size: 16,
                ..Default::default()
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(out.token_ids, cpu_tokens);
    }

    // 2. d128_q8_embd + MTP draft_len=5 + stochastic sampling + stop conditions
    {
        let moe_spec = MiniGemma4MoeSpec::d128_q8_embd();
        let moe_gguf = Arc::new(GgufFile::from_bytes(build_mini_gemma4_moe_gguf(&moe_spec)).unwrap());
        let asst_spec = MiniGemma4AssistantSpec::for_main(&moe_spec);
        let asst_gguf =
            Arc::new(GgufFile::from_bytes(build_mini_gemma4_assistant_gguf(&asst_spec)).unwrap());

        let cpu_model = CpuGemma4Model::from_gguf(Arc::clone(&moe_gguf)).unwrap();
        let main_w = ModelWeights::from_gguf(dev.clone(), Arc::clone(&moe_gguf)).unwrap();
        let asst_w = AssistantWeights::from_gguf(dev, Arc::clone(&asst_gguf)).unwrap();

        let mut engine = Gemma4Engine::from_weights(main_w, EngineConfig::default()).unwrap();
        let mut assistant = Gemma4Assistant::from_weights(
            asst_w,
            engine.model_config(),
            Arc::clone(engine.pipeline_cache()),
            false,
        )
        .unwrap();

        let prompt = [2u32, 105, 120, 121, 122, 123];
        let (_, _, cpu_tokens) = cpu_greedy_run(&cpu_model, &prompt, 16);

        let mtp5 = generate_with_callback(
            &mut engine,
            Some(&mut assistant),
            &prompt,
            GenerateConfig {
                max_tokens: 16,
                sampling: SamplingParams::greedy(),
                spec_mode: SpecMode::Mtp { draft_len: 5 },
                draft_conf: 0.0,
                chunk_size: 8,
                ..Default::default()
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(mtp5.token_ids, cpu_tokens);

        // One callback can carry a whole chain of greedy tokens.
        let mut calls = 0;
        let mut delivered = Vec::new();
        let cancelled = loopy_engine::speculative::generate_until(
            &mut engine,
            None,
            &prompt,
            GenerateConfig {
                max_tokens: 16,
                spec_mode: SpecMode::Off,
                sampling: SamplingParams::greedy(),
                ..Default::default()
            },
            |tokens| {
                delivered.extend_from_slice(tokens);
                calls += 1;
                calls < 2
            },
        )
        .unwrap();
        assert_eq!(calls, 2);
        assert!(delivered.len() < 16);
        assert_eq!(cancelled.token_ids, delivered);
        assert_eq!(cancelled.token_ids, cpu_tokens[..delivered.len()]);
        assert_eq!(cancelled.stop_reason, loopy_engine::StopReason::Stop);

        // Edge max_tokens = 0 and 1
        let zero_out = generate_with_callback(
            &mut engine,
            Some(&mut assistant),
            &prompt,
            GenerateConfig {
                max_tokens: 0,
                ..Default::default()
            },
            |_| {},
        )
        .unwrap();
        assert!(zero_out.token_ids.is_empty());

        let one_out = generate_with_callback(
            &mut engine,
            Some(&mut assistant),
            &prompt,
            GenerateConfig {
                max_tokens: 1,
                ..Default::default()
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(one_out.token_ids, vec![cpu_tokens[0]]);

        // Stop token handling: stop on the first occurrence of cpu_tokens[stop_idx]
        let stop_idx = cpu_tokens
            .iter()
            .position(|&t| t != cpu_tokens[0])
            .unwrap_or(0);
        let stop_tok = cpu_tokens[stop_idx];
        let stop_out = generate_with_callback(
            &mut engine,
            Some(&mut assistant),
            &prompt,
            GenerateConfig {
                max_tokens: 16,
                sampling: SamplingParams::greedy(),
                spec_mode: SpecMode::Mtp { draft_len: 3 },
                draft_conf: 0.0,
                stop_token_ids: vec![stop_tok],
                ..Default::default()
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(stop_out.token_ids, &cpu_tokens[..=stop_idx]);

        // Stochastic sampling with MTP
        let stoch_out = generate_with_callback(
            &mut engine,
            Some(&mut assistant),
            &prompt,
            GenerateConfig {
                max_tokens: 10,
                sampling: SamplingParams {
                    temperature: 0.7,
                    top_k: 8,
                    top_p: 0.9,
                    min_p: 0.05,
                    seed: 42,
                    ..SamplingParams::default()
                },
                spec_mode: SpecMode::Mtp { draft_len: 2 },
                draft_conf: 0.0,
                ..Default::default()
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(stoch_out.token_ids.len(), 10);
        assert!(stoch_out.token_ids.iter().all(|&t| t < 256));

        // Repack Q8_0 assistant matrices -> Q4_0 and verify lossless MTP + Auto gating parity.
        let mut repacked_asst_w =
            AssistantWeights::from_gguf(engine.device().clone(), Arc::clone(&asst_gguf)).unwrap();
        let orig_bytes = repacked_asst_w.active_matrix_bytes();
        assert!(repacked_asst_w.repack_q8_to_q4_0(true).unwrap());
        assert_eq!(repacked_asst_w.token_embd.qtype, QuantType::Q4_0);
        assert!(repacked_asst_w.active_matrix_bytes() * 10 < orig_bytes * 6);

        let mut repacked_asst = Gemma4Assistant::from_weights(
            repacked_asst_w,
            engine.model_config(),
            Arc::clone(engine.pipeline_cache()),
            false,
        )
        .unwrap();

        let (_, _, cpu_40) = cpu_greedy_run(&cpu_model, &prompt, 40);
        let q4_mtp = generate_with_callback(
            &mut engine,
            Some(&mut repacked_asst),
            &prompt,
            GenerateConfig {
                max_tokens: 40,
                sampling: SamplingParams::greedy(),
                spec_mode: SpecMode::Mtp { draft_len: 3 },
                draft_conf: 0.0,
                chunk_size: 8,
                ..Default::default()
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(q4_mtp.token_ids, cpu_40, "Q4_0 repacked MTP parity mismatch");

        let auto_out = generate_with_callback(
            &mut engine,
            Some(&mut repacked_asst),
            &prompt,
            GenerateConfig {
                max_tokens: 40,
                sampling: SamplingParams::greedy(),
                spec_mode: SpecMode::Auto,
                chunk_size: 8,
                ..Default::default()
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(auto_out.token_ids, cpu_40, "SpecMode::Auto gated parity mismatch");
        assert!(
            auto_out.spec_stats.suffix_steps > 0
                || auto_out.spec_stats.verify_steps
                    > auto_out.spec_stats.mtp_steps + auto_out.spec_stats.suffix_steps,
            "SpecMode::Auto should either engage Suffix on cycles or pause low-acceptance MTP ({:?})",
            auto_out.spec_stats
        );

        // 4-run bit-exact determinism under concurrent encoder (batched prefill + verify window).
        let det_prompt: Vec<u32> = (0..18).map(|i| 120 + (i % 7)).collect();
        let det_win: [u32; 4] = [105, 106, 107, 108];
        let mut base_pre_bits: Option<Vec<u32>> = None;
        let mut base_win_bits: Option<Vec<u32>> = None;
        for run in 0..4 {
            engine.reset();
            let pre = engine.prefill(&det_prompt, 16, SamplingMode::Logits).unwrap();
            let win = engine
                .forward_window(&det_win, det_prompt.len(), SamplingMode::Logits)
                .unwrap();
            let pre_bits: Vec<u32> = pre.logits.unwrap().into_iter().map(f32::to_bits).collect();
            let win_bits: Vec<u32> = win.logits.unwrap().into_iter().map(f32::to_bits).collect();
            if let Some(ref exp_pre) = base_pre_bits {
                assert_eq!(&pre_bits, exp_pre, "concurrent prefill drifted on run {run}");
            } else {
                base_pre_bits = Some(pre_bits);
            }
            if let Some(ref exp_win) = base_win_bits {
                assert_eq!(&win_bits, exp_win, "concurrent forward_window drifted on run {run}");
            } else {
                base_win_bits = Some(win_bits);
            }
        }
    }
}

#[test]
#[ignore = "requires 14.4 GB real Gemma 4 26B model; run with --release -- --ignored --nocapture"]
fn test_real_gemma4_26b_parity_and_profile() {
    let home = std::env::var("HOME").unwrap();
    let model_path = std::path::PathBuf::from(&home).join(".cache/loopy/models/gemma-4-26B_q4_0-it.gguf");
    let asst_path = std::path::PathBuf::from(&home).join(".cache/loopy/models/MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf");
    let baseline_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../bench/results/llama_baseline.json");

    let baseline: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&baseline_path).unwrap()).unwrap();
    let short = &baseline["reference_prompts"]["short_qa"];
    let prompt_ids: Vec<u32> = short["prompt_token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let expected_128: Vec<u32> = short["greedy_128_token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();

    let dev = MetalDevice::system_default().unwrap();
    let t_load = std::time::Instant::now();
    let weights = ModelWeights::open(dev.clone(), &model_path).unwrap();
    let asst_weights = AssistantWeights::open(dev, &asst_path).unwrap();
    println!(
        "Loaded 26B + MTP in {:.1} ms (mmap={}, pinned={:.2} GB)",
        t_load.elapsed().as_secs_f64() * 1000.0,
        weights.is_zero_copy_mmap(),
        weights.pinned_bytes() as f64 / 1e9
    );

    let mut engine = Gemma4Engine::from_weights(
        weights,
        EngineConfig {
            profile: false,
            ..EngineConfig::default()
        },
    )
    .unwrap();
    let mut assistant = Gemma4Assistant::from_weights(
        asst_weights,
        engine.model_config(),
        Arc::clone(engine.pipeline_cache()),
        false,
    )
    .unwrap();

    // 1. Greedy parity: SpecMode::Off (128 tokens) vs llama.cpp
    let off = generate_with_callback(
        &mut engine,
        None,
        &prompt_ids,
        GenerateConfig {
            max_tokens: 128,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Off,
            ..Default::default()
        },
        |_| {},
    )
    .unwrap();
    println!(
        "Off: ttft={:.1}ms pp={:.1} tok/s tg={:.2} tok/s ({:.1} GB/s)",
        off.ttft_ms, off.prefill_tok_s, off.decode_tok_s, off.decode_eff_gb_s
    );
    assert_eq!(off.token_ids, expected_128, "SpecMode::Off must match llama.cpp 128 tokens!");

    // 2. SpecMode::Mtp { draft_len: 3 } vs llama.cpp
    let mtp = generate_with_callback(
        &mut engine,
        Some(&mut assistant),
        &prompt_ids,
        GenerateConfig {
            max_tokens: 128,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Mtp { draft_len: 3 },
            ..Default::default()
        },
        |_| {},
    )
    .unwrap();
    println!(
        "MTP(K=3): ttft={:.1}ms tg={:.2} tok/s accept={:.1}% ({}/{}) mean_len={:.2}",
        mtp.ttft_ms,
        mtp.decode_tok_s,
        mtp.spec_stats.accept_rate() * 100.0,
        mtp.spec_stats.accepted,
        mtp.spec_stats.drafted,
        mtp.spec_stats.mean_accept_len()
    );
    assert_eq!(mtp.token_ids, expected_128, "SpecMode::Mtp must match llama.cpp 128 tokens!");

    // 2b. 4-run bit-exact determinism under concurrent encoder on real 26B batches
    let mut base_pre_bits: Option<Vec<u32>> = None;
    let mut base_win_bits: Option<Vec<u32>> = None;
    let win_toks = &expected_128[..4];
    for run in 0..4 {
        engine.reset();
        let pre = engine.prefill(&prompt_ids, 512, SamplingMode::Logits).unwrap();
        let win = engine
            .forward_window(win_toks, prompt_ids.len(), SamplingMode::Logits)
            .unwrap();
        let pre_bits: Vec<u32> = pre.logits.unwrap().into_iter().map(f32::to_bits).collect();
        let win_bits: Vec<u32> = win.logits.unwrap().into_iter().map(f32::to_bits).collect();
        if let Some(ref exp_pre) = base_pre_bits {
            assert_eq!(&pre_bits, exp_pre, "real 26B concurrent prefill drifted on run {run}");
        } else {
            base_pre_bits = Some(pre_bits);
        }
        if let Some(ref exp_win) = base_win_bits {
            assert_eq!(&win_bits, exp_win, "real 26B concurrent window drifted on run {run}");
        } else {
            base_win_bits = Some(win_bits);
        }
    }

    // 3. Per-stage GPU profiles (decode-only, excluding prefill!)
    // 3a. Off (n_tok=1)
    engine.reset();
    let pre_p = engine.prefill(&prompt_ids, 512, SamplingMode::Greedy).unwrap();
    let mut tok = pre_p.next_token_id;
    engine.clear_profile();
    engine.set_profiling(true);
    for pos in prompt_ids.len()..prompt_ids.len() + 8 {
        let out = engine.forward_window(&[tok], pos, SamplingMode::Greedy).unwrap();
        tok = out.token_ids[0];
    }
    println!("\n=== Decode-Only Profile (Off, 8 tokens, n_tok=1) ===\n{}", engine.profile().format_table());

    // 3b. MTP (K=3, n_tok=4)
    engine.set_profiling(false);
    let (_s, _p, _r, _init) = loopy_engine::SpeculativeSession::start(
        &mut engine,
        &prompt_ids,
        GenerateConfig {
            max_tokens: 16,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Mtp { draft_len: 3 },
            ..Default::default()
        },
    )
    .unwrap();
    let (mut session, _, _, _) = loopy_engine::SpeculativeSession::start(
        &mut engine,
        &prompt_ids,
        GenerateConfig {
            max_tokens: 24,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Mtp { draft_len: 3 },
            ..Default::default()
        },
    )
    .unwrap();
    engine.clear_profile();
    engine.set_profiling(true);
    while !session.is_finished() {
        let _ = session.next_step(&mut engine, Some(&mut assistant)).unwrap();
    }
    println!("\n=== Decode-Only Profile (MTP K=3, 24 tokens) ===\n{}", engine.profile().format_table());
}

fn synthetic_q2k_matrix(rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    assert!(cols.is_multiple_of(256));
    let n_blocks = (rows * cols) / 256;
    let mut out = Vec::with_capacity(n_blocks * 84);
    for blk in 0..n_blocks {
        let s_base = seed.wrapping_add(blk as u64);
        for j in 0..16 {
            let sc = ((j as u64 + s_base) % 7 + 1) as u8;
            let mn = ((j as u64 * 3 + s_base) % 5) as u8;
            out.push((sc & 0x0F) | ((mn & 0x0F) << 4));
        }
        for j in 0..64 {
            out.push(((s_base.wrapping_mul(17) + j as u64 * 29) & 0xFF) as u8);
        }
        let d = half::f16::from_f32(0.015).to_le_bytes();
        let dmin = half::f16::from_f32(0.020).to_le_bytes();
        out.extend_from_slice(&d);
        out.extend_from_slice(&dmin);
    }
    out
}

enum TestKvVal {
    U32(u32),
    F32(f32),
    Str(String),
    I32Arr(Vec<i32>),
}

struct RawGgufBuilder {
    kv: Vec<(String, TestKvVal)>,
    tensors: Vec<(String, GgmlType, Vec<u64>, Vec<u8>)>,
}

impl RawGgufBuilder {
    fn new() -> Self {
        Self {
            kv: Vec::new(),
            tensors: Vec::new(),
        }
    }
    fn kv_str(mut self, k: &str, v: &str) -> Self {
        self.kv.push((k.to_string(), TestKvVal::Str(v.to_string())));
        self
    }
    fn kv_u32(mut self, k: &str, v: u32) -> Self {
        self.kv.push((k.to_string(), TestKvVal::U32(v)));
        self
    }
    fn kv_f32(mut self, k: &str, v: f32) -> Self {
        self.kv.push((k.to_string(), TestKvVal::F32(v)));
        self
    }
    fn kv_i32_arr(mut self, k: &str, v: Vec<i32>) -> Self {
        self.kv.push((k.to_string(), TestKvVal::I32Arr(v)));
        self
    }
    fn add_tensor(mut self, name: &str, ty: GgmlType, dims: Vec<u64>, data: Vec<u8>) -> Self {
        self.tensors.push((name.to_string(), ty, dims, data));
        self
    }
    fn build(self) -> Vec<u8> {
        let write_str = |out: &mut Vec<u8>, s: &str| {
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        };
        let align = 32usize;
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kv.len() as u64).to_le_bytes());
        for (k, v) in &self.kv {
            write_str(&mut out, k);
            match v {
                TestKvVal::U32(x) => {
                    out.extend_from_slice(&4u32.to_le_bytes());
                    out.extend_from_slice(&x.to_le_bytes());
                }
                TestKvVal::F32(x) => {
                    out.extend_from_slice(&6u32.to_le_bytes());
                    out.extend_from_slice(&x.to_le_bytes());
                }
                TestKvVal::Str(s) => {
                    out.extend_from_slice(&8u32.to_le_bytes());
                    write_str(&mut out, s);
                }
                TestKvVal::I32Arr(arr) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&5u32.to_le_bytes());
                    out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for x in arr {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                }
            }
        }
        let mut cur_off = 0u64;
        for (name, ty, dims, data) in &self.tensors {
            let rem = (cur_off as usize) % align;
            if rem != 0 {
                cur_off += (align - rem) as u64;
            }
            write_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&(*ty as u32).to_le_bytes());
            out.extend_from_slice(&cur_off.to_le_bytes());
            cur_off += data.len() as u64;
        }
        if !self.tensors.is_empty() {
            let rem = out.len() % align;
            if rem != 0 {
                out.resize(out.len() + (align - rem), 0);
            }
        }
        let mut written = 0usize;
        for (_, _, _, data) in &self.tensors {
            let rem = written % align;
            if rem != 0 {
                let pad = align - rem;
                out.resize(out.len() + pad, 0);
                written += pad;
            }
            out.extend_from_slice(data);
            written += data.len();
        }
        out
    }
}

fn build_synthetic_q2k_mixed_moe_gguf(seed: u64) -> Vec<u8> {
    let d = 256usize;
    let ff = 256usize;
    let moe_ff = 256usize;
    let vocab = 256usize;
    let n_exp = 4usize;
    let top_k = 2usize;
    let n_heads = 4usize;
    let n_kv = 2usize;
    let hd_swa = 64usize;
    let hd_full = 128usize;

    let det_f32 = |len: usize, tag: u64| -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = ((i as u64).wrapping_mul(6364136223846793005) ^ tag) as u32;
                let u = ((x >> 8) as f32) / ((1u32 << 24) as f32) - 0.5;
                u * 0.12
            })
            .collect()
    };
    let f32_bytes = |vals: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };
    let pos_norm = |len: usize, tag: u64| -> Vec<f32> {
        (0..len)
            .map(|i| 0.8 + 0.3 * (((i as u64 + tag) % 7) as f32) / 7.0)
            .collect()
    };

    let mut b = RawGgufBuilder::new()
        .kv_str("general.architecture", "gemma4")
        .kv_str("general.name", "mini-gemma4-q2k-mixed")
        .kv_u32("gemma4.block_count", 2)
        .kv_u32("gemma4.context_length", 128)
        .kv_u32("gemma4.embedding_length", d as u32)
        .kv_u32("gemma4.feed_forward_length", ff as u32)
        .kv_u32("gemma4.expert_feed_forward_length", moe_ff as u32)
        .kv_u32("gemma4.expert_count", n_exp as u32)
        .kv_u32("gemma4.expert_used_count", top_k as u32)
        .kv_u32("gemma4.attention.head_count", n_heads as u32)
        .kv_i32_arr("gemma4.attention.head_count_kv", vec![n_kv as i32, n_kv as i32])
        .kv_u32("gemma4.attention.key_length", hd_full as u32)
        .kv_u32("gemma4.attention.value_length", hd_full as u32)
        .kv_u32("gemma4.attention.key_length_swa", hd_swa as u32)
        .kv_u32("gemma4.attention.value_length_swa", hd_swa as u32)
        .kv_u32("gemma4.attention.sliding_window", 16)
        .kv_i32_arr("gemma4.attention.sliding_window_pattern", vec![1, 0])
        .kv_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6)
        .kv_u32("gemma4.rope.dimension_count", hd_full as u32)
        .kv_u32("gemma4.rope.dimension_count_swa", hd_swa as u32)
        .kv_f32("gemma4.rope.freq_base", 10_000.0)
        .kv_f32("gemma4.rope.freq_base_swa", 10_000.0)
        .kv_f32("gemma4.final_logit_softcap", 30.0)
        .kv_u32("tokenizer.ggml.bos_token_id", 2)
        .kv_u32("tokenizer.ggml.eos_token_id", 1);

    let quant_rows = |ty: GgmlType, n_rows: usize, n_cols: usize, tag: u64| -> Vec<u8> {
        let vals = det_f32(n_rows * n_cols, tag);
        let mut out = Vec::new();
        for row in vals.chunks_exact(n_cols) {
            out.extend_from_slice(&loopy_gguf::quantize_row(ty, row).unwrap());
        }
        out
    };

    b = b
        .add_tensor(
            "token_embd.weight",
            GgmlType::Q6_K,
            vec![d as u64, vocab as u64],
            quant_rows(GgmlType::Q6_K, vocab, d, seed + 1),
        )
        .add_tensor(
            "output_norm.weight",
            GgmlType::F32,
            vec![d as u64],
            f32_bytes(&pos_norm(d, seed + 2)),
        );

    for i in 0..2usize {
        let is_swa = i == 0;
        let hd = if is_swa { hd_swa } else { hd_full };
        let q_dim = n_heads * hd;
        let kv_dim = n_kv * hd;
        let t = seed + ((i as u64 + 1) * 100);
        // Layer 0 uses Q2_K attn_q, layer 1 uses Q6_K attn_q (matches google_gemma-4-26B-A4B-it-Q2_K.gguf).
        let q_ty = if is_swa { GgmlType::Q2_K } else { GgmlType::Q6_K };
        let q_bytes = if q_ty == GgmlType::Q2_K {
            synthetic_q2k_matrix(q_dim, d, t + 3)
        } else {
            quant_rows(q_ty, q_dim, d, t + 3)
        };
        b = b
            .add_tensor(
                &format!("blk.{i}.attn_norm.weight"),
                GgmlType::F32,
                vec![d as u64],
                f32_bytes(&pos_norm(d, t + 1)),
            )
            .add_tensor(
                &format!("blk.{i}.attn_q.weight"),
                q_ty,
                vec![d as u64, q_dim as u64],
                q_bytes,
            )
            .add_tensor(
                &format!("blk.{i}.attn_q_norm.weight"),
                GgmlType::F32,
                vec![hd as u64],
                f32_bytes(&pos_norm(hd, t + 4)),
            )
            .add_tensor(
                &format!("blk.{i}.attn_k.weight"),
                GgmlType::Q8_0,
                vec![d as u64, kv_dim as u64],
                quant_rows(GgmlType::Q8_0, kv_dim, d, t + 5),
            )
            .add_tensor(
                &format!("blk.{i}.attn_k_norm.weight"),
                GgmlType::F32,
                vec![hd as u64],
                f32_bytes(&pos_norm(hd, t + 6)),
            )
            .add_tensor(
                &format!("blk.{i}.attn_v.weight"),
                GgmlType::Q8_0,
                vec![d as u64, kv_dim as u64],
                quant_rows(GgmlType::Q8_0, kv_dim, d, t + 7),
            )
            .add_tensor(
                &format!("blk.{i}.attn_output.weight"),
                GgmlType::Q4_K,
                vec![q_dim as u64, d as u64],
                quant_rows(GgmlType::Q4_K, d, q_dim, t + 8),
            )
            .add_tensor(
                &format!("blk.{i}.post_attention_norm.weight"),
                GgmlType::F32,
                vec![d as u64],
                f32_bytes(&pos_norm(d, t + 9)),
            )
            .add_tensor(
                &format!("blk.{i}.ffn_norm.weight"),
                GgmlType::F32,
                vec![d as u64],
                f32_bytes(&pos_norm(d, t + 10)),
            )
            .add_tensor(
                &format!("blk.{i}.ffn_gate.weight"),
                GgmlType::Q2_K,
                vec![d as u64, ff as u64],
                synthetic_q2k_matrix(ff, d, t + 11),
            )
            .add_tensor(
                &format!("blk.{i}.ffn_up.weight"),
                GgmlType::Q2_K,
                vec![d as u64, ff as u64],
                synthetic_q2k_matrix(ff, d, t + 12),
            )
            .add_tensor(
                &format!("blk.{i}.ffn_down.weight"),
                GgmlType::Q4_0,
                vec![ff as u64, d as u64],
                quant_rows(GgmlType::Q4_0, d, ff, t + 13),
            )
            .add_tensor(
                &format!("blk.{i}.post_ffw_norm_1.weight"),
                GgmlType::F32,
                vec![d as u64],
                f32_bytes(&pos_norm(d, t + 14)),
            )
            .add_tensor(
                &format!("blk.{i}.ffn_gate_inp.scale"),
                GgmlType::F32,
                vec![d as u64],
                f32_bytes(&pos_norm(d, t + 15)),
            )
            .add_tensor(
                &format!("blk.{i}.ffn_gate_inp.weight"),
                GgmlType::F32,
                vec![d as u64, n_exp as u64],
                f32_bytes(
                    &det_f32(n_exp * d, t + 16)
                        .into_iter()
                        .enumerate()
                        .map(|(k, v)| v * 4.0 + ((k / d) as f32 - 1.5) * 0.08)
                        .collect::<Vec<_>>(),
                ),
            )
            .add_tensor(
                &format!("blk.{i}.pre_ffw_norm_2.weight"),
                GgmlType::F32,
                vec![d as u64],
                f32_bytes(&pos_norm(d, t + 17)),
            )
            .add_tensor(
                &format!("blk.{i}.ffn_gate_up_exps.weight"),
                GgmlType::Q2_K,
                vec![d as u64, (2 * moe_ff) as u64, n_exp as u64],
                synthetic_q2k_matrix(n_exp * 2 * moe_ff, d, t + 18),
            )
            .add_tensor(
                &format!("blk.{i}.ffn_down_exps.weight"),
                GgmlType::Q4_0,
                vec![moe_ff as u64, d as u64, n_exp as u64],
                quant_rows(GgmlType::Q4_0, n_exp * d, moe_ff, t + 19),
            )
            .add_tensor(
                &format!("blk.{i}.ffn_down_exps.scale"),
                GgmlType::F32,
                vec![n_exp as u64],
                f32_bytes(&pos_norm(n_exp, t + 20)),
            )
            .add_tensor(
                &format!("blk.{i}.post_ffw_norm_2.weight"),
                GgmlType::F32,
                vec![d as u64],
                f32_bytes(&pos_norm(d, t + 21)),
            )
            .add_tensor(
                &format!("blk.{i}.post_ffw_norm.weight"),
                GgmlType::F32,
                vec![d as u64],
                f32_bytes(&pos_norm(d, t + 22)),
            );
    }

    b.build()
}

#[test]
fn test_v2_indirect_chain_batch_pack_and_q2k() {
    let dev = MetalDevice::system_default().expect("Metal device required");
    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir();
    let pack_gguf_path = tmp_dir.join(format!("loopy_v2_pack_{pid}.gguf"));
    let pack_lpack_path = tmp_dir.join(format!("loopy_v2_pack_{pid}.lpack"));
    let q2k_gguf_path = tmp_dir.join(format!("loopy_v2_q2k_{pid}.gguf"));

    let moe_spec = MiniGemma4MoeSpec {
        hidden_size: 256,
        feed_forward_length: 256,
        expert_feed_forward_length: 128,
        n_experts: 4,
        n_experts_used: 2,
        n_heads: 4,
        n_kv_swa: 2,
        head_dim_swa: 64,
        n_kv_full: 2,
        head_dim_full: 128,
        is_swa: vec![true, false],
        vocab_size: 256,
        sliding_window: 16,
        context_length: 128,
        token_embd_type: GgmlType::Q6_K,
        weight_type: GgmlType::Q4_0,
        seed: 4242,
    };
    let gguf_bytes = build_mini_gemma4_moe_gguf(&moe_spec);
    std::fs::write(&pack_gguf_path, &gguf_bytes).unwrap();
    let gguf = Arc::new(GgufFile::open(&pack_gguf_path).unwrap());
    let cpu_model = CpuGemma4Model::from_gguf(Arc::clone(&gguf)).unwrap();

    // Verify prebuild_pack returns built=true once, then built=false when cached.
    let _ = std::fs::remove_file(&pack_lpack_path);
    let (built_path, was_built) =
        ModelWeights::prebuild_pack(&pack_gguf_path, Some(&pack_lpack_path)).unwrap();
    assert_eq!(built_path, pack_lpack_path);
    assert!(was_built, "first prebuild_pack call should build");
    let (_, was_built_second) =
        ModelWeights::prebuild_pack(&pack_gguf_path, Some(&pack_lpack_path)).unwrap();
    assert!(!was_built_second, "second prebuild_pack call should reuse cache");

    let packed_weights = ModelWeights::open_with_options(
        dev.clone(),
        &pack_gguf_path,
        LoadOptions {
            no_pack: false,
            custom_pack_path: Some(pack_lpack_path.clone()),
        },
    )
    .unwrap();
    assert!(packed_weights.is_packed(), "expected .loopy-pack to load");
    assert!(packed_weights.packed_lm_head_view().is_some(), "expected PackedQ6KView LM head");

    let asst_bytes = build_mini_gemma4_assistant_gguf(&MiniGemma4AssistantSpec {
        hidden_size: 256,
        hidden_size_out: 256,
        feed_forward_length: 256,
        n_heads: 4,
        n_kv_swa: 2,
        head_dim_swa: 64,
        n_kv_full: 2,
        head_dim_full: 128,
        is_swa: vec![true, false],
        vocab_size: 256,
        sliding_window: 16,
        context_length: 128,
        weight_type: GgmlType::Q8_0,
        seed: 7777,
    });
    let asst_gguf = Arc::new(GgufFile::from_bytes(asst_bytes).unwrap());
    let asst_w = AssistantWeights::from_gguf(dev.clone(), asst_gguf).unwrap();

    let mut engine = Gemma4Engine::from_weights(
        packed_weights,
        EngineConfig {
            profile: false,
            ..EngineConfig::default()
        },
    )
    .unwrap();
    assert!(engine.supports_indirect_decode());
    let mut assistant = Gemma4Assistant::from_weights(
        asst_w,
        engine.model_config(),
        Arc::clone(engine.pipeline_cache()),
        false,
    )
    .unwrap();

    let prompt = vec![2u32, 121, 122, 123, 124, 125, 126, 127, 128];
    let (cpu_logits, _, cpu_24) = cpu_greedy_run(&cpu_model, &prompt, 24);

    // 1. SamplingMode::Logits still uses raw token_embd slice under .loopy-pack.
    engine.reset();
    let pre_logits = engine.prefill(&prompt, 8, SamplingMode::Logits).unwrap();
    let pre_diff = max_abs_diff(pre_logits.logits.as_ref().unwrap(), &cpu_logits);
    assert!(pre_diff < 1e-2, "packed prefill logits max diff {pre_diff}");

    // 2. Async indirect forward_chain_greedy 4-run determinism + parity.
    let mut base_chain: Option<Vec<u32>> = None;
    for run in 0..4 {
        engine.reset();
        let pre = engine.prefill(&prompt, 8, SamplingMode::Greedy).unwrap();
        let mut chain = vec![pre.next_token_id];
        let c1 = engine
            .forward_chain_greedy(pre.next_token_id, prompt.len(), 8)
            .unwrap();
        chain.extend_from_slice(&c1.token_ids);
        let c2 = engine
            .forward_chain_greedy(*chain.last().unwrap(), prompt.len() + 8, 8)
            .unwrap();
        chain.extend_from_slice(&c2.token_ids);
        assert_eq!(chain, cpu_24[..17], "chain parity mismatch on run {run}");
        if let Some(ref exp) = base_chain {
            assert_eq!(&chain, exp, "chain determinism drifted on run {run}");
        } else {
            base_chain = Some(chain);
        }
    }

    // 3. SpecMode::Off (chained) & SpecMode::Mtp (K=6, shortlist=64, draft_conf=0.0 and 0.65).
    let off_out = generate_with_callback(
        &mut engine,
        None,
        &prompt,
        GenerateConfig {
            max_tokens: 24,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Off,
            ..Default::default()
        },
        |_| {},
    )
    .unwrap();
    assert_eq!(off_out.token_ids, cpu_24, "packed SpecMode::Off parity mismatch");

    for conf in [0.0f32, DEFAULT_MTP_DRAFT_CONF] {
        let mtp_out = generate_with_callback(
            &mut engine,
            Some(&mut assistant),
            &prompt,
            GenerateConfig {
                max_tokens: 24,
                sampling: SamplingParams::greedy(),
                spec_mode: SpecMode::Mtp {
                    draft_len: DEFAULT_MTP_K_MAX,
                },
                draft_conf: conf,
                draft_shortlist: 64,
                ..Default::default()
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(
            mtp_out.token_ids, cpu_24,
            "packed shortlist MTP parity mismatch (draft_conf={conf})"
        );
    }

    drop(engine);

    // 4. BatchGemma4Engine on .loopy-pack: B=4 with 6 queued prompts (continuous rollover)
    //    AND B=10 (> MOE_MAX_VERIFY_TOKENS=8) testing MMA + lm_head_argmax_packed_q6_k.
    let prompts_owned: Vec<Vec<u32>> = (0..10usize)
        .map(|i| vec![2u32, 120 + i as u32, 130 + (i as u32 % 5), 140 + i as u32])
        .collect();
    let expected_streams: Vec<Vec<u32>> = prompts_owned
        .iter()
        .map(|p| cpu_greedy_run(&cpu_model, p, 16).2)
        .collect();

    let packed_w2 = ModelWeights::open_with_options(
        dev.clone(),
        &pack_gguf_path,
        LoadOptions {
            no_pack: false,
            custom_pack_path: Some(pack_lpack_path.clone()),
        },
    )
    .unwrap();
    let mut batch_pack_10 = BatchGemma4Engine::from_weights(
        packed_w2,
        BatchEngineConfig {
            max_batch: 10,
            initial_full_kv_capacity: 64,
            swa_slack: 32,
            max_prefill_chunk: 64,
            ..Default::default()
        },
    )
    .unwrap();

    let p_refs_6: Vec<&[u32]> = prompts_owned[..6].iter().map(Vec::as_slice).collect();
    // Run continuous rollover with 4 active slots over 6 queued prompts using max_batch=10 or dedicated B=4 engine.
    let p_refs_10: Vec<&[u32]> = prompts_owned.iter().map(Vec::as_slice).collect();
    let res_10 = batch_pack_10
        .generate_batch_greedy(&p_refs_10, 16, None, &[], 64)
        .unwrap();
    assert_eq!(res_10.streams.len(), 10);
    for (i, st) in res_10.streams.iter().enumerate() {
        assert_eq!(
            st.generated, expected_streams[i],
            "packed B=10 stream {i} parity mismatch"
        );
    }
    drop(batch_pack_10);

    let packed_w3 = ModelWeights::open_with_options(
        dev.clone(),
        &pack_gguf_path,
        LoadOptions {
            no_pack: false,
            custom_pack_path: Some(pack_lpack_path.clone()),
        },
    )
    .unwrap();
    let mut batch_pack_4 = BatchGemma4Engine::from_weights(
        packed_w3,
        BatchEngineConfig {
            max_batch: 4,
            initial_full_kv_capacity: 64,
            swa_slack: 32,
            max_prefill_chunk: 64,
            ..Default::default()
        },
    )
    .unwrap();
    let res_rollover = batch_pack_4
        .generate_batch_greedy(&p_refs_6, 16, None, &[], 64)
        .unwrap();
    assert_eq!(res_rollover.streams.len(), 6);
    for (i, st) in res_rollover.streams.iter().enumerate() {
        assert_eq!(
            st.generated, expected_streams[i],
            "packed B=4 continuous rollover stream {i} parity mismatch"
        );
    }
    drop(batch_pack_4);

    // 5. Q2_K mixed-quant MoE parity (single-stream + BatchGemma4Engine B=10 raw logits_argmax fallback).
    let q2k_bytes = build_synthetic_q2k_mixed_moe_gguf(9091);
    std::fs::write(&q2k_gguf_path, &q2k_bytes).unwrap();
    let q2k_gguf = Arc::new(GgufFile::open(&q2k_gguf_path).unwrap());
    let q2k_cpu = CpuGemma4Model::from_gguf(Arc::clone(&q2k_gguf)).unwrap();
    let q2k_w = ModelWeights::open(dev.clone(), &q2k_gguf_path).unwrap();
    assert!(
        !q2k_w.is_packed(),
        "Q2_K model should stay on zero-copy raw GGUF mmap"
    );
    let mut q2k_engine = Gemma4Engine::from_weights(
        q2k_w,
        EngineConfig {
            profile: false,
            ..EngineConfig::default()
        },
    )
    .unwrap();
    let (_, _, q2k_cpu_16) = cpu_greedy_run(&q2k_cpu, &prompt, 16);
    let q2k_off = generate_with_callback(
        &mut q2k_engine,
        None,
        &prompt,
        GenerateConfig {
            max_tokens: 16,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Off,
            ..Default::default()
        },
        |_| {},
    )
    .unwrap();
    assert_eq!(q2k_off.token_ids, q2k_cpu_16, "Q2_K SpecMode::Off parity mismatch");
    drop(q2k_engine);

    let q2k_w2 = ModelWeights::open(dev, &q2k_gguf_path).unwrap();
    let mut q2k_batch = BatchGemma4Engine::from_weights(
        q2k_w2,
        BatchEngineConfig {
            max_batch: 10,
            initial_full_kv_capacity: 64,
            swa_slack: 32,
            max_prefill_chunk: 64,
            ..Default::default()
        },
    )
    .unwrap();
    let q2k_expected: Vec<Vec<u32>> = prompts_owned
        .iter()
        .map(|p| cpu_greedy_run(&q2k_cpu, p, 12).2)
        .collect();
    let q2k_res = q2k_batch
        .generate_batch_greedy(&p_refs_10, 12, None, &[], 64)
        .unwrap();
    for (i, st) in q2k_res.streams.iter().enumerate() {
        assert_eq!(
            st.generated, q2k_expected[i],
            "Q2_K B=10 stream {i} parity mismatch"
        );
    }

    let _ = std::fs::remove_file(&pack_gguf_path);
    let _ = std::fs::remove_file(&pack_lpack_path);
    let _ = std::fs::remove_file(&q2k_gguf_path);
}

#[test]
#[ignore = "requires real Gemma 4 26B Q4_0 + Q2_K + MTP models; run with --release -- --ignored --nocapture"]
fn test_real_gemma4_26b_v2_suite() {
    let home = std::env::var("HOME").unwrap();
    let q4_path = std::path::PathBuf::from(&home).join(".cache/loopy/models/gemma-4-26B_q4_0-it.gguf");
    let q2_path = std::path::PathBuf::from(&home).join(".cache/loopy/models/google_gemma-4-26B-A4B-it-Q2_K.gguf");
    let asst_path = std::path::PathBuf::from(&home).join(".cache/loopy/models/mtp-gemma-4-26B-A4B-it-Q8_0.gguf");
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let baseline: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(root.join("bench/results/llama_baseline.json")).unwrap(),
    )
    .unwrap();
    let prompt_names = ["short_qa", "code_refactor", "long_context", "story_gen"];
    let mut prompts: Vec<(&str, Vec<u32>, Vec<u32>)> = Vec::new();
    for name in prompt_names {
        let entry = &baseline["reference_prompts"][name];
        let pids: Vec<u32> = entry["prompt_token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let exp: Vec<u32> = entry["greedy_128_token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        prompts.push((name, pids, exp));
    }

    let dev = MetalDevice::system_default().unwrap();

    // --- Phase 1: Q4_0 .loopy-pack single-stream parity & speed ---
    let t_load = std::time::Instant::now();
    let q4_w = ModelWeights::open(dev.clone(), &q4_path).unwrap();
    assert!(q4_w.is_packed(), "expected Q4_0 model to load via .loopy-pack");
    let asst_w = AssistantWeights::open(dev.clone(), &asst_path).unwrap();
    println!(
        "[Q4_0 pack] loaded in {:.1} ms, pack={}, pinned={:.2} GB",
        t_load.elapsed().as_secs_f64() * 1000.0,
        q4_w.packed_path().map(|p| p.display().to_string()).unwrap_or_default(),
        q4_w.pinned_bytes() as f64 / 1e9
    );

    let mut engine = Gemma4Engine::from_weights(
        q4_w,
        EngineConfig {
            profile: false,
            ..EngineConfig::default()
        },
    )
    .unwrap();
    let mut assistant = Gemma4Assistant::from_weights(
        asst_w,
        engine.model_config(),
        Arc::clone(engine.pipeline_cache()),
        false,
    )
    .unwrap();

    // 4-run bit-exact determinism on short_qa
    let short_p = &prompts[0].1;
    let short_exp = &prompts[0].2;
    for run in 0..4 {
        engine.reset();
        let pre = engine.prefill(short_p, 512, SamplingMode::Greedy).unwrap();
        let out = engine
            .forward_chain_greedy(pre.next_token_id, short_p.len(), 8)
            .unwrap();
        let mut got = vec![pre.next_token_id];
        got.extend_from_slice(&out.token_ids);
        assert_eq!(got, short_exp[..9], "real Q4_0 chain drifted on run {run}");
    }

    let mut pack_single_tokens: Vec<Vec<u32>> = Vec::with_capacity(prompts.len());
    for (name, pids, exp) in &prompts {
        let off = generate_with_callback(
            &mut engine,
            None,
            pids,
            GenerateConfig {
                max_tokens: 128,
                sampling: SamplingParams::greedy(),
                spec_mode: SpecMode::Off,
                ..Default::default()
            },
            |_| {},
        )
        .unwrap();
        pack_single_tokens.push(off.token_ids.clone());
        let off_match = off.token_ids == *exp;

        let mtp = generate_with_callback(
            &mut engine,
            Some(&mut assistant),
            pids,
            GenerateConfig {
                max_tokens: 128,
                sampling: SamplingParams::greedy(),
                spec_mode: SpecMode::Mtp {
                    draft_len: DEFAULT_MTP_K_MAX,
                },
                draft_conf: DEFAULT_MTP_DRAFT_CONF,
                ..Default::default()
            },
            |_| {},
        )
        .unwrap();
        let mtp_match = mtp.token_ids == *exp;

        let auto = generate_with_callback(
            &mut engine,
            Some(&mut assistant),
            pids,
            GenerateConfig {
                max_tokens: 128,
                sampling: SamplingParams::greedy(),
                spec_mode: SpecMode::Auto,
                ..Default::default()
            },
            |_| {},
        )
        .unwrap();
        let auto_match = auto.token_ids == *exp;

        let suffix = generate_with_callback(
            &mut engine,
            None,
            pids,
            GenerateConfig {
                max_tokens: 128,
                sampling: SamplingParams::greedy(),
                spec_mode: SpecMode::Suffix,
                ..Default::default()
            },
            |_| {},
        )
        .unwrap();
        let mtp_vs_off = mtp.token_ids.iter().zip(off.token_ids.iter()).filter(|(a, b)| a == b).count();
        let auto_vs_off = auto.token_ids.iter().zip(off.token_ids.iter()).filter(|(a, b)| a == b).count();
        let suffix_vs_off = suffix.token_ids.iter().zip(off.token_ids.iter()).filter(|(a, b)| a == b).count();
        let suffix_match = suffix.token_ids == *exp;
        let off_matches = off.token_ids.iter().zip(exp.iter()).filter(|(a, b)| a == b).count();
        let mtp_exp_matches = mtp.token_ids.iter().zip(exp.iter()).filter(|(a, b)| a == b).count();
        let auto_exp_matches = auto.token_ids.iter().zip(exp.iter()).filter(|(a, b)| a == b).count();
        let suffix_exp_matches = suffix.token_ids.iter().zip(exp.iter()).filter(|(a, b)| a == b).count();
        println!(
            "[Q4_0 {name}] pp={:.1} tok/s (ttft={:.1}ms) | Off={:.2} tok/s ({off_matches}/128) | Suffix={:.2} ({suffix_exp_matches}/128, vs_off={suffix_vs_off}/128) | MTP6={:.2} tok/s (accept={:.1}% mean={:.2} {mtp_exp_matches}/128, vs_off={mtp_vs_off}/128) | Auto={:.2} tok/s ({auto_exp_matches}/128, vs_off={auto_vs_off}/128)",
            off.prefill_tok_s,
            off.ttft_ms,
            off.decode_tok_s,
            suffix.decode_tok_s,
            mtp.decode_tok_s,
            mtp.spec_stats.accept_rate() * 100.0,
            mtp.spec_stats.mean_accept_len(),
            auto.decode_tok_s,
        );
        if *name != "long_context" {
            assert_eq!(off_matches, 128, "{name} Off must match baseline 128/128");
            assert_eq!(off.token_ids, mtp.token_ids, "{name} MTP6 must match Off bit-for-bit");
            assert_eq!(off.token_ids, auto.token_ids, "{name} Auto must match Off bit-for-bit");
            assert_eq!(off.token_ids, suffix.token_ids, "{name} Suffix must match Off bit-for-bit");
        } else {
            assert_eq!(off_matches, 128, "long_context Off must match baseline 128/128");
            assert!(mtp_exp_matches >= 125 && mtp_match == (mtp_exp_matches == 128), "long_context MTP6 expected >=125/128, got {mtp_exp_matches}/128");
            assert!(auto_exp_matches >= 125 && auto_match == (auto_exp_matches == 128), "long_context Auto expected >=125/128, got {auto_exp_matches}/128");
            assert!(suffix_exp_matches >= 125 && suffix_match == (suffix_exp_matches == 128), "long_context Suffix expected >=125/128, got {suffix_exp_matches}/128");
        }
        if !off_match {
            for (k, (g, e)) in off.token_ids.iter().zip(exp.iter()).enumerate() {
                if g != e {
                    println!("  -> {name} Off first/diff pos={k}: got={g} exp={e}");
                }
            }
        }
    }

    // Profile 16 decode steps of MTP6 and compare long_context with raw GGUF vs pack
    engine.reset();
    let short_p = &prompts[0].1;
    let (mut sess, _, _, _) = loopy_engine::SpeculativeSession::start(
        &mut engine,
        short_p,
        GenerateConfig {
            max_tokens: 32,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Mtp {
                draft_len: DEFAULT_MTP_K_MAX,
            },
            draft_conf: DEFAULT_MTP_DRAFT_CONF,
            ..Default::default()
        },
    )
    .unwrap();
    engine.clear_profile();
    engine.set_profiling(true);
    while !sess.is_finished() {
        let _ = sess.next_step(&mut engine, Some(&mut assistant)).unwrap();
    }
    println!("\n=== Pack MTP(K=6, conf=0.65) Decode Profile ===\n{}", engine.profile().format_table());
    engine.set_profiling(false);

    // Check long_context prefill logits packed vs raw GGUF
    let lc_p = &prompts[2].1;
    let lc_exp = &prompts[2].2;
    engine.reset();
    let lc_pack_pre = engine.prefill(lc_p, 512, SamplingMode::Logits).unwrap();
    let lc_pack_logits = lc_pack_pre.logits.unwrap();

    drop(engine);

    {
        let raw_w = ModelWeights::open_with_options(
            dev.clone(),
            &q4_path,
            LoadOptions {
                no_pack: true,
                custom_pack_path: None,
            },
        )
        .unwrap();
        let mut raw_eng = Gemma4Engine::from_weights(
            raw_w,
            EngineConfig {
                profile: false,
                ..EngineConfig::default()
            },
        )
        .unwrap();
        let lc_raw_pre = raw_eng.prefill(lc_p, 512, SamplingMode::Logits).unwrap();
        let lc_raw_logits = lc_raw_pre.logits.unwrap();
        println!(
            "[long_context prefill] pack_vs_raw max_diff={:.6} raw_first={} pack_first={} exp_first={}",
            max_abs_diff(&lc_pack_logits, &lc_raw_logits),
            lc_raw_pre.next_token_id,
            lc_pack_pre.next_token_id,
            lc_exp[0],
        );
        let lc_raw_off = generate_with_callback(
            &mut raw_eng,
            None,
            lc_p,
            GenerateConfig {
                max_tokens: 128,
                sampling: SamplingParams::greedy(),
                spec_mode: SpecMode::Off,
                ..Default::default()
            },
            |_| {},
        )
        .unwrap();
        let raw_matches = lc_raw_off.token_ids.iter().zip(lc_exp.iter()).filter(|(a, b)| a == b).count();
        println!("[long_context raw Off] match={raw_matches}/128 decode={:.2} tok/s", lc_raw_off.decode_tok_s);
        drop(raw_eng);
    }

    // --- Phase 2: Q4_0 .loopy-pack BatchGemma4Engine B=8 ---
    let q4_w_b = ModelWeights::open(dev.clone(), &q4_path).unwrap();
    let mut batch8 = BatchGemma4Engine::from_weights(
        q4_w_b,
        BatchEngineConfig {
            max_batch: 8,
            initial_full_kv_capacity: 2048,
            ..Default::default()
        },
    )
    .unwrap();
    let batch_prompts: Vec<&[u32]> = (0..8)
        .map(|i| prompts[i % prompts.len()].1.as_slice())
        .collect();
    let default_chunk = GenerateConfig::default().chunk_size;
    let batch_res = batch8
        .generate_batch_greedy(&batch_prompts, 128, None, &[], default_chunk)
        .unwrap();
    for (i, st) in batch_res.streams.iter().enumerate() {
        let (pname, _, exp) = &prompts[i % prompts.len()];
        let m_base = st.generated.iter().zip(exp.iter()).filter(|(a, b)| a == b).count();
        let m_single = st
            .generated
            .iter()
            .zip(pack_single_tokens[i % prompts.len()].iter())
            .filter(|(a, b)| a == b)
            .count();
        if *pname != "long_context" {
            assert_eq!(m_single, 128, "Batch8 stream {i} ({pname}) diverged from single Off");
        } else {
            assert!(m_base >= 125, "Batch8 long_context stream {i} unexpected drift {m_base}/128");
        }
        println!("  [Batch8 stream {i} ({pname})] vs_baseline={m_base}/128 vs_single_pack={m_single}/128 ttft={:.1}ms", st.ttft_ms);
    }
    let mean_ttft = batch_res.streams.iter().map(|s| s.ttft_ms).sum::<f64>()
        / (batch_res.streams.len() as f64);
    println!(
        "[Q4_0 Batch8] agg_decode={:.2} tok/s (mean_ttft={:.1}ms, decode_wall={:.1}ms, decode_gpu={:.1}ms)",
        batch_res.agg_decode_tok_per_sec,
        mean_ttft,
        batch_res.decode_wall_ms,
        batch_res.decode_gpu_ms
    );
    drop(batch8);

    // --- Phase 2b: Q4_0 .loopy-pack BatchGemma4Engine B=16 ---
    let q4_w_b16 = ModelWeights::open(dev.clone(), &q4_path).unwrap();
    let mut batch16 = BatchGemma4Engine::from_weights(
        q4_w_b16,
        BatchEngineConfig {
            max_batch: 16,
            initial_full_kv_capacity: 2048,
            ..Default::default()
        },
    )
    .unwrap();
    let batch16_prompts: Vec<&[u32]> = (0..16)
        .map(|i| prompts[i % prompts.len()].1.as_slice())
        .collect();
    let batch16_res = batch16
        .generate_batch_greedy(&batch16_prompts, 128, None, &[], default_chunk)
        .unwrap();
    for (i, st) in batch16_res.streams.iter().enumerate() {
        let (pname, _, exp) = &prompts[i % prompts.len()];
        let m_base = st.generated.iter().zip(exp.iter()).filter(|(a, b)| a == b).count();
        let m_single = st
            .generated
            .iter()
            .zip(pack_single_tokens[i % prompts.len()].iter())
            .filter(|(a, b)| a == b)
            .count();
        if *pname != "long_context" {
            assert_eq!(m_single, 128, "Batch16 stream {i} ({pname}) diverged from single Off");
        } else {
            assert!(m_base >= 125, "Batch16 long_context stream {i} unexpected drift {m_base}/128");
        }
        if i < 4 {
            println!("  [Batch16 stream {i} ({pname})] vs_baseline={m_base}/128 vs_single_pack={m_single}/128");
        }
    }
    println!(
        "[Q4_0 Batch16] agg_decode={:.2} tok/s (decode_wall={:.1}ms, decode_gpu={:.1}ms)",
        batch16_res.agg_decode_tok_per_sec,
        batch16_res.decode_wall_ms,
        batch16_res.decode_gpu_ms
    );
    drop(batch16);

    // --- Phase 3: Q2_K parity & speed ---
    if q2_path.exists() {
        let q2_baseline: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(root.join("bench/results/llama_q2_k.json")).unwrap(),
        )
        .unwrap();
        let q2_w = ModelWeights::open(dev.clone(), &q2_path).unwrap();
        assert!(!q2_w.is_packed());
        println!(
            "[Q2_K] loaded raw GGUF pinned={:.2} GB",
            q2_w.pinned_bytes() as f64 / 1e9
        );
        let mut q2_engine = Gemma4Engine::from_weights(
            q2_w,
            EngineConfig {
                profile: false,
                ..EngineConfig::default()
            },
        )
        .unwrap();
        for name in prompt_names {
            let e = &q2_baseline["reference_prompts"][name];
            let pids: Vec<u32> = e["prompt_token_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let exp: Vec<u32> = e["greedy_128_token_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let off = generate_with_callback(
                &mut q2_engine,
                None,
                &pids,
                GenerateConfig {
                    max_tokens: 128,
                    sampling: SamplingParams::greedy(),
                    spec_mode: SpecMode::Off,
                    ..Default::default()
                },
                |_| {},
            )
            .unwrap();
            let q2_matches = off.token_ids.iter().zip(exp.iter()).filter(|(a, b)| a == b).count();
            println!(
                "[Q2_K {name}] pp={:.1} tok/s (ttft={:.1}ms) | Off={:.2} tok/s (match={q2_matches}/128)",
                off.prefill_tok_s, off.ttft_ms, off.decode_tok_s
            );
        }
        drop(q2_engine);

        let q2_w_b = ModelWeights::open(dev, &q2_path).unwrap();
        let mut q2_batch8 = BatchGemma4Engine::from_weights(
            q2_w_b,
            BatchEngineConfig {
                max_batch: 8,
                initial_full_kv_capacity: 2048,
                ..Default::default()
            },
        )
        .unwrap();
        let q2_short_entry = &q2_baseline["reference_prompts"]["short_qa"];
        let q2_short_p: Vec<u32> = q2_short_entry["prompt_token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let q2_short_exp: Vec<u32> = q2_short_entry["greedy_128_token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let q2_prompts = vec![q2_short_p.as_slice(); 8];
        let q2_res = q2_batch8
            .generate_batch_greedy(&q2_prompts, 128, None, &[], default_chunk)
            .unwrap();
        for (i, st) in q2_res.streams.iter().enumerate() {
            let m = st.generated.iter().zip(q2_short_exp.iter()).filter(|(a, b)| a == b).count();
            println!("  [Q2_K Batch8 stream {i}] vs_baseline={m}/128");
        }
        println!(
            "[Q2_K Batch8] agg_decode={:.2} tok/s (decode_wall={:.1}ms)",
            q2_res.agg_decode_tok_per_sec, q2_res.decode_wall_ms
        );
    }
}

struct PleDetRng(u64);

impl PleDetRng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|_| {
                let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn norm(&mut self, len: usize) -> Vec<f32> {
        (0..len)
            .map(|_| {
                let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
                0.9 + (u * 2.0 - 1.0) * 0.15
            })
            .collect()
    }
}

#[derive(Default)]
struct PleFixtureFaults {
    omit_ple_tok: bool,
    bad_model_proj_shape: bool,
    bad_proj_norm_len: bool,
    bad_inp_gate_shape: bool,
    omit_post_norm_l1: bool,
    with_moe: bool,
    shared_kv_override: Option<u32>,
    ple_tok_type_override: Option<GgmlType>,
    ple_proj_type_override: Option<GgmlType>,
    inp_gate_type_override: Option<GgmlType>,
}

fn build_mini_gemma4_edge_ple_gguf(
    quantized: bool,
    ple_dim: usize,
    faults: PleFixtureFaults,
) -> Vec<u8> {
    let d = 256usize;
    let ff = 256usize;
    let n_heads = 4usize;
    let n_kv = 2usize;
    let hd_swa = 32usize;
    let hd_full = 64usize;
    let is_swa = [true, false, true, false];
    let n_layers = is_swa.len();
    let total_ple = n_layers * ple_dim;
    let vocab = 256usize;
    let shared_kv_layers = faults.shared_kv_override.unwrap_or(2);
    let has_own_kv = |i: usize| i < n_layers - (shared_kv_layers as usize);
    let dense_ty = if quantized { GgmlType::Q4_K } else { GgmlType::F32 };
    let ple_tok_ty = faults
        .ple_tok_type_override
        .unwrap_or(if quantized { GgmlType::Q6_K } else { GgmlType::F32 });
    let ple_proj_ty = faults
        .ple_proj_type_override
        .unwrap_or(if quantized { GgmlType::BF16 } else { GgmlType::F32 });
    let pick_dense = |cols: usize| {
        if !quantized {
            GgmlType::F32
        } else if cols.is_multiple_of(256) {
            GgmlType::Q4_K
        } else {
            GgmlType::Q8_0
        }
    };

    let mut b = GgufBuilder::new()
        .kv_str("general.architecture", "gemma4")
        .kv_str("general.name", "mini-gemma4-edge-ple")
        .kv_u32("gemma4.block_count", n_layers as u32)
        .kv_u32("gemma4.context_length", 512)
        .kv_u32("gemma4.embedding_length", d as u32)
        .kv_u32("gemma4.feed_forward_length", ff as u32)
        .kv_u32("gemma4.attention.head_count", n_heads as u32)
        .kv_array("gemma4.attention.head_count_kv", GgufArray::I32(vec![n_kv as i32; n_layers]))
        .kv_u32("gemma4.attention.key_length", hd_full as u32)
        .kv_u32("gemma4.attention.value_length", hd_full as u32)
        .kv_u32("gemma4.attention.key_length_swa", hd_swa as u32)
        .kv_u32("gemma4.attention.value_length_swa", hd_swa as u32)
        .kv_u32("gemma4.rope.dimension_count", hd_full as u32)
        .kv_u32("gemma4.rope.dimension_count_swa", hd_swa as u32)
        .kv_f32("gemma4.rope.freq_base", 1_000_000.0)
        .kv_f32("gemma4.rope.freq_base_swa", 10_000.0)
        .kv_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6)
        .kv_f32("gemma4.final_logit_softcapping", 30.0)
        .kv_u32("gemma4.attention.sliding_window", 64)
        .kv_u32("gemma4.attention.shared_kv_layers", shared_kv_layers)
        .kv_u32("gemma4.embedding_length_per_layer_input", ple_dim as u32)
        .kv_array("gemma4.attention.sliding_window_pattern", GgufArray::Bool(is_swa.to_vec()));
    if faults.with_moe {
        b = b
            .kv_u32("gemma4.expert_count", 4)
            .kv_u32("gemma4.expert_used_count", 2)
            .kv_u32("gemma4.expert_feed_forward_length", 64);
    }

    let mut rng = PleDetRng(0xE4B0_BEEF_1234_5678);
    let toks: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
    b = b
        .kv_str("tokenizer.ggml.model", "gpt2")
        .kv_array("tokenizer.ggml.tokens", GgufArray::String(toks))
        .kv_array("tokenizer.ggml.scores", GgufArray::F32(vec![-1.0; vocab]))
        .kv_array("tokenizer.ggml.token_type", GgufArray::I32(vec![1; vocab]))
        .kv_u32("tokenizer.ggml.bos_token_id", 2)
        .kv_u32("tokenizer.ggml.eos_token_id", 1);

    b.add_f32_tensor("output_norm.weight", &[d as u64], &rng.norm(d));
    let emb = rng.vec(d * vocab, 0.2);
    b.add_quantized_tensor("token_embd.weight", &[d as u64, vocab as u64], dense_ty, &emb);

    if !faults.omit_ple_tok {
        if ple_tok_ty == GgmlType::Q5_K {
            let block_bytes = ple_tok_ty.row_byte_size(total_ple as u64).unwrap() * vocab;
            b.add_raw_tensor(
                "per_layer_token_embd.weight",
                &[total_ple as u64, vocab as u64],
                ple_tok_ty,
                vec![0u8; block_bytes],
            );
        } else {
            let ptok = rng.vec(total_ple * vocab, 0.2);
            b.add_quantized_tensor(
                "per_layer_token_embd.weight",
                &[total_ple as u64, vocab as u64],
                ple_tok_ty,
                &ptok,
            );
        }
    }
    let proj_rows = if faults.bad_model_proj_shape {
        total_ple - ple_dim
    } else {
        total_ple
    };
    let pproj = rng.vec(d * proj_rows, 0.08);
    b.add_quantized_tensor(
        "per_layer_model_proj.weight",
        &[d as u64, proj_rows as u64],
        ple_proj_ty,
        &pproj,
    );
    let pnorm_len = if faults.bad_proj_norm_len { ple_dim - 1 } else { ple_dim };
    b.add_f32_tensor("per_layer_proj_norm.weight", &[pnorm_len as u64], &rng.norm(pnorm_len));

    let scales = [0.73f32, 1.15, 0.85, 1.25];
    for (i, &swa) in is_swa.iter().enumerate() {
        let hd = if swa { hd_swa } else { hd_full };
        let q_out = n_heads * hd;
        let kv_out = n_kv * hd;
        b.add_f32_tensor(format!("blk.{i}.attn_norm.weight"), &[d as u64], &rng.norm(d));
        b.add_quantized_tensor(
            format!("blk.{i}.attn_q.weight"),
            &[d as u64, q_out as u64],
            dense_ty,
            &rng.vec(d * q_out, 0.1),
        );
        b.add_f32_tensor(format!("blk.{i}.attn_q_norm.weight"), &[hd as u64], &rng.norm(hd));
        if has_own_kv(i) {
            b.add_quantized_tensor(
                format!("blk.{i}.attn_k.weight"),
                &[d as u64, kv_out as u64],
                dense_ty,
                &rng.vec(d * kv_out, 0.1),
            );
            b.add_f32_tensor(format!("blk.{i}.attn_k_norm.weight"), &[hd as u64], &rng.norm(hd));
            if swa || shared_kv_layers == 0 {
                b.add_quantized_tensor(
                    format!("blk.{i}.attn_v.weight"),
                    &[d as u64, kv_out as u64],
                    dense_ty,
                    &rng.vec(d * kv_out, 0.1),
                );
            }
        }
        b.add_quantized_tensor(
            format!("blk.{i}.attn_output.weight"),
            &[q_out as u64, d as u64],
            pick_dense(q_out),
            &rng.vec(q_out * d, 0.1),
        );
        b.add_f32_tensor(format!("blk.{i}.post_attention_norm.weight"), &[d as u64], &rng.norm(d));
        b.add_f32_tensor(format!("blk.{i}.ffn_norm.weight"), &[d as u64], &rng.norm(d));
        b.add_quantized_tensor(
            format!("blk.{i}.ffn_gate.weight"),
            &[d as u64, ff as u64],
            dense_ty,
            &rng.vec(d * ff, 0.08),
        );
        b.add_quantized_tensor(
            format!("blk.{i}.ffn_up.weight"),
            &[d as u64, ff as u64],
            dense_ty,
            &rng.vec(d * ff, 0.08),
        );
        b.add_quantized_tensor(
            format!("blk.{i}.ffn_down.weight"),
            &[ff as u64, d as u64],
            dense_ty,
            &rng.vec(ff * d, 0.08),
        );
        b.add_f32_tensor(format!("blk.{i}.post_ffw_norm.weight"), &[d as u64], &rng.norm(d));
        b.add_f32_tensor(format!("blk.{i}.layer_output_scale.weight"), &[1], &[scales[i]]);

        if faults.with_moe {
            b.add_f32_tensor(format!("blk.{i}.ffn_gate_inp.scale"), &[d as u64], &rng.norm(d));
            b.add_f32_tensor(format!("blk.{i}.ffn_gate_inp.weight"), &[d as u64, 4], &rng.vec(d * 4, 0.1));
            b.add_f32_tensor(format!("blk.{i}.pre_ffw_norm_2.weight"), &[d as u64], &rng.norm(d));
            b.add_f32_tensor(format!("blk.{i}.post_ffw_norm_1.weight"), &[d as u64], &rng.norm(d));
            b.add_f32_tensor(format!("blk.{i}.post_ffw_norm_2.weight"), &[d as u64], &rng.norm(d));
            b.add_quantized_tensor(
                format!("blk.{i}.ffn_gate_exps.weight"),
                &[d as u64, 64, 4],
                GgmlType::Q4_0,
                &rng.vec(d * 64 * 4, 0.05),
            );
            b.add_quantized_tensor(
                format!("blk.{i}.ffn_up_exps.weight"),
                &[d as u64, 64, 4],
                GgmlType::Q4_0,
                &rng.vec(d * 64 * 4, 0.05),
            );
            b.add_quantized_tensor(
                format!("blk.{i}.ffn_down_exps.weight"),
                &[64, d as u64, 4],
                GgmlType::Q4_0,
                &rng.vec(64 * d * 4, 0.05),
            );
            b.add_f32_tensor(format!("blk.{i}.ffn_down_exps.scale"), &[4], &[1.0; 4]);
        }

        let ig_out = if faults.bad_inp_gate_shape && i == 0 {
            ple_dim / 2
        } else {
            ple_dim
        };
        let ig_ty = faults.inp_gate_type_override.unwrap_or(dense_ty);
        if ig_ty == GgmlType::IQ4_NL {
            let block_bytes = ig_ty.row_byte_size(d as u64).unwrap() * ig_out;
            b.add_raw_tensor(
                format!("blk.{i}.inp_gate.weight"),
                &[d as u64, ig_out as u64],
                ig_ty,
                vec![0u8; block_bytes],
            );
        } else {
            b.add_quantized_tensor(
                format!("blk.{i}.inp_gate.weight"),
                &[d as u64, ig_out as u64],
                ig_ty,
                &rng.vec(d * ig_out, 0.08),
            );
        }
        b.add_quantized_tensor(
            format!("blk.{i}.proj.weight"),
            &[ple_dim as u64, d as u64],
            faults.ple_proj_type_override.unwrap_or_else(|| pick_dense(ple_dim)),
            &rng.vec(ple_dim * d, 0.08),
        );
        if !(faults.omit_post_norm_l1 && i == 1) {
            b.add_f32_tensor(format!("blk.{i}.post_norm.weight"), &[d as u64], &rng.norm(d));
        }
    }
    b.build()
}

fn cpu_rms_norm(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let mean_sq = x.iter().map(|v| v * v).sum::<f64>() / (x.len() as f64);
    let inv = 1.0 / (mean_sq + eps).sqrt();
    x.iter().zip(w).map(|(v, wi)| v * inv * wi).collect()
}

fn cpu_matvec(w: &[f32], x: &[f64], n_rows: usize, n_cols: usize) -> Vec<f64> {
    (0..n_rows)
        .map(|r| {
            let row = &w[r * n_cols..(r + 1) * n_cols];
            row.iter().zip(x).map(|(&wv, &xv)| (wv as f64) * xv).sum()
        })
        .collect()
}

fn cpu_gelu_tanh(x: f64) -> f64 {
    let k0 = 0.797_884_560_802_865_4_f64;
    let inner = (k0 * (x + 0.044_715 * x * x * x)).clamp(-15.0, 15.0);
    0.5 * x * (1.0 + inner.tanh())
}

fn cpu_gemma4_edge_ple_last_logits(gguf: &GgufFile, tokens: &[u32]) -> Vec<f32> {
    let cfg = loopy_core::GemmaConfig::from_gguf(gguf).unwrap();
    let d = cfg.hidden_size;
    let ff = cfg.feed_forward_length;
    let p = cfg.embedding_length_per_layer_input;
    let nl = cfg.n_layers;
    let total_p = nl * p;
    let eps = cfg.rms_norm_eps as f64;
    let t_len = tokens.len();

    let tok_embd = gguf.dequantize_tensor("token_embd.weight").unwrap();
    let ptok_embd = gguf.dequantize_tensor("per_layer_token_embd.weight").unwrap();
    let pproj_w = gguf.dequantize_tensor("per_layer_model_proj.weight").unwrap();
    let pproj_norm: Vec<f64> = gguf
        .dequantize_tensor("per_layer_proj_norm.weight")
        .unwrap()
        .into_iter()
        .map(|v| v as f64)
        .collect();
    let out_norm: Vec<f64> = gguf
        .dequantize_tensor("output_norm.weight")
        .unwrap()
        .into_iter()
        .map(|v| v as f64)
        .collect();

    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    let tok_scale = (d as f64).sqrt();
    let ple_tok_scale = (p as f64).sqrt() * inv_sqrt2;
    let mut h: Vec<Vec<f64>> = tokens
        .iter()
        .map(|&tok| {
            let row = &tok_embd[(tok as usize) * d..(tok as usize + 1) * d];
            row.iter().map(|&v| (v as f64) * tok_scale).collect()
        })
        .collect();
    let ple: Vec<Vec<Vec<f64>>> = (0..t_len)
        .map(|t| {
            let tok = tokens[t] as usize;
            let raw_t = &ptok_embd[tok * total_p..(tok + 1) * total_p];
            let proj = cpu_matvec(&pproj_w, &h[t], total_p, d);
            (0..nl)
                .map(|il| {
                    let s = il * p;
                    let n = cpu_rms_norm(&proj[s..s + p], &pproj_norm, eps * (d as f64));
                    (0..p)
                        .map(|c| (raw_t[s + c] as f64) * ple_tok_scale + n[c] * inv_sqrt2)
                        .collect()
                })
                .collect()
        })
        .collect();

    let mut kv_k: Vec<Vec<Vec<f64>>> = vec![Vec::new(); nl];
    let mut kv_v: Vec<Vec<Vec<f64>>> = vec![Vec::new(); nl];
    let ones_v = |len: usize| vec![1.0f64; len];

    for il in 0..nl {
        let lc = &cfg.layers[il];
        let hd = lc.head_dim;
        let q_dim = lc.n_heads * hd;
        let kv_dim = lc.n_kv_heads * hd;
        let attn_norm: Vec<f64> = gguf.dequantize_tensor(&format!("blk.{il}.attn_norm.weight")).unwrap().into_iter().map(|v| v as f64).collect();
        let wq = gguf.dequantize_tensor(&format!("blk.{il}.attn_q.weight")).unwrap();
        let q_norm: Vec<f64> = gguf.dequantize_tensor(&format!("blk.{il}.attn_q_norm.weight")).unwrap().into_iter().map(|v| v as f64).collect();
        let wo = gguf.dequantize_tensor(&format!("blk.{il}.attn_output.weight")).unwrap();
        let pan: Vec<f64> = gguf.dequantize_tensor(&format!("blk.{il}.post_attention_norm.weight")).unwrap().into_iter().map(|v| v as f64).collect();
        let fnrm: Vec<f64> = gguf.dequantize_tensor(&format!("blk.{il}.ffn_norm.weight")).unwrap().into_iter().map(|v| v as f64).collect();
        let wfg = gguf.dequantize_tensor(&format!("blk.{il}.ffn_gate.weight")).unwrap();
        let wfu = gguf.dequantize_tensor(&format!("blk.{il}.ffn_up.weight")).unwrap();
        let wfd = gguf.dequantize_tensor(&format!("blk.{il}.ffn_down.weight")).unwrap();
        let pfn: Vec<f64> = gguf.dequantize_tensor(&format!("blk.{il}.post_ffw_norm.weight")).unwrap().into_iter().map(|v| v as f64).collect();
        let los = gguf.dequantize_tensor(&format!("blk.{il}.layer_output_scale.weight")).unwrap()[0] as f64;
        let wig = gguf.dequantize_tensor(&format!("blk.{il}.inp_gate.weight")).unwrap();
        let wpr = gguf.dequantize_tensor(&format!("blk.{il}.proj.weight")).unwrap();
        let ppn: Vec<f64> = gguf.dequantize_tensor(&format!("blk.{il}.post_norm.weight")).unwrap().into_iter().map(|v| v as f64).collect();

        let rope_neox = |v: &mut [f64], pos: usize| {
            let half = hd / 2;
            let theta = lc.rope_theta as f64;
            for i in 0..(lc.rope_dim / 2) {
                let freq = 1.0 / theta.powf((2 * i) as f64 / lc.rope_dim as f64);
                let ang = (pos as f64) * freq;
                let (s, c) = ang.sin_cos();
                let x0 = v[i];
                let x1 = v[i + half];
                v[i] = x0 * c - x1 * s;
                v[i + half] = x0 * s + x1 * c;
            }
        };

        let src_l = lc.kv_source_layer.unwrap_or(il);
        let wk_opt = (lc.kv_source_layer.is_none()).then(|| gguf.dequantize_tensor(&format!("blk.{il}.attn_k.weight")).unwrap());
        let kn_opt = (lc.kv_source_layer.is_none()).then(|| gguf.dequantize_tensor(&format!("blk.{il}.attn_k_norm.weight")).unwrap().into_iter().map(|v| v as f64).collect::<Vec<_>>());
        let wv_opt = (lc.kv_source_layer.is_none() && !lc.k_eq_v).then(|| gguf.dequantize_tensor(&format!("blk.{il}.attn_v.weight")).unwrap());
        let v_ones = ones_v(hd);

        let mut next_h = Vec::with_capacity(t_len);
        for t in 0..t_len {
            let xn = cpu_rms_norm(&h[t], &attn_norm, eps);
            let mut q = cpu_matvec(&wq, &xn, q_dim, d);
            for head in 0..lc.n_heads {
                let sl = &mut q[head * hd..(head + 1) * hd];
                let normed = cpu_rms_norm(sl, &q_norm, eps);
                sl.copy_from_slice(&normed);
                rope_neox(sl, t);
            }
            if let (Some(wk), Some(kn)) = (&wk_opt, &kn_opt) {
                let k_raw = cpu_matvec(wk, &xn, kv_dim, d);
                let v_raw = wv_opt.as_ref().map(|wv| cpu_matvec(wv, &xn, kv_dim, d)).unwrap_or_else(|| k_raw.clone());
                let mut k_cur = k_raw;
                let mut v_cur = v_raw;
                for kh in 0..lc.n_kv_heads {
                    let ks = &mut k_cur[kh * hd..(kh + 1) * hd];
                    let knorm = cpu_rms_norm(ks, kn, eps);
                    ks.copy_from_slice(&knorm);
                    rope_neox(ks, t);
                    let vs = &mut v_cur[kh * hd..(kh + 1) * hd];
                    let vnorm = cpu_rms_norm(vs, &v_ones, eps);
                    vs.copy_from_slice(&vnorm);
                }
                kv_k[il].push(k_cur);
                kv_v[il].push(v_cur);
            }
            let ratio = lc.n_heads / lc.n_kv_heads;
            let mut attn_res = vec![0.0f64; q_dim];
            let k_start = lc.sliding_window.map(|w| (t + 1).saturating_sub(w)).unwrap_or(0);
            for head in 0..lc.n_heads {
                let kh = head / ratio;
                let qh = &q[head * hd..(head + 1) * hd];
                let mut scores = Vec::with_capacity(t + 1 - k_start);
                for kt in k_start..=t {
                    let kvec = &kv_k[src_l][kt][kh * hd..(kh + 1) * hd];
                    scores.push(qh.iter().zip(kvec).map(|(a, b)| a * b).sum::<f64>());
                }
                let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
                let z: f64 = exps.iter().sum();
                for (j, (k_tok, v_tok)) in kv_k[src_l][k_start..=t]
                    .iter()
                    .zip(&kv_v[src_l][k_start..=t])
                    .enumerate()
                {
                    let prob = exps[j] / z;
                    let vvec = &v_tok[kh * hd..(kh + 1) * hd];
                    let _ = k_tok;
                    for c in 0..hd {
                        attn_res[head * hd + c] += prob * vvec[c];
                    }
                }
            }
            let o = cpu_matvec(&wo, &attn_res, d, q_dim);
            let on = cpu_rms_norm(&o, &pan, eps);
            let attn_out: Vec<f64> = h[t].iter().zip(&on).map(|(a, b)| a + b).collect();

            let fn_in = cpu_rms_norm(&attn_out, &fnrm, eps);
            let fg = cpu_matvec(&wfg, &fn_in, ff, d);
            let fu = cpu_matvec(&wfu, &fn_in, ff, d);
            let inter: Vec<f64> = fg.iter().zip(&fu).map(|(&g, &u)| cpu_gelu_tanh(g) * u).collect();
            let fd = cpu_matvec(&wfd, &inter, d, ff);
            let fdn = cpu_rms_norm(&fd, &pfn, eps);
            let pe_in: Vec<f64> = attn_out.iter().zip(&fdn).map(|(a, b)| a + b).collect();

            let gate_raw = cpu_matvec(&wig, &pe_in, p, d);
            let gated: Vec<f64> = gate_raw.iter().zip(&ple[t][il]).map(|(&g, &pv)| cpu_gelu_tanh(g) * pv).collect();
            let ple_out = cpu_matvec(&wpr, &gated, d, p);
            let ple_n = cpu_rms_norm(&ple_out, &ppn, eps);
            let final_t: Vec<f64> = pe_in.iter().zip(&ple_n).map(|(a, b)| (a + b) * los).collect();
            next_h.push(final_t);
        }
        h = next_h;
    }

    let final_h = cpu_rms_norm(h.last().unwrap(), &out_norm, eps);
    let raw_logits = cpu_matvec(&tok_embd, &final_h, cfg.vocab_size, d);
    raw_logits.into_iter().map(|v| (30.0 * (v / 30.0).tanh()) as f32).collect()
}

#[test]
fn test_gemma4_edge_ple_parity_batch_and_validation() {
    let dev = MetalDevice::system_default().expect("Metal device required");

    // 1. Validation rejects missing/mismatched PLE weights and MoE+PLE hybrid.
    for (label, ple_dim, faults, expected) in [
        ("omit_ple_tok", 64, PleFixtureFaults { omit_ple_tok: true, ..Default::default() }, &["per_layer_token_embd.weight"][..]),
        ("bad_model_proj_shape", 64, PleFixtureFaults { bad_model_proj_shape: true, ..Default::default() }, &["per_layer_model_proj.weight"][..]),
        ("bad_proj_norm_len", 64, PleFixtureFaults { bad_proj_norm_len: true, ..Default::default() }, &["per_layer_proj_norm.weight"][..]),
        ("bad_inp_gate_shape", 64, PleFixtureFaults { bad_inp_gate_shape: true, ..Default::default() }, &["blk.0.inp_gate.weight"][..]),
        ("omit_post_norm_l1", 64, PleFixtureFaults { omit_post_norm_l1: true, ..Default::default() }, &["blk.1.post_norm.weight"][..]),
        ("unsupported_q5k_ple_embd", 256, PleFixtureFaults { ple_tok_type_override: Some(GgmlType::Q5_K), ..Default::default() }, &["per_layer_token_embd.weight", "Q5K"][..]),
        ("unsupported_iq4nl_inp_gate", 64, PleFixtureFaults { inp_gate_type_override: Some(GgmlType::IQ4_NL), ..Default::default() }, &["blk.0.inp_gate.weight", "IQ4NL"][..]),
        ("misaligned_bf16_proj", 65, PleFixtureFaults { ple_proj_type_override: Some(GgmlType::BF16), ..Default::default() }, &["blk.0.proj.weight", "BF16", "65"][..]),
    ] {
        let gguf = Arc::new(GgufFile::from_bytes(build_mini_gemma4_edge_ple_gguf(false, ple_dim, faults)).unwrap());
        let err = ModelWeights::from_gguf(dev.clone(), gguf)
            .err()
            .unwrap_or_else(|| panic!("expected ModelWeights error for {label}"))
            .to_string();
        for needle in expected {
            assert!(err.contains(needle), "{label}: expected error containing {needle:?}, got: {err}");
        }
    }
    let moe_gguf = Arc::new(GgufFile::from_bytes(build_mini_gemma4_edge_ple_gguf(false, 64, PleFixtureFaults { with_moe: true, ..Default::default() })).unwrap());
    let moe_w = ModelWeights::from_gguf(dev.clone(), moe_gguf).unwrap();
    assert!(Gemma4Engine::from_weights(moe_w, EngineConfig { precompile_shaders: false, ..Default::default() }).is_err());

    // 2. Exact F32 parity against f64 CPU reference across n_tok = 1, 4, and 12 in both
    //    split-chunk (8) and single-chunk (16, exercising LastLayerRows::Last) prefills,
    //    plus prefix-cached suffix > 8 tokens.
    let f32_gguf = Arc::new(GgufFile::from_bytes(build_mini_gemma4_edge_ple_gguf(false, 64, PleFixtureFaults::default())).unwrap());
    let f32_w = ModelWeights::from_gguf(dev.clone(), f32_gguf.clone()).unwrap();
    let mut f32_eng = Gemma4Engine::from_weights(f32_w, EngineConfig { precompile_shaders: false, ..Default::default() }).unwrap();
    for (prompt, chunk_size) in [
        (vec![5u32], 8usize),
        (vec![5u32, 11, 23, 47], 8),
        (vec![3u32, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43], 8),
        (vec![3u32, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43], 16),
    ] {
        f32_eng.reset();
        let out = f32_eng.prefill(&prompt, chunk_size, SamplingMode::Logits).unwrap();
        let got = out.logits.unwrap();
        let exp = cpu_gemma4_edge_ple_last_logits(&f32_gguf, &prompt);
        let diff = max_abs_diff(&got, &exp);
        eprintln!("F32 PLE n_tok={} chunk={chunk_size} max_abs_diff={diff:.6}", prompt.len());
        let tol = if chunk_size > 8 && prompt.len() > 8 { 0.02 } else { 0.005 };
        assert!(diff < tol, "F32 PLE n_tok={} chunk={chunk_size} max_abs_diff={diff}", prompt.len());
        assert_eq!(greedy_argmax(&got), greedy_argmax(&exp), "F32 PLE argmax mismatch at n_tok={} chunk={chunk_size}", prompt.len());
    }
    let cache_base = vec![3u32, 7, 11];
    let cache_full = vec![3u32, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43];
    let exp_full = cpu_gemma4_edge_ple_last_logits(&f32_gguf, &cache_full);
    f32_eng.reset();
    let _ = f32_eng.prefill_with_prefix_cache(&cache_base, 16, SamplingMode::Logits).unwrap();
    let (cached_out, reused) = f32_eng.prefill_with_prefix_cache(&cache_full, 16, SamplingMode::Logits).unwrap();
    assert_eq!(reused, cache_base.len());
    let cached_diff = max_abs_diff(cached_out.logits.as_ref().unwrap(), &exp_full);
    assert!(cached_diff < 0.02, "F32 PLE cached suffix > 8 max_abs_diff={cached_diff}");

    // Non-shared-KV fixture exercises forward_chain_greedy (indirect_pos = true).
    let ns_gguf = Arc::new(GgufFile::from_bytes(build_mini_gemma4_edge_ple_gguf(false, 64, PleFixtureFaults { shared_kv_override: Some(0), ..Default::default() })).unwrap());
    let ns_w = ModelWeights::from_gguf(dev.clone(), ns_gguf).unwrap();
    let mut ns_eng = Gemma4Engine::from_weights(ns_w, EngineConfig { precompile_shaders: false, ..Default::default() }).unwrap();
    assert!(ns_eng.supports_indirect_decode());
    let ns_prompt = [5u32, 11, 23];
    let pf_ns = ns_eng.prefill(&ns_prompt, 16, SamplingMode::Greedy).unwrap();
    assert!(ns_eng.forward_chain_greedy(9999, ns_prompt.len(), 2).is_err());
    let chain = ns_eng.forward_chain_greedy(pf_ns.next_token_id, ns_prompt.len(), 4).unwrap();
    ns_eng.reset();
    let pf_ref = ns_eng.prefill(&ns_prompt, 16, SamplingMode::Greedy).unwrap();
    let mut cur = pf_ref.next_token_id;
    let mut step_toks = Vec::new();
    for step in 0..4 {
        let out = ns_eng.forward_window(&[cur], ns_prompt.len() + step, SamplingMode::Greedy).unwrap();
        cur = out.token_ids[0];
        step_toks.push(cur);
    }
    assert_eq!(chain.token_ids, step_toks, "PLE indirect decode chain must match step-by-step forward_window");

    // 3. Quantized Q6_K/BF16/Q4_K model (ple_dim=256 matches E4B dtypes): prefill (n=12), indirect decode, and BatchGemma4Engine parity.
    let q_bytes = build_mini_gemma4_edge_ple_gguf(true, 256, PleFixtureFaults::default());
    let q_gguf = Arc::new(GgufFile::from_bytes(q_bytes).unwrap());
    let q_w = ModelWeights::from_gguf(dev.clone(), q_gguf.clone()).unwrap();
    let mut q_eng = Gemma4Engine::from_weights(q_w, EngineConfig { precompile_shaders: false, ..Default::default() }).unwrap();
    let p1 = [5u32, 11, 23, 47, 53, 59, 61, 67, 71, 73, 79, 83];
    let p2 = [9u32, 14, 21, 35, 42];
    let gen1 = generate_with_callback(
        &mut q_eng,
        None,
        &p1,
        GenerateConfig { max_tokens: 6, spec_mode: SpecMode::Off, ..Default::default() },
        |_| {},
    )
    .unwrap();
    let gen2 = generate_with_callback(
        &mut q_eng,
        None,
        &p2,
        GenerateConfig { max_tokens: 6, spec_mode: SpecMode::Off, ..Default::default() },
        |_| {},
    )
    .unwrap();
    // Verify step-by-step forward_window matches prefill on p1.
    q_eng.reset();
    let pf_l = q_eng.prefill(&p1, 8, SamplingMode::Logits).unwrap().logits.unwrap();
    q_eng.reset();
    let mut step_l = Vec::new();
    for (i, &tok) in p1.iter().enumerate() {
        step_l = q_eng.forward_window(&[tok], i, SamplingMode::Logits).unwrap().logits.unwrap();
    }
    assert!(max_abs_diff(&pf_l, &step_l) < 0.05, "quantized PLE prefill vs step diff={}", max_abs_diff(&pf_l, &step_l));

    let qb_w = ModelWeights::from_gguf(dev.clone(), q_gguf).unwrap();
    let mut batch = BatchGemma4Engine::from_weights(
        qb_w,
        BatchEngineConfig { max_batch: 2, initial_full_kv_capacity: 128, precompile_shaders: false, ..Default::default() },
    )
    .unwrap();
    let bres = batch.generate_batch_greedy(&[&p1, &p2], 6, None, &[], 8).unwrap();
    assert_eq!(bres.streams[0].generated, gen1.token_ids);
    assert_eq!(bres.streams[1].generated, gen2.token_ids);

    // 4. Metal kernel validation rejects unaligned/short/OOB views and invalid dimensions.
    let cache = loopy_metal::PipelineCache::new(dev.clone());
    let k = loopy_metal::LoopyKernels::new(Arc::new(cache), false);
    let buf16 = dev.alloc_shared_zeroed(16, Some("ple_val_16")).unwrap();
    let forged = loopy_metal::BufferView { buffer: buf16.clone(), offset: 4, len: 16 };
    let unaligned = loopy_metal::BufferView { buffer: buf16.clone(), offset: 2, len: 8 };
    let ok_view = buf16.view(0, 16);
    let cmd = loopy_metal::CommandBatch::begin_concurrent(&dev, None, Some("ple_val")).unwrap();
    assert!(k.ple_norm_add(&cmd, &forged, &ok_view, &ok_view, 4, 1, 1, 1e-3, 0.7).is_err());
    assert!(k.ple_norm_add(&cmd, &unaligned, &ok_view, &ok_view, 2, 1, 1, 1e-3, 0.7).is_err());
    assert!(k.ple_norm_add(&cmd, &ok_view, &ok_view, &ok_view, 4, 1, 1, f32::NAN, 0.7).is_err());
    assert!(k.ple_gelu_mul(&cmd, &forged, &ok_view, 1, 0, 4, 1).is_err());
    assert!(k.ple_gelu_mul(&cmd, &ok_view, &ok_view, 1, 1, 4, 1).is_err());
}
