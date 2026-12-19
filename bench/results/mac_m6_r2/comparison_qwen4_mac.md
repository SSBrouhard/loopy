# loopy vs llama.cpp Benchmark Comparison

- Timestamp (UTC): `2026-12-18T20:31:46.008906+00:00`
- Model: `/Users/admin/.cache/loopy/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf`
- Assistant MTP model: `built-in (nextn_predict_layers)`
- Greedy parity reference: `bench/results/mac_m6/llama_qwen4_mac_baseline.json`
- Precision reference: `bench/results/mac/qwen4_iq2xs_f64_reference.json` (Ref Parity column)
- Interleaved rounds: `3`
- Max generated tokens per prompt: `128`
- Draft length: `native defaults (loopy K_max=6, or 3 for MoE models with IQ-quantized experts; suffix=4; llama.cpp 3)`

## Synthetic Throughput (Median Across Interleaved Rounds)

| Case | llama.cpp tok/s | loopy tok/s | Speedup | llama.cpp ms | loopy ms | loopy GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp128` | 266.93 | 485.38 | 1.82x | 479.53 | 263.71 | 48.4 |
| `pp512` | 318.42 | 542.44 | 1.70x | 1607.95 | 943.88 | 13.5 |
| `pp2048` | 427.96 | 466.92 | 1.09x | 4785.53 | 4386.20 | 2.9 |
| `tg128` | 42.74 | 51.58 | 1.21x | 2994.99 | 2481.79 | 116.3 |
| `tg256` | 42.67 | 51.47 | 1.21x | 5999.49 | 4974.22 | 116.1 |

## End-to-End Prompt Suite (Median Across Interleaved Rounds)

| Prompt | Engine / Spec | Prompt Toks | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Mean Accept | Accept Rate | Peak RSS (GB) | Greedy Parity | Ref Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `short_qa` | `llama:none` | 36 | 448.4 | 82.2 | 42.38 | 1.00 | 0.0% | 12.76 | PASS 128/128 | DIFF @92 (m 0.10, gap 0.10) near-tie |
| `short_qa` | `llama:ngram-simple` | 36 | 396.0 | 91.8 | 44.34 | 1.00 | 0.0% | 12.73 | PASS 128/128 | DIFF @92 (m 0.10, gap 0.10) near-tie |
| `short_qa` | `llama:draft-mtp` | 36 | 482.5 | 77.4 | 47.50 | 2.29 | 43.9% | 13.26 | PASS 128/128 | DIFF @92 (m 0.10, gap 0.10) near-tie |
| `short_qa` | `loopy:off` | 36 | 131.3 | 274.2 | 51.54 | 1.00 | 0.0% | 0.84 | FAIL 92/128 @92 (28495!=41776) | MATCH 128/128 |
| `short_qa` | `loopy:mtp` | 36 | 136.1 | 264.5 | 77.52 | 1.90 | 89.6% | 0.87 | FAIL 92/128 @92 (28495!=41776) | MATCH 128/128 |
| `short_qa` | `loopy:auto` | 36 | 150.1 | 239.9 | 77.41 | 1.90 | 89.6% | 1.05 | FAIL 92/128 @92 (28495!=41776) | MATCH 128/128 |
| `code_refactor` | `llama:none` | 571 | 1810.3 | 316.1 | 42.97 | 1.00 | 0.0% | 12.76 | PASS 128/128 | DIFF @103 (m 0.38, gap 0.38) |
| `code_refactor` | `llama:ngram-simple` | 571 | 1410.1 | 406.0 | 36.55 | 1.06 | 7.3% | 12.73 | PASS 128/128 | DIFF @103 (m 0.38, gap 0.38) |
| `code_refactor` | `llama:draft-mtp` | 571 | 1532.8 | 373.6 | 52.78 | 2.51 | 52.4% | 13.26 | PASS 128/128 | DIFF @103 (m 0.38, gap 0.38) |
| `code_refactor` | `loopy:off` | 571 | 1116.6 | 511.4 | 51.34 | 1.00 | 0.0% | 0.84 | FAIL 103/128 @103 (2490!=12966) | MATCH 128/128 |
| `code_refactor` | `loopy:mtp` | 571 | 1159.1 | 492.6 | 70.82 | 1.77 | 77.1% | 0.87 | FAIL 103/128 @103 (2490!=12966) | MATCH 128/128 |
| `code_refactor` | `loopy:auto` | 571 | 1159.3 | 492.6 | 70.84 | 1.77 | 77.1% | 1.16 | FAIL 103/128 @103 (2490!=12966) | MATCH 128/128 |
| `long_context` | `llama:none` | 3029 | 7627.6 | 397.7 | 41.68 | 1.00 | 0.0% | 12.76 | PASS 128/128 | DIFF @113 (m 0.95, gap 1.71) |
| `long_context` | `llama:ngram-simple` | 3029 | 6830.3 | 444.2 | 43.57 | 1.00 | 0.0% | 13.19 | PASS 128/128 | DIFF @113 (m 0.95, gap 1.71) |
| `long_context` | `llama:draft-mtp` | 3029 | 7438.6 | 407.8 | 48.97 | 2.42 | 49.0% | 13.62 | PASS 128/128 | DIFF @113 (m 0.95, gap 1.71) |
| `long_context` | `loopy:off` | 3029 | 6849.6 | 442.2 | 49.62 | 1.00 | 0.0% | 1.31 | FAIL 113/128 @113 (4496!=318) | MATCH 128/128 |
| `long_context` | `loopy:mtp` | 3029 | 7086.7 | 427.4 | 72.82 | 1.92 | 92.1% | 1.35 | FAIL 113/128 @113 (4496!=318) | MATCH 128/128 |
| `long_context` | `loopy:auto` | 3029 | 7084.4 | 427.6 | 72.83 | 1.92 | 92.1% | 1.72 | FAIL 113/128 @113 (4496!=318) | MATCH 128/128 |
| `story_gen` | `llama:none` | 47 | 278.6 | 175.8 | 42.09 | 1.00 | 0.0% | 12.86 | PASS 128/128 | DIFF @11 (m 0.09, gap 0.09) near-tie |
| `story_gen` | `llama:ngram-simple` | 47 | 238.6 | 204.3 | 44.68 | 1.00 | 0.0% | 13.25 | PASS 128/128 | DIFF @11 (m 0.09, gap 0.09) near-tie |
| `story_gen` | `llama:draft-mtp` | 47 | 323.4 | 176.0 | 36.59 | 1.78 | 26.9% | 13.62 | FAIL 119/128 @116 (9770!=46810) | DIFF @11 (m 0.09, gap 0.09) near-tie |
| `story_gen` | `loopy:off` | 47 | 142.1 | 330.8 | 51.46 | 1.00 | 0.0% | 1.35 | FAIL 12/128 @11 (2783!=488) | DIFF @107 (m 0.01, gap 0.01) near-tie |
| `story_gen` | `loopy:mtp` | 47 | 147.0 | 319.7 | 63.91 | 1.69 | 68.9% | 1.40 | FAIL 12/128 @11 (2783!=488) | DIFF @107 (m 0.01, gap 0.01) near-tie |
| `story_gen` | `loopy:auto` | 47 | 146.8 | 320.1 | 63.89 | 1.69 | 68.9% | 1.76 | FAIL 12/128 @11 (2783!=488) | DIFF @107 (m 0.01, gap 0.01) near-tie |

## Precision Reference Parity

Reference: `bench/results/mac/qwen4_iq2xs_f64_reference.json`. Method: CpuQwen4Model token by token; weights dequantized exactly to f32; matvec dot products accumulated in f64; f32 activations, f32 KV cache, f32 attention softmax, f32 Gated DeltaNet state; greedy argmax with ties to the lower id.

`m` is the reference top-1 minus top-2 logit at an engine's first divergence and `gap` is how far below the reference's token the engine's token sits. A divergence with `m < 0.25` is marked near-tie: the reference barely prefers its own token there, so fp16 rounding alone can flip it. Ref near-ties counts such steps along the reference's own 128 tokens.

| Prompt | Ref min margin | Ref near-ties | `llama:none` | `llama:ngram-simple` | `llama:draft-mtp` | `loopy:off` | `loopy:mtp` | `loopy:auto` |
| --- | ---: | ---: | --- | --- | --- | --- | --- | --- |
| `short_qa` | 0.004 | 7 | DIFF @92 (m 0.10, gap 0.10) near-tie | DIFF @92 (m 0.10, gap 0.10) near-tie | DIFF @92 (m 0.10, gap 0.10) near-tie | MATCH 128/128 | MATCH 128/128 | MATCH 128/128 |
| `code_refactor` | 0.075 | 3 | DIFF @103 (m 0.38, gap 0.38) | DIFF @103 (m 0.38, gap 0.38) | DIFF @103 (m 0.38, gap 0.38) | MATCH 128/128 | MATCH 128/128 | MATCH 128/128 |
| `long_context` | 0.036 | 3 | DIFF @113 (m 0.95, gap 1.71) | DIFF @113 (m 0.95, gap 1.71) | DIFF @113 (m 0.95, gap 1.71) | MATCH 128/128 | MATCH 128/128 | MATCH 128/128 |
| `story_gen` | 0.005 | 12 | DIFF @11 (m 0.09, gap 0.09) near-tie | DIFF @11 (m 0.09, gap 0.09) near-tie | DIFF @11 (m 0.09, gap 0.09) near-tie | DIFF @107 (m 0.01, gap 0.01) near-tie | DIFF @107 (m 0.01, gap 0.01) near-tie | DIFF @107 (m 0.01, gap 0.01) near-tie |

- `llama:none`: 0/4 prompts match the reference; 2 of the divergences are near-ties
- `llama:ngram-simple`: 0/4 prompts match the reference; 2 of the divergences are near-ties
- `llama:draft-mtp`: 0/4 prompts match the reference; 2 of the divergences are near-ties
- `loopy:off`: 3/4 prompts match the reference; 1 of the divergences are near-ties
- `loopy:mtp`: 3/4 prompts match the reference; 1 of the divergences are near-ties
- `loopy:auto`: 3/4 prompts match the reference; 1 of the divergences are near-ties

## Concurrent Batch-8 Throughput (Median Across Interleaved Rounds)

Slot parity compares every slot with the same engine's single-stream greedy output (`loopy:off`, `llama:none`).

| Engine | Slots | Total Wall (ms) | Aggregate Decode (tok/s) | E2E Gen (tok/s) | Aggregate Total (tok/s) | Per-Stream Decode (tok/s) | Mean TTFT (ms) | Eff GB/s | Peak RSS (GB) | Slot Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `llama:np8` | 8 | 27893.0 | 80.54 | 36.71 | 300.79 | 10.07 | 16708.7 | N/A | 13.88 | NO_REF |
| `loopy:batch8` | 8 | 15470.2 | 142.18 | 66.19 | 542.33 | 17.77 | 5409.4 | 43.5 | 1.98 | PASS 24/24 |

## Concurrent Batch-16 Throughput (Median Across Interleaved Rounds)

Slot parity compares every slot with the same engine's single-stream greedy output (`loopy:off`, `llama:none`).

| Engine | Slots | Total Wall (ms) | Aggregate Decode (tok/s) | E2E Gen (tok/s) | Aggregate Total (tok/s) | Per-Stream Decode (tok/s) | Mean TTFT (ms) | Eff GB/s | Peak RSS (GB) | Slot Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `loopy:batch16` | 16 | 26363.0 | 146.68 | 77.68 | 636.50 | 9.17 | 10282.5 | 23.6 | 2.24 | PASS 48/48 |
