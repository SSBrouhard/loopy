# loopy vs llama.cpp Benchmark Comparison

- Timestamp (UTC): `2026-12-18T20:54:51.359518+00:00`
- Model: `/Users/admin/.cache/loopy/models/Inkling-2-Mini-UD-IQ3_XXS.gguf`
- Assistant MTP model: `/Users/admin/.cache/loopy/models/dspark-Inkling-2-Mini-Q8_0.gguf`
- Greedy parity reference: `bench/results/mac_m6/llama_inkling2_mac_baseline.json`
- Precision reference: `bench/results/mac/inkling2_f64_reference.json` (Ref Parity column)
- Interleaved rounds: `3`
- Max generated tokens per prompt: `128`
- Draft length: `native defaults (loopy K_max=6, or 3 for MoE models with IQ-quantized experts; suffix=4; llama.cpp 3)`

## Synthetic Throughput (Median Across Interleaved Rounds)

| Case | llama.cpp tok/s | loopy tok/s | Speedup | llama.cpp ms | loopy ms | loopy GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp128` | 207.99 | 274.56 | 1.32x | 615.43 | 466.19 | 24.9 |
| `pp512` | 239.44 | 344.40 | 1.44x | 2138.29 | 1486.63 | 7.8 |
| `pp2048` | 210.83 | 327.43 | 1.55x | 9713.80 | 6254.82 | 7.4 |
| `tg128` | 14.09 | 37.71 | 2.68x | 9082.65 | 3393.97 | 121.3 |
| `tg256` | 13.79 | 37.27 | 2.70x | 18567.54 | 6868.87 | 119.9 |

## End-to-End Prompt Suite (Median Across Interleaved Rounds)

| Prompt | Engine / Spec | Prompt Toks | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Mean Accept | Accept Rate | Peak RSS (GB) | Greedy Parity | Ref Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `short_qa` | `llama:none` | 40 | 1057.5 | 37.9 | 13.33 | 1.00 | 0.0% | 12.43 | PASS 128/128 | DIFF @80 (m 0.00, gap 0.00) near-tie |
| `short_qa` | `llama:ngram-simple` | 40 | 819.4 | 48.9 | 13.55 | 1.02 | 6.1% | 12.48 | PASS 128/128 | DIFF @80 (m 0.00, gap 0.00) near-tie |
| `short_qa` | `loopy:off` | 40 | 276.9 | 144.5 | 37.48 | 1.00 | 0.0% | 0.88 | PASS 128/128 | DIFF @80 (m 0.00, gap 0.00) near-tie |
| `short_qa` | `loopy:mtp` | 40 | 276.9 | 144.5 | 42.46 | 1.81 | 62.0% | 1.02 | PASS 128/128 | DIFF @80 (m 0.00, gap 0.00) near-tie |
| `code_refactor` | `llama:none` | 736 | 3759.3 | 196.0 | 11.02 | 1.00 | 0.0% | 12.86 | PASS 128/128 | DIFF @63 (m 0.15, gap 0.15) near-tie |
| `code_refactor` | `llama:ngram-simple` | 736 | 3733.1 | 197.4 | 9.93 | 1.00 | 0.0% | 12.91 | PASS 128/128 | DIFF @63 (m 0.15, gap 0.15) near-tie |
| `code_refactor` | `loopy:off` | 736 | 2444.2 | 301.1 | 35.74 | 1.00 | 0.0% | 0.88 | FAIL 76/128 @76 (153075!=151201) | DIFF @63 (m 0.15, gap 0.15) near-tie |
| `code_refactor` | `loopy:mtp` | 736 | 2448.2 | 300.6 | 43.19 | 1.91 | 74.1% | 1.02 | FAIL 76/128 @76 (153075!=151201) | DIFF @63 (m 0.15, gap 0.15) near-tie |
| `long_context` | `llama:none` | 3055 | 15819.3 | 193.3 | 9.16 | 1.00 | 0.0% | 13.42 | PASS 128/128 | DIFF @110 (m 0.12, gap 0.12) near-tie |
| `long_context` | `llama:ngram-simple` | 3055 | 15834.4 | 193.1 | 8.78 | 1.02 | 5.0% | 13.64 | PASS 128/128 | DIFF @110 (m 0.12, gap 0.12) near-tie |
| `long_context` | `loopy:off` | 3055 | 10107.9 | 302.2 | 34.76 | 1.00 | 0.0% | 0.88 | FAIL 119/128 @119 (149983!=162263) | DIFF @110 (m 0.12, gap 0.12) near-tie |
| `long_context` | `loopy:mtp` | 3055 | 10124.3 | 301.7 | 52.13 | 2.74 | 92.0% | 1.02 | FAIL 119/128 @119 (149983!=162263) | DIFF @110 (m 0.12, gap 0.12) near-tie |
| `story_gen` | `llama:none` | 58 | 647.7 | 95.1 | 13.32 | 1.00 | 0.0% | 13.71 | PASS 128/128 | DIFF @25 (m 0.02, gap 0.02) near-tie |
| `story_gen` | `llama:ngram-simple` | 58 | 606.4 | 100.9 | 13.20 | 1.00 | 0.0% | 13.92 | PASS 128/128 | DIFF @25 (m 0.02, gap 0.02) near-tie |
| `story_gen` | `loopy:off` | 58 | 327.4 | 177.2 | 37.48 | 1.00 | 0.0% | 0.88 | FAIL 26/128 @25 (149923!=150900) | MATCH 128/128 |
| `story_gen` | `loopy:mtp` | 58 | 328.2 | 176.7 | 42.82 | 1.83 | 67.9% | 1.02 | FAIL 26/128 @25 (149923!=150900) | MATCH 128/128 |

## Precision Reference Parity

Reference: `bench/results/mac/inkling2_f64_reference.json`. Method: CpuInkling2Model token by token; weights dequantized exactly to f32; matvec dot products accumulated in f64; f32 activations, f32 KV cache, f32 short-conv state, f32 attention softmax with relative bias and zero sink; .scale tensors applied, .input_scale ignored; greedy argmax with ties to the lower id.

`m` is the reference top-1 minus top-2 logit at an engine's first divergence and `gap` is how far below the reference's token the engine's token sits. A divergence with `m < 0.25` is marked near-tie: the reference barely prefers its own token there, so fp16 rounding alone can flip it. Ref near-ties counts such steps along the reference's own 128 tokens.

| Prompt | Ref min margin | Ref near-ties | `llama:none` | `llama:ngram-simple` | `loopy:off` | `loopy:mtp` |
| --- | ---: | ---: | --- | --- | --- | --- |
| `short_qa` | 0.005 | 8 | DIFF @80 (m 0.00, gap 0.00) near-tie | DIFF @80 (m 0.00, gap 0.00) near-tie | DIFF @80 (m 0.00, gap 0.00) near-tie | DIFF @80 (m 0.00, gap 0.00) near-tie |
| `code_refactor` | 0.027 | 5 | DIFF @63 (m 0.15, gap 0.15) near-tie | DIFF @63 (m 0.15, gap 0.15) near-tie | DIFF @63 (m 0.15, gap 0.15) near-tie | DIFF @63 (m 0.15, gap 0.15) near-tie |
| `long_context` | 0.046 | 4 | DIFF @110 (m 0.12, gap 0.12) near-tie | DIFF @110 (m 0.12, gap 0.12) near-tie | DIFF @110 (m 0.12, gap 0.12) near-tie | DIFF @110 (m 0.12, gap 0.12) near-tie |
| `story_gen` | 0.001 | 7 | DIFF @25 (m 0.02, gap 0.02) near-tie | DIFF @25 (m 0.02, gap 0.02) near-tie | MATCH 128/128 | MATCH 128/128 |

- `llama:none`: 0/4 prompts match the reference; 4 of the divergences are near-ties
- `llama:ngram-simple`: 0/4 prompts match the reference; 4 of the divergences are near-ties
- `loopy:off`: 1/4 prompts match the reference; 3 of the divergences are near-ties
- `loopy:mtp`: 1/4 prompts match the reference; 3 of the divergences are near-ties
