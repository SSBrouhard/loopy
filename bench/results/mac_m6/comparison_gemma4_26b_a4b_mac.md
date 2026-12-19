# loopy vs llama.cpp Benchmark Comparison

- Timestamp (UTC): `2026-12-18T09:46:01.346537+00:00`
- Model: `/Users/admin/.cache/loopy/models/gemma-4-26B-A4B-it-UD-IQ3_XXS.gguf`
- Assistant MTP model: `/Users/admin/.cache/loopy/models/MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf`
- Greedy parity reference: `bench/results/mac_m6/llama_gemma4_26b_a4b_mac_baseline.json`
- Interleaved rounds: `3`
- Max generated tokens per prompt: `128`
- Draft length: `native defaults (loopy K_max=6, or 3 for MoE models with IQ-quantized experts; suffix=4; llama.cpp 3)`

## Synthetic Throughput (Median Across Interleaved Rounds)

| Case | llama.cpp tok/s | loopy tok/s | Speedup | llama.cpp ms | loopy ms | loopy GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp128` | 454.24 | 553.47 | 1.22x | 281.79 | 231.27 | 5.3 |
| `pp512` | 575.61 | 648.48 | 1.13x | 889.49 | 789.54 | 1.7 |
| `pp2048` | 546.26 | 610.29 | 1.12x | 3749.12 | 3355.77 | 1.1 |
| `tg128` | 48.35 | 47.88 | 0.99x | 2647.37 | 2673.31 | 127.2 |
| `tg256` | 48.60 | 47.66 | 0.98x | 5267.41 | 5371.39 | 127.3 |

## End-to-End Prompt Suite (Median Across Interleaved Rounds)

| Prompt | Engine / Spec | Prompt Toks | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Mean Accept | Accept Rate | Peak RSS (GB) | Greedy Parity | Ref Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `short_qa` | `llama:none` | 40 | 376.8 | 106.4 | 47.77 | 1.00 | 0.0% | 12.04 | PASS 128/128 | NO_REF |
| `short_qa` | `llama:draft-mtp` | 40 | 340.6 | 117.6 | 65.21 | 3.05 | 69.9% | 12.60 | PASS 128/128 | NO_REF |
| `short_qa` | `loopy:off` | 40 | 120.7 | 331.4 | 47.72 | 1.00 | 0.0% | 0.81 | FAIL 87/128 @74 (13217!=1458) | NO_REF |
| `short_qa` | `loopy:mtp` | 40 | 120.7 | 331.6 | 82.25 | 2.70 | 74.8% | 1.60 | FAIL 87/128 @74 (13217!=1458) | NO_REF |
| `code_refactor` | `llama:none` | 638 | 1281.5 | 498.2 | 45.99 | 1.00 | 0.0% | 12.06 | PASS 128/128 | NO_REF |
| `code_refactor` | `llama:draft-mtp` | 638 | 1262.3 | 505.9 | 62.38 | 3.05 | 71.7% | 12.62 | PASS 128/128 | NO_REF |
| `code_refactor` | `loopy:off` | 638 | 1025.5 | 622.2 | 45.14 | 1.00 | 0.0% | 0.81 | FAIL 50/128 @50 (4144!=795) | NO_REF |
| `code_refactor` | `loopy:mtp` | 638 | 1023.4 | 623.5 | 82.36 | 2.82 | 78.1% | 1.60 | FAIL 50/128 @50 (4144!=795) | NO_REF |
| `long_context` | `llama:none` | 2049 | 3823.6 | 536.3 | 44.53 | 1.00 | 0.0% | 12.06 | PASS 128/128 | NO_REF |
| `long_context` | `llama:draft-mtp` | 2049 | 3814.3 | 537.6 | 62.09 | 3.20 | 75.9% | 12.62 | PASS 128/128 | NO_REF |
| `long_context` | `loopy:off` | 2049 | 3391.2 | 604.2 | 43.66 | 1.00 | 0.0% | 0.81 | FAIL 20/128 @18 (49263!=13768) | NO_REF |
| `long_context` | `loopy:mtp` | 2049 | 3389.4 | 604.5 | 78.20 | 3.02 | 81.7% | 1.60 | FAIL 20/128 @18 (49263!=13768) | NO_REF |
| `story_gen` | `llama:none` | 51 | 172.7 | 296.2 | 48.02 | 1.00 | 0.0% | 12.06 | PASS 128/128 | NO_REF |
| `story_gen` | `llama:draft-mtp` | 51 | 172.4 | 296.7 | 50.37 | 2.33 | 45.9% | 12.62 | PASS 128/128 | NO_REF |
| `story_gen` | `loopy:off` | 51 | 143.4 | 355.7 | 47.65 | 1.00 | 0.0% | 0.81 | FAIL 29/128 @28 (35197!=236743) | NO_REF |
| `story_gen` | `loopy:mtp` | 51 | 140.6 | 362.7 | 65.12 | 1.95 | 61.4% | 1.60 | FAIL 29/128 @28 (35197!=236743) | NO_REF |
