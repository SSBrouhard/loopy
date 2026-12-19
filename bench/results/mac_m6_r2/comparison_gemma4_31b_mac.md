# loopy vs llama.cpp Benchmark Comparison

- Timestamp (UTC): `2026-12-18T20:01:59.035952+00:00`
- Model: `/Users/admin/.cache/loopy/models/gemma-4-31B-it-UD-IQ3_XXS.gguf`
- Assistant MTP model: `/Users/admin/.cache/loopy/models/MTP/mtp-gemma-4-31B-it-Q8_0.gguf`
- Greedy parity reference: `bench/results/mac_m6/llama_gemma4_31b_mac_baseline.json`
- Interleaved rounds: `3`
- Max generated tokens per prompt: `128`
- Draft length: `native defaults (loopy K_max=6, or 3 for MoE models with IQ-quantized experts; suffix=4; llama.cpp 3)`

## Synthetic Throughput (Median Across Interleaved Rounds)

| Case | llama.cpp tok/s | loopy tok/s | Speedup | llama.cpp ms | loopy ms | loopy GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp128` | 68.79 | 79.98 | 1.16x | 1860.69 | 1600.49 | 7.6 |
| `pp512` | 71.74 | 79.31 | 1.11x | 7136.90 | 6455.78 | 7.3 |
| `pp2048` | 69.52 | 76.54 | 1.10x | 29459.57 | 26757.32 | 7.2 |
| `tg128` | 11.25 | 11.70 | 1.04x | 11373.43 | 10939.64 | 141.6 |
| `tg256` | 11.32 | 11.59 | 1.02x | 22610.85 | 22080.65 | 140.9 |

## End-to-End Prompt Suite (Median Across Interleaved Rounds)

| Prompt | Engine / Spec | Prompt Toks | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Mean Accept | Accept Rate | Peak RSS (GB) | Greedy Parity | Ref Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `short_qa` | `llama:none` | 40 | 1092.2 | 36.6 | 11.27 | 1.00 | 0.0% | 13.66 | PASS 128/128 | NO_REF |
| `short_qa` | `llama:draft-mtp` | 40 | 1061.0 | 37.8 | 19.11 | 2.91 | 65.1% | 14.22 | PASS 128/128 | NO_REF |
| `short_qa` | `loopy:off` | 40 | 651.9 | 61.4 | 11.64 | 1.00 | 0.0% | 1.44 | PASS 128/128 | NO_REF |
| `short_qa` | `loopy:mtp` | 40 | 652.1 | 61.4 | 24.34 | 3.53 | 42.7% | 1.77 | PASS 128/128 | NO_REF |
| `code_refactor` | `llama:none` | 638 | 9196.5 | 69.4 | 10.58 | 1.00 | 0.0% | 13.69 | PASS 128/128 | NO_REF |
| `code_refactor` | `llama:draft-mtp` | 638 | 9192.7 | 69.5 | 18.37 | 3.05 | 70.5% | 14.22 | PASS 128/128 | NO_REF |
| `code_refactor` | `loopy:off` | 638 | 8102.5 | 78.7 | 11.06 | 1.00 | 0.0% | 1.44 | PASS 128/128 | NO_REF |
| `code_refactor` | `loopy:mtp` | 638 | 8104.6 | 78.7 | 24.51 | 3.85 | 48.5% | 1.77 | PASS 128/128 | NO_REF |
| `long_context` | `llama:none` | 2049 | 30289.4 | 67.7 | 10.49 | 1.00 | 0.0% | 13.69 | PASS 128/128 | NO_REF |
| `long_context` | `llama:draft-mtp` | 2049 | 30338.8 | 67.6 | 18.95 | 3.12 | 75.0% | 14.22 | PASS 128/128 | NO_REF |
| `long_context` | `loopy:off` | 2049 | 26859.6 | 76.3 | 10.70 | 1.00 | 0.0% | 1.44 | PASS 128/128 | NO_REF |
| `long_context` | `loopy:mtp` | 2049 | 26857.0 | 76.3 | 27.03 | 4.54 | 63.1% | 1.77 | PASS 128/128 | NO_REF |
| `story_gen` | `llama:none` | 51 | 888.2 | 57.5 | 11.28 | 1.00 | 0.0% | 13.69 | PASS 128/128 | NO_REF |
| `story_gen` | `llama:draft-mtp` | 51 | 886.7 | 57.6 | 15.66 | 2.37 | 47.4% | 14.22 | PASS 128/128 | NO_REF |
| `story_gen` | `loopy:off` | 51 | 780.8 | 65.3 | 11.64 | 1.00 | 0.0% | 1.44 | PASS 128/128 | NO_REF |
| `story_gen` | `loopy:mtp` | 51 | 779.5 | 65.4 | 19.28 | 2.76 | 29.5% | 1.77 | PASS 128/128 | NO_REF |
