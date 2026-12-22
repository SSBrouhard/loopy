# Loopy benchmarks

[Back to usage](README.md)

## Supported models and benchmark gains

The summary table, with the best result for each model and its speedup over `llama.cpp` and Ollama, is on the [front page](README.md#benchmark-gains). The sections below hold the runs behind it. On the RTX 5090 and the M1 Max the two engines ran in interleaved rounds. On the Mac mini M4 Pro, `loopy` ran 5 rounds against one stored `llama.cpp` run made earlier.

`loopy` also supports Gemma 4 Dense, Gemma 4 Edge E2B and E4B, and Gemma 3.

## Benchmarks

### Qwen4-35B-A3B Q4_K_M on one RTX 5090

![Qwen4-35B-A3B benchmark on one RTX 5090](bench/results/loopy_qwen4_5090_final.png)

`loopy` and `llama.cpp` numbers are medians of 5 interleaved rounds on 2026-12-08 with `max_tokens=128`. The Ollama numbers are medians of 5 rounds from a separate run on 2026-12-06. Per-prompt tables, precision parity, and caveats live in [bench/results/loopy_qwen4_5090_final.md](bench/results/loopy_qwen4_5090_final.md) and [bench/results/ollama_qwen4_5090.json](bench/results/ollama_qwen4_5090.json). The result JSON records the `llama.cpp` commit as `build_commit` `a105b19` in its `llama-bench` rows. It records no build flags. [scripts/instabox_5090.sh](scripts/instabox_5090.sh) sets up the box with a Release build, `-DGGML_CUDA=ON`, for `sm_120`.

| Metric | loopy | llama.cpp | Ollama 0.40.21 |
| --- | ---: | ---: | ---: |
| Single-user MTP 4-prompt mean | `504.55 tok/s` | `200.64 tok/s` | `204.63 tok/s` |
| `pp2048` prefill | `14,720.06 tok/s` | `6,957.20 tok/s` | `5,449.29 tok/s` |
| `tg128` raw decode | `315.24 tok/s` | `158.70 tok/s` | `198.49 tok/s` |
| `batch8` aggregate decode | `980.87 tok/s` | `518.66 tok/s` | `331.77 tok/s` |
| `batch16` aggregate decode | `1,373.09 tok/s` | `505.05 tok/s` | `401.96 tok/s` |

Single-user speculative modes match `loopy:off` on all `60/60` runs. Scored against each engine's own single-stream greedy output, batch slots match on `40/40` at B=8 and `80/80` at B=16 for `loopy`, on `11/40` and `12/80` for `llama.cpp`, and on `0/40` and `1/80` for Ollama, which is scored by output text. The linked table scores `loopy` against `live llama:none` instead and prints `FAIL 0/40` and `FAIL 0/80`. Those count matched slots out of the total. No `loopy` slot equals the `llama:none` output, because `loopy:off` already differs from `llama:none` on all 4 prompts.

### Qwen4-35B-A3B DFlash2 update on RTX 5090

On December 16, 2026, three consecutive 3,000-token greedy (`--temp 0.0`) runs on one RTX 5090 (`CUDA 13.0.88`, driver `580.178.04`) averaged **713.43 tok/s** (`713.52`, `713.41`, and `713.35 tok/s`), a **2.35x** speedup over `loopy --spec off` (`303.81 tok/s`) with all `9,000/9,000` generated token IDs matching `loopy:off` verbatim. Full run metadata and SHA-256 digests live in [bench/results/qwen4_dflash2_5090.json](bench/results/qwen4_dflash2_5090.json).

| Mode (`3,000` greedy tokens) | Decode | Eff BW | TTFT | Spec accept / mean len | Greedy parity vs off |
| --- | ---: | ---: | ---: | ---: | ---: |
| `--spec off` | `303.81 tok/s` | `962.99 GB/s` | `153.63 ms` | n/a | baseline |
| `--assistant Qwen4-35B-A3B-Dflash2` (3-run mean) | **`713.43 tok/s`** | **`2,261.38 GB/s`** | **`33.34 ms`** | `82.36%` / `4.33` | `9,000/9,000` (`0` diffs) |

This build adds an `sm_120a` NVFP4 DFlash2 block-diffusion drafter with one-pass dynamic quantization, fused RMSNorm+quant, pre-quantized base MMA, and a merged 10-segment KV upload (`qwen4_dflash.cu`), paired with multi-row `R_GRP=2` MoE `down_reduce` kernels (`qwen4_quant.cu`), zero-copy `T=4..8` verify ping-pong CUDA graphs with `cudaGraphUpload`, and PDL `R_CTA=1` router GEMV. Run it directly with the external DFlash2 drafter directory:

```sh
./target/release/loopy run \
  --model ~/.cache/loopy/models/Qwen4-35B-A3B-Q4_K_M.gguf \
  --assistant ~/.cache/loopy/models/Qwen4-35B-A3B-Dflash2 \
  --chat-template -p "Your prompt here" --max-tokens 3000
```

### Inkling 2 CUDA update on RTX 5090

<picture>
  <source media="(prefers-color-scheme: light)" srcset="bench/results/loopy_inkling2_decode_5090_light.png">
  <img src="bench/results/loopy_inkling2_decode_5090.png" alt="Inkling 2 on RTX 5090. Single-user decode reached 304.91 tok/s for Mini with DSpark, 228.68 for Mini and 182.50 for Mini Base.">
</picture>

On December 15, 2026, we ran each release build three times on the same RTX 5090. All 29,184 generated token IDs matched `e5cc236` in the corresponding mode. Prefill changed by less than 0.2% on both models. See the [individual runs](bench/results/inkling2_decode_ab_5090.json) and [benchmark commands](docs/inkling2_mini_spec.md#decode-comparison-on-december-15-2026). Run `python3 scripts/render_inkling2_decode.py` to recreate both charts.

### Inkling 2 Mini NVFP4 on one RTX 5090

![Inkling 2 Mini NVFP4 benchmark on one RTX 5090](bench/results/loopy_inkling2_5090.png)

The CUDA backend runs `Inkling-2-Mini-NVFP4.gguf` and the `dspark-Inkling-2-Mini-Q8_0.gguf` drafter via `--spec mtp --assistant` on one RTX 5090, using `sm_120a` hardware FP4 MMA prefill kernels with `BK=128` by default and FP8 E4M3 batched KV caches at `max_batch >= 32`. `loopy` and CUDA `llama.cpp` numbers are medians of 5 interleaved rounds on 2026-12-14 with `max_tokens=128`. The DSpark row comes from a `loopy`-only run of 5 rounds the same day. The result JSON records the `llama.cpp` commit as `build_commit` `aa16847` and no build flags. Rows marked "separate run" are standalone `loopy bench` runs on 2026-12-13 whose raw output is not in the repo. Section 13 of [docs/inkling2_mini_spec.md](docs/inkling2_mini_spec.md), under "Box results", records how those 2026-12-13 runs were run. It also records that `llama-server` ran out of memory at batch 32 while allocating 7,680 MiB of KV cache. No log of that failure is in the repo. Full tables live in [bench/results/comparison_inkling2_5090.md](bench/results/comparison_inkling2_5090.md) and [bench/results/comparison_inkling2_dspark_5090.md](bench/results/comparison_inkling2_dspark_5090.md), with kernel details in the same spec.

| Metric | loopy | llama.cpp | Speedup |
| --- | ---: | ---: | ---: |
| Single-user DSpark 4-prompt mean, against llama.cpp plain decode | `290.49 tok/s` | `126.34 tok/s` | `2.30x` |
| Same with `--repack all`, separate 2026-12-13 run | `257.33 tok/s` | `126.37 tok/s` | `2.04x` |
| Plain decode 4-prompt mean | `220.67 tok/s` | `126.34 tok/s` | `1.75x` |
| `tg128` raw decode | `227.67 tok/s` | `133.15 tok/s` | `1.71x` |
| `pp128` prefill | `5,001.79 tok/s` | `2,744.46 tok/s` | `1.82x` |
| `pp512` prefill | `12,392.23 tok/s` | `6,715.48 tok/s` | `1.85x` |
| `pp2048` prefill | `20,026.03 tok/s` | `6,492.72 tok/s` | `3.08x` |
| `long_context`, 3,055 tokens, time to first token | `167.0 ms` | `684.3 ms` | `4.10x` TTFT ratio |
| `batch8` aggregate decode | `508.07 tok/s` | `308.98 tok/s` | `1.64x` |
| `batch16` aggregate decode | `1,182.30 tok/s` | `324.38 tok/s` | `3.64x` |
| `batch32` aggregate decode, FP8 KV, separate 2026-12-13 run | `1,833.00 tok/s` | OOM | n/a |
| `batch64` aggregate decode, FP8 KV, separate 2026-12-13 run | `3,223.72 tok/s` | OOM | n/a |
| `batch128` aggregate decode, FP8 KV `synthetic64`, separate 2026-12-13 run | `6,405.77 tok/s` | OOM | n/a |

The DSpark rows put `loopy` with its drafter next to `llama.cpp` plain decode. This comparison ran `llama.cpp` with no drafter. Its `ngram-simple` mode averaged `117.28 tok/s`, below its plain decode.

With DSpark, `loopy` decodes `276.82`, `306.24`, `316.57`, and `262.34 tok/s` on `short_qa`, `code_refactor`, `long_context`, and `story_gen`. It accepts `2.81` to `3.24` tokens per verify step at an `80.6%` to `90.2%` acceptance rate, and its output equals `loopy:off` on all 4 prompts in all 5 rounds. Opt-in `--repack all` converts `Q8_0` matrices to `NVFP4` at load. A separate run on 2026-12-13 measured it at `242.83 tok/s` plain `tg128`, `300.22 tok/s` DSpark on `long_context`, and `6,561.02 tok/s` on `batch128` `synthetic64`. The raw output of that run is not in the repo.

Against `live llama:none`, batched `B=8` and `B=16` match `0/40` and `0/80` slots for `loopy` and `4/40` and `4/80` for `llama.cpp`. Scored against each engine's own single-stream greedy run, `loopy` matches `20/40` and `0/80` slots and `llama.cpp` `4/40` and `4/80`. Against the `f64` CPU reference in [bench/results/inkling2_f32_reference.json](bench/results/inkling2_f32_reference.json), `loopy` matches on 0 of 4 prompts and `llama.cpp` on 0 of 4. All 4 `loopy` divergences are near-ties with margin `0.01` to `0.09`. `llama.cpp` has 3 near-ties with margin `0.01` to `0.03`, and on `story_gen` it leaves the reference at margin `0.31` for `none` and `0.48` for `ngram-simple`, which is past the `0.25` near-tie cutoff.

### Inkling 2 Mini Base NVFP4 on one RTX 5090

![Inkling 2 Mini Base NVFP4 benchmark on one RTX 5090](bench/results/loopy_inkling2_base_5090.png)

The Base GGUF runs `Inkling-2-Mini-Base-NVFP4.gguf` at `22.9 GB`, with native NVFP4 experts in layers 0 to 19 and BF16 weights in layers 20 to 23, attention, and the LM head. Both `loopy` and CUDA `llama.cpp`, `build_commit` `aa16847`, ran 5 interleaved rounds on 2026-12-14 with `max_tokens=128`, F16 KV cache, and speculative decoding off. Full tables live in [bench/results/comparison_inkling2_base_5090.md](bench/results/comparison_inkling2_base_5090.md).

| Metric | loopy | llama.cpp | Speedup |
| --- | ---: | ---: | ---: |
| Plain decode 4-prompt mean | `177.07 tok/s` | `115.14 tok/s` | `1.54x` |
| `tg128` raw decode | `181.48 tok/s` | `120.18 tok/s` | `1.51x` |
| `pp128` prefill | `4,419.42 tok/s` | `2,776.49 tok/s` | `1.59x` |
| `pp512` prefill | `10,565.09 tok/s` | `5,834.24 tok/s` | `1.81x` |
| `pp2048` prefill | `17,572.83 tok/s` | `5,181.36 tok/s` | `3.39x` |
| `long_context`, 2,911 tokens, time to first token | `187.6 ms` | `745.6 ms` | `3.98x` TTFT ratio |
| `batch8` aggregate decode | `429.86 tok/s` | `276.48 tok/s` | `1.55x` |
| `batch16` aggregate decode | `1,003.89 tok/s` | `305.10 tok/s` | `3.29x` |

`loopy:off` matches `llama:none` on `code_refactor` for 128 of 128 tokens and differs on `short_qa` at token 24, `long_context` at token 0, and `story_gen` at token 35. Against `live llama:none`, batch slots match `10/40` at B=8 and `20/80` at B=16 for `loopy`, against `10/40` and `19/80` for `llama.cpp`. Scored against each engine's own single-stream greedy run, `loopy` matches `30/40` and `20/80` slots while `llama.cpp` matches `10/40` and `19/80`.

### Muse Glimmer 1.5 30B on one RTX 5090

<picture>
  <source media="(prefers-color-scheme: light)" srcset="bench/results/loopy_glimmer_5090_v56_light.png">
  <img src="bench/results/loopy_glimmer_5090_v56.png" alt="Muse Glimmer 1.5 30B — sustained on one RTX 5090. Loopy reaches 433.8 tok/s sustained DFlash-2 decode across 120 prompts, 6,890 tok/s pp2048 prefill, and 101.8 tok/s plain decode (105.7 tg128).">
</picture>

On December 20, 2026, the updated [RTX 5090 preset](scripts/glimmer_5090.sh) (`Wave 5.6`) reached **433.8 tok/s** sustained across the [120-prompt suite](bench/results/glimmer_loopy_5090_eval_w56.json) (`+29.5%` over the initial port, `+5.3%` over `Wave 4.5` at `411.9 tok/s`, **`1.86x`** over saved `llama.cpp`), **302.6 tok/s** on the [3×3,000-token orbital simulator](bench/results/glimmer_loopy_5090_orbital_w56.json) (**`1.92x`** over `llama.cpp`), **101.8 tok/s** plain decode on the 4-prompt suite (`105.7 tok/s` `tg128`, **`1.19x`**), and **6,890 tok/s** `pp2048` prefill (**`1.45x`**).

| Metric | `loopy` (Wave 5.6) | `llama.cpp` | Speedup |
| --- | ---: | ---: | ---: |
| DFlash-2, all 120 prompts (sustained) | **`433.8 tok/s`** | `233.2 tok/s` | **`1.86x`** |
| MT-Bench, 80 | `378.3 tok/s` | `209.7 tok/s` | `1.80x` |
| CanItEdit code edits, 20 | `530.1 tok/s` | `273.2 tok/s` | `1.94x` |
| CNN/DailyMail summaries, 20 | `693.8 tok/s` | `326.8 tok/s` | `2.12x` |
| DFlash-2, orbital (3×3,000) | **`302.6 tok/s`** | `157.9 tok/s` | **`1.92x`** |
| DFlash-2, 4-prompt peak suite mean | `1,922 tok/s` | `352 tok/s` | `5.46x` |
| Plain decode, 4-prompt mean | `101.8 tok/s` | `88.6 tok/s` | `1.15x` |
| Plain decode, orbital | `98.8 tok/s` | `87.4 tok/s` | `1.13x` |
| Synthetic `tg128` (target-only) | **`105.7 tok/s`** | `88.6 tok/s` | **`1.19x`** |
| Prefill `pp2048` | **`6,890.0 tok/s`** | `4,766 tok/s` | **`1.45x`** |
| Prefill `pp512` / `pp128` | `7,219` / `5,915 tok/s` | — | — |
| Bonus `v3 int16` orbital (PPL `8.89769`) | `213.7 tok/s` | `157.9 tok/s` | `1.35x` |

- **Exactness and quality:** `loopy` matched its own fresh plain greedy output on **120/120** eval prompts (`114,403/114,403` tokens; per-prompt median `467.7 tok/s`, p10 `280.8`, p90 `716.8`, faster than `llama.cpp` on `119/120`) and **9,000/9,000** orbital tokens. On WikiText-2 (`32,704` tokens), Wave 5.6 `int8` scores PPL **`9.00165`** (0-ULP bit-exact to Wave 4.5, better than `v3`'s `9.00551` and the original `9.00979`). The `v3 int16` (`F16_SCALES=0`) parity run in [glimmer_ppl_v3.json](bench/results/glimmer_ppl_v3.json) scores PPL **`8.89769`** (≤ `llama.cpp` `8.90105`, `99.07%` top-1 agreement).
- **What changed:**
  - *Target CUDA kernels:* 170-SM wave-balanced `WARPS=16` `glm_gemm_v5_w16_kernel` (`STACK=0` across all 24 templates) with contiguous `cp.async` weight staging, single-pass INT4 unpack feeding `kSub=4/3` independent `mma_s8` accumulators, 1-group-ahead scale prefetch, and 2/4-barrier coalesced `float4` epilogue (`R048` `13.60 → 11.88 ms`, `R064` `16.01 → 12.89 ms`); zero-SMEM single-pass `glm_gemm4_v5_kernel` for `R024`/`R032` (`T001` `9.30 ms`, `R032` `10.94 ms`); in-place half-V pipelined `glm_attn_mma_v5_kernel` with XOR-swizzled 64-dim warp merge (`8 → 4` barriers), hoisted RoPE `sincosf`, vectorized `glm_kv_v5_kernel`, and specialized `NS=2` `glm_attn_merge_v5_kernel` (0-ULP exact); 2-stage SMEM-tiled 1-bit coarse → exact 4-bit G256 refine target LM head (`M=1024`, ~100% INT8 TC peak).
  - *DFlash-2 drafter:* cut real draft latency from `2.81 ms` (orig) / `1.85 ms` (`v3`) → **`1.34 ms/step`** (`100% STACK=0`), using 3-stage `cp.async.cg` `Q3_G64` 3-bit FFN GEMMs, native FP8 Tensor Core `mma.m16n8k32.e4m3` conv projections, half-V staged fused-KV `dfl_attn`, parallel-MLP `vec_conv_reg`, and single-kernel 1-unit exact 4096-bin Top-M + SMEM-staged coalesced 1-bit drafter LM head.
  - *Speculative decoding:* depth-32 adaptive expected-value trees calibrated to the measured 5090 verify curve (`SHALLOW_TEMP=1.35`, `SHAPE_DECAY=0.15`), `T256` verbatim copy passes, hybrid copy+tree verification preserving shallow DFlash-2 recovery branches, unlimited-length Suffix Automaton (`SamLookup`) with multi-branch and leaf copy-splicing, cold-skip ramp protection, and tree-preserving 2-block chaining (`5.70 tok/step` overall; CanItEdit `7.11`, CNN/DM `9.85`).
- **Details and artifacts:** full 120-prompt Wave 5.6 results are in [glimmer_loopy_5090_eval_w56.json](bench/results/glimmer_loopy_5090_eval_w56.json) and orbital in [glimmer_loopy_5090_orbital_w56.json](bench/results/glimmer_loopy_5090_orbital_w56.json). Earlier Wave 4.5 (`411.9 tok/s`) and `v3` (`390.1 tok/s`) results, stage-by-stage progression, roofline analysis, timing controls, WikiText-2 protocol, and reproduction commands live in [glimmer_loopy_5090_v45_eval.json](bench/results/glimmer_loopy_5090_v45_eval.json), [bench/results/glimmer_stages.md](bench/results/glimmer_stages.md), [glimmer_loopy_5090_v3_eval.json](bench/results/glimmer_loopy_5090_v3_eval.json), [glimmer_loopy_5090_v3_orbital.json](bench/results/glimmer_loopy_5090_v3_orbital.json), [glimmer_loopy_5090_v3_prefill.json](bench/results/glimmer_loopy_5090_v3_prefill.json), [glimmer_loopy_5090_v3_prefill_after.json](bench/results/glimmer_loopy_5090_v3_prefill_after.json), [glimmer_loopy_5090_v3_prefill_target.json](bench/results/glimmer_loopy_5090_v3_prefill_target.json), and [glimmer_loopy_5090_v3_int16.json](bench/results/glimmer_loopy_5090_v3_int16.json).

#### Multi-user serving (continuous batching)

![Muse Glimmer 1.5 30B multi-user serving on one RTX 5090](bench/results/loopy_glimmer_5090_multiuser.png)

On December 20, 2026, we added multi-user batched CUDA kernels (`B = 1..64` per-slot KV caches, CUDA-graphed batched decode, and live continuous-batching admission in `loopy serve --parallel N` and `loopy bench --batch`) and ran a paired HTTP streaming comparison against `llama-server -np B` on the same RTX 5090, using distinct prompts from the 120-prompt suite (`max_tokens=256`, greedy, median of 3 passes after warm-up).

| Concurrent users | `loopy serve` steady decode | `llama-server` steady decode | Speedup | `loopy` / user | `llama.cpp` / user | `loopy` E2E gen (incl. prefill) | `llama.cpp` E2E gen | `loopy bench` exact parity vs `B=1` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B=1` (plain) | `107.0 tok/s` | `90.2 tok/s` | `1.19x` | `107.0` | `90.2` | `105.6 tok/s` | `88.3 tok/s` | `1/1` |
| `B=2` (`4K`/slot) | `209.8 tok/s` | `167.2 tok/s` | `1.25x` | `104.9` | `83.6` | `204.4 tok/s` | `160.6 tok/s` | `2/2` |
| `B=3` (`4K`/slot) | `313.2 tok/s` | `237.1 tok/s` | `1.32x` | `104.4` | `79.0` | `301.1 tok/s` | `225.6 tok/s` | `3/3` |
| `B=4` (`4K`/slot) | `415.4 tok/s` | `317.6 tok/s` | `1.31x` | `103.9` | `79.4` | `394.3 tok/s` | `297.0 tok/s` | `4/4` |
| `B=8` (`4K`/slot) | `818.3 tok/s` | `586.9 tok/s` | `1.39x` | `102.3` | `73.4` | `740.7 tok/s` | `526.3 tok/s` | `8/8` |
| `B=16` (`4K`/slot) | `1,534.6 tok/s` | `872.4 tok/s` | `1.76x` | `95.9` | `54.5` | `1,272.4 tok/s` | `727.7 tok/s` | `16/16` |
| `B=32` (`4K`/slot · 131K KV) | **`2,821.2 tok/s`** | `1,175.5 tok/s` | **`2.40x`** | **`88.2`** | `36.7` | **`2,030.9 tok/s`** | `911.7 tok/s` | `32/32` |
| `B=64` (`2K`/slot · 131K KV) | **`4,634.1 tok/s`** | `1,408.2 tok/s` | **`3.29x`** | **`72.4`** | `22.0` | **`2,738.7 tok/s`** | `1,019.2 tok/s` | `64/64` |

- **Memory and parity:** Both `B=32` (`4,096` ctx/slot) and `B=64` (`2,048` ctx/slot) hold `131,072` KV cache tokens in **`22.2 GiB`** total GPU VRAM (`21.51 GiB` engine allocation, `~9.6 GiB` free on a 32 GB RTX 5090). In `loopy bench --batch`, all **128/128** tested slots across `B=1..64` match single-stream `B=1` greedy token-for-token (`4,625.6 tok/s` agg decode at `B=64`, `2,818.4` at `B=32`).
- **Artifacts:** [glimmer_loopy_5090_serve_http.json](bench/results/glimmer_loopy_5090_serve_http.json), [glimmer_loopy_5090_batch_4096.json](bench/results/glimmer_loopy_5090_batch_4096.json), [glimmer_loopy_5090_batch_2048.json](bench/results/glimmer_loopy_5090_batch_2048.json), [glimmer_llama_5090_batch_4096.json](bench/results/glimmer_llama_5090_batch_4096.json), [glimmer_llama_5090_batch_2048.json](bench/results/glimmer_llama_5090_batch_2048.json), and [bench/bench_glimmer_batch_llama.py](bench/bench_glimmer_batch_llama.py).

#### Original benchmark

The CUDA backend runs `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (15.69 GB, a dense 30B model) with its DFlash-2 drafter `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (1.88 GB), both from [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF). All runs are from 2026-12-19 on one RTX 5090 with greedy decoding and 15 draft tokens per step. `llama.cpp` is commit `e922afc` with the same two files.

**Mixed workload.** 120 prompts taken in file order from public sets: all 80 MT-Bench questions, the first 20 CanItEdit code edits and the first 20 CNN/DailyMail articles with a summary request. Each prompt generates up to 1,024 tokens, with one timed run after a warm-up. A rate is all generated tokens over all decode time, so a few fast prompts cannot lead the figure.

| Decode, `tok/s` | `loopy` DFlash-2 | `llama.cpp` DFlash-2 | Ratio | `loopy` plain | `llama.cpp` plain | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All 120 prompts | **`335.0`** | `233.2` | **`1.44x`** | `85.2` | `88.6` | `0.96x` |
| MT-Bench, 80 | `290.1` | `209.7` | `1.38x` | `85.4` | `88.8` | `0.96x` |
| CanItEdit code edits, 20 | `411.0` | `273.2` | `1.50x` | `85.0` | `88.4` | `0.96x` |
| CNN/DailyMail summaries, 20 | `558.7` | `326.8` | `1.71x` | `84.6` | `88.0` | `0.96x` |

- Per prompt, `loopy` has a median of `351.6 tok/s` with a 10th to 90th percentile range of `221.6` to `587.9`. `llama.cpp` has a median of `246.1` with a range of `158.5` to `364.2`. `loopy` is faster on 118 of 120 prompts.
- `loopy`'s DFlash-2 output equals its own plain greedy output on 120 of 120 prompts. `llama.cpp`'s DFlash-2 output equals its own plain output on 3 of 120.
- `loopy`'s plain output equals `llama.cpp`'s plain output token for token on 1 of 120 prompts. `loopy` runs 8-bit activations, as the model's quantization spec describes, and `llama.cpp` keeps activations in float. The follow-up above measures perplexity separately.
- About 14% of `loopy`'s generated tokens were accepted from a copy lookup, which verifies text the answer repeats from earlier context in the same pass as the draft. Without a drafter, both engines are bound by reading all 30B weights for each token.
- Prefill at `pp2048` is `5,363 tok/s` against `4,766 tok/s`, `1.13x`, from the paired three-run rerun of the four-prompt suite.

**One long generation.** The same recipe as the [Qwen4 DFlash2 run](#qwen4-35b-a3b-dflash2-update-on-rtx-5090): the orbital simulator prompt, 3,000 greedy tokens, three timed runs.

| 3,000 greedy tokens | `loopy` | `llama.cpp` |
| --- | ---: | ---: |
| DFlash-2 decode, 3-run mean | **`239.6 tok/s`** | `157.9 tok/s` |
| Plain decode | `84.3 tok/s` | `87.4 tok/s` |
| Speedup over plain | `2.84x` | `1.81x` |
| Tokens per verify step | `3.71` | not recorded |
| DFlash-2 output equals own plain output | 3,000 of 3,000 | no |

Only 19 of the 3,000 tokens came from the copy lookup, so this figure is the drafter and draft trees alone. Muse Glimmer's plain decode is `84.3 tok/s` where Qwen4-35B-A3B's is `303.8 tok/s`, because Qwen4 reads about 3B active parameters for each token and Muse Glimmer reads all 30B.

**Best case.** On the four-prompt suite of [bench/prompts_glimmer.json](bench/prompts_glimmer.json) at 256 tokens per prompt, with the median of 3 runs and `loopy` run before and after `llama.cpp`:

| DFlash-2 decode, 256 tokens | `loopy` | `llama.cpp` | Ratio |
| --- | ---: | ---: | ---: |
| `short_qa` | `254.6 tok/s` | `154.0 tok/s` | `1.65x` |
| `code_refactor` | **`4,180.8 tok/s`** | `807.5 tok/s` | `5.18x` |
| `long_context` | `760.8 tok/s` | `278.5 tok/s` | `2.73x` |
| `story_gen` | `262.1 tok/s` | `169.3 tok/s` | `1.55x` |
| Mean of the four | `1,364.6 tok/s` | `352.3 tok/s` | `3.87x` |

The `code_refactor` answer repeats the prompt's code, and the copy lookup verifies about 127 repeated tokens per pass, so 256 tokens finish in two passes. The copy thresholds were tuned on these four prompts. At 1,024 tokens per prompt the same suite runs at `272.6 tok/s` against `195.5 tok/s` over all tokens. The mixed-workload figure above is the one to expect in ordinary use.

Result files are [glimmer_loopy_5090_eval.json](bench/results/glimmer_loopy_5090_eval.json), [glimmer_llama_5090_eval.json](bench/results/glimmer_llama_5090_eval.json), [glimmer_loopy_5090_orbital.json](bench/results/glimmer_loopy_5090_orbital.json), [glimmer_llama_5090_orbital.json](bench/results/glimmer_llama_5090_orbital.json), [glimmer_loopy_5090_v2.json](bench/results/glimmer_loopy_5090_v2.json) and [glimmer_llama_5090.json](bench/results/glimmer_llama_5090.json). The evaluation files omit generated text, because the summary prompts quote news articles, and keep token IDs. Build the 120 prompts with `bench/build_glimmer_eval_prompts.py`, run `loopy bench --prompts-json <file> --json` and `bench/bench_glimmer_llama.py`, and render the chart with `scripts/render_glimmer_card.py`.

### Muse Glimmer 1.5 30B UD-IQ2_XS on Apple M6 (16 GB, Metal)

![Muse Glimmer 1.5 30B UD-IQ2_XS on Apple M6 Mac mini (16 GB, Metal)](bench/results/loopy_glimmer_m6.png)

On December 20, 2026, we brought native Metal support for Muse Glimmer 1.5 30B to an Apple M6 Mac mini VM (`16 GB` unified memory, `14 GiB` Metal working set), and on December 22, 2026 shipped a second optimization pass (**v4**: `Q4qIlv4` 4-row interleaved packing for `77.6%` of weights, GQA-16 + DFlash-2 GQA-4 `simdgroup_half8x8` FlashAttention-2, Method-of-Four-Russians 2-stage 1-bit coarse → exact `IQ3_S` LM head, deferred-scale integer-half MMA, `Q4_K` `mmh`, 103 fused norm barriers, single-CB drafter commit/inject/draft, and M6-calibrated `T=8`/`T=16` adaptive trees). Running `Muse-Glimmer-1.5-30B-UD-IQ2_XS.gguf` (`10.72 GiB`, from `unsloth/Muse-Glimmer-1.5-30B-GGUF`) alongside `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf` (`1.47 GiB`, from `ggml-org/dflash-Muse-Glimmer-1.5-30B-GGUF`) fits both models and KV caches in **`12.60 GiB`** device memory with zero swap (`11.64 GiB` target-only for `B=1..16` multi-user serving, `0.9–3.3 s` warm load).

| Metric | `loopy` v4 (Metal) | `loopy` prev (`c600a4b`) | `llama.cpp` (`56354d960`) | Speedup vs `llama.cpp` |
| --- | ---: | ---: | ---: | ---: |
| Synthetic `pp128` prefill | **`84.3 tok/s`** | `80.3 tok/s` | `17.3 tok/s` | **`4.88x`** |
| Synthetic `pp512` prefill (`~99%` M6 FP16 peak) | **`89.7 tok/s`** | `75.1 tok/s` | `26.7 tok/s` | **`3.36x`** |
| Synthetic `pp2048` prefill (`+28%` vs prev) | **`83.9 tok/s`** | `65.6 tok/s` | `25.7 tok/s` | **`3.26x`** |
| Synthetic `tg128` plain decode (`84%` M6 DRAM peak) | **`12.04 tok/s`** | `9.96 tok/s` | `2.69 tok/s` | **`4.48x`** |
| DFlash-2 4-prompt mean (`+45%` vs prev) | **`35.28 tok/s`** (`2.98x` plain) | `24.26 tok/s` | — | **`13.1x`** vs `tg128` |
| `short_qa` (166p / 128g, `3.20 tok/step`) | **`23.93 tok/s`** (`11.96` plain) | `20.46 tok/s` | `0.78 tok/s` DFlash-2 (`2.66` plain) | **`30.7x`** (`9.0x` vs plain) |
| `code_refactor` (669p / 128g, `4.13 tok/step`) | **`26.09 tok/s`** (`11.86` plain) | `17.82 tok/s` | `2.3 tok/s` plain | **`11.3x`** vs plain |
| `story_gen` (178p / 128g, `3.97 tok/step`) | **`26.79 tok/s`** (`11.89` plain) | `21.40 tok/s` | — | — |
| `long_context` (2,870p / 128g, `32.0 tok/step`) | **`64.32 tok/s`** (`11.66` plain) | `37.38 tok/s` | — | — |
| Multi-user `B=1` / `B=2` (`ctx=2048`/slot) | **`11.81`** / **`22.01 tok/s`** | `9.78` / `11.40 tok/s` | — | `1/1`, `2/2` exact (`1.93x` prev) |
| Multi-user `B=4` (`ctx=2048`/slot) | **`36.16 tok/s`** (`9.04/user`) | `22.71 tok/s` | — | `4/4` exact (`1.59x` prev) |
| Multi-user `B=8` (`ctx=2048`/slot) | **`68.16 tok/s`** (`8.52/user`) | `44.93 tok/s` | — | `8/8` exact (`1.52x` prev) |
| Multi-user `B=16` (`ctx=1024`/slot) | **`74.66 tok/s`** (`4.67/user`) | — | — | `16/16` exact (**`6.3x` `B=1`**) |

- **Exactness:** DFlash-2 with adaptive trees, SAM lookup, `Q4qIlv4` packing, FlashAttention-2, and the M4R 2-stage 1-bit LM head matched plain `loopy` (and the previous `c600a4b` baseline) token-for-token on **4/4** prompts (`512/512` tokens). Batched decode matched `B=1` single-stream greedy output on **31/31** tested slots across `B=1, 2, 4, 8, 16`.
- **Roofline saturation:** On the 12-core Apple M6 (`152 GB/s` DRAM peak, `~4.8 TFLOP/s` FP16 MMA peak), `pp512` (`89.71 tok/s`) sustains **`4.76 TFLOP/s` (~99% of FP16 tensor peak)** and `tg128` (`12.04 tok/s`) sustains **`128 GB/s` (~84% of DRAM peak)**.
- **Virtualization caveat:** This VM exposes `Apple Paravirtual device` (`MTLGPUFamilyApple5`). Stock `llama.cpp` disables Metal simdgroup reductions and simdgroup matrix multiplication on `Apple5` virtualized GPUs (which explains its `2.69 tok/s` plain and `0.78 tok/s` DFlash-2 rates), whereas `loopy` executes `simd_sum` and `simdgroup_half8x8 -> simdgroup_float8x8` natively on the M6 GPU.
- **Implementation notes:** Run `loopy pack <model.gguf>` once to build the `Q4qIlv4` interleaved cache (`253` matrices, `8.44 GiB`); the 2-stage 1-bit LM head (`160.3 MiB`) auto-builds and mmaps on first load. GQA-16 (`glm_attn_gqa16_flash`) and DFlash-2 GQA-4 (`dfl_block_attn_flash`) share `32×128` `K/V` tiles across all GQA heads and token blocks (`64×` / `32×` less KV bandwidth), keeping `pp2048` flat at `83.9 tok/s` and drafter latency flat at `19.1–19.6 ms` across 166–2,870 prompt tokens.
- **Artifacts:** [glimmer_loopy_m6_v4_main.json](bench/results/glimmer_loopy_m6_v4_main.json), [glimmer_loopy_m6_v4_batch.json](bench/results/glimmer_loopy_m6_v4_batch.json), [glimmer_loopy_m6_v4_batch16.json](bench/results/glimmer_loopy_m6_v4_batch16.json), [glimmer_loopy_m6_main.json](bench/results/glimmer_loopy_m6_main.json) (`c600a4b`), [glimmer_loopy_m6_batch.json](bench/results/glimmer_loopy_m6_batch.json) (`c600a4b`), and [glimmer_llama_m6_baseline.json](bench/results/glimmer_llama_m6_baseline.json).

### Gemma 4

- **Apple M1 Max (26B-A4B Q4_0)** in [bench/results/comparison.md](bench/results/comparison.md), 3 interleaved rounds: `81.07 tok/s` `tg128`, `1.16x`, `84.32 tok/s` `short_qa` decode at `0.55 GB` peak host RSS vs `10.78 GB` for llama.cpp, and prefill at `0.61x` to `0.70x` of llama.cpp. `batch8` aggregate decode is `147.88 tok/s`, `1.58x`, with `24/24` parity. End to end the same batch is slower than llama.cpp, `52.70` against `73.78 tok/s`. The `Q2_K` file in the same report is also slower than llama.cpp, `59.82` against `64.33 tok/s` on `tg128`, `0.93x`.
- **Mac mini M4 Pro (26B-A4B UD-IQ3_XXS)** in [bench/results/mac/comparison_gemma4_26b_a4b_mac.md](bench/results/mac/comparison_gemma4_26b_a4b_mac.md), 5 `loopy` rounds on 2026-12-11 against one stored llama.cpp run from 2026-12-10: `82.8 tok/s` MTP 4-prompt mean (`1.36x`), `64.66 tok/s` `tg128` (`1.16x`), and `711.17 tok/s` `pp512` (`1.06x`) at `1.59 GB` peak RSS vs `12.63 GB` for llama.cpp.
- **Mac mini M4 Pro (31B Dense UD-IQ3_XXS)** in [bench/results/mac/comparison_gemma4_31b_mac.md](bench/results/mac/comparison_gemma4_31b_mac.md), 5 `loopy` rounds against one stored llama.cpp run, both on 2026-12-10: `22.9 tok/s` MTP 4-prompt mean (`1.22x`), `13.33 tok/s` `tg128` (`1.31x`), and `94.99 tok/s` `pp512` (`1.09x`) with `128/128` greedy parity on all 4 prompts.
- **RTX 5090 (26B-A4B Q4_0)** in [bench/results/comparison_5090.md](bench/results/comparison_5090.md), 2 interleaved rounds, llama.cpp `build_commit` `e339c7d` in the JSON and no build flags recorded: `368.10 tok/s` `tg128`, `1.17x`, `376.55 tok/s` `short_qa` `loopy:auto`, `1,217.04 tok/s` `batch16`, `2.05x` with `32/32` parity, and prefill at `0.50x` to `0.72x` of llama.cpp.

### Qwen4-35B-A3B IQ2_XS on a Mac mini (M4 Pro VM, 16 GB)

![Qwen4-35B-A3B IQ2_XS on a Mac mini](bench/results/mac/loopy_qwen4_mac_final.png)

The model file is `Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf` from `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`. It is a different file from the `Q4_K_M` in the 5090 section, and no `loopy pull` alias fetches it, so pull it by its `hf://` path. Both engines run this GGUF and its built-in MTP head.

`loopy` numbers are medians of 5 rounds on 2026-12-08 with `LOOPY_BENCH_WARM=1`, which runs each timed case once untimed first. `llama.cpp` numbers come from one stored run on 2026-12-07. That `llama.cpp` was built with [bench/mac/llama_force_simdgroup.patch](bench/mac/llama_force_simdgroup.patch), which turns on its simdgroup kernels on this VM's GPU. The first 5-round run had no warm pass and an earlier `loopy` build. It measured `pp512` at `0.80x` and `pp2048` at `0.44x` of `llama.cpp`, see [bench/results/mac/comparison_qwen4_mac_nowarm.md](bench/results/mac/comparison_qwen4_mac_nowarm.md). Tables in [bench/results/mac/comparison_qwen4_mac.md](bench/results/mac/comparison_qwen4_mac.md), design in [docs/qwen4_metal_port.md](docs/qwen4_metal_port.md), ceilings in [bench/mac/THEORY.md](bench/mac/THEORY.md).

| Metric | loopy | llama.cpp |
| --- | ---: | ---: |
| Single-user MTP 4-prompt mean | `73.8 tok/s` | `45.3 tok/s` |
| `pp512` prefill | `566.6 tok/s` | `315.0 tok/s` |
| `tg128` raw decode | `59.4 tok/s` | `43.6 tok/s` |
| `batch8` aggregate decode | `118.6 tok/s` | `79.1 tok/s` |
| `batch16` aggregate decode | `120.9 tok/s` | `3.6 tok/s` (swapping) |

loopy matches its f64 CPU reference on 128/128 tokens for `short_qa`, `code_refactor` and `long_context`. On `story_gen` it leaves the reference at a near-tie with margin under `0.01`. llama.cpp matches the reference on 0 of 4 prompts, and 2 of its 4 divergences are near-ties.

`--ctx-size` sets the context for `run` and `bench` (default 8192). On this VM the K/V cache fits in GPU memory up to about 59K tokens with MTP and 75K for plain decode. Past that, `--kv-offload [DIR]` keeps the cache in a memory-mapped file and copies in only the key blocks sparse attention selects. The output tokens are the same. Decode in tok/s, plain and with MTP, from [qwen4_kv_offload_mac.json](bench/results/mac/long_ctx/qwen4_kv_offload_mac.json):

| Context | In GPU memory | `--kv-offload` |
| ---: | ---: | ---: |
| 12.5K | `49.4` / `60.4` | `40.8` / `53.2` |
| 25K | `48.1` / `59.7` | `37.0` / `50.0` |
| 52.8K | `47.9` / `61.8` | `35.5` / `47.0` |
| 85.2K | out of memory | `25.8` / `27.8` |
| 153K | out of memory | `10.1` plain |

At 153K the 4.1 GiB store no longer fits in RAM beside the weights, so the SSD sets the pace: prefill drops to 60 tok/s.

### Inkling 2 Mini UD-IQ3_XXS on the same Mac mini

![Inkling 2 Mini on a Mac mini](bench/results/mac/loopy_inkling2_mac_final.png)

Both engines run the same `dspark-Inkling-2-Mini-Q8_0.gguf` drafter with at most 3 draft tokens per step. That is loopy's default for this drafter, `DEFAULT_INKLING2_DSPARK_DRAFT_LEN` in `crates/loopy-cli/src/common.rs`, and the `draft_len` the llama.cpp files record. The linked table's header prints `loopy K_max=6`. That is a fixed string in `bench/compare.py` and does not describe DSpark.

loopy numbers are medians of 5 rounds on 2026-12-10, in [bench/results/mac/comparison_inkling2_mac_dspark.md](bench/results/mac/comparison_inkling2_mac_dspark.md). The llama.cpp decode numbers `14.1` and `7.6` are not in that table. They are 4-prompt means of per-prompt medians over 3 runs on 2026-12-09: [r1](bench/results/mac/llama_inkling2_mac_dspark_r1.json), [r2](bench/results/mac/llama_inkling2_mac_dspark_r2.json), [r3](bench/results/mac/llama_inkling2_mac_dspark_r3.json). The table's `llama:none` rows show an older stored run from 2026-12-08 at a mean of `7.2 tok/s`, and that stored run also supplies the llama.cpp prefill, `tg128` and `batch8` numbers.

| Metric | loopy | llama.cpp |
| --- | ---: | ---: |
| Single-user DSpark 4-prompt mean | `39.8 tok/s` | `14.1 tok/s` |
| Plain decode 4-prompt mean | `33.6 tok/s` | `7.6 tok/s` |
| `pp512` prefill | `350.3 tok/s` | `259.8 tok/s` |
| `tg128` raw decode | `34.5 tok/s` | `9.1 tok/s` |
| `batch8` aggregate decode | `75.9 tok/s` | `2.4 tok/s` (swapping) |
| `batch16` aggregate decode | `87.3 tok/s` | not run |

DSpark output equals plain loopy output on 2560/2560 tokens. Against the f64 CPU reference over all 128 tokens, loopy matches on `short_qa`, `long_context` and `story_gen` and leaves `code_refactor` at token 84, where the reference's top two logits differ by 0.03. llama.cpp leaves the reference on all 4 prompts. All 4 are near-ties, with margins from under `0.01` to `0.15`.

### Inkling 2 Mini Base 3-bit MLX on the same Mac mini

[scripts/inkling2_base_mlx/](scripts/inkling2_base_mlx/README.md) quantizes `thinkingmachines/Inkling-2-Mini-Base` from `19.53 GB` to an `11.83 GB` MLX checkpoint (`3-bit` routed experts with `bfloat16` scales/biases, `6-bit` embedding/head, `8-bit` or optional `6-bit` attention) and pairs it with custom Metal kernels (`fast_kernels.py`), a static-cache `mx.compile` runner (`fast_model.py`), and a native 4-bit MLX DSpark + n-gram suffix drafter (`fast_dspark.py`).

The fast-runner numbers below exist only as text in the scripts README, with no raw output in the repo. The stock `mlx_lm` numbers come from [results/verify.json](scripts/inkling2_base_mlx/results/verify.json) and [results/fidelity.json](scripts/inkling2_base_mlx/results/fidelity.json). The two columns are not the same checkpoint. The fast runner uses 6-bit attention, stock uses 8-bit, and the scripts README says the stock run predates the re-store of expert scales and biases as `bfloat16`. Stock `mlx_lm` has no drafter, so the speculative rows compare against its plain decode, and it has no batch run.

| Metric | Fast MLX (`--attn-bits 6`) | Stock `mlx_lm` (8-bit attention) | Speedup | Peak wired |
| --- | ---: | ---: | ---: | ---: |
| Plain decode, short | `58.1 tok/s` | `20.55 tok/s` | `2.83x` | `11.89 GiB` |
| Speculative decode, prose (512 ctx) | `60.2 tok/s` | `20.33 tok/s` plain, 512 ctx | `2.96x` | `11.92 GiB` |
| Speculative decode, factual | `66.2 tok/s` | `20.55 tok/s` plain | `3.22x` | `12.09 GiB` |
| Speculative decode, Python code | `75.8 tok/s` | `20.55 tok/s` plain | `3.69x` | `12.00 GiB` |
| Speculative decode, RAG copy | `102.8 tok/s` | `20.55 tok/s` plain | `5.00x` | `11.93 GiB` |
| `pp512` prefill (`step=256`) | `363.6 tok/s` | `285 tok/s` | `1.28x` | `11.66 GiB` |
| `batch8` distinct prompts, aggregate | `136.6 tok/s` | not run | n/a | `12.07 GiB` |
| `batch16` distinct prompts, aggregate | `149.1 tok/s` | not run | n/a | `12.54 GiB` |

On 8,188 tokens of `eval/neutral`, the original checkpoint has `PPL = 4.9175`. Stock `mlx_lm` at 8-bit attention scores `KL = 0.04074`, `PPL = 5.0259` and `92.24%` top-1, per `results/fidelity.json`. The scripts README reports the fast runner at `KL = 0.04096`, `PPL = 5.0307` and `92.01%` top-1 with 8-bit attention, and at `KL = 0.04159`, `PPL = 5.0312` and `91.98%` top-1 with 6-bit attention.
