# Muse Glimmer 1.5 30B on one RTX 5090

December 19, 2026 · Instabox · CUDA 13.0.88 · driver 580.178.04 · one active request · greedy Q4_K target · 15 draft tokens · 8,192-token context.

![Throughput chart](loopy_glimmer_5090_stages.png)

## Results

| Tokens per second | Original Loopy | Updated Loopy | Change | Saved llama.cpp |
|---|---:|---:|---:|---:|
| DFlash-2, all 120 prompts | 335.0 | **345.0** | +3.0% | 233.2 |
| MT-Bench, 80 | 290.1 | 298.9 | +3.0% | 209.7 |
| CanItEdit, 20 | 411.0 | 423.0 | +2.9% | 273.2 |
| CNN/DailyMail, 20 | 558.7 | 573.6 | +2.7% | 326.8 |
| DFlash-2, orbital simulator | 239.6 | **248.0** | +3.5% | 157.9 |
| Plain, all 120 prompts | 85.2 | 88.7 | +4.1% | 88.6 |
| Plain, orbital simulator | 84.3 | 87.7 | +4.1% | 87.4 |
| Prefill, 2,048 tokens | 5,363 | **5,894** | +9.9% | 4,766 |

Loopy beat the original on 115/120 mixed prompts and the saved llama.cpp DFlash-2 run on 118/120. The mixed speedup over updated plain decoding was 3.89×. The original and llama.cpp throughput columns are archived results. The target-only timing controls below were rerun on this VM.

- [Mixed run](glimmer_loopy_5090_stages_eval.json) and [original](glimmer_loopy_5090_eval.json). Each mode got a warm-up and one timed generation per prompt, capped at 1,024 tokens. DFlash-2 matched fresh greedy and the original IDs for all 116,273 tokens. The published mixed rate divides all generated tokens by total decode time. Excluding each prompt's first token, which comes from prefill, gives 344.6 versus 334.7 tok/s. The new per-prompt median was 363.1 tok/s.
- [Orbital simulator](glimmer_loopy_5090_stages_orbital.json) and [original](glimmer_loopy_5090_orbital.json). The same prompt as the Qwen comparison took 179 Glimmer input tokens. Three 3,000-token runs measured 247.975, 247.970 and 247.959 tok/s, averaging 247.968. All 9,000 IDs matched. Plain greedy measured 87.736 tok/s, giving 2.83× with DFlash-2. The median run accepted 2,193 of 12,194 proposals (18.0%), including 23 from lookup. It emitted 3.72 tokens per verification. At 15.0 ms per step, reaching 700 tok/s would require about 10.5 tokens per step.
- Synthetic prefill averaged the best of three [before](glimmer_loopy_5090_stages_prefill.json) and [after](glimmer_loopy_5090_stages_prefill_after.json) the long runs. The 512-token rate averaged 5,976 tok/s. The [four-prompt check](glimmer_loopy_5090_stages_four.json) also reproduced all 4,096 original tokens, using 512-token prefill chunks.
- Both updated plain and synthetic benchmarks skip unnecessary drafter injection. With the drafter **unloaded on both builds**, the original binary measured 5,575 tok/s at pp2048 and 87.3 at tg128. The updated binary at the original 512-token chunk size measured 5,598 and 89.9. Raising the chunk size to 2,048 gave 5,904 and 89.8. That makes the target-only prefill gain **5.9%**. The larger buffers raise reported allocations with the drafter from 17.5 to 22.1 GiB.

## Where the time went

The performance targets were missed. Mixed verification cost fell from 15.65 to 15.16 ms per step. The target took 12.60 ms and the drafter took 2.55 ms. The average number of tokens emitted per step moved from 5.24 to 5.23. Copy lookup skipped 188 drafter calls. It contributed 18,587 tokens, up from 16,753, but accepted only 28.9% of its proposals, below the previous 29.9% and the proposed 55% threshold. The expanded accounting includes grafted branches and copy-only proposals.

1. **Lookup and trees.** A rolling trigram index keeps eight recent matches. Strong copies can bypass drafting, with a cooldown on misses. Weaker matches can share tree edges. Temperature, depth penalty and graft length are tunable. The selected tree kept 15 proposals.
2. **Drafter.** The preset uses BF16 projection MMA, faster attention, tiled INT8 injection for longer passes and a second stream with an event before layer-zero attention. Full vocabulary won. The lowest 16K, 32K, 64K and 96K token IDs covered 76.2%, 85.2%, 92.0% and 95.4% of generated tokens respectively. This measures output coverage, not top-16 candidate recall. Narrowing the head saved work but reduced accepted tokens enough to lose throughput. The optional prompt rows are gathered from the original packed head on device.
3. **Target.** The exact path combines attention merge, gate and quantization, fuses single-token KV writes, parallelizes vector work and commits all layers in one launch. The optional direct tree path gathers ancestors at their original positions to preserve reduction order. The split-K heuristic applies to prefill only to preserve exact verification. Chaining and 23-, 31- and 47-node trees were slower on the calibration split.
4. **Prefill.** The preset keeps exact W4A8 with larger chunks. The pipelined 128×64 kernel, fused gate/up epilogue, tiled half-precision attention and NVFP4 path are experiments. NVFP4 converts projections on demand to limit memory. The optional prefix cache reuses live rows and keeps up to 32 host pages of 64 tokens each, keyed by exact token blocks and parent. The serial server supports greedy requests. Prefix reuse was disabled for all headline numbers.

The [baseline profile](glimmer_profile_baseline.txt) and [updated profile](glimmer_profile_stages.txt) include per-kernel times with graphs and overlap disabled. Committing a tree path including tap rows fell from about 425 to 21 microseconds. Unprofiled 16-token tree verification after a 200-token context fell from 12.34 to 12.08 ms. Profiles help attribute work, while end-to-end rates come from the normal graph path.

The [controls and sweep](glimmer_loopy_5090_stages_controls.json) include a 128-token screen on 60 odd-indexed prompts. The held-out 60 even-indexed prompts improved from 493.9 to 499.1 tok/s over the development build's defaults, with 60/60 matches. The screen preceded the final attention specialization. The prompt-specific shortlist was tested separately on the newer build. Timings across these builds are not paired. The full suite includes the calibration prompts.

On the 3,000-token orbital prompt, one timed replay per tree size gave 226.1, 230.5 and 218.5 tok/s at 23, 31 and 47 proposals. Each matched all 3,000 original IDs. The 47-node tree emitted 4.27 tokens per step, but each verification took longer. Chaining above 0.65 confidence fired nine times and reached 247.1 tok/s. The 15-node configuration without chaining remained fastest.

## Quality checks

The selected target path reproduced all 32,704 teacher-forced top-1 predictions and the original INT8 perplexity (9.00979) on 64 disjoint 512-token WikiText-2 test chunks. This establishes parity with Loopy on this sample. The [quality results](glimmer_ppl_baseline.json) also show an existing **+0.109** perplexity gap to llama.cpp (8.90105). Changing only target activations to INT16 gave 8.89757. INT8 and llama.cpp agreed on 93.07% of top predictions. This does not establish equal task accuracy across engines.

| Target-only experiment | pp2048 tok/s | WikiText-2 PPL | Selected |
|---|---:|---:|---|
| Exact W4A8, larger chunks | 5,904 | 9.00979 | Yes |
| Dynamic split-K during prefill | 6,526 | 8.99316 | No |
| Pipelined W4A8 | 4,926 | — | No |
| Pipelined with dynamic split and fused gate/up | 5,592 | — | No |
| Tiled prefill attention | 6,340 | 9.01733 | No |
| Single-pass FP16 attention | 6,319 | 9.00048 | No |
| Single-pass FP16 and FMAD | 6,423 | 9.03000 | No |
| NVFP4 prefill | 2,588 | 9.69638 | No |

Dynamic split-K produced different output on all four 1,024-token prompts versus the original greedy IDs. It stayed off despite a lower perplexity. The fast attention plus FMAD result exceeded the proposed +0.02 PPL limit by 0.00021. FP4 exceeded its +0.05 limit. Faster attention modes that passed the perplexity threshold still changed predictions. They remain opt-in. A dash indicates an unscored configuration.

## Verification

After the timed run, the build with serial serving and the bounded prefix cache replayed the same 120 prompts and all three orbital repetitions against the saved greedy tokens. All matched. The speculative replay measured 344.45 tok/s on the mixed set excluding first tokens, compared with 344.63 on the paired build by the same convention. Its orbital mean was 248.28 tok/s. The chart uses the paired measurements.

Both CUDA test configurations passed all 18 active tests and the separate real-model parity test passed. Serial API checks in greedy and DFlash-2 modes restored 384 cached tokens after switching away from a 448-token input and returning to it, then 447 on immediate reuse of the 448-token input. Responses were identical across those visits. Streaming chat completed and non-greedy requests returned HTTP 400. The macOS workspace had 333 passes and 11 ignored tests.

## Reproduce the measurements

Run the following commands from the repository root on a dedicated RTX 5090. Place the DFlash-2 GGUF alongside the target under the name `dflash-<target filename>`. The benchmark runner clears inherited Glimmer tuning variables and writes a result only after verifying the prompt IDs, lengths, repetitions and greedy IDs. Set `--output` to another directory to preserve the checked-in files.

```sh
cargo build --release -p loopy-cli
model="$HOME/.cache/loopy/models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
export LOOPY_GLIMMER_GGUF="$model"
export LOOPY_GLIMMER_DFLASH_GGUF="$(dirname "$model")/dflash-$(basename "$model")"
cargo test --release -p loopy-engine --test glimmer_cuda_tests -- --test-threads=1
cargo test --release -p loopy-engine --test glimmer_cuda_tests -- --ignored --nocapture real_model_speculative_equals_greedy
python3 bench/build_glimmer_eval_prompts.py --cache-dir /tmp/glm-data --out /tmp/glm-eval.json
python3 bench/run_glimmer_stages.py "$model" /tmp/glm-eval.json
python3 scripts/render_glimmer_stages.py
```

For the calibration sweep, use a clean shell with no Glimmer overrides. Rendering the PNG requires Chrome or Chromium.

```sh
python3 bench/sweep_glimmer.py target/release/loopy "$model" /tmp/glm-eval.json \
    bench/results/glimmer_loopy_5090_eval.json /tmp/glm-sweep --tokens 128
```

For the quality comparison, extract [WikiText-2 raw](https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip) and build llama.cpp at `e922afc`. The comparison program consumes the same token IDs and scores every label after the first token of each independent block. This protocol differs from tools that discard half a context as warm-up.

```sh
for act in int8 int16; do
    LOOPY_GLIMMER_ACT=$act LOOPY_GLIMMER_PPL_TEXT=wikitext-2-raw/wiki.test.raw \
        LOOPY_GLIMMER_PPL_DUMP="/tmp/$act.ids" target/release/loopy bench \
        -m "$model" --spec off --skip-synthetic --skip-prompts --json
done
llama="$HOME/llama.cpp-glimmer"
c++ -std=c++17 -O3 -I"$llama/include" -I"$llama/ggml/include" \
    bench/glimmer_ppl_compare.cpp -L"$llama/build/bin" -Wl,-rpath,"$llama/build/bin" \
    -lllama -o /tmp/glm-ppl
/tmp/glm-ppl "$model" /tmp/int8.ids
```

---

## v3 Final Results (December 20, 2026)

![v3 throughput chart](loopy_glimmer_5090_v3.png)

All changes preserve single-user (`B = 1`), single-RTX-5090, 100% lossless speculative decoding (`dflash2 == fresh plain greedy`), and WikiText-2 PPL ≤ original `loopy` (`9.00979`).

| Metric | Original Loopy | Stages | **Loopy v3** | v3 vs Stages | v3 vs Original | Saved llama.cpp | v3 vs llama.cpp |
|---|---:|---:|---:|---:|---:|---:|---:|
| DFlash-2, all 120 prompts | 335.0 | 345.0 | **390.1** | +13.1% | +16.5% | 233.2 | **1.67×** |
| MT-Bench, 80 | 290.1 | 298.9 | **337.8** | +13.0% | +16.4% | 209.7 | **1.61×** |
| CanItEdit, 20 | 411.0 | 423.0 | **484.2** | +14.5% | +17.8% | 273.2 | **1.77×** |
| CNN/DailyMail, 20 | 558.7 | 573.6 | **632.9** | +10.3% | +13.3% | 326.8 | **1.94×** |
| DFlash-2, orbital (3×3,000) | 239.6 | 248.0 | **270.6** | +9.1% | +12.9% | 157.9 | **1.71×** |
| Plain, all 120 prompts | 85.2 | 88.7 | **96.1** | +8.3% | +12.8% | 88.6 | **1.08×** |
| Plain, orbital | 84.3 | 87.7 | **93.9** | +7.1% | +11.4% | 87.4 | **1.07×** |
| Synthetic `tg128` (target-only) | — | 88.7 | **98.9** | +11.5% | — | 88.6 | **1.12×** |
| Prefill `pp2048` (mean before/after) | 5,363 | 5,894 | **6,829.5** | +15.9% | +27.3% | 4,766 | **1.43×** |
| Prefill `pp512` (mean before/after) | — | 5,976 | **6,975.0** | +16.7% | — | — | — |
| Bonus `int16` orbital (PPL 8.89769) | — | — | **213.7** | — | — | 157.9 | **1.35×** |

### Exactness & Quality (WikiText-2, 32,704 tokens)

- **120/120** eval prompts (`114,649` tokens) matched fresh plain greedy; beat `stages` on **102/120** and `llama.cpp` on **119/120** (median **416.6 tok/s**, p10 `255.3`, p90 `665.7`).
- **9,000/9,000** orbital tokens matched across 3 reps (`270.71, 270.74, 270.37 tok/s`; `763` steps, `2,235/22,883` accepted, `21/120` lookup).
- **Mixed step breakdown:** `5.726 tok/step`, `14.677 ms/step` = **`1.853 ms` draft** (`-34.1%` vs original `2.81 ms`, `-27.3%` vs stages `2.55 ms`) + **`12.803 ms` target**.
- **WikiText-2 PPL** ([glimmer_ppl_v3.json](glimmer_ppl_v3.json)):
  - `loopy v3 (int8, F16_SCALES=1)`: **`9.00551`** (≤ `9.00979` original), top-1 accuracy `0.53269`, top-1 agreement vs `llama.cpp` **`93.17%`** (≥ `93.0%`).
  - `loopy v3 (int16, F16_SCALES=0)`: **`8.89769`** (≤ `llama.cpp` `8.90105`), top-1 accuracy `0.53367`, top-1 agreement vs `llama.cpp` **`99.07%`**.
- **Tests:** macOS `cargo test --workspace` green; RTX 5090 `glimmer_cuda_tests` **20/20** under both `F16_SCALES=1` and `0`; `real_model_speculative_equals_greedy` **1,102.9 tok/s** (`15.00 tok/step`).

### What Landed in v3

1. **Target kernels:** templated `glm_gemm_kernel` / `glm_gemm_tiled_kernel`, compact split-K strides, low default split `{2, 2, 1, 3, 1}`, register-resident `glm_vec_reg_kernel`, fused `SwiGLU + amax` (`n <= 32`) + `glm_quant_direct_kernel`, `exact_s2` (`ATTN_EXACT=1, SLICES=2`) + register-only `attn_merge<true>`, `LOOPY_GLIMMER_F16_SCALES=1` (2,112 B/tile except `head` kept at f32 scales for `PL=2`/`gather_head_rows` safety), 4-op `__byte_perm` `spread4` (`spread4_sm` kept on `NOCT=16, WARPS=16`), 255-reg `WARPS=8` `__launch_bounds__` (0 spills on `<8,8>` / `<16,8>`), and auto `WARPS` selector (`8` for `n<=24 / 33..48 / 65..96`, `16` otherwise).
2. **Drafter:** `DRAFT_ACT=int8` (`DFL_WARPS=1`), `DFL_FUSE_GU=1`, `DFL_FUSE_ATTN=0`, `GEMV_SPLIT=2`, `Dfl kDefaultSplit={2, 2, 2, 1, 1, 3}`, `AUTO_INJECT=0` (contended with target tail), and **2-stage 1-bit coarse → exact row-major G256 refine LM head** (`M=512, WARPS=4`, 0 spills; profiled `head+topk`: `592.5 → 214.0 µs`, real `draft_ms`: `2.55 → 1.853 ms`).
3. **Speculative yield:** depth-32 trees (`GLM_TREE_DEPTH=32`, `kTreeTiles=3`, `41,984 B <= 48 KB`), `BinaryHeap` `ranked_tree_scored`, and expected-value `LOOPY_GLIMMER_ADAPTIVE_TREE=1` using the measured RTX 5090 latency curve (`10.89 / 11.76 / 12.11 / 15.34 / 17.34 ms`). Linear multi-block chaining (`CHAIN_PATH_P`) was measured and rejected (disabled trees on confident steps, dropping odd-60 from `585.6 → 565.9 tok/s`).

### Roofline Analysis (RTX 5090, 1,792 GB/s GDDR7 peak)

- **Target active weights per pass:** `14.09 GB` standard (`7.86 ms` floor), **`13.68 GB` with `f16` G256 scales** (`7.63 ms` floor, `head` at `f32` scales).
- **Measured single-token target pass (`T001`):** **`10.138 ms`** (`1,349 GB/s` effective end-to-end = **75.3%** of peak GDDR7 bandwidth including attention, norms, RoPE, quant, embed, argmax; GEMMs alone are ~`1,500–1,650 GB/s`).
- **Measured 32-token tree verify (`R032`):** **`12.119 ms`** (`+1.98 ms` over `T001` to verify 31 speculative tokens in parallel).
- **Why 10× over 345 tok/s (`3,450 tok/s` single-stream `B=1` prose) is physically impossible with exact Q4_K + DFlash-2:** At `14.68 ms/step` (`12.80 ms` target + `1.85 ms` draft), reaching `3,450 tok/s` requires **`50.6` accepted tokens per step** (and even at the absolute 100%-bandwidth zero-overhead hardware floor of `7.63 ms` target + `0 ms` draft, it would require **`26.3` accepted tokens per step** every single step — far beyond DFlash-2's 15-token block and ~`3.9–5.7` empirical acceptance on non-repetitive text).
- **Artifacts:** [eval](glimmer_loopy_5090_v3_eval.json), [orbital](glimmer_loopy_5090_v3_orbital.json), [prefill](glimmer_loopy_5090_v3_prefill.json), [prefill_after](glimmer_loopy_5090_v3_prefill_after.json), [prefill_target](glimmer_loopy_5090_v3_prefill_target.json), [int16](glimmer_loopy_5090_v3_int16.json), [ppl](glimmer_ppl_v3.json), [profile](glimmer_profile_v3.txt), [script](../../scripts/glimmer_5090.sh).
