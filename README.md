# loopy

[![CI](https://github.com/itsthecsguy/loopy/actions/workflows/ci.yml/badge.svg)](https://github.com/itsthecsguy/loopy/actions/workflows/ci.yml)
[![Version](https://img.shields.io/github/v/release/itsthecsguy/loopy?label=version)](https://github.com/itsthecsguy/loopy/releases)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![Rust 1.88+](https://img.shields.io/badge/rust-1.88%2B-orange.svg)](Cargo.toml)

Self-hosted LLM inference engine in Rust, CUDA, and Apple Silicon Metal. Runs GGUF models with zero-copy mmap weight loading, speculative decoding, continuous batching, OpenAI and Anthropic HTTP APIs, and an embedded Web UI.

## Supported models and benchmark gains

The [Qwen4-35B-A3B DFlash2 update](#qwen4-35b-a3b-dflash2-update-on-rtx-5090) reaches **713.43 tok/s** mean over three 3,000-token greedy runs on one RTX 5090 with zero diffs against plain decode (`2,261.38 GB/s` effective bandwidth). The [latest Inkling 2 CUDA benchmarks](#inkling-2-cuda-update-on-rtx-5090) reach **304.91 tok/s** on Mini with DSpark and **1,217.16 tok/s** across 16 users. The table below keeps the original head-to-head runs with `llama.cpp`.

All throughput values are in `tok/s`. Every GGUF row compares `loopy` with `llama.cpp` on the same file, using speculative decoding where noted. On the RTX 5090 and the M1 Max the two engines ran in interleaved rounds. On the Mac mini M4 Pro, `loopy` ran 5 rounds against one stored `llama.cpp` run made earlier. Full tables, dates, parity checks, and Ollama comparisons live in [Benchmarks](#benchmarks).

| Model | Hardware | Decode, tok/s | vs llama.cpp | Prefill, tok/s | vs llama.cpp | Batch, tok/s | vs llama.cpp |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B `Q4_K_M` | RTX 5090, CUDA | 504.6 MTP⁶ | **2.51x** | 14,720 pp2048 | **2.12x** | 1,373 B=16 | **2.72x** |
| Qwen4-35B-A3B `IQ2_XS` | M4 Pro, Metal | 73.8 MTP | **1.63x** | 566.6 pp512 | **1.80x** | 118.6 B=8 | **1.50x**¹ |
| Inkling 2 Mini `NVFP4` | RTX 5090, CUDA | 290.5 DSpark | **2.30x**² | 20,026 pp2048 | **3.08x** | 1,182 B=16 | **3.64x**² |
| Inkling 2 Mini Base `NVFP4` | RTX 5090, CUDA | 177.1 plain | **1.54x** | 17,573 pp2048 | **3.39x** | 1,004 B=16 | **3.29x** |
| Inkling 2 Mini `UD-IQ3_XXS` | M4 Pro, Metal | 39.8 DSpark | **2.82x** | 350.3 pp512 | **1.35x** | 75.9 B=8 | n/a³ |
| Inkling 2 Mini Base `3-bit`⁴ | M4 Pro, MLX | 58.1 plain | **2.83x**⁴ | 363.6 pp512 | **1.28x**⁴ | 136.6 B=8 | n/a⁴ |
| Gemma 4 26B-A4B `Q4_0` | RTX 5090, CUDA | 368.1 tg128 | **1.17x** | 10,322 pp2048 | 0.66x | 1,217 B=16 | **2.05x** |
| Gemma 4 26B-A4B `Q4_0`⁵ | M1 Max, Metal | 81.1 tg128 | **1.16x** | 506.7 pp2048 | 0.65x | 147.9 B=8 | **1.58x**⁵ |
| Gemma 4 26B-A4B `UD-IQ3_XXS` | M4 Pro, Metal | 82.8 MTP | **1.36x** | 711.2 pp512 | **1.06x** | n/a | n/a |
| Gemma 4 31B `UD-IQ3_XXS` | M4 Pro, Metal | 22.9 MTP | **1.22x** | 95.0 pp512 | **1.09x** | n/a | n/a |

1. Qwen4-35B-A3B `IQ2_XS` on the Mac mini M4 Pro also reaches `120.9 tok/s` at B=16, where `llama.cpp` swaps at `3.6 tok/s`.
2. Inkling 2 Mini `NVFP4` DSpark compares against `llama.cpp` plain decode because `llama.cpp` ran with no drafter; plain `loopy` decode is `220.7 tok/s`, `1.75x`. Separate runs on 2026-12-13 whose raw output is not in the repo reached `257.3 tok/s` with `--repack all`, `2.04x`, `3,223.7 tok/s` at B=64, and `6,405.8 tok/s` at B=128 `synthetic64`, where `llama.cpp` OOMs.
3. Inkling 2 Mini `UD-IQ3_XXS` reaches `87.3 tok/s` at B=16; `llama.cpp` swaps at B=8, `2.4 tok/s`, and was not run at B=16.
4. The MLX row compares the custom Metal MLX runner at 6-bit attention against stock `mlx_lm` at 8-bit attention, not `llama.cpp`. DSpark reaches `60.2` to `102.8 tok/s`, `2.96x` to `5.00x` against stock plain decode, and B=16 reaches `149.1 tok/s` with no stock batch run. Fast-runner numbers exist only as text in [scripts/inkling2_base_mlx/README.md](scripts/inkling2_base_mlx/README.md).
5. Gemma 4 26B-A4B `Q4_0` on Apple M1 Max uses `0.55 GB` peak host RSS vs `10.78 GB` for `llama.cpp`. Its B=8 figure is decode-only; end-to-end B=8 is `52.7` against `73.8 tok/s`, `0.71x`. The `Q2_K` file on M1 Max runs `59.8 tok/s` on `tg128`, `0.93x`.
6. With the NVFP4 DFlash2 block-diffusion drafter (`--assistant Qwen4-35B-A3B-Dflash2`), sustained 3,000-token single-user decode on RTX 5090 reaches `713.43 tok/s` mean with `0` greedy diffs vs `loopy:off` (see [Qwen4-35B-A3B DFlash2 update](#qwen4-35b-a3b-dflash2-update-on-rtx-5090)).

`loopy` also supports Gemma 4 Dense, Gemma 4 Edge E2B and E4B, and Gemma 3.

## Quickstart

Prebuilt macOS Apple Silicon and Linux CUDA 12.9 tarballs with SHA-256 checksums live on [GitHub Releases](https://github.com/itsthecsguy/loopy/releases). Building from source requires Rust 1.88 or newer, plus CUDA Toolkit 12.8 or newer on Linux NVIDIA hosts, with 12.9 or newer recommended for Blackwell 256-bit loads, or Xcode Command Line Tools on Apple Silicon.

```sh
cargo build --release -p loopy-cli

# Pull a built-in alias or any hf://owner/repo/file.gguf
./target/release/loopy pull qwen4-35b        # NVIDIA CUDA or Apple Silicon
./target/release/loopy pull inkling2-mini    # NVIDIA CUDA or Apple Silicon
./target/release/loopy pull gemma4-26b       # Apple Silicon or CUDA

# Start the API server and Web UI on http://127.0.0.1:8080
./target/release/loopy serve qwen4-35b
```

Set `LOOPY_MODELS_DIR` for a custom cache path and `HF_TOKEN` for gated Hugging Face repos. Built-in `loopy pull` aliases resolve to pinned Hugging Face commit revisions and verify byte counts, the 4-byte `GGUF` header, and SHA-256 digests after download, with `--sha256` for custom URLs and `--no-verify` to opt out. `loopy serve` binds `127.0.0.1` by default. If you bind any other address with `--host`, set `--api-key` or `LOOPY_API_KEY`. Without a key the server prints a warning at startup and still starts. It sends no CORS headers unless you pass `--cors-origin`. For Qwen4 and Inkling 2 Mini on CUDA, `loopy serve` uses the single-user speculative engine at concurrency 1 and switches to continuous batching via `--parallel N` at concurrency 2+.

![loopy embedded Web UI](docs/web_ui.png)

## Docker

`Dockerfile` builds a multi-arch CUDA 12.9 binary for `LOOPY_CUDA_ARCHS=80,86,89,90,120a` onto `nvidia/cuda:12.9.2-runtime-ubuntu24.04`.

```sh
mkdir -p ./models
docker compose run --rm loopy pull qwen4-35b
docker compose up --build
```

`docker compose` publishes the port on `127.0.0.1` only. Set `LOOPY_PUBLISH_ADDR=0.0.0.0` to expose it on the network, and set `LOOPY_API_KEY` when you do. The plain `Dockerfile` command binds all interfaces inside the container, so with `docker run -p` you choose the published address yourself. Configure `LOOPY_PORT`, `LOOPY_MODEL`, `LOOPY_PARALLEL`, `LOOPY_CTX_SIZE`, and `LOOPY_CUDA_ARCHS` via environment variables or `.env`.

## API

`loopy serve` exposes OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/models`, Anthropic `/v1/messages`, plus `/v1/status`, `/metrics`, `/health`, `/ready`, and the Web UI at `/`. Supports SSE streaming, tool calling, `reasoning_effort` and `thinking` blocks, and sampling penalties. Bearer and `x-api-key` auth guard `/v1/*` and `/metrics` when `--api-key` is set. `/health` and `/ready` need no key.

```python
# OpenAI SDK
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="not-needed")
resp = client.chat.completions.create(
    model="qwen4-35b",
    messages=[{"role": "user", "content": "Explain speculative decoding in 3 bullets."}],
)
```

```python
# Anthropic SDK
import anthropic
client = anthropic.Anthropic(base_url="http://127.0.0.1:8080", api_key="not-needed")
msg = client.messages.create(
    model="qwen4-35b",
    max_tokens=256,
    messages=[{"role": "user", "content": "Explain speculative decoding in 3 bullets."}],
)
```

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

## CLI and workspace

Run `loopy <command> --help` for flags.

- `pull` and `models`: download GGUF aliases or `hf://` URIs and inspect cached weights.
- `serve` and `run`: run the OpenAI/Anthropic server with Web UI or interactive terminal chat.
- `inspect` and `pack`: print model metadata and build 16 KiB aligned `.lpack` caches.
- `bench`, `compare`, and `reference`: measure throughput, compare against `llama.cpp`, and verify `f64` reference logits.

Workspace crates: `loopy-gguf`, `loopy-core`, `loopy-metal`, `loopy-cuda`, `loopy-engine`, and `loopy-cli`.

## Tests

```sh
cargo test --workspace -- --test-threads=1
cargo clippy --workspace --all-targets -- -D warnings
node --check crates/loopy-cli/web/markdown.js crates/loopy-cli/web/app.js && node --test scripts/test_web_ui.mjs

# NVIDIA CUDA hosts
python3 scripts/pdl_sass_scan.py target/release/build/loopy-cuda-*/out --arch sm_120 --suspects
cargo test --release -p loopy-engine --test qwen4_cuda_tests -- --test-threads=1
cargo test --release -p loopy-engine --test inkling2_cuda_tests --test inkling2_attn_cuda_tests --test inkling2_prefill_cuda_tests --test inkling2_dspark_cuda_tests --test inkling2_batch_cuda_tests -- --test-threads=1
```

## Models and licences

`loopy` ships no model weights. `loopy pull` downloads each built-in alias from the Hugging Face repo listed in [crates/loopy-cli/src/models.rs](crates/loopy-cli/src/models.rs):

| Alias | Also accepted | Hugging Face repo | File |
| --- | --- | --- | --- |
| `qwen4-35b` | `qwen4`, `qwen4-35b-a3b`, `qwen4-35b-q4_k_m` | `bartowski/Qwen4-35B-A3B-GGUF` | `Qwen4-35B-A3B-Q4_K_M.gguf` |
| `gemma4-26b` | `gemma4`, `gemma4-26b-q4_0` | `google/gemma-4-26B-A4B-it-qat-q4_0-gguf` | `gemma-4-26B_q4_0-it.gguf` |
| `gemma4-26b-q2k` | `gemma4-q2k` | `bartowski/google_gemma-4-26B-A4B-it-GGUF` | `google_gemma-4-26B-A4B-it-Q2_K.gguf` |
| `gemma4-26b-mtp` | `gemma4-mtp` | `unsloth/gemma-4-26B-A4B-it-GGUF` | `MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf` |
| `inkling2-mini` | `inkling2`, `inkling2-mini-nvfp4` | `ggml-org/Inkling-2-Mini-GGUF` | `Inkling-2-Mini-NVFP4.gguf` |
| `inkling2-mini-dspark` | `inkling2-dspark`, `dspark-inkling2` | `unsloth/Inkling-2-Mini-GGUF` | `dspark-Inkling-2-Mini-Q8_0.gguf` |

Each model carries its own licence and terms. Read its model card before you use or redistribute it. The licences below cover the `loopy` code only.

## License

Dual-licensed under [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE). See [CONTRIBUTING.md](CONTRIBUTING.md), [CHANGELOG.md](CHANGELOG.md), and [SECURITY.md](SECURITY.md).
