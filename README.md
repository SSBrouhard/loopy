# loopy

[![CI](https://github.com/itsthecsguy/loopy/actions/workflows/ci.yml/badge.svg)](https://github.com/itsthecsguy/loopy/actions/workflows/ci.yml)
[![Version](https://img.shields.io/github/v/release/itsthecsguy/loopy?label=version)](https://github.com/itsthecsguy/loopy/releases)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![Rust 1.88+](https://img.shields.io/badge/rust-1.88%2B-orange.svg)](Cargo.toml)

Run GGUF language models locally on Apple Silicon Macs or Linux machines with NVIDIA GPUs. Chat in a terminal or browser, or connect an OpenAI or Anthropic client.

[Quickstart](#quickstart) · [Models](#choose-a-model) · [API](#call-the-api) · [Docker](docs/usage.md#docker) · [Benchmark gains](#benchmark-gains) · [Full benchmarks](BENCHMARKS.md)

## Benchmark gains

Best measured `loopy` throughput for each supported model, with the speedup over `llama.cpp` and Ollama on the same model file and machine. Throughput is in `tok/s`, and a ratio above `1.00x` means `loopy` is faster. Ollama was run on two of the RTX 5090 rows. The RTX 5090 Muse Glimmer row shows its average over 120 prompts. Run details, dates and parity checks are in [BENCHMARKS.md](BENCHMARKS.md).

| Model | Hardware | Best decode, tok/s | vs llama.cpp | vs Ollama | Prefill, tok/s | vs llama.cpp | Batch, tok/s | vs llama.cpp |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B `Q4_K_M` | RTX 5090, CUDA | 713.4 DFlash2¹ | **3.56x**¹ | **3.49x**¹ | 14,720 pp2048 | **2.12x** | 1,373 B=16 | **2.72x** |
| Qwen4-35B-A3B `IQ2_XS` | M4 Pro, Metal | 73.8 MTP | **1.63x** | n/a | 566.6 pp512 | **1.80x** | 118.6 B=8 | **1.50x** |
| Muse Glimmer 1.5 30B `INT4 Q4_K` | RTX 5090, CUDA | 433.8 DFlash-2⁷ | **1.86x**⁷ | n/a | 6,890 pp2048 | **1.45x** | 4,634 B=64⁸ | **3.29x**⁸ |
| Muse Glimmer 1.5 30B `UD-IQ2_XS` | Apple M6 (16 GB), Metal | 35.3 DFlash-2⁹ | **30.7x**⁹ | n/a | 89.7 pp512 | **3.36x**⁹ | 74.7 B=16⁹ | n/a |
| Inkling 2 Mini `NVFP4` | RTX 5090, CUDA | 304.9 DSpark² | **2.41x**² | n/a | 20,026 pp2048 | **3.08x** | 1,217 B=16² | **3.75x**² |
| Inkling 2 Mini Base `NVFP4` | RTX 5090, CUDA | 182.5 plain² | **1.58x**² | n/a | 17,573 pp2048 | **3.39x** | 1,028 B=16² | **3.37x**² |
| Inkling 2 Mini `UD-IQ3_XXS` | M4 Pro, Metal | 39.8 DSpark | **2.82x** | n/a | 350.3 pp512 | **1.35x** | 75.9 B=8 | n/a³ |
| Inkling 2 Mini Base `3-bit` | M4 Pro, MLX | 58.1 plain | **2.83x**⁴ | n/a | 363.6 pp512 | **1.28x**⁴ | 136.6 B=8 | n/a |
| Gemma 4 26B-A4B `Q4_0` | RTX 5090, CUDA | 368.1 tg128 | **1.17x** | **1.27x**⁶ | 10,322 pp2048 | 0.66x | 1,217 B=16 | **2.05x** |
| Gemma 4 26B-A4B `Q4_0` | M1 Max, Metal | 81.1 tg128 | **1.16x** | n/a | 506.7 pp2048 | 0.65x | 147.9 B=8 | **1.58x**⁵ |
| Gemma 4 26B-A4B `UD-IQ3_XXS` | M4 Pro, Metal | 82.8 MTP | **1.36x** | n/a | 711.2 pp512 | **1.06x** | n/a | n/a |
| Gemma 4 31B `UD-IQ3_XXS` | M4 Pro, Metal | 22.9 MTP | **1.22x** | n/a | 95.0 pp512 | **1.09x** | n/a | n/a |

1. `713.43 tok/s` is the mean of three 3,000-token greedy runs of one prompt on 2026-12-16 with the [DFlash2 drafter](BENCHMARKS.md#qwen4-35b-a3b-dflash2-update-on-rtx-5090), with `0` token differences from plain `loopy` decode. `llama.cpp` and Ollama were not run on that prompt. The ratios use their best single-user decode from the earlier 4-prompt, 128-token comparison, `200.64` and `204.63 tok/s`. In that paired comparison `loopy` with MTP reached `504.55 tok/s`, `2.51x` and `2.47x`.
2. Decode and B=16 figures come from a `loopy`-only run on 2026-12-15. The `llama.cpp` figures come from the paired run on 2026-12-14, where `loopy` measured `290.5 tok/s` DSpark (`2.30x`) and `1,182 tok/s` at B=16 (`3.64x`) on Mini, and `177.1 tok/s` (`1.54x`) and `1,004 tok/s` (`3.29x`) on Mini Base. The Mini DSpark ratio is against `llama.cpp` plain decode, which ran with no drafter.
3. `llama.cpp` swaps at B=8 on this machine, at `2.4 tok/s`.
4. The MLX row compares the custom Metal MLX runner with stock `mlx_lm`, not `llama.cpp`.
5. Decode only. End to end, the same batch runs at `0.71x` of `llama.cpp`.
6. Against Ollama 0.40.21 at `289.65 tok/s` on `tg128`, from a separate 2-round run in [bench/results/ollama_5090.json](bench/results/ollama_5090.json).
7. The [RTX 5090 preset](scripts/glimmer_5090.sh) reached `433.8 tok/s` sustained across 120 prompts (80 MT-Bench at `378.3`, 20 CanItEdit at `530.1`, and 20 CNN/DailyMail at `693.8`), up to 1,024 tokens each. The saved `llama.cpp` result with the same DFlash-2 drafter was `233.2 tok/s`. Plain decode averages `101.8 tok/s` on the 4-prompt suite (`105.7 tok/s` `tg128` vs `88.6` on `llama.cpp`). Loopy matched its own fresh greedy output on all 120/120 prompts (114,403 tokens), with WikiText-2 PPL `9.00165` (vs `9.00979` original). See [Muse Glimmer 1.5 30B on one RTX 5090](BENCHMARKS.md#muse-glimmer-15-30b-on-one-rtx-5090) for the 3×3,000-token orbital run (`302.6 tok/s`), `int16` parity run, and timing controls.
8. Paired continuous-batching HTTP streaming (`loopy serve --parallel B` vs `llama-server -np B`, distinct prompts, 256 tokens/user, median of 3) on 2026-12-20: steady-state decode reached `4,634.1 tok/s` at `B=64` (`72.4/user`, `ctx=2048`/slot, `3.29x` vs `1,408.2`), `2,821.2 tok/s` at `B=32` (`88.2/user`, `ctx=4096`/slot, `2.40x` vs `1,175.5`), and `1,534.6 tok/s` at `B=16` (`95.9/user`, `1.76x` vs `872.4`), fitting 131K KV tokens in `22.2 GiB` VRAM (`~9.6 GiB` free on 32 GB) with `128/128` exact greedy parity against `B=1` in `loopy bench --batch`. See [Multi-user serving](BENCHMARKS.md#multi-user-serving-continuous-batching).
9. Apple M6 VM (16 GB unified memory, 14 GiB Metal working set, `unsloth/Muse-Glimmer-1.5-30B-UD-IQ2_XS.gguf` + `ggml-org/dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf`, `12.60 GiB` total GPU memory, zero swap) on 2026-12-22: `35.3 tok/s` is the 4-prompt DFlash-2 mean (`2.98x` plain `loopy` at `11.84 tok/s`, `13.1x` `llama.cpp` `tg128` at `2.69 tok/s`; `4/4` exact greedy parity, `long_context` `64.3 tok/s`). The `30.7x` ratio is from the paired `short_qa` DFlash-2 run (`23.93` vs `0.78 tok/s` on `llama.cpp` build 13041 / `56354d960`); `tg128` is `12.04` vs `2.69 tok/s` (`4.48x`, `128 GB/s` sustained = 84% of M6 DRAM peak), `pp512` is `89.7` vs `26.7 tok/s` (`3.36x`, `4.76 TFLOP/s` ≈ 99% of M6 FP16 tensor peak), and `pp2048` is `83.9` vs `25.7 tok/s` (`3.26x`). Caveat: this VM exposes `Apple Paravirtual device` (`MTLGPUFamilyApple5`), where stock `llama.cpp` disables Metal simdgroup reduction and simdgroup MMA while `loopy` runs them natively. Multi-user batching (`11.64 GiB`, `31/31` exact greedy parity) reaches `68.2 tok/s` at `B=8` (`8.52/user`, `ctx=2048`/slot) and `74.7 tok/s` at `B=16` (`4.67/user`, `ctx=1024`/slot). See [Muse Glimmer 1.5 30B on Apple M6](BENCHMARKS.md#muse-glimmer-15-30b-ud-iq2_xs-on-apple-m6-16-gb-metal).

## Quickstart

Download the archive for Apple Silicon or Linux CUDA from [GitHub Releases](https://github.com/itsthecsguy/loopy/releases). Extract it and put `loopy` on your `PATH`, or use `./loopy` in the extracted directory.

<details>
<summary>Build from source</summary>

Install Rust 1.88 or newer. On Apple Silicon, install Xcode Command Line Tools. On Linux, install the NVIDIA driver and CUDA Toolkit 12.8 or newer. Use 12.9 or newer for Blackwell.

```sh
git clone https://github.com/itsthecsguy/loopy.git
cd loopy
cargo build --release --locked -p loopy-cli
export PATH="$PWD/target/release:$PATH"
```

</details>

Start with Gemma 4 on either platform. The download is 13.45 GiB. If Hugging Face asks for access, [accept the model terms and set `HF_TOKEN`](docs/usage.md#downloads).

```sh
loopy pull gemma4-26b
loopy serve gemma4-26b --parallel 1
```

Open [the web UI](http://127.0.0.1:8080) when the server says it is ready. Choose **Chat** to send a message, **API** for client examples or **Status** to check throughput. Press Ctrl+C in the terminal to stop the server. [View screenshot](docs/web_ui.png)

## Use the terminal

No server is needed. Use either command below. On older releases that require a model flag, use `loopy run -m gemma4-26b --chat`.

```sh
loopy run gemma4-26b --chat
loopy run gemma4-26b --chat-template -p "Why is the sky blue?"
```

In chat, type `/reset` to clear the conversation or `/exit` to quit. For a single prompt, `--chat-template` formats it as a user message. Omit the flag for raw text completion.

## Choose a model

| Built-in name | Download | Terminal | Web UI and API |
| --- | ---: | --- | --- |
| `gemma4-26b` | 13.45 GiB | Metal, CUDA | Metal, CUDA |
| `gemma4-26b-q2k` | 10.20 GiB | Metal, CUDA | Metal, CUDA |
| `inkling2-mini` | 16.42 GiB | Metal, CUDA | CUDA |
| [`inkling2-mini-base`](docs/usage.md#inkling-2) | 17.06 GiB | Metal, CUDA | CUDA |
| `qwen4-35b` | 34.75 GiB | Metal, CUDA | CUDA |

Download size excludes the runtime, context and optional weight cache. Run `loopy models` to see what's cached. Already have a supported GGUF? Pass its path directly, for example `loopy serve ./model.gguf`.

See [model sources, assistant models and cache settings](docs/usage.md#models-and-licences). Run `loopy <command> --help` for all options.

## Call the API

Leave the quickstart server running and use a second terminal.

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma4-26b","messages":[{"role":"user","content":"What is GGUF?"}],"max_tokens":128}'
```

| Client | Base URL |
| --- | --- |
| OpenAI | `http://127.0.0.1:8080/v1` |
| Anthropic | `http://127.0.0.1:8080` |

By default, only this machine can reach the server. Set `LOOPY_API_KEY` before binding to a network address. See [Python examples](docs/usage.md#python-clients) and the [HTTP API reference](docs/api.md).

## Benchmarks

The [summary table](#benchmark-gains) at the top of this page has the best result for each model. [Full results and charts](BENCHMARKS.md) add per-prompt tables, parity checks, Apple Silicon runs and the Ollama comparisons.

## License

[MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE). Model weights have [separate terms](docs/usage.md#models-and-licences).

[Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Security](SECURITY.md)
