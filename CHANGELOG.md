# Changelog

All notable changes to loopy live in this file.

## [Unreleased]

### Added

- Muse Glimmer 1.5 30B on CUDA for `loopy run` and `loopy bench`, with its DFlash-2 drafter, draft trees and a copy lookup for repeated text. On one RTX 5090 it decodes at 335.0 tok/s over 120 public prompts, 1.44x `llama.cpp` with the same drafter, and its drafted output equals plain greedy output on all 120. See [the benchmarks](BENCHMARKS.md#muse-glimmer-15-30b-on-one-rtx-5090).
- A benchmark summary table on the README front page with the best result for each model and its speedup over `llama.cpp` and Ollama.

## [0.2.0] - 2026-12-18

### Added

- Qwen4-35B-A3B NVFP4 DFlash2 CUDA drafter and `.safetensors` loader, reaching 713.43 tok/s mean over three 3,000-token greedy runs on one RTX 5090 with zero greedy diffs against plain decode, alongside multi-row MoE `down_reduce` kernels, ping-pong verify CUDA graphs, and PDL router GEMV.
- Positional model arguments for `loopy run`, `loopy serve`, and other subcommands, while keeping `-m` and `--model` flags.
- Dedicated [BENCHMARKS.md](BENCHMARKS.md), [docs/usage.md](docs/usage.md), and [docs/api.md](docs/api.md) guides plus Python SDK client tests in `scripts/test_api_clients.py`.
- 4-row interleaved .loopy-pack layout (`Q4qIlv4`) for dense IQ2 and IQ3 matrices on Apple Silicon Metal, plus M6 Mac mini benchmark results and the M6 vs M4 Pro chart script.

### Changed

- Inkling 2 Mini and Mini Base CUDA decode optimizations reaching 304.91 tok/s single-user with DSpark and 1,217.16 tok/s across 16 users on one RTX 5090, with paired benchmark tables and charts.
- Apple Silicon Metal support for paravirtual GPUs without residency sets, capping no-copy weight buffers at 1 GiB, touching large weight buffers at load, running Inkling 2 fused row kernels on up to 1024 threads within pipeline limits, and reading contiguous packed MoE down chunks.
- Trimmed README to a focused quickstart and simplified the embedded Web UI with model examples and updated styling.
- The HTTP API now rejects unknown model IDs, multiple prompts, invalid sampling values, and unsupported content. Gemma batch mode reports its greedy decoding limit. See [client migration notes](docs/api.md#upgrading).
- Streaming text completions send usage in a separate event. Messages streams report input tokens at the start. Interrupted workers return an error.
- Gemma stops decoding after a disconnect or a matching stop sequence at the next callback. Queue admission now enforces the configured limit across concurrent requests.

### Fixed

- Qwen4 on Metal can finish the fused projection even when the GPU schedules consumers before producers. This prevents GPU timeouts and reads of unfinished results.
- Release workflow artifact downloads now filter to `macos-arm64` and `linux-cuda`.

## [0.1.0] - 2026-12-13

### Added

- Qwen4-35B-A3B `Q4_K_M` CUDA backend for NVIDIA GPUs with built-in MTP speculative decoding, PDL weight prefetching, CUDA Graphs, and continuous batching.
- Qwen4-35B-A3B on Apple Silicon Metal with built-in MTP speculative decoding, continuous batching, and `--kv-offload` for single-stream long context up to 153K tokens.
- Inkling 2 Mini CUDA backend with NVFP4 decode and `sm_120a` FP4 MMA prefill kernels, batched FP8 KV cache engine up to 128 concurrent sequences, and opt-in `--repack` for `Q8_0` matrices.
- Inkling 2 Mini on Apple Silicon Metal and `scripts/inkling2_base_mlx` for 3-bit MLX checkpoints with custom Metal kernels.
- DSpark drafting for Inkling 2 Mini on CUDA and Metal through `--spec mtp --assistant <dspark.gguf>`.
- Gemma 4 `26B-A4B`, dense `31B`, edge PLE, IQ-quant, and Gemma 3 backends on Apple Silicon Metal and CUDA, with 16 KiB aligned `.lpack` caches, SWA ring buffers, and external MTP draft heads.
- Multi-architecture CUDA fatbin compilation via `LOOPY_CUDA_ARCHS` and runtime compute capability detection for pre-Hopper GPUs.
- OpenAI and Anthropic HTTP server at `loopy serve` supporting `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/models`, `/v1/status`, `/metrics`, `/health`, and `/ready`.
- Hybrid Qwen4 and Inkling 2 server schedulers switching between speculative single-user decode at concurrency 1 and continuous batching at concurrency 2+ via `--parallel N`, with `presence_penalty`, `frequency_penalty`, and `repetition_penalty`.
- Canonical Qwen4 and Gemma 4 tool calling and reasoning separation across OpenAI `reasoning_content` and Anthropic `thinking` blocks.
- Single-binary Web UI served at `/` with chat threads, thinking toggle, sampler controls, live speed telemetry, SDK snippets, and server status monitoring.
- CLI subcommands `pull`, `models`, `serve`, `run`, `inspect`, `pack`, `bench`, `compare`, and `reference`, including `inkling2-mini` and `inkling2-mini-dspark` aliases.
- Multi-stage CUDA 12.9 `Dockerfile`, `docker-compose.yml`, GitHub Actions CI, release workflows, and dual MIT / Apache-2.0 licensing.

### Security

- `loopy serve` sends no CORS headers by default unless `--cors-origin` is set, and warns at startup when binding a non-loopback address without an API key.
- `docker-compose.yml` publishes on `127.0.0.1` unless `LOOPY_PUBLISH_ADDR` is set.
- `loopy pull` pins built-in aliases to immutable Hugging Face commit revisions and verifies byte counts, the 4-byte `GGUF` magic header, and SHA-256 digests, with `--sha256` for custom URLs and `--no-verify` to opt out.
- `loopy pull` sends `HF_TOKEN` only to `https://huggingface.co` and its subdomains and passes it to `curl` on stdin.
- The GGUF parser validates counts and offsets against file size before allocating and caps nested array depth at 16, while tokenization runs in linear time for special tokens.
- Gemma 4, Inkling 2 Metal, and Qwen4 CUDA engines reject models whose MoE expert count or active top-k count exceeds kernel limits.
- The pack cache fingerprint samples 64 regions across tensor data; old caches in `~/.cache/loopy/packs` rebuild once on load.
- HTTP streaming drops free server slots promptly, and requests with more than 16 stop sequences or any stop sequence over 256 bytes return 400.
- `scripts/dashboard.py` binds `127.0.0.1` by default, checks `Host` and `Origin`, and avoids exposing keys in process arguments.
- CI and release workflows pin third-party GitHub Actions to commit SHAs and scope write permissions to individual release jobs.

### Fixed

- Rewrote Metal `q4o_ple_fusion` to use 256 threads per threadgroup and match Apple Silicon hardware limits.
- Fixed the Inkling 2 Metal DSpark verification loop so rejecting the final draft token never commits an unverified bonus token.
- Handled paravirtual macOS VM GPU constraints for `MTLResidencySet` checks and `hcs_fused` spin-wait kernel scheduling in tests.
- Resolved Linux CLI compilation and Rust 1.100 Clippy compatibility across the workspace while keeping MSRV `1.88`.
