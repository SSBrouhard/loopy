# loopy

[![CI](https://github.com/itsthecsguy/loopy/actions/workflows/ci.yml/badge.svg)](https://github.com/itsthecsguy/loopy/actions/workflows/ci.yml)
[![Version](https://img.shields.io/github/v/release/itsthecsguy/loopy?label=version)](https://github.com/itsthecsguy/loopy/releases)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![Rust 1.88+](https://img.shields.io/badge/rust-1.88%2B-orange.svg)](Cargo.toml)

Run GGUF language models locally on Apple Silicon Macs or Linux machines with NVIDIA GPUs. Chat in a terminal or browser, or connect an OpenAI or Anthropic client.

[Quickstart](#quickstart) · [Models](#choose-a-model) · [API](#call-the-api) · [Docker](docs/usage.md#docker) · [Benchmarks](BENCHMARKS.md)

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

On one RTX 5090, Qwen4-35B-A3B reached **713.43 tok/s** with the DFlash2 drafter, and Inkling 2 Mini reached **304.91 tok/s** with DSpark for one user and **1,217.16 tok/s** in aggregate for 16 users. [Full results and charts](BENCHMARKS.md) include Apple Silicon runs and comparisons with llama.cpp.

## License

[MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE). Model weights have [separate terms](docs/usage.md#models-and-licences).

[Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Security](SECURITY.md)
