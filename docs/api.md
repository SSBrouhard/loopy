# HTTP API

[Quickstart](../README.md#quickstart) · [Python clients](usage.md#python-clients) · [Streaming](#streaming) · [Errors](#errors) · [Upgrading](#upgrading)

One server loads one model. Use `http://127.0.0.1:8080/v1` as the OpenAI base URL and `http://127.0.0.1:8080` for Anthropic. Send JSON with `Content-Type: application/json`. The request body limit is 16 MiB.

## Routes

| Method and path | Purpose |
| --- | --- |
| `GET /v1/models` | List the primary model ID first, then accepted aliases |
| `GET /v1/models/{id}` | Look up one ID, including names such as `org/model` |
| `POST /v1/chat/completions` | Generate an assistant message |
| `POST /v1/completions` | Continue one raw text prompt |
| `POST /v1/messages` | Generate an Anthropic-style message |
| `GET /v1/status` | Inspect context size, output default, queue limit, timeout, throughput and active requests |
| `GET /metrics` | Read Prometheus metrics |
| `GET /health` | See the model, backend and readiness state |
| `GET /ready` | Check readiness. Returns 503 while draining |

When authentication is enabled, send `Authorization: Bearer <key>` or `x-api-key: <key>` to `/v1/*` and `/metrics`. The UI, health and readiness routes remain public. See [network settings](usage.md#authentication-and-network-access).

Use the exact `model` ID or alias listed by the server. If omitted, Loopy uses the primary ID. Set `--model-alias` to expose a stable name across file changes. Loopy echoes the selected ID in the response.

## Generation

These are minimal request bodies for a default local server. SDKs may require additional fields such as `model`. All three endpoints support `stream`, which defaults to `false`.

**OpenAI chat** accepts a nonempty `messages` array. Use `system`, `developer`, `user`, `assistant` or `tool` roles. Pass a string or text parts for content. An assistant message with tool calls can omit content.

```json
{"messages":[{"role":"user","content":"Explain a KV cache in one sentence."}],"max_completion_tokens":64}
```

**Text completion** accepts one string or a one-element string array. Send separate requests for multiple prompts. The scheduler can batch concurrent requests.

```json
{"prompt":"The capital of France is","max_tokens":8,"stop":["\n"]}
```

**Anthropic Messages** accepts `user` and `assistant` messages. Put system instructions in the top-level `system` field. Use `stop_sequences` for custom stops.

```json
{"system":"Keep it brief.","messages":[{"role":"user","content":"What is a token?"}],"max_tokens":64}
```

### Defaults and limits

| Field | Default | Behavior |
| --- | --- | --- |
| `max_tokens` | 2,048 | Positive output limit. Chat also accepts `max_completion_tokens`. Send only one. |
| `temperature` | 0 | Greedy by default. Range 0 to 2 for OpenAI routes, 0 to 1 for Messages. |
| `top_p` | 0.95 | Range 0 to 1 |
| `top_k` | 64 | Nonnegative integer. Zero disables the cutoff. |
| `stop` or `stop_sequences` | None | Up to 16 nonempty strings, 256 bytes each. OpenAI also accepts one string. The response excludes the matched stop. |
| `n` | 1 | OpenAI routes support one choice. |
| `stream` | `false` | Set to `true` for server-sent events. |

OpenAI routes also accept an unsigned 64-bit `seed`. The server uses a fixed seed by default. `min_p` ranges from 0 to 1. Both `presence_penalty` and `frequency_penalty` range from -2 to 2. All three default to 0. `repetition_penalty` ranges from 0.1 to 10 and defaults to 1.

Check `greedy_only` in `/health` or `/v1/status`. Gemma with multiple slots requires greedy decoding without penalties. To sample, run `loopy serve gemma4-26b --parallel 1`. Qwen4 serving on Metal requires Metal-supported quantizations (such as `IQ2_XS`). Inkling 2 serving requires CUDA.

`--max-tokens` sets the default when the client omits a limit. The server caps output at the remaining context after chat formatting and tokenization. A prompt that leaves no room for output gets HTTP 400. The default `--ctx-size` is 16,384. Inkling 2 can report a lower limit if an engine has less capacity.

### Tools, reasoning and JSON

- Gemma and Qwen4 accept OpenAI function tools and Anthropic tools with an `input_schema`. Each tool needs a unique name. Return results with the matching `tool_call_id` or `tool_use_id`. Loopy never executes tools.
- OpenAI `tool_choice` accepts `auto`, `none`, `required` or a named function. Messages accepts `auto`, `none`, `any` or `tool` in the choice object's `type` field. A named choice must refer to a declared tool.
- Chat `reasoning_effort` accepts `off`, `low`, `medium`, `high` and `xhigh`. Medium maps to high. Explicit effort overrides `enable_thinking`, then the server default applies. Messages maps enabled thinking to high. Loopy does not enforce a separate thinking budget or issue thinking signatures.
- On Gemma and Qwen4, tool choice and JSON response formats guide the prompt. Always validate generated arguments and JSON before using them. Loopy does not enforce a grammar or a strict schema. Inkling 2 rejects tool history, active tools and JSON output modes.

## Reading a response

| Endpoint | Where to read the reply | How generation ended |
| --- | --- | --- |
| Chat | `choices[0].message.content` can be null when the model returns `message.tool_calls`. Reasoning appears in `message.reasoning_content` when present. | `choices[0].finish_reason` is `stop`, `length` or `tool_calls`. |
| Text completion | `choices[0].text` | `choices[0].finish_reason` is `stop` or `length`. |
| Messages | Read each block in `content` by its `type`, which can be `text`, `thinking` or `tool_use`. | `stop_reason` is `end_turn`, `max_tokens`, `tool_use` or `stop_sequence`. For a custom stop, `stop_sequence` holds the matched string. |

OpenAI responses report `prompt_tokens`, `completion_tokens` and `total_tokens` in `usage`. Messages reports `input_tokens` and `output_tokens`. For non-streaming requests, check the `x-loopy-ttft-ms` and `x-loopy-decode-tok-s` headers for time to first token and decode speed.

## Streaming

For OpenAI routes, set `"stream_options":{"include_usage":true}` with `"stream":true`. Read chat text from `choices[0].delta.content` or completion text from `choices[0].text`. The final usage event has an empty `choices` array. Check for it before indexing. A successful stream ends with `[DONE]`. See the [chat](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) and [completion](https://developers.openai.com/api/reference/resources/completions/methods/create) stream options.

For Messages, read input tokens from `message_start`, process the content block events, then read the stop reason and output count from `message_delta`. Success ends with `message_stop`. See [Anthropic streaming](https://platform.claude.com/docs/en/build-with-claude/streaming).

Check every event for an error, even after HTTP 200. An OpenAI error can precede `[DONE]`. Messages sends an `error` event without a successful stop. Treat a dropped connection as incomplete. Closing a stream signals cancellation. An in-flight prefill or GPU step may finish first.

## Errors

Use `x-request-id` or `request-id` to correlate a request. Clients can supply `X-Request-Id` up to 128 ASCII characters. OpenAI errors expose `error.message`, `error.type`, `error.code` and a nullable `error.param`. Messages HTTP errors include `type: "error"`, `error.type`, `error.message` and `request_id`. See [Anthropic error handling](https://platform.claude.com/docs/en/api/errors).

| HTTP | What to do |
| --- | --- |
| 400 | Check JSON, roles, unsupported settings, sampling ranges and context length. |
| 401 | Check the client key against the server key. |
| 404 or 405 | Check the model ID, path and HTTP method. |
| 413 or 415 | Reduce the body size or send JSON with the correct content type. |
| 429 | The queue is full. Back off before retrying. The default `--max-queue` is 64. |
| 500 or 503 | Check worker health and server logs. |
| 504 | The request exceeded `--timeout-secs`, which defaults to 300 seconds and includes time waiting in the queue. |

## Upgrading

The routes remain under `/v1`. This is a text inference subset. Loopy does not implement OpenAI Responses, embeddings, media input or hosted tools. Unrecognized extra fields may be ignored. Loopy accepts the Anthropic version header but does not negotiate feature versions.

For clients moving from the previous build, replace placeholder model IDs with a listed ID or omit the field. Send one prompt per request and only one output limit. Invalid roles, unsupported content, invalid sampling ranges and unsupported Gemma batch sampling now return errors. Raw completion streams now send usage separately, like chat streams.

To check a running local server, install `openai` and `anthropic` in a Python environment and run `python scripts/test_api_clients.py --port 8080` from the repository root. Set `LOOPY_API_KEY` in that shell if needed.
