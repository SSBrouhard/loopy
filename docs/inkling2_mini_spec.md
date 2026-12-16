# Inkling 2 Mini technical specification for loopy (Rust + CUDA)

This document pins down the architecture, GGUF schema, tensor layout, forward pass, tokenizer rules, memory budget and bandwidth roofline for Inkling 2 Mini (`general.architecture = "inkling2_loop"`, Thinking Machines Lab). Sections 1 to 12 were written before the first GPU run and were its handoff. The port has since run on an RTX 5090 with CUDA and on a Mac mini M4 Pro with Metal. Section 13 has the status and the measured numbers.

Where the facts come from:

- Forward pass: `ggml-org/llama.cpp` at commit `aa16847d7c49c1094d076dc8e1cdd2413b485a98`, files `src/models/inkling2.cpp`, `src/models/inkling2-loop.cpp`, `src/llama-graph.cpp` (`build_moe_ffn`, `build_lora_mm`, `build_attn_mha`), `src/llama-kv-cache.cpp` (`set_input_relative_pos`), `src/llama-hparams.h` (`is_masked_swa`), `src/llama-quant.cpp`, `src/llama-vocab.cpp`, `ggml/src/ggml-quants.c`, `ggml/src/ggml-impl.h`, `ggml/src/ggml-cpu/ops.cpp`.
- Metadata and tensor inventory: parsed from the first 12 MB of `Inkling-2-Mini-NVFP4.gguf` on Hugging Face (the GGUF header, 59 keys and 744 tensor records). No weights were downloaded.
- Model config and chat template: `config.json` and `chat_template.jinja` in `thinkingmachines/Inkling-2-Mini`. The template embedded in the GGUF is byte-identical to `chat_template.jinja`.

Section 12 lists what was unverified before the first run and says which items are still open.

---

## 1. Hugging Face GGUF inventory and the 5090 target

Base repo: `thinkingmachines/Inkling-2-Mini` (`Inkling2LoopForConditionalGeneration`, `model_type = "inkling2_loop"`, Apache-2.0, text plus image input, native context 1,048,576). The checkpoint is quantized by its authors: `quantization_config.quant_algo = "NVFP4"`. The repo also ships `mtp.safetensors` (636 MB), the drafter that llama.cpp calls DSpark.

| Repo | File | Bytes | Notes |
|---|---|---:|---|
| `ggml-org/Inkling-2-Mini-GGUF` | `Inkling-2-Mini-NVFP4.gguf` | 17,627,963,488 | Original NVFP4 experts on layers 0-19, every other weight matrix `Q8_0`, loop controllers `F32`. Target. |
| `ggml-org/Inkling-2-Mini-GGUF` | `Inkling-2-Mini-IQ4_NL.gguf` | 17,627,940,768 | Same layout with the layer 0-19 experts requantized to `IQ4_NL` |
| `ggml-org/Inkling-2-Mini-GGUF` | `Inkling-2-Mini-Q8_0.gguf` | 27,820,099,264 | All weight matrices `Q8_0` |
| `ggml-org/Inkling-2-Mini-GGUF` | `Inkling-2-Mini-BF16.gguf` | 52,226,509,504 | NVFP4 and MXFP8 experts upcast to `BF16` |
| `ggml-org/Inkling-2-Mini-GGUF` | `mmproj-Inkling-2-Mini-{BF16,Q8_0}.gguf` | 641,805,984 / 345,910,944 | Vision encoder, not used by loopy |
| `unsloth/Inkling-2-Mini-GGUF` | `Inkling-2-Mini-UD-Q4_K_XL.gguf` | 17,629,760,736 | K-quant mix |
| `unsloth/Inkling-2-Mini-GGUF` | `Inkling-2-Mini-UD-Q4_K_M.gguf` | 16,610,544,608 | |
| `unsloth/Inkling-2-Mini-GGUF` | `Inkling-2-Mini-UD-IQ3_XXS.gguf` | 11,663,310,784 | |
| `unsloth/Inkling-2-Mini-GGUF` | `Inkling-2-Mini-UD-Q2_K_XL.gguf` | 9,138,716,608 | |
| `unsloth/Inkling-2-Mini-GGUF` | `dspark-Inkling-2-Mini-Q8_0.gguf` | 503,889,952 | DSpark drafter, see section 10 |

The unsloth repo keeps a second copy of each file under `Mainline_Support/` with a `.gguf_file` suffix and an `Old_Support/` directory. Which copy loads on which llama.cpp build is unverified, so the first run uses the ggml-org file only.

### Why the NVFP4 file is the target

- It is the checkpoint's own quantization. The ggml-org README reports KL divergence against BF16 of 0.0029 for NVFP4 and 0.0030 for `Q8_0`, both with 97.6% same top token, at 63% of the `Q8_0` file size.
- NVFP4 weights are small integers times a block scale: 16 nibbles from the table `{0, 1, 2, 3, 4, 6, 8, 12}` with a sign, and one scale per 16 elements. That is the shape loopy's exact kernels want, f32 activations against integer weights with one `fmaf` per block.
- The file uses three tensor types: NVFP4, `Q8_0` and `F32`. Each needs one decode kernel family and one prefill kernel family.
- 16.41 GiB of weights leave about 15 GiB of a 32 GB RTX 5090 for KV cache and scratch.

SHA-256 of the target file (Hugging Face LFS object id): `d4fcaf47c7f3efbbe057bcf2e516076b7a517017308284b2032c92851edfbd37`. `bench/download_inkling2.sh` checks the size, the GGUF magic, the architecture string and the tensor count, and the hash when `LOOPY_INKLING2_VERIFY_SHA=1`.

Ollama support for `inkling2_loop` is unconfirmed. The bench flow treats the Ollama leg as optional and off by default.

Published speeds for reference: Unsloth reports tg1024 of 81 to 125 tok/s for `UD-Q4_K_XL` on an RTX PRO 6000 Blackwell and 68 to 111 tok/s on a B200. No RTX 5090 number was found.

---

## 2. GGUF metadata schema (`inkling2_loop`)

Every key in the target file, with its value. Arrays are noted.

| Key | Value | Meaning |
|---|---|---|
| `general.architecture` | `inkling2_loop` | `inkling2` is the same model without a loop |
| `general.name` | `Inkling 2 Mini` | |
| `general.file_type` | 7 | Mostly `Q8_0` |
| `inkling2_loop.block_count` | 24 | Physical layers |
| `inkling2_loop.context_length` | 1,048,576 | |
| `inkling2_loop.embedding_length` | 2304 | Hidden size |
| `inkling2_loop.feed_forward_length` | 1152 | Not read by the loader |
| `inkling2_loop.attention.head_count` | array of 24, all 24 | Q heads per layer. This is an array, not a scalar |
| `inkling2_loop.attention.head_count_kv` | array of 24, all 8 | KV heads per layer. Also an array |
| `inkling2_loop.attention.key_length` | 128 | Head dim |
| `inkling2_loop.attention.value_length` | 128 | Must equal `key_length` |
| `inkling2_loop.attention.key_length_swa`, `value_length_swa` | 128 | |
| `inkling2_loop.attention.layer_norm_rms_epsilon` | 1e-6 | |
| `inkling2_loop.attention.qk_clip` | 22.627416610717773 | sqrt(512) in f32. L2 clip for Q and K head vectors |
| `inkling2_loop.attention.relative_length` | 16 | Relative-position feature width per head |
| `inkling2_loop.attention.relative_extent` | 1024 | Distances `0..1023` get a learned bias |
| `inkling2_loop.attention.relative_clip` | 8.0 | L2 clip for the relative query |
| `inkling2_loop.attention.log_scale_floor` | 8192 | |
| `inkling2_loop.attention.log_scale_alpha` | 0.1 | |
| `inkling2_loop.attention.sliding_window` | 1024 | |
| `inkling2_loop.attention.sliding_window_pattern` | bool array of 24 | `true` on layers 0-4, 6-10, 12-16, 18-22. Full attention on 5, 11, 17, 23 |
| `inkling2_loop.rope.dimension_count` | 0 | No RoPE |
| `inkling2_loop.shortconv.l_cache` | 4 | Short-conv taps |
| `inkling2_loop.attn_res.block_size` | 6 | Layers per residual block |
| `inkling2_loop.vocab_size` | 201,024 | Rows of `token_embd` and `output` (padded) |
| `inkling2_loop.vocab_size_unpadded` | 200,058 | Tokenizer size. Logits past this index are dropped |
| `inkling2_loop.expert_count` | 128 | |
| `inkling2_loop.expert_used_count` | 8 | |
| `inkling2_loop.expert_feed_forward_length` | 1152 | Scalar here. The loader also accepts an array |
| `inkling2_loop.expert_weights_scale` | 8.0 | Optional key |
| `inkling2_loop.activation.situ_beta` | 4.0 | |
| `inkling2_loop.activation.situ_linear_beta` | 25.0 | |
| `inkling2_loop.final_logit_softcapping` | 30.0 | Optional key |
| `inkling2_loop.loop.start` | 6 | First core layer |
| `inkling2_loop.loop.end` | 18 | One past the last core layer |
| `inkling2_loop.loop.count` | 3 | Passes over the core |
| `inkling2_loop.loop.gate_rank` | 64 | Controller bottleneck |
| `inkling2_loop.loop.varying` | false | Optional key. `true` is not supported by loopy |
| `tokenizer.ggml.model` | `gpt2` | |
| `tokenizer.ggml.pre` | `inkling2` | |
| `tokenizer.ggml.tokens`, `token_type` | arrays of 200,058 | |
| `tokenizer.ggml.merges` | array of 424,413 | |
| `tokenizer.ggml.eos_token_id`, `eot_token_id` | 200006 | `<|content_model_end_sampling|>` |
| `tokenizer.ggml.padding_token_id` | 199999 | `<|endoftext|>` |
| `tokenizer.ggml.add_bos_token`, `add_eos_token` | false | There is no `bos_token_id` key |
| `tokenizer.ggml.clean_spaces` | false | |
| `tokenizer.chat_template` | 6,868 characters | Section 6 |

Values the loader sets without a key: sigmoid expert gating, router logits in f32 (`expert_router_f32`), router weight normalization epsilon 1e-20, standard sliding window, no RoPE.

Loader checks worth copying: the pattern array length equals `block_count`; `l_cache` is in 2..=64; `vocab_size_unpadded <= vocab_size`; head count is a multiple of KV head count; the loop core starts after layer 0, has `start < end <= block_count`, and both ends are multiples of the block size; a fixed loop has at least 2 passes; the tokenizer size equals `vocab_size_unpadded`.

---

## 3. Tensor inventory, shapes and types

744 tensors, 26,070,390,272 parameters, 17,615,983,616 tensor bytes (16.406 GiB): 11,466,178,560 bytes NVFP4, 6,002,260,992 bytes `Q8_0`, 147,544,064 bytes `F32`. Shapes are in ggml order, input dimension first, and the first index varies fastest in memory. So `attn_rel_bias[r, dist]` sits at `r + 16 * dist`, `attn_q_clip[c, h]` at `c + 128 * h`, and expert `e` of `ffn_gate_up_exps` is a contiguous run of 2304 rows of 2304 inputs. Every name ends in `.weight` unless shown otherwise.

### Global tensors

| Tensor | Shape | Type | Bytes |
|---|---|---|---:|
| `token_embd` | `[2304, 201024]` | `Q8_0` | 492,106,752 |
| `token_embd_norm` | `[2304]` | `F32` | 9,216 |
| `output` | `[2304, 201024]` | `Q8_0` | 492,106,752 |
| `output_norm` | `[2304]` | `F32` | 9,216 |
| `output_res_query` | `[2304]` | `F32` | 9,216 |

### Per-layer tensors on all 24 layers (`blk.N.`)

| Tensor | Shape | Type | Bytes per layer |
|---|---|---|---:|
| `attn_q` | `[2304, 3072]` | `Q8_0` | 7,520,256 |
| `attn_k` | `[2304, 1024]` | `Q8_0` | 2,506,752 |
| `attn_v` | `[2304, 1024]` | `Q8_0` | 2,506,752 |
| `attn_output` | `[3072, 2304]` | `Q8_0` | 7,520,256 |
| `attn_gate` | `[2304, 3072]` | `Q8_0` | 7,520,256 |
| `attn_rel` | `[2304, 384]` | `Q8_0` | 940,032 |
| `attn_sink_proj` | `[2304, 24]` | `Q8_0` | 58,752 |
| `attn_q_clip` | `[128, 24]` | `F32` | 12,288 |
| `attn_rel_clip` | `[16, 24]` | `F32` | 1,536 |
| `attn_rel_bias` | `[16, 1024]` | `F32` | 65,536 |
| `attn_k_conv`, `attn_v_conv` | `[4, 1024]` | `F32` | 16,384 each |
| `attn_post_conv`, `ffn_post_conv` | `[4, 2304]` | `F32` | 36,864 each |
| `ffn_res_query` | `[2304]` | `F32` | 9,216 |
| `ffn_norm` | `[2304]` | `F32` | 9,216 |
| `ffn_gate_inp` | `[2304, 128]` | `F32` | 1,179,648 |
| `exp_probs_b.bias` | `[128]` | `F32` | 512 |
| `ffn_gate_up_exps` | `[2304, 2304, 128]` | NVFP4 on layers 0-19, `Q8_0` on 20-23 | 382,205,952 or 721,944,576 |
| `ffn_down_exps` | `[1152, 2304, 128]` | NVFP4 on layers 0-19, `Q8_0` on 20-23 | 191,102,976 or 360,972,288 |
| `ffn_gate_up_exps.scale`, `ffn_down_exps.scale` | `[128]` | `F32`, layers 0-19 only | 512 each |

`ffn_gate_up_exps` holds the gate rows first (output rows `0..1152`) and the up rows second (`1152..2304`) for each expert. The checkpoint's MXFP8 experts on layers 20-23 are stored as `Q8_0` and have no `.scale` tensor. The file has no `.input_scale` tensors.

### Sliding-window layers only (0-4, 6-10, 12-16, 18-22)

| Tensor | Shape | Type |
|---|---|---|
| `attn_norm` | `[2304]` | `F32` |
| `attn_res_query` | `[2304]`, one dimension, absent on layer 0 | `F32` |

### Full-attention layers only (5, 11, 17, 23)

| Tensor | Shape | Type |
|---|---|---|
| `attn_q_inp_norm`, `attn_k_inp_norm`, `attn_v_inp_norm` | `[2304]` | `F32` |
| `attn_res_query` | `[2304, 3]` | `F32` |
| `attn_k_conv_proj`, `attn_v_conv_proj` | `[2304, 32]` | `Q8_0`, 78,336 bytes each |

### Loop tensors on core layers 6-17

| Tensor | Shape | Type | Bytes per layer |
|---|---|---|---:|
| `loop_msg_query` | `[2304, 4]` | `F32` | 36,864 |
| `loop_{q,k,v,ffn}_ctrl_down` | `[4608, 64]` | `F32` | 1,179,648 each |
| `loop_{q,k,v,ffn}_ctrl_gain` | `[64, 2304]` | `F32` | 589,824 each |
| `loop_{q,k,v,ffn}_ctrl_forget` | `[64, 2304]` | `F32` | 589,824 each |

llama.cpp's converter keeps these unquantized for this architecture: `*_conv.weight`, `*_clip.weight`, `*_res_query.weight`, `attn_rel_bias.weight` and every `.loop_` tensor.

---

## 4. Exact forward pass

Notation: `n = 2304`, `H = 24` Q heads, `G = 8` KV heads, `d = 128`, `R = 16`, `C = 4` conv taps, `E = 1024` extent, `W = 1024` window. `rms(x) = x / sqrt(mean(x^2) + eps)` and `l2(x, t) = x / max(|x|_2, t)`, both as in ggml (the sum of squares accumulates in double). `W_x . v` is a plain matrix-vector product. A `.scale` tensor, where present, multiplies the product's output.

### 4.1 Embedding and position scale

1. `cur = token_embd[token]`, then `cur = rms(cur) * token_embd_norm` with `eps = 1e-6`. Image embeddings would skip the norm. loopy handles tokens only.
2. `tau(pos) = 1 + alpha * ln(max(1, (pos + 1) / floor))` in f32, with `alpha = 0.1` and `floor = 8192`. It equals 1 for positions up to 8191 and applies on full-attention layers only.

### 4.2 `mix(blocks, cur, query)`

Attention over depth. `blocks` is the list of saved block inputs `b_0 .. b_{m-1}`.

1. `states = [rms(b_{m-1}), ..., rms(b_0), rms(cur)]`, each with no gamma and the constant `eps = 1e-6`.
2. For each query column `q_j`: `score_i = (state_i . q_j) / sqrt(n)`, then a softmax over the states.
3. `out_j = sum_i score_i * state_i`.

One output per query column. With an empty block list the result is `rms(cur)`.

### 4.3 `clip(x, scale, t)`

`x = x * scale` per channel when a scale tensor is given, then `x = l2(x, t) * t`. A vector with norm at most `t` passes through unchanged. Applied per head.

### 4.4 `convolve(x, w, taps, offset)`

A causal short conv with a residual. The state keeps the last `C - 1 = 3` inputs of each channel, the values before the conv.

1. Static part: `out[c] = sum_{k=0..3} w[k, c] * x_{t-3+k}[c]`. `w[3, c]` multiplies the current input and missing history is zero.
2. Dynamic part, full-attention K and V only: `taps = W_conv_proj . input`, a vector of 32 read as `[4, 8]` with index `lag + 4 * head`. Then `out[c] += x_{t-lag}[c] * taps[lag, c / 128]` for `lag = 0..3`.
3. `result = (x + out) / sqrt(taps_total + 1)`, which is `1/sqrt(5)` for a static conv and `1/sqrt(9)` with dynamic taps.
4. The state then shifts in the current `x`.

Channel offsets inside one slot's state: K at 0, V at 1024, attention output at 2048, FFN output at 4352. That is 6656 channels by 3 rows of f32 per slot.

### 4.5 `control(cur, msg, ctrl)`

Loop passes after the first rewrite the Q, K, V and FFN inputs of each core layer with a message from the previous pass.

1. `g = W_down . [rms(cur); rms(msg)]`, each half normalized on its own with `eps = 1e-6`, input width 4608, rank 64.
2. `gain = tanh(W_gain . g)` and `forget = tanh(W_forget . g)`, each of width 2304.
3. `out = (cur - forget * cur) + gain * msg`.

### 4.6 One layer visit

`build_layer(slot, phys, cur, blocks, messages)`. `slot` picks the KV cache and conv state, `phys` picks the weights.

1. `inpSA = cur`.
2. Attention inputs `in_q, in_k, in_v`. On layer 0 all three are `cur`. A sliding-window layer uses one `mix(blocks, cur, attn_res_query)` output for all three. A full-attention layer uses the three columns of its `attn_res_query`, one each.
3. With messages: `in_j = control(in_j, message_j, ctrl_j)` for `j = q, k, v`.
4. Norms with gamma, `eps = 1e-6`. A sliding-window layer without messages applies `attn_norm` once and shares the result. With messages it applies `attn_norm` to each of the three. A full-attention layer applies `attn_q_inp_norm`, `attn_k_inp_norm`, `attn_v_inp_norm`.
5. `Q = clip(W_q . in_q as [128, 24], attn_q_clip, qk_clip)`.
6. `K = clip(convolve(W_k . in_k, attn_k_conv, taps_k, 0) as [128, 8], none, qk_clip)`.
7. `V = rms(convolve(W_v . in_v, attn_v_conv, taps_v, 1024) as [128, 8])` per head, no gamma, `eps = 1e-6`.
8. `Rq = clip(W_rel . in_q as [16, 24], attn_rel_clip, rel_clip)`.
9. Full-attention layers only: `Q *= tau` and `Rq *= tau`.
10. `sink[h] = (W_sink . in_q)[h]`.
11. Append K and V for this position to the slot's cache.
12. For Q head `h`, with KV head `h / 3`, and each visible key `j` at distance `dist = pos - pos_j`:
    `logit_j = (Q_h . K_j) / sqrt(128) + bias(dist, h) - sink[h]`, where `bias(dist, h) = sum_r attn_rel_bias[r, dist] * Rq[r, h]` for `0 <= dist < 1024` and 0 otherwise.
13. Softmax over the keys plus one extra logit fixed at 0, the sink: `p_j = exp(logit_j) / (1 + sum_k exp(logit_k))`. The sink's own share is dropped, so the weights sum to less than 1.
14. Visibility: a sliding-window layer sees keys with `dist < 1024`. A full-attention layer sees every earlier key, with zero bias past distance 1023.
15. `attn_h = sum_j p_j * V_j`, concatenated over heads to width 3072.
16. `a = attn * sigmoid(W_gate . in_q)`.
17. `a = convolve(W_o . a, attn_post_conv, none, 2048)`.
18. Residual. If `phys % 6 == 0`: push `inpSA` onto `blocks` and set `cur = a`, so the stream restarts. Otherwise `cur = inpSA + a`.
19. `ffn_inp = cur`.
20. `x = mix(blocks, cur, ffn_res_query)`. With messages: `x = control(x, message_ffn, ctrl_ffn)`.
21. `x = rms(x) * ffn_norm`.
22. `y = moe(x)`, section 4.7.
23. `y = convolve(y, ffn_post_conv, none, 4352)`.
24. `cur = ffn_inp + y`.

### 4.7 MoE with SiTU

1. `logits = W_gate_inp . x`, 128 values in f32.
2. `probs = sigmoid(logits)`.
3. `selection = probs + exp_probs_b`. Take the 8 largest, in descending order.
4. `w_k = probs[e_k] / (sum_k probs[e_k] + 1e-20)`. The bias affects selection only.
5. `w_k *= expert_weights_scale`, 8.0 here. The loader skips this when the scale is 0 or 1.
6. For each selected expert: `gu = (W_gate_up[e] . x) * scale_gate_up[e]`, `gate = gu[0..1152]`, `up = gu[1152..2304]`.
7. SiTU: `act = beta * tanh(gate / beta) * sigmoid(gate) * lb * tanh(up / lb)` with `beta = 4` and `lb = 25`.
8. `y_k = (W_down[e] . act) * scale_down[e]`.
9. `out = w_0 * y_0 + w_1 * y_1 + ... + w_7 * y_7`, added in selection order.

The per-expert `.scale` exists on the NVFP4 layers 0-19 and is 1 elsewhere.

### 4.8 Loop schedule, slots and visits

24 physical layers and 48 visits per token. Every visit has its own cache slot.

| Stage | Physical layers | Slots | Visit index | Messages |
|---|---|---|---|---|
| Prelude | 0-5 | 0-5 | 0-5 | no |
| Core pass 0 | 6-17 | 6-17 | 6-17 | no |
| Core pass 1 | 6-17 | 24-35 | 18-29 | yes |
| Core pass 2 | 6-17 | 36-47 | 30-41 | yes |
| Coda | 18-23 | 18-23 | 42-47 | no |

`layer_phys(slot) = slot` for `slot < 24`, else `6 + (slot - 24) % 12`.

Stream handling:

1. The prelude runs layers 0-5. Layer 0 pushes the normed embedding, so `blocks = [emb]` afterwards. Save `prelude = cur` and `prelude_blocks = blocks`.
2. Pass 0 runs the core from `prelude`. Layers 6 and 12 push their inputs, so `blocks = [emb, in6, in12]` at the end of the pass.
3. Before each later pass: `bank = blocks[2..]`, which is `[in12]` of the pass just finished, and `bank_out = cur`. Then reset `cur = prelude` and `blocks = prelude_blocks`.
4. In a later pass, core layer `ip` gets `messages = mix(bank, bank_out, loop_msg_query[ip])`. The four output columns are the Q, K, V and FFN messages in that order. The states are `[rms(in12), rms(bank_out)]`.
5. The coda runs layers 18-23 from the last pass's stream and blocks. Layer 18 pushes its input.

Full-attention visits: 8 per token (layer 5 once, 11 and 17 three times each, 23 once). Message visits: 24. Visits that push a block: layer 0, layers 6 and 12 in each pass, layer 18.

The DSpark drafter reads the stream at visit indexes 5, 23, 41 and the final norm output (index 48).

### 4.9 Output head

1. `x = mix(blocks, cur, output_res_query)`, over `[emb, in6, in12, in18]` plus `cur`.
2. `x = rms(x) * output_norm`.
3. `logits = W_output . x`, 201,024 values. llama.cpp forces f32 accumulation here.
4. `logits = 30 * tanh(logits / 30)`.
5. Keep the first 200,058.

The soft cap is monotonic, so greedy argmax can skip it.

---

## 5. NVFP4 and UE4M3 byte format

`GGML_TYPE_NVFP4 = 40`. One block holds 64 elements in 36 bytes: `d[4]` then `qs[32]`.

- `d[s]` is the UE4M3 scale of sub-block `s`, the elements `16 * s .. 16 * s + 15`.
- Sub-block `s` uses bytes `qs[8 * s .. 8 * s + 7]`. In byte `j`, the low nibble is element `j` and the high nibble is element `j + 8`.
- Nibble to value: `{0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}`. This is E2M1 doubled, the table MXFP4 uses.
- `value = table[nibble] * scale(d[s])`.

UE4M3 decode, with the half factor that pairs with the doubled table: bytes `0x00` and `0x7F` give 0. Otherwise `exp = (x >> 3) & 0xF`, `man = x & 7`, and `scale = 0.5 * (man * 2^-9)` when `exp == 0`, else `0.5 * (1 + man / 8) * 2^(exp - 7)`. Bit 7 is ignored.

One row of `ffn_gate_up_exps` or `ffn_down_exps` has 2304 or 1152 inputs, so 36 or 18 blocks and 144 or 72 scaled sub-blocks.

The exact decode kernel for one row: for each sub-block, `s = sum_i float(q_i) * x_i` over its 16 elements in a fixed order, then `acc = fmaf(scale, s, acc)`. After the row, multiply by the expert's `.scale`. Every `|q_i| <= 12`, so the weights are exact in int8 and in f32.

`Q8_0` for comparison: 32 elements in 34 bytes, one f16 scale then 32 int8 values. `GGML_TYPE_F8_E4M3 = 43` also exists (one byte per element, sign, 4 exponent bits with bias 7, 3 mantissa bits) but the target file does not use it.

---

## 6. Tokenizer and chat template

Tokenizer: GPT-2 style BPE with 200,058 tokens and 424,413 merges. `tokenizer.ggml.pre = "inkling2"` selects llama.cpp's GPT4O pre-tokenizer with no BOS token, `clean_spaces = false` and `ignore_merges = true` (a word that is already a vocabulary entry becomes one token without running merges).

The pre-tokenizer regex in llama.cpp at the pinned commit:

```
[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

Note the lookaheads accept `\p{L}` or `\p{M}`, so combining marks stay attached to their letters.

Special tokens: `<|endoftext|>` 199999 (pad), `<|message_user|>` 200000, `<|message_model|>` 200001, `<|message_system|>` 200002, `<|message_tool|>` 200003, `<|content_text|>` 200004, `<|content_image|>` 200005, `<|content_model_end_sampling|>` 200006 (EOS), `<|content_thinking|>` 200008, `<|end_message|>` 200010, `<|content_tool_error|>` 200022, `<|content_xml|>` 200024, `<|begin_of_text|>` 200028, `<|content_invoke_tool_json|>` 200049, `<|content_invoke_tool_text|>` 200057.

Chat template rules:

- Each message is one or more blocks of the form `<role><|content_text|>text<|end_message|>` with `<role>` one of `<|message_system|>`, `<|message_user|>`, `<|message_model|>`, `<|message_tool|>`.
- Before the first non-system message the template inserts `<|message_system|><|content_text|>Thinking effort level: X<|end_message|>`. `X` comes from `reasoning_effort`: `none` 0.0, `minimal` 0.1, `low` 0.2, `medium` 0.7, `high` 0.9 (the default), `xhigh` and `max` 0.99, or a number in 0.0 to 0.99. The value 0.0 prints as `0`.
- There is no generation prompt. The prompt ends at the last `<|end_message|>` and the model opens its own block: `<|message_model|><|content_thinking|>...<|end_message|>` then `<|message_model|><|content_text|>...<|end_message|>`.
- An assistant turn in history ends with `<|content_model_end_sampling|>`, which is also the EOS token that stops generation.

A single user turn at the default effort:

```
<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>{prompt}<|end_message|>
```

`bench/prompts_inkling2.json` uses effort 0 so the 128 benchmarked tokens are answer text. Its prompts are stored pre-formatted with `chat_template: false`, so loopy and llama.cpp tokenize the same string whatever loopy's own chat formatter does.

---

## 7. RTX 5090 memory budget and roofline

RTX 5090: 32 GB (31.84 GiB) of VRAM and 1,792 GB/s of memory bandwidth, the figure `loopy inspect` uses.

### VRAM footprint

| Component | Size |
|---|---:|
| Weights, all 744 tensors | 16.406 GiB |
| KV cache, 40 sliding-window slots kept as 1024-position rings, f16 (40 x 1024 x 4096 bytes) | 0.156 GiB |
| KV cache, 8 full-attention slots, f16 (8 x ctx x 4096 bytes) | 0.250 GiB at ctx 8,192, 1.000 GiB at 32,768, 4.000 GiB at 131,072 |
| Conv state (48 slots x 6656 channels x 3 rows x 4 bytes) | 0.004 GiB |
| Scratch and CUDA graph buffers | about 0.5 GiB |
| Total at ctx 32,768 | about 18.1 GiB, 13.8 GiB free |

One KV position in one slot is K plus V, 2 x 1024 values, 4096 bytes in f16. If the sliding-window slots are stored as plain linear caches instead of rings, all 48 slots grow with the context: 1.5 GiB at 8,192, 6.0 GiB at 32,768 and 24 GiB at 131,072, which no longer fits. The ring layout is what makes long contexts fit. With rings, the 8 full-attention slots cap the context at roughly 480,000 positions.

### Active weight bytes per decoded token

| Group | Per visit | Visits | Per token |
|---|---:|---:|---:|
| Attention dense `Q8_0` (`attn_q`, `k`, `v`, `output`, `gate`, `rel`, `sink_proj`) | 28.573 MB | 48 | 1,371.5 MB |
| Dynamic conv tap projections `Q8_0` | 0.157 MB | 8 | 1.3 MB |
| 8 experts NVFP4 (8 x 4,478,976 bytes) | 35.832 MB | 44 | 1,576.6 MB |
| 8 experts `Q8_0` (8 x 8,460,288 bytes) | 67.682 MB | 4 | 270.7 MB |
| Router `F32` | 1.180 MB | 48 | 56.6 MB |
| Loop controllers and message queries `F32` | 9.474 MB | 24 | 227.4 MB |
| Norms, convs, clips, queries, relative bias, scales `F32` | about 0.23 MB | 48 | 11.0 MB |
| LM head `Q8_0`, all 201,024 rows | | 1 | 492.1 MB |
| Embedding row | | 1 | 0.002 MB |
| Total | | | 4,007.2 MB |

Arithmetic for the two big rows. Attention dense per visit is 26,892,288 parameters at 34/32 bytes each, 28,573,056 bytes. One NVFP4 expert is `2304 * 2304 + 1152 * 2304 = 7,962,624` parameters at 36/64 bytes each, 4,478,976 bytes. The NVFP4 layers 0-19 account for 44 visits: 6 prelude, 36 core, 2 coda. Layers 20-23 account for 4.

Active parameters per token: 4.887 billion, of which 0.463 billion is the LM head.

Bandwidth ceiling: `1,792 GB/s / 4.007 GB = 447 tok/s` at zero context. The KV cache adds reads on top:

| Context | KV bytes read per token (f16) | Total | Ceiling |
|---:|---:|---:|---:|
| 128 | 25 MB | 4.03 GB | 444 tok/s |
| 1,024 | 201 MB | 4.21 GB | 426 tok/s |
| 8,192 | 436 MB | 4.44 GB | 403 tok/s |
| 32,768 | 1,242 MB | 5.25 GB | 341 tok/s |

Stopping the LM head at row 200,058 saves 2.4 MB per token, which is not worth a special case.

For scale: the Qwen4-35B-A3B roofline in this repo is 3.12 GB per token and a 574 tok/s ceiling, and loopy's plain decode reached 302.9 tok/s, 53% of it. The same fraction of 447 is about 236 tok/s. That is a planning number, not a measurement. The decode path as written launches 412 kernels per token (7 per plain visit, 10 per loop-pass visit, plus embed, output mix, LM head and argmax). Each visit moves only about 64 MB, so launch overhead rivals the work. Getting to 6 per visit, about 290 per token, is the first tuning target after the path is correct.

### Prefill work per token

Each prompt token multiplies through 4.423 billion weights (everything in the table above except the LM head and embedding), which is 8.85 GFLOP. Attention adds 0.15 GFLOP per token averaged over a 512-token prompt and 0.48 GFLOP over 2,048 tokens. The LM head runs once per prompt. Totals: 9.0 GFLOP per token at pp512 and 9.3 at pp2048.

Qwen4 prefill multiplies through roughly 3.3 billion weights per token and reaches 14,172 tok/s at pp2048 in this repo. Scaling by weight count alone gives roughly 10,000 tok/s for Inkling at the same kernel efficiency. NVFP4's 16-element scale groups double the number of block sums per row compared with 32-element quant blocks, so expect less until measured.

---

## 8. How each Qwen4 lesson maps onto Inkling

| Lesson from the Qwen4 work | Inkling 2 Mini |
|---|---|
| Decode kernels keep f32 activations against exact integer weights, one `fmaf` per quant block | `Q8_0` blocks of 32 int8 and NVFP4 sub-blocks of 16 values in `-12..12`. One `fmaf` per `Q8_0` block and per NVFP4 sub-block, then the per-expert `.scale` |
| n-token verify kernels repeat the 1-token arithmetic bit for bit | Write every kernel over `T` tokens with the per-token operation order fixed. Decode is `T = 1`. Windows of 2 to 16 tokens then match decode by construction |
| Router and expert plan stay on the GPU | Sigmoid, bias, top-8, normalize and scale by 8 inside the gate/up kernel. No host round trip in any of the 48 visits |
| Fuse small ops into the big kernels | 48 visits per token makes this matter more than on Qwen4. Target about 6 kernels per visit: input prep (mix, control, norms), fused Q/K/V/rel/sink/gate GEMV, clip plus conv plus KV append plus attention plus gate, output GEMV plus post conv plus residual plus FFN prep, router plus gate/up, SiTU plus down plus post conv plus residual |
| PDL (programmatic dependent launch) with the `loopy_ld_act` rule | Same rule and the same `scripts/pdl_sass_scan.py` check for the new kernel file |
| CUDA graph capture of the whole decode step | One graph for 48 visits plus the head. The loop schedule is static, so the graph is too. Positions, `tau` and KV lengths go in through device buffers |
| f16 KV cache | Q and K are clipped to an L2 norm of at most 22.63 and V is RMS-normalized, so f16 has headroom. 4096 bytes per position per slot |
| Exact path for short prompts, MMQ for long ones | Prompts up to 64 tokens go through the windowed exact kernels. Longer prompts use integer MMA GEMMs: int16 activations split into two int8 halves, exact int32 sums per `Q8_0` block or NVFP4 sub-block |
| Per-expert tile classes in prefill MoE | 128 experts with top-8 routing, the same grouping problem as Qwen4 |
| Suffix drafting with bitwise verify windows | Works unchanged once the `T`-token window exists. Rollback needs the KV length and the 3-row conv state per slot, both small |
| f64 reference and teacher-forced agreement | `loopy reference` on the CPU reference model first. A GPU f64 reference can follow |
| Interleaved 5-round benchmark against llama.cpp | `bench/compare.py` with `bench/prompts_inkling2.json`, through `scripts/instabox_5090.sh bench-inkling2` |

The kernel split in the fusion row is the design target. The code under `crates/loopy-cuda/kernels/` is authoritative for what was built.

Two properties of this model that Qwen4 did not have:

- Weights are shared across passes, state is not. Core layers 6-17 are read three times per token from the same device buffers. Every slot needs its own KV cache and conv state.
- The relative bias table is 64 KB per layer and the bias is a 16-wide dot product per key and head. It belongs inside the attention kernel, computed from `Rq` on the fly.

---

## 9. Qwen4 pieces that do not apply

- Gated DeltaNet layers and their recurrent state. Inkling's only recurrent state is the 3-row conv history.
- Hyper-connections. Inkling has one residual stream plus the block list that `mix` reads.
- PLE n-gram tables and host-side hashing.
- RoPE of any kind. Positions enter through the relative bias and `tau`.
- The QSA Lightning Indexer and block-sparse attention. Full-attention layers here read every key.
- The shared expert. `n_shared_experts = 0`.
- The built-in MTP layer and everything built on it: the fused draft and verify path, the draft shortlist LM head, confidence gating. Inkling's drafter is a separate model, section 10.

---

## 10. Follow-ups

This section was written before the first box run. All three follow-ups have since shipped. Each one ends with its current state.

### DSpark drafter

A separate GGUF, `dspark-Inkling-2-Mini-Q8_0.gguf` (504 MB) in `unsloth/Inkling-2-Mini-GGUF`, converted from `mtp.safetensors`. From `mtp_config` in `config.json`: 3 layers, hidden 2304, 24 Q heads and 8 KV heads of dim 128, intermediate size 9216, RoPE theta 1e6, sliding window 1024 on layers 0 and 2, `block_size = 8`, `markov_rank = 256`, `markov_head_type = "rnn_hidden"`, and `target_layer_ids = [5, 23, 41, 48]`, which are the visit indexes from section 4.8. llama.cpp implements it in `src/models/dspark.cpp` on its DFlash backbone with tensors `markov_w1`, `markov_w2`, `conf_proj`, `joint_proj`, `markov_ctx_mix`, `markov_ctx_norm` and `mask_embd`.

It drafts blocks of up to 8 tokens from the target model's features, so it needs the stream captured at visits 5, 23 and 41 plus the final norm output. When this was written, only the first 140 of 1,011 lines of `dspark.cpp` had been read and the port was left for later.

Current state: the drafter is ported. The CPU reference is `crates/loopy-core/src/dspark_cpu_ref.rs`, the CUDA kernels are `crates/loopy-cuda/kernels/inkling2_dspark.cu`, and the Metal side is `crates/loopy-metal/src/inkling2_dspark.rs`. `--spec mtp --assistant <dspark.gguf>` runs it. Section 13 has the measured speed.

### Metal backend

The plan was to reuse the Qwen4 Metal engine's design: no-copy mmap chunks, A/B state arenas, lane-per-key attention, word loads. The 16.4 GiB of NVFP4 weights fit a 32 GB Mac and do not fit a 16 GB one.

Current state: the Qwen4 Metal engine and the Inkling Metal port are both in this repo, in `crates/loopy-metal/src/inkling2_ops.rs`, `inkling2_quant.rs` and `crates/loopy-engine/src/inkling2.rs`. The Mac mini M4 Pro runs the 11.7 GB `Inkling-2-Mini-UD-IQ3_XXS.gguf`, not the NVFP4 file. Results are in `bench/results/mac/comparison_inkling2_mac_dspark.md`.

### Batched slots

`loopy serve` with more than one concurrent stream needs batched decode kernels. The first run left them out and benched single stream only.

Current state: `BatchInkling2Engine` serves up to 128 concurrent sequences on CUDA. Section 13 describes the batched path and its measured numbers.

---

## 11. Validation plan for the first box run

This is the plan as written before the first box run. The run has since happened on the RTX 5090 box. Section 13 records its build, test suites, reference comparison and bench. Nothing in the repo shows the tokenizer diff in step 3 or the Ollama leg in step 8. The plan stays here as the record of what the run checked.

Do the steps in order and stop at the first failure.

The Instabox wrapper's Inkling subcommands never stop, pause or remove the box and ignore `--auto-stop`. Create or start the box with `LOOPY_AUTO_SUSPEND=0 scripts/instabox_5090.sh up`, because the script's own default is a 5 minute auto-suspend.

1. Build. `scripts/instabox_5090.sh sync`, then `setup-inkling2`. It downloads the target GGUF and builds llama.cpp at `aa16847d7c49c1094d076dc8e1cdd2413b485a98` in its own directory (`~/llama.cpp-inkling2`), leaving the Qwen4 baseline build alone. That commit includes the `inkling2_loop` graph (PR 32694) and the loop-slot scale fix (PR 32704). The first `cargo build` on the box is also the first time nvcc sees the Inkling kernels, so expect compile errors to fix here.
2. Synthetic model, CPU against GPU. `scripts/instabox_5090.sh test-inkling2` runs the workspace tests, including `crates/loopy-engine/tests/inkling2_cuda_tests.rs`. The synthetic GGUF must cover a sliding-window layer, a full-attention layer with dynamic taps, a block boundary, a loop core with at least 2 passes, and both NVFP4 and `Q8_0` experts. Compare GPU logits with the CPU reference per token and check that a `T`-token window gives the same bits as `T` single steps.
3. Config and tokenizer on the real file. `loopy inspect` must report 24 layers, 48 slots, 4.007 GB active bytes per token and a 447 tok/s ceiling. `attention.head_count` and `attention.head_count_kv` are arrays in the real file. Tokenize the four bench prompts with loopy and with `llama-tokenize` and diff the ids.
4. Reference. `scripts/instabox_5090.sh reference-inkling2` writes `bench/results/inkling2_f32_reference.json` from the CPU reference. It is slow: about 4.9 billion multiply-adds per generated token and 4.4 billion per prompt token.
5. Real model, teacher-forced. `test-inkling2 --real` runs `test_real_inkling2_mini_cuda` with `LOOPY_INKLING2_GGUF` set to the model path. Score loopy's greedy tokens against the reference with `loopy reference --compare ... --teacher-force`. Qwen4 landed at 503 of 512 steps. A first divergence at a reference margin above 0.25 logits is a bug, not rounding.
6. llama.cpp agreement. Run one prompt through `llama-server` with `--spec-type none` and compare the 128 greedy tokens. llama.cpp accumulates NVFP4 products in reduced precision on CUDA, so expect near-tie divergences and judge them against the reference margin.
7. Bench. `scripts/instabox_5090.sh bench-inkling2` runs 5 interleaved rounds: synthetic pp128, pp512, pp2048, tg128 and tg256, then the four prompts with loopy `off` and `suffix` against llama.cpp `none` and `ngram-simple`. Results land in `bench/results/comparison_inkling2_5090.{md,json}`. `pull` copies them back.
8. Optional Ollama leg. `LOOPY_INKLING2_OLLAMA=1 scripts/instabox_5090.sh ollama-inkling2`, only if Ollama loads the architecture.

Checks that catch the likely mistakes early:

- Slot mix-ups. Pass 1 and pass 2 of a core layer must not share KV or conv state. Decode two tokens and confirm that slots 6, 24 and 36 hold different K vectors.
- Block list resets. After the coda the output `mix` reads exactly 4 blocks plus `cur`.
- Window edge. At position 1,024 a sliding-window slot must drop position 0, and a full-attention slot must give it zero bias.
- `tau`. It is exactly 1 up to position 8,191, so a short prompt cannot test it. Feed a synthetic model a small `log_scale_floor`.
- Sink. Attention weights sum to less than 1. A kernel that renormalizes them is wrong.

---

## 12. Unverified items

This list dates from before the first box run. Three items are settled. The drafter is ported and runs, see section 10. The bench prompts have measured token counts in `bench/results/comparison_inkling2_5090.json`, for example 3,055 for `long_context`. The real-model tests pass on the box, see section 13. The first three items are still open.

- The PR numbers 32694 and 32704 come from earlier reading and are not visible in the shallow clone. The pinned commit does contain `inkling2-loop.cpp` and the slot-sharing code.
- Which unsloth files load on mainline llama.cpp, and the claim that their root files use `block_count = 48`.
- Ollama support for `inkling2_loop`.
- The DSpark details beyond `config.json` and the first 140 lines of `dspark.cpp`.
- Token counts in the bench prompt descriptions are estimates. No tokenizer run has been done on them.
- `scripts/instabox_5090.sh test-inkling2 --real` calls `test_real_inkling2_mini_cuda` in `inkling2_cuda_tests.rs` and passes the model path in `LOOPY_INKLING2_GGUF`.

## 13. Implementation status

Everything below has run on the RTX 5090 box (CUDA 13.0, driver 580). `cargo test --workspace` passes there, and so do all Inkling GPU suites and the real-model tests. Locally, every CUDA file still compiles with nvcc 12.9 in Docker for `sm_120a` and `sm_120`; `scripts/cuda_check_local.sh` repeats the nvcc and PDL checks. The CPU side is tested on macOS. "Box results" below has the measured numbers and what the first run changed.

### What exists

| Piece | Files | Local verification |
|---|---|---|
| NVFP4 and F8_E4M3 codecs | `crates/loopy-gguf/src/quant.rs` | Unit tests against hand-computed blocks |
| `inkling2` pre-tokenizer (GPT4O regex set) | `crates/loopy-gguf/src/tokenizer.rs` | 800,000 random strings against `std::regex`, real vocabulary loads and round-trips |
| Chat template | `crates/loopy-gguf/src/chat_template.rs` | Strings pinned from the real Jinja template |
| Config and visit schedule | `crates/loopy-core/src/inkling2_config.rs` | Parses the real GGUF: 48 visits, 3.73 GiB read per token |
| CPU reference | `crates/loopy-core/src/inkling2_cpu_ref.rs` | 11 tests against an independent f64 implementation, worst logit gap 6e-6, plus the real-weights run below |
| DSpark drafter, CPU | `crates/loopy-core/src/dspark_config.rs`, `dspark_cpu_ref.rs` | 7 tests, including a speculative loop that must equal plain greedy |
| Device weight layout | `crates/loopy-cuda/src/inkling2_layout.rs` | Host mirror of the repack, tested against `dequantize_row_nvfp4` |
| Decode kernels | `crates/loopy-cuda/kernels/inkling2.cu` | nvcc, SASS and PDL scan |
| Decode megakernel | `crates/loopy-cuda/kernels/inkling2_mega.cu`, `inkling2_mega_api.h` | nvcc `sm_120a`/`sm_120`, 128 regs, 0 spills, `test_inkling2_mega_parity` & real 128/128 greedy parity pass; `LOOPY_INKLING2_MEGA` default off |
| Batched decode kernels | `crates/loopy-cuda/kernels/inkling2_batch.cu`, `inkling2_batch_api.h` | nvcc, 0 spills in ptxas; synthetic F16/FP8 and real `B=8`/`B=32`/`B=128` runs pass |
| Split-K decode attention | `crates/loopy-cuda/kernels/inkling2_attn.cu` | nvcc, SASS, f64 host model of the split and merge order |
| Fast prefill GEMMs | `crates/loopy-cuda/kernels/inkling2_prefill.cu` | nvcc, SASS, 17 host tests of encoders, quantizers, plans and scratch sizing |
| Prefill flash attention | `crates/loopy-cuda/kernels/inkling2_prefill_attn.cu` | nvcc and SASS |
| DSpark kernels | `crates/loopy-cuda/kernels/inkling2_dspark.cu` | nvcc and PDL scan |
| Engine | `crates/loopy-engine/src/cuda/inkling2*.rs` | Linux build and link |
| GPU tests | `crates/loopy-engine/tests/inkling2_*cuda_tests.rs` | Pass on the 5090 box: 32 synthetic tests across all 5 suites (`inkling2_cuda_tests` 13, `inkling2_attn_cuda_tests` 4, `inkling2_prefill_cuda_tests` 10, `inkling2_dspark_cuda_tests` 3, `inkling2_batch_cuda_tests` 2) plus all 6 `--ignored` real-model tests |

### Real-weights CPU run

On the real NVFP4 file (sha256 `d4fcaf47...bd37`) and the real DSpark drafter, the CPU reference writes coherent chat output. For "What is the capital of France? Answer in one sentence." it thinks briefly, answers "The capital of France is Paris." and stops on `<|content_model_end_sampling|>`. That checks the tokenizer, chat template, loader and forward pass end to end against real weights. It does not check agreement with llama.cpp token for token; that stays a box task.

`bench/results/inkling2_f32_reference.json` holds the f64 CPU reference for the four bench prompts, 128 greedy tokens each with the top 5 logits per step. All four answers read coherently, including `long_context` at 3,055 prompt tokens, which runs well past the 1,024-token sliding window and relative extent. It took 73 minutes on an M1 Max. The smallest top-2 margins are 0.008 to 0.035 logits, so teacher-forced comparisons on the box should expect a few divergences at those steps.

DSpark acceptance on the CPU reference, measured before the GPU drafter existed, on 4 short chat prompts at thinking effort 0, 64 new tokens each, draft length 7: 251 tokens in 91 verify steps, so 2.70 tokens per step and 25% of drafted tokens accepted. The GPU bench in "Box results" uses draft length 3 on other prompts and accepts 53.6% to 81.9%. The per-prompt range was 2.30 to 3.69. Most of that text is the model's thinking, which the drafter predicts poorly. Run it again with `cargo test --release -p loopy-core --test dspark_tests real_dspark_cpu_acceptance -- --ignored --nocapture` (`LOOPY_DSPARK_MAX_NEW`, `LOOPY_DSPARK_PROMPTS`).

### Device weight layout

- NVFP4: each 16-element sub-block is 8 bytes and byte k holds elements 2k (low nibble) and 2k + 1 (high nibble), the order `cvt.rn.f16x2.e2m1x2` and the `mxf4nvf4` MMA read. Scale bytes are UE4M3 with 0x7F mapped to 0 and bit 7 cleared. A 0xFF scale fails the load, because no UE4M3 code holds ggml's value for it.
- F32 tensors whose values are all exactly BF16 are stored as BF16. On the real file that covers the router and all controller matrices, which halves 284 MB of reads per token. `LOOPY_INKLING2_BF16=0` keeps F32.
- Controller gain and forget matrices are stored transposed, rank by d, so a thread per channel reads coalesced.

### Decode path

- One kernel family takes 1 to 16 tokens with per-token arithmetic that does not depend on the count, so a verify window gives the same bits as single steps. Every fusion has an off switch and keeps that property.
- NVFP4 nibbles unpack with `F2FP.F16.E2M1.UNPACK_B` on sm_120a (byte permutes elsewhere), weights load 128 bits at a time, lane counts per row fit the row width, and grids are sized from the SM count.
- Top-k runs once per token inside the router launch. Every launch fusion sits behind `LOOPY_INKLING2_FUSE`, which is off by default because each one measured slower: the attention mix in the QKV GEMV, the output mix, norm and argmax in the LM head, and the controller and router rows in the mix launches. A fused mix runs at the start of every CTA of the bigger kernel and delays its first weight load. A separate one-CTA mix runs while the next GEMV prefetches its weights. A decode step is 484 launches.
- Small kernels batch their loads: each thread loads several elements, then runs its fmaf chain in the original element order, so the bits match the unbatched loop. The residual mix, the controller kernels, the GEMV norm pass and the GEMV staging loop work this way. Attention spreads the K and V convs of a window over all 256 threads, then norms K and V on the warps that Phase B leaves free, in parallel with Phase B.
- Small weight vectors (norm gammas, mix queries, the router selection bias, attention conv weights and clip vectors) are prefetched into L1 before the PDL wait. Prefetches issued after the wait measured slower every time they were tried.
- For one to four tokens, `ink2_down_warp_kernel` assigns each of eight selected NVFP4 experts to a warp. Each warp computes eight rows at a time and reuses its own shared memory. The block synchronizes once before the first warp combines the experts in rank order and applies the four-tap convolution. This path requires an expert width of 1,152 and four lanes per row. Set `LOOPY_INKLING2_DOWN_WARP=0` to use the previous kernels.
- For up to 32 token and expert pairs, gate/up uses one warp ballot to find all routes to an expert when the grid has one group per pair. The first matching route handles that expert for all its tokens. Larger windows use the shared expert list. Both paths keep the original rank for each token.
- Split-K attention reserves shared K and V rows for the current verify window. A single step with 128 channels needs 512 bytes for those rows, down from 8,192. The last block still merges splits in position order.
- PDL only for windows of up to 4 tokens, weight prefetch before the PDL wait, and an L2 persistence window over the state arena.
- Where each kernel fires its PDL trigger is set per launch class and compiled in (`INK2_TRIG_DEFAULT`). The GEMVs and `ctrl_down` trigger after their wait, the one-token MoE down never triggers, and the rest trigger before their wait. A launch that starts early prefetches its weights, and that prefetch takes DRAM bandwidth from the kernel still streaming. Holding the QKV prefetch back until MoE down exits, and each GEMV's successor until the GEMV has passed its wait, gained 4.5%. Reading the modes from a constant-memory table at kernel entry instead cost 1.7%, so the table only exists in A/B builds.
- Greedy argmax runs over soft-capped logits and the lowest id wins a tie, on CPU and GPU.
- `--spec suffix` works. `--spec mtp` and `--spec auto` run DSpark when `--assistant <dspark.gguf>` is given.

### Prefill path

- Prompts over 16 tokens run through `Inkling2FastPrefill` in chunks of up to 2,048 tokens (sized from free device memory), then run output mix and the LM head on the last row.
- Dense `Q8_0` GEMMs use 3-stage `cp.async`, 128-row tiles, split-K on small grids, and one launch per shared input. `ink2_prefill` fuses SiTU and the down-projection input encoding in the gate/up epilogue, hoists reciprocal block scales across `situ_quantize_tile` and `pf_prep_kernel`, vectorizes `pf_moe_combine_conv_vec4_kernel` and `pf_conv_resid_vec4_kernel`, and sizes `loopy_cuda_ink2pf_kv_prep` blocks by `head_dim`.
- Router and loop controllers run batched BF16 tensor-core GEMMs with high/low activation splitting.
- NVFP4 experts take a tier from `LOOPY_INKLING2_PREFILL_FP4`: `nvfp4` (default when hardware FP4 MMA is present and `hidden_size >= 256`), `nvfp4x2` (default for narrow `hidden_size < 256` synthetic models), or `int`. Non-`sm_120a` builds fall back to `int`. On `nvfp4`, `mm_kernel_f4f_k128` (`BK=128`, 3-stage `cp.async`, `LOOPY_INKLING2_PF_K128=1` default) halves K iterations while preserving `pf_situ` reference parity.
- Attention uses tensor-core flash attention with relative bias via Toeplitz MMA and the sink folded into the softmax start.

### Batched path (`serve --parallel` and `bench --batch`)

- `BatchInkling2Engine` (`crates/loopy-engine/src/cuda/inkling2_batch.rs`, `inkling2_batch.cu`) serves up to `INK2B_MAX_BATCH = 128` concurrent sequences with CUDA graph capture (`LOOPY_INKLING2_BATCH_GRAPH=1`), per-engine `hist_rows = 4`, VRAM-aware `max_context` capping, `MIN_SPLITS=1, TARGET_MULT=2` split-K scheduling, F16 KV below `max_batch = 32`, and FP8 E4M3 KV at `max_batch >= 32` (`LOOPY_INKLING2_BATCH_FP8_KV`).
- Dense projections switch from GEMV to tensor-core GEMMs at `n_active >= 8` (`LOOPY_INKLING2_BATCH_GEMM_MIN=8`), MoE defaults to persistent scheduling (`LOOPY_INKLING2_BATCH_MOE_PERSIST=1`, uniform `BN=16` or `32`), MoE combines/post-convs fuse via `moe_combine_post_conv`, and the LM head reduces argmax partials directly via `argmax_partials`.
- Batched attention merges each query head on a separate warp. Each lane handles four channels. The aligned F16 path specializes for 128 channels and three query heads per KV head. A single split covers the whole sliding window even when it crosses an absolute block boundary.
- On the RTX 5090, Mini and Base use `Fp4Tier::Int` for `max_batch < 16` and `Fp4Tier::Nvfp4` for `max_batch >= 16` by default. The latter also enables INT8 activations for Q8 projections. To measure the standalone eight-slot default, run `--batch 8` separately. With `--batch 8,16`, both sizes share a 16-slot engine.

### Decode comparison on December 15, 2026

The [RTX 5090 results](../bench/results/inkling2_decode_ab_5090.json) compare this change with `e5cc236`. Both release binaries ran three times on the same GPU. Each prompt generated 128 greedy tokens. The single-stream rates below average the four prompt medians. Batch rates count all streams. We checked the generated token IDs against the earlier build in the same mode.

| Model | Plain tok/s | DSpark tok/s | Batch 16 tok/s | Prefill 2,048 tok/s |
| --- | ---: | ---: | ---: | ---: |
| Mini before | 220.63 | 291.01 | 1,150.20 | 19,980.96 |
| Mini after | 228.68 | 304.91 | 1,217.16 | 19,957.35 |
| Base before | 177.07 | | 980.84 | 17,581.91 |
| Base after | 182.50 | | 1,027.52 | 17,567.01 |

Run the following commands for each binary. For Base, use the Base GGUF and `bench/prompts_inkling2_base.json` with the two plain commands. DSpark uses the Mini Q8_0 drafter.

```sh
loopy bench -m "$MINI" --prompts-json bench/prompts_inkling2.json --spec off --batch 8,16 --json
loopy bench -m "$MINI" --prompts-json bench/prompts_inkling2.json --spec off --batch 8 --skip-synthetic --skip-prompts --json
loopy bench -m "$MINI" --prompts-json bench/prompts_inkling2.json --spec mtp --assistant "$DSPARK" --skip-synthetic --json
```

### Environment switches

Bisecting: `LOOPY_INKLING2_FUSE` (default off), `LOOPY_INKLING2_MIX_GROUPED` (default off; grouped residual mix), `LOOPY_INKLING2_FUSE_CTRL`, `LOOPY_INKLING2_FUSE_ROUTER` (both only with `FUSE=1`), `LOOPY_INKLING2_FUSE_QKV_MIX`, `LOOPY_INKLING2_FUSE_HEAD`, `LOOPY_INKLING2_TOPK_ONCE`, `LOOPY_INKLING2_ATTN_SPLITK`, `LOOPY_INKLING2_PREFILL_FA`, `LOOPY_INKLING2_FAST_PREFILL`, `LOOPY_INKLING2_PREFILL_FP4` (default `nvfp4` on real widths), `LOOPY_INKLING2_DENSE_FP4`, `LOOPY_INKLING2_FP4_SF_SWAP`, `LOOPY_INKLING2_BF16`, `LOOPY_INKLING2_REPACK` (`off`, `attn-coda`, `all`; default `off`), `LOOPY_INKLING2_TANH_GUARD`, `LOOPY_INKLING2_L2_PERSIST`, `LOOPY_INKLING2_PDL`, `LOOPY_INKLING2_PDL_MAX_TOK`, `LOOPY_INKLING2_GRAPH`, `LOOPY_INKLING2_PREFETCH`, `LOOPY_INKLING2_GAMMA_PF` (1 = L1, the default, 2 = L2, 0 = off), `LOOPY_INKLING2_DOWN1`, `LOOPY_INKLING2_DOWN1_LPR16`, `LOOPY_INKLING2_DOWN1_SM_GRID`, `LOOPY_INKLING2_DOWN_SMALL`, `LOOPY_INKLING2_MEGA`, `LOOPY_INKLING2_TRIG`, `LOOPY_INKLING2_ATTN_TRIG`, `LOOPY_DSPARK_SHORTLIST` (default 0), `LOOPY_DSPARK_SUFFIX` (default off), `LOOPY_DSPARK_FIRST_GATE` (0.55), `LOOPY_DSPARK_GATE` (0.25), `LOOPY_DSPARK_MAX` (3), `LOOPY_DSPARK_ASYNC_INJECT` (1), `LOOPY_INKLING2_BATCH_FP8_KV`, `LOOPY_INKLING2_BATCH_FP4`, `LOOPY_INKLING2_BATCH_Q8_INT8`, `LOOPY_INKLING2_BATCH_DENSE_FP4`, `LOOPY_INKLING2_BATCH_MOE_PERSIST`, `LOOPY_INKLING2_BATCH_GEMM_MIN`, `LOOPY_INKLING2_BATCH_GRAPH`, `LOOPY_INKLING2_BATCH_PROFILE`.

`LOOPY_INKLING2_TRIG` works only in a build with `LOOPY_CUDA_INKLING2_TRIG_RUNTIME=1`. It takes one digit per launch class, in this order: embed, mix, mix tail, `ctrl_down`, `ctrl_apply`, GEMV, argmax, unsplit attention, gate/up, windowed down, one-token down, top-k. A digit is 0 (trigger before the wait), 1 (after the wait), 2 (at the kernel's late point, only the one-token down has one) or 3 (never, dependents launch as CTAs exit). The compiled-in default is `000101000030`. `LOOPY_INKLING2_ATTN_TRIG` sets split attention's mode (0, 1 or 3, default 0) in any build, because it travels in the kernel arguments.

Tuning: `LOOPY_INKLING2_PREFILL_CHUNK`, `LOOPY_INKLING2_GEMV_RPW`, `LOOPY_INKLING2_GATE_UP_RPW`, `LOOPY_INKLING2_DOWN_RPW`, `LOOPY_INKLING2_DOWN1_ROWS`, `LOOPY_INKLING2_GEMV_WAVES`, `LOOPY_INKLING2_LPR`, `LOOPY_INKLING2_SMEM_KB`, `LOOPY_INKLING2_L2_PERSIST_MB`, `LOOPY_INKLING2_PIPE_DEPTH`, `LOOPY_INKLING2_CTX`. Build time: `LOOPY_CUDA_INKLING2_FMAD=1` drops `--fmad=false` for inkling2.cu. `LOOPY_CUDA_INKLING2_TRIG_RUNTIME=1` reads the PDL trigger modes from `LOOPY_INKLING2_TRIG`.

Profiling: `LOOPY_INKLING2_PROFILE`, `LOOPY_INKLING2_PREFILL_PROFILE`. Tests read `LOOPY_INKLING2_GGUF`, `LOOPY_INKLING2_DSPARK_GGUF` and `LOOPY_INKLING2_REAL_CPU`.

### Box results

RTX 5090, CUDA 13.0, llama.cpp at the pinned commit, `compare.py` with 5 interleaved rounds (`2026-12-13 22:38 UTC`). Reports are in `bench/results/comparison_inkling2_5090.md` and `bench/results/comparison_inkling2_dspark_5090.md`. The DSpark report is a `loopy`-only run of 5 rounds with no llama.cpp leg, written at 22:39 UTC the same day.

Some numbers below are in neither report. They come from standalone `loopy bench` runs and test runs on 2026-12-13 whose raw output is not in the repo. They are the `--repack all` numbers 242.83, 236.20, 257.33, 300.22 and 6,561.02, the `B=32`, `B=64`, `B=96` and `B=128` rows 1,833.0, 3,223.7, 4,678.0, 5,832.0 and 6,405.8, and the three prefill tier triples from `test_real_inkling2_mini_fast_prefill`. The `12-08` column is the earlier run of this bench. The `12-13` run overwrote its result file, so its numbers are not in the repo either. The repo also holds no log of the `llama-server` out-of-memory failure at `B=32`.

| Case | llama.cpp tok/s | loopy prior (`12-08`) | loopy current (`12-13`) | vs llama.cpp |
|---|---:|---:|---:|---:|
| `pp128` | 3,585.2 | 2,770.4 | 4,813.6 | 1.34x |
| `pp512` | 7,654.4 | 6,178.9 | 11,548.7 | 1.51x |
| `pp2048` | 6,757.5 | 9,334.6 | 17,590.2 | 2.60x |
| `tg128` | 133.1 | 210.8 | 211.7 | 1.59x |
| `tg256` | 134.1 | 209.9 | 210.7 | 1.57x |

End to end across the 4 bench prompts (`short_qa`, `code_refactor`, `long_context`, `story_gen`):

- Plain decode (`loopy:off`): 201.0 to 210.7 tok/s (mean 206.7) vs `llama:none` at 123.1 to 128.7 tok/s (mean 126.4). Long-context prefill (3,055 tokens) hits 16,306.0 tok/s (`187.4 ms` TTFT) vs `llama:none` at 5,255.1 tok/s (`621.4 ms` TTFT).
- DSpark decode (`loopy:mtp`): 219.4 to 288.9 tok/s (mean 246.7 tok/s, 1.95x vs `llama:none`), accepting 2.28 to 3.32 tokens per verify step (`53.6%` to `81.9%`). Keeping `blk.0..2` and `target_out` as `Q8_0` plus switching `markov_w2` and `joint_proj` to `Q8_0` (`825 MiB`) and disabling shortlist/suffix overrides keeps DSpark ahead on all four prompts.
- Real-model prefill tiers in `test_real_inkling2_mini_fast_prefill` (`pp128` / `pp512` / `pp2048`): `int` hits 3,564 / 7,454 / 9,274 tok/s, `nvfp4x2` hits 4,041 / 11,296 / 14,422 tok/s, and `nvfp4` hits 5,129 / 13,907 / 18,164 tok/s.
- Opt-in load-time Q8-to-NVFP4 repack (`--repack all`, standalone `loopy bench`, raw output not in the repo): plain `tg128` reaches 242.83 tok/s (4-prompt mean 236.20), DSpark reaches a 4-prompt mean of 257.33 tok/s (`300.22 tok/s` on `long_context`), and `batch128` `synthetic64` reaches `6,561.02 agg tok/s`.
- Batched concurrent decode (5 interleaved rounds vs `llama-server` for `B=8, 16`, plus standalone `loopy bench` for `B=32, 64, 96, 128`, raw output not in the repo. `llama-server` ran out of memory at `B=32` while allocating 7,680 MiB of KV cache, and no log of that is in the repo):

| Batch size | `llama-server` agg tok/s | `loopy` agg tok/s | Speedup | Notes |
|---|---:|---:|---:|---|
| `B=8` | 315.7 | 488.3 | 1.55x | `F16 KV` (`Int` tier); `0/40` vs `live llama:none`, `30/40` vs own single-stream (llama `4/40`); TTFT 321 ms vs 1,372 ms |
| `B=16` | 335.9 | 927.6 | 2.76x | `F16 KV` (`Nvfp4x2` tier); `0/80` vs `live llama:none`, `20/80` vs own single-stream (llama `3/80`); TTFT 621 ms vs 1,949 ms |
| `B=32` | OOM | 1,833.0 | n/a | `FP8 KV` (`Nvfp4` tier) standalone `loopy bench` on 4 prompts (`per_stream 57.3 tok/s`) |
| `B=64` | OOM | 3,223.7 | n/a | `FP8 KV` standalone `loopy bench` on 4 prompts (`per_stream 50.4 tok/s`) |
| `B=96` | OOM | 4,678.0 | n/a | `FP8 KV` standalone on 3 short prompts (`long_context` > `2,752` VRAM ctx cap); `synthetic64` hits `5,832.0` |
| `B=128` | OOM | 6,405.8 | n/a | `FP8 KV` standalone on `synthetic64` (`6,561.0` with `--repack all`) |

Parity against `bench/results/inkling2_f32_reference.json`: no engine matches the reference on any of the 4 prompts. `loopy:off`, `loopy:suffix`, and `loopy:mtp` each leave it on 4/4 prompts at near-ties (margin 0.03 to 0.09 logits). `llama:none` and `llama:ngram-simple` leave it at near-ties on 3/4 prompts and past the 0.25 near-tie cutoff on `story_gen` (margin 0.31 and 0.48).

The rest of "Box results" is the log of three earlier tuning rounds. They predate the `12-13` run and end at 209.7 tok/s, close to the `12-08` column's 210.8 on `tg128`. Their tok/s numbers describe the builds of those rounds, not the current one, and no raw output for them is in the repo. The current plain decode numbers are the `12-13` column and the bullets above.

Decode tuning on the box, in order, real model, graph decode:

| Change | tok/s |
|---|---:|
| First correct run | 124.7 |
| Mix inputs loaded with static indexes (`ink2_mix_load`) | 143.4 |
| `LOOPY_INKLING2_FUSE` default off | 153.1 |
| Attention Phase A convs spread over all threads | 172.8 |
| Mix loops batched, 3 elements per thread | 181.0 |
| Controller kernels and GEMV norm pass batched | 188.8 |
| One-token MoE down without the cross-CTA combine (`ink2_moe_down1_kernel`) | 189.8 |
| Norm gammas prefetched into L1 before the PDL wait | 190.8 |
| Router top-k rank loop unrolled, selection bias prefetched | 191.3 |
| Mix query and gamma prefetched (mix launch and QKV-fused mix) | 193.6 |
| GEMV staging loads batched, 4 float4 per thread | 194.1 |
| Attention conv weights and clip vectors prefetched | 195.4 |
| Attention relative-bias loads moved into the key load batch | 195.7 |
| Gate/up reuses the router's RMS scale | 196.7 |
| Standalone mix prep loads 9 elements per thread per pass | 198.3 |
| Attention K/V norms on the warps Phase B leaves free | 200.5 |
| One-token MoE down never triggers PDL (runtime trigger table, which itself costs about 3 tok/s) | 200.4 |
| GEMVs trigger after their wait | 203.4 |
| `ctrl_down` triggers after its wait | 206.2 |
| Trigger modes compiled in | 209.7 |

The attention change came from clock64 stamps per phase. One warp ran all the convs of the new token while the other 7 waited, about 40,000 cycles of the roughly 24 us launch, and every split waited on that CTA in the merge. Attention is now 11.3 us per launch. None of these changes alter the arithmetic order, and the bench output tokens are identical before and after.

The second round started from clock64 stamps with PDL on. With PDL off every launch's first global load waits about 7,000 cycles (2.4 us) at the kernel boundary, so nsys durations taken with PDL off overstate the kernels' own time. With PDL on that wait folds into `griddepcontrol.wait`. What was left after the wait was mostly chains of dependent loads: weight vectors missing to DRAM inside a pass, passes of 3 elements that cost 3 round trips, and one warp doing work 5 idle warps could share. Each fix keeps the per-element arithmetic and the reduction trees, and the real-model test (window against single steps, graph against direct) plus the CPU-reference suites pass after every change.

Tried in the second round and reverted: prefetching the down rows inside `ink2_moe_down1_kernel` after the wait (185.1 against 189.0), gate/up CTAs prefetching their expert's down rows at the end (196.9 against 198.4), batching the down1 activation staging (197.0 against 198.3), L1 instead of L2 prefetch for the controller weights (no change), widening the GEMV norm and `ctrl_down` batches (no change), and 4 or 16 rows per CTA in `ink2_moe_down1_kernel` (180.4 and 183.7 against 189.8 at 8). `LOOPY_INKLING2_FUSE=1` still loses, 176.2 against 196.7, most of it from the fused controller. A rank batch of 32 in `ctrl_apply` crashes nvcc 12.9.

The third round started from a no-op experiment. A 288-CTA empty kernel placed after MoE down made decode faster, not slower, so something that launched early was hurting down. With PDL, a kernel that triggers before its wait lets the next launch start and issue its weight prefetch (21 MB for the QKV GEMV) while the current kernel still streams its own weights. A per-class trigger table found the placement above. Single-class results against 200.4 with only down held back: GEMV after the wait 203.4, never 201.4; `ctrl_down` and `ctrl_apply` both after the wait 205.6, `ctrl_down` alone 206.0, `ctrl_apply` alone 205.0, both never 198.6; split attention after the wait 198.8, never 199.4; mix after the wait 203.0. Gate/up, top-k and embed made no difference either way. Letting down trigger at its late point instead of never lost 2.1.

Tried in the third round and reverted. Issuing a lane's unit loads in batches in gate/up (5 units) and the one-token down (all 9) lost: 203.3 with both against 205.7 without, about 204.3 with either alone. The plain loop waits on one DRAM round trip per unit, but more loads in flight made both kernels slower, as with the post-wait prefetches in round two. Under the new triggers every fusion still loses against 206.2: QKV mix 200.9, head 204.7, router 204.3, all three 199.7, everything 185.9. Rechecked knobs held: `DOWN1_ROWS` 16 (202.3) and 4 (196.8), `GEMV_WAVES` 3 (205.0), `GATE_UP_RPW` 2 (204.0). Weight prefetch off now costs 3.7% (198.5), up from 1%.

A/B results from the first round that kept the defaults: `GEMV_WAVES` 1 (158.9), 3 (171.9) and 4 (171.4) against 2 (172.7); `LPR` 16 (162.9) and 8 (157.0); `FUSE_HEAD`, `TOPK_ONCE` and PDL make no measurable difference; L2 persistence off drops 3%, weight prefetch off 1%.

Where a 5.4 ms decode step went at 188 tok/s (nsys, PDL off, so each launch includes the boundary wait above): NVFP4 MoE 1.40 ms (gate/up at about 70% of DRAM bandwidth, down at about 52%), QKV GEMV 0.77 ms (19 us for 21 MB of `Q8_0`), attention 0.55 ms, single-CTA residual mixes 0.51 ms, controllers 0.44 ms, attention output GEMV 0.39 ms, router 0.37 ms, LM head 0.33 ms. Unrolling the GEMV unit loop did not help, so the QKV GEMV is not load-serialized.

The same nsys view at 206 tok/s, before the triggers were compiled in: 5.00 ms of kernel time in a 6.59 ms step. Gate/up 0.97 ms (19.1 us per NVFP4 visit for 23.9 MB), QKV GEMV 0.90 ms, one-token down 0.64 ms (13.3 us for 11.9 MB), attention 0.49 ms, mixes 0.47 ms, controllers 0.44 ms, attention output GEMV 0.39 ms, router 0.35 ms, LM head 0.33 ms. Take about 2.4 us off each launch for the boundary wait and gate/up runs near 80% of DRAM bandwidth, down near 60%.

Fixes from the first run:

- DSpark GPU tests use head_dim 32, which the CUDA drafter requires.
- The exact-against-fast prefill tests select all experts. With top-8 routing, router near-ties (top-2 margin 1.4e-4 on the synthetic model) flip expert choice between paths that are not bitwise equal. Tolerances per FP4 tier are set from measured worst cases.
- DSpark prompt taps come from the fast prefill (`prefill_fast_with_taps`). Taps from exact windows put the drafter on a slightly different context, and speculative output split from plain greedy at token 203.

### Speed expectations

Planning numbers from before the box run, next to the measured ones. The `12-08` column, the `--repack all` numbers and the `B=32` and larger batch numbers have no raw output in the repo, as "Box results" explains.

| Metric | Planned, first run | Planned, after tuning | Measured (`12-08`) | Measured (`12-13`) | Ceiling |
|---|---:|---:|---:|---:|---:|
| Plain decode, tg128 | 150 to 220 tok/s | 240 to 290 tok/s | 210.8 tok/s | 211.7 tok/s (242.8 `--repack all`) | 464 tok/s (3.87 GB per token with BF16 controllers) |
| Decode with DSpark (`--spec mtp`) | about plain | plain plus 0 to 20% | 142 to 192 tok/s | 219.4 to 288.9 tok/s (246.7 mean; 257.3 `--repack all`) | set by acceptance |
| Prefill pp128 | about 3,000 tok/s (`int`) | | 2,770 tok/s | 4,814 tok/s (`nvfp4`) | bound by active experts |
| Prefill pp512 | 3,900 / 7,300 / 8,500 tok/s | | 6,179 tok/s | 11,549 tok/s (`nvfp4`) | |
| Prefill pp2048 | 5,500 / 10,000 / 12,000 tok/s | | 9,335 tok/s | 17,590 tok/s (`nvfp4`) | |
| Batched decode `B=16` / `B=32` / `B=64` / `B=128` | | | not run | 927.6 / 1,833.0 / 3,223.7 / 6,405.8 `synthetic64` agg tok/s | |

Single-stream plain decode sits at 46% of the un-repacked bandwidth ceiling (484 launches per step), reaching 52% (`242.8 tok/s`) with `--repack all`. With `Q8_0` DSpark matrices, shortlist and suffix overrides disabled, speculative decoding averages 246.7 tok/s (`288.9 tok/s` on `long_context`). Prefill reaches 17,590 tok/s on `pp2048` (`BK=128` `nvfp4` default) and concurrent serving scales to 3,224 agg tok/s at `B=64` on 4 prompts and 6,406 agg tok/s at `B=128` on `synthetic64`.
