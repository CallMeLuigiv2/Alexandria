> Written by Claude (Opus) on 2026-12-25 from the linked source code and vendor pages. Checked by a second model: see `R11-first-steps-check.md`. The text was corrected after that check, so the check describes some wording that is no longer here.

# R11: The first steps the voted list left out

The five voters said the parts list skipped three things: the plain path from prompt to text (G1), a streaming web API (G2) and profiling one kernel in depth (G3). This page is the reference for them: the facts, the traps, and the test that shows each step is right. It holds no Tonghe code. The model is Qwen3-0.6B, our suggestion for the first one.

Nothing here was run. "Ours" marks our own arithmetic or advice.

## 1. From prompt to text

Numbers from the model's [config.json](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json): 28 layers, width 1024, 16 heads, 8 key/value heads, head size 128, MLP width 3072, vocabulary 151,936, norm epsilon 1e-6, RoPE base 1,000,000, no attention bias, input and output tables shared.

`n` is the number of tokens in the prompt.

| # | Step | Out | Prove it with |
|---|---|---|---|
| 1 | Wrap the message in the chat template | text | Same text as llama.cpp |
| 2 | Turn text into token numbers | n numbers | llama.cpp's [test strings](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/models/ggml-vocab-qwen2.gguf.inp) and [expected numbers](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/models/ggml-vocab-qwen2.gguf.out) |
| 3 | Look up each token's row | n x 1024 | Layer 0 input |
| 4 | 28 layers, below | n x 1024 | One layer first, then all |
| 5 | RMS norm, then multiply the last row by the token table | 151,936 scores | Same top 5 as llama.cpp |
| 6 | Pick a token | 1 number | Highest score first; random picking later |
| 7 | Token to bytes, bytes to text | text | An emoji split over several tokens |
| 8 | Repeat from 3 with the one new token, reusing stored keys and values | | Same tokens as recomputing everything |

**One layer**, in the order of [llama.cpp's Qwen3](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/src/models/qwen3.cpp#L87) and [nano-vllm's](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/models/qwen3.py#L73):

1. RMS norm.
2. Three multiplies: queries n x 2048, keys n x 1024, values n x 1024.
3. Split into heads of 128: 16 for queries, 8 for keys, 8 for values.
4. RMS norm on each query head and each key head.
5. RoPE on queries and keys, not on values.
6. Attention, scores scaled by 1/sqrt(128). A token sees only itself and earlier ones. Neighbours share: query heads 0 and 1 use key/value head 0, heads 2 and 3 use head 1, and so on.
7. Multiply back from 2048 to 1024, add the layer's input.
8. RMS norm, then the MLP: `down(silu(gate(x)) * up(x))`, add the input of this step.

### Traps
Most of these give wrong text with no error.

- **16 heads of 128 is 2048, not 1024.** Head size comes from the config, not from width / heads.
- **Two RoPE layouts exist.** Qwen3 pairs number `i` with number `i + 64` in a head ([nano-vllm](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/layers/rotary_embedding.py#L6)). llama.cpp calls this [NEOX, `ccccssss`](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/ggml/include/ggml.h#L1741); the other, `cscscscs`, pairs neighbours. For `i` from 0 to 63 at position `p`: `angle = p / 1000000^(2i/128)`, `new[i] = x[i]*cos - x[i+64]*sin`, `new[i+64] = x[i+64]*cos + x[i]*sin`.
- **The norm in step 4 is easy to miss.** A loader that ticks off every tensor (P02) catches it: `attn_q_norm` and `attn_k_norm` stay unused.
- **The official file stores the token table twice.** With one table the weights are 1.19 GB at 16 bits, with two 1.50 GB (ours), and the [file is 1.5 GB](https://huggingface.co/Qwen/Qwen3-0.6B/tree/main). If a GGUF has no output table, [llama.cpp uses the token table](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/src/models/qwen3.cpp#L22).
- **Two 16-bit formats exist.** The official weights are BF16; a GGUF may hold F16 instead. Read the type from the file, because one read as the other gives nonsense.
- **Token text is not plain text.** Each byte is stored as a printable character, so a space looks like `Ġ`. [The byte map](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/src/unicode.cpp#L153) is 20 lines.
- **`<|im_start|>` must become one token.** Typed by a user inside a message, it should not. llama.cpp has [a switch for it](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/include/llama.h#L1327).
- **Do not add a start token.** The config lists one, but llama.cpp [adds it only when told to](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/src/llama-vocab.cpp#L2468), and its Qwen template has none.
- **One token can be half a character.** Hold the bytes back until the character is whole, as [llama.cpp does](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/tools/server/server-context.cpp#L2416).
- **Two tokens end a reply**, 151645 and 151643 ([generation_config.json](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/generation_config.json)).
- **The model thinks first.** Replies start with a `<think>` part. The [template](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/models/templates/Qwen-Qwen3-0.6B.jinja) turns this off only when `enable_thinking` is false, by adding an empty `<think>` part.
- **Always picking the highest score is for tests only.** The [model card](https://huggingface.co/Qwen/Qwen3-0.6B) warns it can cause endless repetition. For chat it advises temperature 0.6, top-p 0.95, top-k 20 with thinking, and 0.7, 0.8, 20 without.

### Finding the first wrong number
llama.cpp's [`llama-debug`](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/examples/debug/README.md) does two jobs, in separate runs. `--save-logits` saves the final scores and token numbers. `--verbose` with `--tensor-filter` prints tensors by name, but only the first and last three numbers of each direction and a sum. Feed Tonghe the same token numbers, so the tokenizer is out of the picture, and compare in this order: `attn_norm`, `Qcur_normed`, `Kcur_normed`, then the last `Qcur`, `Kcur` and `Vcur`, `ffn_inp`, `ffn_norm`, `ffn_out`, `l_out`, each followed by the layer number, then `result_norm` and `result_output`. The first one that differs names the broken step. Expect small differences, not equal bits.

- `Qcur` is printed several times. The first is before the norm; only the last is after RoPE.
- Shapes are printed in reverse: `{128, 16, n}` is n tokens, 16 heads, 128 numbers.
- In the last layer, everything from `ffn_inp` on holds only the last token's row.

## 2. The smallest useful streaming API

One address is enough to start: `POST /v1/chat/completions` with `"stream": true`. The reply is `text/event-stream`: each message is a line starting with `data: ` followed by [a blank line](https://html.spec.whatwg.org/multipage/server-sent-events.html).

```
data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"qwen3-0.6b","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}

data: {"id":"c1", ... "choices":[{"index":0,"delta":{"content":"Hel"},"finish_reason":null}]}

data: {"id":"c1", ... "choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]
```

- `id` and `created` [stay the same](https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events.md) in every chunk of a reply. `finish_reason` is `stop`, or `length` when the token limit was hit.
- If the client sets `stream_options.include_usage`, send one more chunk before `[DONE]` with an empty `choices` list and the token counts. The load test needs them.
- OpenAI's reference page does not mention `[DONE]`. [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/tools/server/server-context.cpp#L5998) and [mini-sglang](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/server/api_server.py#L187) both send it.
- A line starting with a colon is ignored by clients. The standard suggests one about every 15 seconds, so a long wait does not look like a dead connection.
- **When the client leaves, stop working for it.** llama.cpp [checks whether the connection is still open](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/tools/server/server-http.cpp#L920) and cancels.
- **Refuse in plain words before the stream starts** (ours): 400 for a prompt that is too long, with both sizes; 503 while loading, as [llama.cpp does](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/tools/server/README.md#L540); 429 when the queue is full. After the first chunk the status can no longer change, so send an `error` message in the stream.

**Prove it with:** an existing OpenAI client library talking to Tonghe unchanged; an emoji arriving whole; closing the client mid-reply and seeing its memory freed.

## 3. Profiling one kernel

**Order (ours):** Nsight Systems shows which kernel takes the time. Then Nsight Compute explains that one kernel. Then change one thing and measure again.

### First, work out the best possible speed
A kernel cannot finish before its bytes have moved. This card reads 475 GB/s (Jiansu, lab notebook).

| Case (ours) | Bytes | Best time |
|---|---|---|
| RMS norm, 512 tokens x 1024, 32-bit, read and write | 4.2 MB | 8.8 us |
| MLP `up` multiply, 16-bit weights, 1 token | 6.3 MB | 13 us |
| The whole model once, 16-bit weights | 1.19 GB | 2.5 ms, so at most about 400 tokens/s for one user |

**Why many users are cheap at first.** In the MLP multiply each 2-byte weight costs one multiply and one add per token. So work per byte equals the number of tokens in the batch. With its ordinary cores the card can do about 60 operations in the time it reads one byte (5,888 cores x 2 x 2.475 GHz, over 475 GB/s; the clock is from memory, so check it). Below that many tokens per step the multiply mostly waits for memory, so extra users cost little. Above it, arithmetic is the limit. A kernel that uses the tensor cores (P12) moves that point much higher, which is why it pays off with many users and not with one. Two things make the real gain smaller: no kernel reaches the ideal, and attention must also read each user's own keys and values, which grow with the chat. Measure at 1, 8, 32, 64 and 128 tokens.

### Then look inside
```
ncu --set full -k rms_norm -c 1 -o rms_norm tonghe-bench.exe
```
`-k` picks the kernel by its exact name, `-c` how many runs to record, `--set full` collects [the full set of sections](https://docs.nvidia.com/nsight-compute/2025.2/NsightComputeCli/index.html). `ncu --list-sets` shows whether the roofline is in it. With `-c 1` the first run is recorded, so leave out any warm-up. `tonghe-bench.exe` stands for the kernel test program of P04.

Read the roofline chart first. [Under the sloped line](https://developer.nvidia.com/blog/accelerating-hpc-applications-with-nsight-compute-roofline-analysis) a kernel is limited by memory, under the flat line by arithmetic. The distance to the line is what is left to win.

### Traps
- **Do not quote Nsight Compute's times as speed.** By default it [locks the clocks to their base value](https://docs.nvidia.com/nsight-compute/2025.2/NsightComputeCli/index.html) and may [run the kernel several times](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html). Take speed from the test program, reasons from the profiler.
- **"Permission" error on Windows:** [NVIDIA's steps](https://developer.nvidia.com/ERR_NVGPUCTRPERM) are to open access to the GPU performance counters in the NVIDIA App (System, Advanced, Developer) or the NVIDIA Control Panel. Running as administrator is NVIDIA's [other way](https://developer.nvidia.com/nvidia-development-tools-solutions-err-nvgpuctrperm-nsightcompute).
- **Windows stops a kernel that runs too long**, and [some measurements make kernels slower](https://docs.nvidia.com/nsight-compute/ReleaseNotes/topics/known-issues.html). Profile small inputs.
- Windows 10 and 11 are [supported](https://docs.nvidia.com/nsight-compute/ReleaseNotes/topics/system-requirements.html), and Ada cards like ours [since version 2022.3](https://docs.nvidia.com/nsight-compute/ReleaseNotes/index.html.md).

**Prove it with:** a written guess before each run, then a table per kernel: guess, best possible, measured, and the reason for the gap.
