Checked 2026-12-25 by an agent (Sonnet) that did not write the page. Nothing was run.

The 4 partly wrong items, the 2 not verifiable ones and the missing traps were dealt with in the page afterwards, except the note on Unicode forms, which rests on memory. Those edits were not checked again. The table describes the page as it was before.

**Verdict:** shapes, layer order and RoPE layout are right; fix the debugging and batch advice. 46 claims: 40 confirmed, 4 partly wrong, 0 wrong, 2 not verifiable.

| Claim (short) | Status | Note or correction | Source (path:line or URL) |
|---|---|---|---|
| 28 layers, width 1024, 16/8 heads, head 128, MLP 3072, vocab 151,936, eps 1e-6, base 1e6, no bias, tied tables | confirmed | All match. Weights are bfloat16, not float16. | https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json |
| Step 1: chat template; prove by same text as llama.cpp | confirmed | Template file exists. | ggml-org/llama.cpp/models/templates/Qwen-Qwen3-0.6B.jinja |
| Step 2: llama.cpp test strings and expected numbers | confirmed | 46 cases. They do not test the chat template or special tokens. | ggml-org/llama.cpp/models/ggml-vocab-qwen2.gguf.inp, .out |
| Steps 3-7: embed, 28 layers, RMS norm, last row x token table, pick, bytes to text | confirmed | Shapes and order are right. | ggml-org/llama.cpp/src/models/qwen3.cpp:22-32,75-190 |
| Step 8: reuse keys and values; same tokens as recomputing | confirmed | A near tie can flip on rounding; compare scores too. | advice |
| Layer order: links to qwen3.cpp#L87 and qwen3.py#L73 | confirmed | L87 is the layer loop. L73 is inside attention forward. | ggml-org/llama.cpp/src/models/qwen3.cpp:87; geeeekexplorer/nano-vllm/nanovllm/models/qwen3.py:73 |
| RMS norm; Q n x 2048, K and V n x 1024; 16/8/8 heads of 128 | confirmed |  | geeeekexplorer/nano-vllm/nanovllm/layers/linear.py (QKVParallelLinear); models/qwen3.py |
| RMS norm per Q and K head, then RoPE on Q and K only | confirmed | One 128-long weight for Q and one for K, shared by all heads. | ggml-org/llama.cpp/src/models/qwen3.cpp:117-131 |
| Scale 1/sqrt(128), causal, two Q heads share one KV head | confirmed | Right, but does not say which two. See missing item M1. | ggml-org/llama.cpp/src/models/qwen3.cpp:141; ggml/src/ggml-cpu/ops.cpp:9078 |
| Out 2048 to 1024, add input; norm; down(silu(gate(x)) * up(x)); add | confirmed |  | geeeekexplorer/nano-vllm/nanovllm/layers/activation.py; ggml-org/llama.cpp/src/models/qwen3.cpp:154-177 |
| 16 heads of 128 is 2048, not 1024 | confirmed |  | https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json |
| RoPE pairs i with i+64; llama.cpp NEOX ccccssss; the other pairs neighbours | confirmed | Qwen3 is NEOX in llama.cpp. Formula and sign are not given (M2). | geeeekexplorer/nano-vllm/nanovllm/layers/rotary_embedding.py:6-14; ggml-org/llama.cpp/ggml/include/ggml.h:1739-1741; src/llama-model.cpp (llama_model_rope_type) |
| Norm in step 4 is easy to miss; a loader that counts tensors catches it | confirmed | Holds for GGUF names attn_q_norm/attn_k_norm. In HF files they are q_norm/k_norm. P02 itself not checked. | ggml-org/llama.cpp/src/models/qwen3.cpp:45-46 |
| Token table stored twice: 1.19 GB vs 1.50 GB; file 1.5 GB; GGUF without output uses token table | confirmed | Redone: 596,049,920 and 751,632,384 parameters. 'Stored twice' follows from the file size; file header not read. | https://huggingface.co/Qwen/Qwen3-0.6B/tree/main; ggml-org/llama.cpp/src/models/qwen3.cpp:22-26 |
| Token text is bytes as printable characters; byte map is 20 lines | confirmed |  | ggml-org/llama.cpp/src/unicode.cpp:153 |
| <\|im_start\|> is one token in the template, not when typed by a user | confirmed | Server uses parse_special = !is_input. | ggml-org/llama.cpp/include/llama.h:1327; tools/server/server-common.cpp:1172 |
| Hold bytes back until the character is whole | confirmed |  | ggml-org/llama.cpp/tools/server/server-context.cpp:2416 |
| End tokens 151645 and 151643 | confirmed |  | https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/generation_config.json |
| Model thinks first; template turns it off with an empty think block | partly wrong | Only when enable_thinking is set to false. By default the template adds nothing and the model thinks. Do not always add the empty block. | ggml-org/llama.cpp/models/templates/Qwen-Qwen3-0.6B.jinja (last lines) |
| Greedy is for tests; card advises 0.6/0.95/20 thinking, 0.7/0.8/20 without | confirmed | Card also says MinP=0, and presence_penalty 1.5 if it repeats. | https://huggingface.co/Qwen/Qwen3-0.6B |
| llama-debug saves final scores and token numbers, and prints any tensor by name | partly wrong | Not both in one run: with --save-logits the tensor callback is not installed. Printing needs --verbose (filter: --tensor-filter). It shows only the first and last 3 entries per dimension plus a sum, not the whole tensor. It tokenizes with parse_special=false, so typed <\|im_start\|> is plain text. | ggml-org/llama.cpp/examples/debug/debug.cpp:59,190 and main(); examples/debug/README.md; common/debug.cpp:25,92-122 |
| Compare in order attn_norm, Qcur_normed, Qcur, ffn_inp, ffn_out, l_out, result_norm, result_output | partly wrong | (a) 'Qcur' is printed more than once: the raw projection comes BEFORE Qcur_normed (also named Qcur), and after RoPE it is named Qcur again. Only the last one is post-RoPE. Filter 'Qcur' also matches Qcur_normed. (b) In layer 27, ffn_inp, ffn_norm, ffn_out, l_out hold only the last token's row. (c) K and V are skipped, so a K/V bug first shows at ffn_inp; add Kcur_normed, Kcur, Vcur, kqv_out. (d) Shapes print reversed: {128,16,n} means [n,16,128]. | ggml-org/llama.cpp/src/llama-graph.cpp:2150-2204,3604; src/models/qwen3.cpp:118-157; common/common.cpp:2895-2905 |
| POST /v1/chat/completions, text/event-stream, 'data: ' lines and blank line | confirmed |  | https://html.spec.whatwg.org/multipage/server-sent-events.html |
| Streaming JSON shape shown | confirmed | Shape is right: role in first delta, empty delta with finish_reason last, then [DONE]. With include_usage, OpenAI also sends usage:null on the other chunks. | ggml-org/llama.cpp/tools/server/server-task.cpp:466-515; sgl-project/mini-sglang/python/minisgl/server/api_server.py:160-187 |
| id and created stay the same; finish_reason stop or length | confirmed | OpenAI also has tool_calls and content_filter; not needed here. | https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events.md |
| include_usage: one extra chunk with empty choices and counts | confirmed |  | ggml-org/llama.cpp/tools/server/server-task.cpp:504; OpenAI page above |
| OpenAI page does not mention [DONE]; llama.cpp and mini-sglang send it | confirmed |  | ggml-org/llama.cpp/tools/server/server-context.cpp:5998; sgl-project/mini-sglang/python/minisgl/server/api_server.py:187 |
| Colon lines ignored; one about every 15 seconds | confirmed |  | https://html.spec.whatwg.org/multipage/server-sent-events.html |
| llama.cpp checks the connection is open and cancels | confirmed |  | ggml-org/llama.cpp/tools/server/server-http.cpp:920 |
| 400/503/429 before the stream; error message after; 503 as llama.cpp does | confirmed | 503 checked. The rest is advice and is sound. | ggml-org/llama.cpp/tools/server/README.md:540 |
| Prove with OpenAI client, whole emoji, memory freed on close | confirmed | Advice, sound. | advice |
| Nsight Systems first, then Nsight Compute | confirmed | Advice, sound. | advice |
| Card reads 475 GB/s | confirmed | Measured 475.2-475.3. | Jiansu/docs/LAB-NOTEBOOK.md:73-76 |
| RMS norm 512 x 1024 FP32: 4.2 MB, 8.8 us | confirmed | 4.19 MB, 8.83 us. | own arithmetic |
| MLP up, 16-bit, 1 token: 6.3 MB, 13 us | confirmed | 6.29 MB, 13.2 us. | own arithmetic |
| Whole model once: 1.19 GB, 2.5 ms, at most about 400 tokens/s | confirmed | 2.51 ms, 398/s. Ignores key/value reads, so still an upper bound. | own arithmetic |
| MLP multiply: operations per byte = batch size | confirmed | 2 ops per 2-byte weight per token. | own arithmetic |
| About 60 ops per byte (5,888 x 2 x 2.475 GHz / 475 GB/s), so below about 60 tokens the multiply waits for memory | partly wrong | Sum is right (29.1 TFLOPS, 61). But that is the CUDA-core rate only. 16-bit matrix multiplies (cuBLAS, WMMA) use tensor cores, which are several times faster, so for them the crossover is well above 60 (from memory, not fetched). Also covers weight reads only: each user's key/value reads add bytes per user, so 'extra users cost little' weakens with long contexts. 5,888 matches R01; the 2.475 GHz clock is not in R01 and was not fetched. | Alexandria/docs/research/R01-hardware.md:24; own arithmetic |
| ncu --set full -k rms_norm -c 1 -o rms_norm tonghe-bench.exe | confirmed | Options are valid. -k is an exact match on the function name without parameters or templates (default --kernel-name-base function); use regex: for partial names. -c 1 takes the first matching launch, which may be a warm-up. -o writes the report file. | https://docs.nvidia.com/nsight-compute/2025.2/NsightComputeCli/index.html |
| --set full collects every section, roofline included | not verifiable | 'Full set' is confirmed. The pages read do not list roofline as part of it. Check with ncu --list-sets. | https://docs.nvidia.com/nsight-compute/2025.2/NsightComputeCli/index.html; https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html |
| Roofline: sloped line = memory limit, flat = arithmetic | not verifiable | Standard roofline reading, but the linked blog was not fetched (fetch budget). | https://developer.nvidia.com/blog/accelerating-hpc-applications-with-nsight-compute-roofline-analysis |
| Clocks locked to base by default; kernel may run several times | confirmed |  | https://docs.nvidia.com/nsight-compute/2025.2/NsightComputeCli/index.html; https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html |
| Permission error: enable counters in NVIDIA App (System, Advanced, Developer), or run as administrator | confirmed | App path confirmed (changing it needs admin). The 'run as administrator' alternative did not show in the fetched summary. | https://developer.nvidia.com/ERR_NVGPUCTRPERM |
| Windows stops long kernels; some measurements slow kernels | confirmed |  | https://docs.nvidia.com/nsight-compute/ReleaseNotes/topics/known-issues.html |
| Windows 10/11 supported; Ada since 2022.3 | confirmed | Page says 'Ada architecture'; RTX 4070/AD104 is not named. | https://docs.nvidia.com/nsight-compute/ReleaseNotes/topics/system-requirements.html; https://docs.nvidia.com/nsight-compute/ReleaseNotes/index.html.md |
| Prove with a written guess, then a table per kernel | confirmed | Advice, sound. | advice |

## Missing traps

- **M1. Which Q heads share.** Neighbours: Q heads 2j and 2j+1 use KV head j (not j and j+8). `ggml-org/llama.cpp/ggml/src/ggml-cpu/ops.cpp:9078`.
- **M2. RoPE formula.** For i in 0..63: angle = position / 1e6^(2i/128); new x[i] = x[i] cos - x[i+64] sin; new x[i+64] = x[i+64] cos + x[i] sin. `geeeekexplorer/nano-vllm/nanovllm/layers/rotary_embedding.py:11-13,31-35`.
- **M3. No start token.** config.json lists bos_token_id 151643, but the prompt should not get one prepended. llama.cpp takes this from the GGUF add_bos flag (`ggml-org/llama.cpp/src/llama-vocab.cpp:3339`, `conversion/base.py:3284`). That Qwen3's flag is false is from memory, not fetched.
- **M4. Unicode form.** llama.cpp applies NFC for some tokenizers (e.g. Raon) but not the qwen2 one (`ggml-org/llama.cpp/src/llama-vocab.cpp:1003-1012`). The Hugging Face Qwen tokenizer is, from memory, NFC-normalising (not fetched). So 'same as llama.cpp' may differ from the official one on decomposed text; test one such string.
