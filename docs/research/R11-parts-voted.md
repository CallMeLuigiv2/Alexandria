# Parts for Tonghe: the vote (2026-12-25)

42 candidate parts taken from the source code of vLLM, SGLang, mini-sglang, nano-vllm, TensorRT-LLM, llama.cpp, ExLlamaV3, Strata, KTransformers and mistral.rs. Five fresh agents (two Opus, two Sonnet, one Haiku) voted without seeing each other's votes or the research notes, each from one point of view: kernel engineer, serving engineer, teacher, daily user, sceptic.

Votes are written core / later / no. Three or more "core" makes a part **core** (in the first complete version). Three or more "no" means **left out**. Everything else is **later**.

Learnable means: on one RTX 4070 with Qwen3-0.6B.

## Missing from the ballot
The voters named these themselves. They were not voted on as parts, but the core needs the first two. G1, G2 and G3 are worked out in `R11-first-steps.md`.

- **G1. A plain path from prompt to text**: tokenizer, chat template, unoptimised forward pass, one contiguous KV cache, sampler. All five voters named a piece of it; two named the whole path. It needs P01 and P02 for the weights. Build it before any optimised part. Learnable: yes. Reading: [nano-vllm's Qwen3 model](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/models/qwen3.py#L178).
- **G2. A streaming web API that follows OpenAI's format.** Named by three. P27, P40 and P54 all depend on it. Learnable: yes. Reading: [llama.cpp's server](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/tools/server/server-http.cpp).
- **G3. Profiling one kernel in depth**: Nsight Compute, and an estimate of the best possible speed from memory bandwidth. Three named the speed estimate, two of them Nsight Compute. P41 only shows the timeline. Learnable: yes. No engine source; it is NVIDIA's tool.
- **G4. Limits under overload**: maximum queue, request size and time, with a clear refusal. Named by one.
- **G5. A repeatable Windows CUDA build with a one-command test run and recorded speeds.** Named by one.


## Core (17)

### P01. Load one self-describing model file directly
- **From:** llama.cpp · **Vote:** 4 / 1 / 0
- **What it does:** A GGUF file carries weights, settings and tokenizer; the engine maps it into memory and reads everything from it. The alternative is Hugging Face safetensors plus separate JSON files.
- **Main objection:** GGUF parsing plus tokenizer rebuilding delays the first token; safetensors has a simpler header and an official Qwen3 release.
- **Learnable:** yes · **Needs first:** nothing
- **Source:** [llama-model-loader.cpp#L1617](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/src/llama-model-loader.cpp#L1617)

### P02. A loader that accounts for every tensor
- **From:** ExLlamaV3 · **Vote:** 5 / 0 / 0
- **What it does:** Check sizes against the file before allocating and name the file, the expected and the actual size when they differ (ExLlamaV3). Then tick off every tensor the model needs: nano-vllm does not, so a missing weight goes unnoticed.
- **Main objection:** Header checks do not catch wrong contents, such as swapped or transposed weights; only reference comparison finds those.
- **Learnable:** yes · **Needs first:** P01
- **Source:** [safetensors.py#L138](https://github.com/turboderp-org/exllamav3/blob/4a6d9e2255f475bad2dee41a3e07c7e6783f3733/exllamav3/loader/safetensors.py#L138) · [loader.py#L14](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/utils/loader.py#L14)

### P03. Compare output with a reference engine
- **From:** vLLM · **Vote:** 5 / 0 / 0
- **What it does:** At the first token where two engines differ, each one's choice must be among the other's top few. It catches real bugs and forgives rounding.
- **Main objection:** Top-few agreement can hide small numerical bugs; compare per-layer activations as well.
- **Learnable:** yes · **Needs first:** P01
- **Source:** [utils.py#L129](https://github.com/vllm-project/vllm/blob/d0c88fdc95b394a9b7da2fbacd9ed9d74c95c2c5/tests/models/utils.py#L129)

### P04. A test bench for single kernels
- **From:** llama.cpp · **Vote:** 5 / 0 / 0
- **What it does:** Run one operation on random data on the GPU and on the CPU, compare by normalised error, detect writes past the end, and time it in a second mode.
- **Main objection:** Needs a trusted CPU version of every operation, so each kernel gets written twice before any text appears.
- **Learnable:** yes · **Needs first:** nothing
- **Source:** [common.cpp#L1360](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/tests/test-backend-ops/common.cpp#L1360)

### P10. RMS norm as the first CUDA kernel
- **From:** llama.cpp · **Vote:** 5 / 0 / 0
- **What it does:** Sum of squares across a block, then scale the values. One block per row. The faster, vectorised version keeps the values in registers and reads the row once; the plain version reads it twice.
- **Main objection:** RMS norm is a tiny share of runtime, so it teaches the workflow, not meaningful optimisation.
- **Learnable:** yes · **Needs first:** P04
- **Source:** [norm.cu#L127](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/ggml/src/ggml-cuda/norm.cu#L127)

### P12. Tiled matrix multiply on tensor cores
- **From:** llama.cpp · **Vote:** 3 / 2 / 0 (close)
- **What it does:** Load tiles into shared memory, multiply with tensor cores, accumulate in registers. Quantized types share this frame: each brings its own tile loader and picks its dot routine. Start with 16-bit floats, which need no int8 work first.
- **Main objection:** Very hard for a beginner; tensor core fragment layouts could stall the project without a naive kernel first.
- **Learnable:** yes, hard · **Needs first:** P04, P10
- **Source:** [mmq.cuh#L231](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/ggml/src/ggml-cuda/mmq.cuh#L231) · [mmf.cuh](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/ggml/src/ggml-cuda/mmf.cuh)

### P20. KV memory in fixed-size blocks
- **From:** vLLM · **Vote:** 5 / 0 / 0
- **What it does:** Each request has a table of blocks instead of one long reserved area; freed blocks return to a shared pool.
- **Main objection:** Block indirection complicates the attention kernel; a contiguous cache should work first as a stepping stone.
- **Learnable:** yes · **Needs first:** P03
- **Source:** [block_pool.py#L704](https://github.com/vllm-project/vllm/blob/d0c88fdc95b394a9b7da2fbacd9ed9d74c95c2c5/vllm/v1/core/block_pool.py#L704)

### P21. One token budget per step, no phases
- **From:** vLLM · **Vote:** 5 / 0 / 0
- **What it does:** Each request owes some tokens; each step hands out a budget, running requests first. Batching, long-prompt chunking and drafting all become the same rule.
- **Main objection:** Elegant rule, but mixed prompt and decode batches need variable-length kernels, a big jump from single-request generation.
- **Learnable:** yes · **Needs first:** P20
- **Source:** [scheduler.py#L799](https://github.com/vllm-project/vllm/blob/d0c88fdc95b394a9b7da2fbacd9ed9d74c95c2c5/vllm/v1/core/sched/scheduler.py#L799)

### P24. Preempt and recompute when memory runs out
- **From:** vLLM · **Vote:** 4 / 1 / 0
- **What it does:** Admit freely; if blocks run out, drop the newest request's memory, put it back in the queue and recompute it later. The recomputed text can differ slightly, because batch sizes change rounding.
- **Main objection:** A 0.6B model on 12 GB rarely runs out, so it needs an artificially small pool to exercise it.
- **Learnable:** yes · **Needs first:** P20, P21
- **Source:** [scheduler.py#L2090](https://github.com/vllm-project/vllm/blob/d0c88fdc95b394a9b7da2fbacd9ed9d74c95c2c5/vllm/v1/core/sched/scheduler.py#L2090)

### P27. One engine thread fed by a queue, cancel on disconnect
- **From:** llama.cpp · **Vote:** 5 / 0 / 0
- **What it does:** Web threads post tasks; one thread owns the GPU. When a client leaves, a cancel goes to the front of the queue.
- **Main objection:** One slow task on the engine thread stalls every user, so tokenising and streaming must stay outside.
- **Learnable:** yes · **Needs first:** P21
- **Source:** [server-queue.cpp#L279](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/tools/server/server-queue.cpp#L279)

### P40. Load test with timed arrivals
- **From:** vLLM · **Vote:** 4 / 1 / 0
- **What it does:** Send requests at a set random rate and report time to first token, gap between tokens and how many requests per second met a target, with percentiles.
- **Main objection:** Client and server share one PC, so load generation can distort the latencies measured.
- **Learnable:** yes · **Needs first:** P21
- **Source:** [serve.py#L569](https://github.com/vllm-project/vllm/blob/d0c88fdc95b394a9b7da2fbacd9ed9d74c95c2c5/vllm/benchmarks/serve.py#L569)

### P41. Profile a chosen range of steps, with labels
- **From:** TensorRT-LLM · **Vote:** 5 / 0 / 0
- **What it does:** Label each step with its batch and token counts and record only steps 100 to 150, for example, in NVIDIA's Nsight Systems.
- **Main objection:** A timeline shows gaps, not why a kernel is slow; Nsight Compute counters are also needed.
- **Learnable:** yes · **Needs first:** nothing
- **Source:** [perf-analysis.md#L181](https://github.com/NVIDIA/TensorRT-LLM/blob/32ed9556c418ca7f4e7e8c80a16c94978b2eedeb/docs/source/developer-guide/perf-analysis.md#L181)

### P42. A small set of live numbers
- **From:** vLLM · **Vote:** 3 / 2 / 0 (close)
- **What it does:** Running, waiting, KV memory used, preemptions, tokens per step. Together they tell whether admission, memory or compute is the limit.
- **Main objection:** Numbers without an explanation of which limit they indicate become another wall of text.
- **Learnable:** yes · **Needs first:** P21
- **Source:** [loggers.py#L541](https://github.com/vllm-project/vllm/blob/d0c88fdc95b394a9b7da2fbacd9ed9d74c95c2c5/vllm/v1/metrics/loggers.py#L541)

### P50. Show the memory plan before loading
- **From:** mistral.rs, llama.cpp · **Vote:** 4 / 1 / 0
- **What it does:** Work out weights, KV and working space against free memory first, show one small table, and stop early if it does not fit. mistral.rs refuses GGUF files here, so only the idea carries over.
- **Main objection:** Windows reports free memory imprecisely, since the desktop shares the GPU, so the plan needs a margin.
- **Learnable:** yes · **Needs first:** P01
- **Source:** [tuning.rs#L482](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/tuning.rs#L482) · [fit.cpp#L280](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/common/fit.cpp#L280)

### P52. Errors shaped like the Rust compiler's
- **From:** Rust compiler; best engine example mistral.rs · **Vote:** 5 / 0 / 0
- **What it does:** One cause, one error: a code, what was asked, what is available, and how to fix it. The code and explain command come from Rust; mistral.rs shows the asked, available and fix part.
- **Main objection:** One exact fix is often unknowable, such as for CUDA faults mid-run.
- **Learnable:** yes · **Needs first:** nothing
- **Source:** [mod.rs#L1391](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/pipeline/mod.rs#L1391) · [diagnostics.html](https://rustc-dev-guide.rust-lang.org/diagnostics.html)

### P53. One progress bar, one summary, one line of stats
- **From:** ExLlamaV3 · **Vote:** 5 / 0 / 0
- **What it does:** A bar with stage, percent and time left that disappears when done; after each reply one line with speed, cached tokens and context.
- **Main objection:** A progress bar can flicker in plain terminals; keep the bar and the summary line both minimal.
- **Learnable:** yes · **Needs first:** P01
- **Source:** [chat.py#L599](https://github.com/turboderp-org/exllamav3/blob/4a6d9e2255f475bad2dee41a3e07c7e6783f3733/examples/chat.py#L599) · [progress.py#L7](https://github.com/turboderp-org/exllamav3/blob/4a6d9e2255f475bad2dee41a3e07c7e6783f3733/exllamav3/util/progress.py#L7)

### P54. Pop-out window as a local page served by the engine
- **From:** llama.cpp, mistral.rs · **Vote:** 3 / 2 / 0 (close)
- **What it does:** The engine serves one local page that shows the same stream as the terminal. In these engines you open the address in a browser yourself; opening it in its own window is our addition.
- **Main objection:** Frontend work can swallow weeks; it must stay one static page over the existing stream.
- **Learnable:** yes · **Needs first:** P27
- **Source:** [serve.rs#L203](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-cli/src/commands/serve.rs#L203)


## Later (14)

### P05. One file per model, plus a registry entry
- **From:** mini-sglang · **Vote:** 0 / 5 / 0
- **What it does:** A new model is one file built from shared layers and one line in a table of names. The engine loop does not change.
- **Main objection:** With one model, a registry is abstraction before evidence; extract it when the second model arrives.
- **Learnable:** yes · **Needs first:** P01
- **Source:** [register.py#L5](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/models/register.py#L5)

### P11. Int8 dot product: plain C++, then AVX2, then CUDA
- **From:** llama.cpp (ggml) · **Vote:** 2 / 3 / 0 (close)
- **What it does:** The Q8_0 format: 32 int8 weights and one scale per block. llama.cpp has the plain C and AVX2 versions; writing it a third time in CUDA, each version checked against the one before, is our own exercise.
- **Main objection:** Qwen3-0.6B fits unquantized, so int8 can distract before a plain float forward pass works.
- **Learnable:** yes · **Needs first:** P04
- **Source:** [quants.c#L1437](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/ggml/src/ggml-cpu/arch/x86/quants.c#L1437) · [quants.c#L494](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/ggml/src/ggml-cpu/quants.c#L494)

### P13. Attention with a running softmax
- **From:** llama.cpp · **Vote:** 2 / 3 / 0 (close)
- **What it does:** Flash-style attention: keep a running maximum and sum while streaming keys, so the full score table is never stored.
- **Main objection:** A hand-written flash attention is hard to get right; a plain attention kernel must come first.
- **Learnable:** yes, hard · **Needs first:** P04
- **Source:** [fattn-mma-f16.cuh#L1321](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/ggml/src/ggml-cuda/fattn-mma-f16.cuh#L1321)

### P14. Kernel fusion with a switch and a count
- **From:** llama.cpp · **Vote:** 0 / 5 / 0
- **What it does:** Join neighbouring operations into one kernel, keep a flag to turn it off, and test that the expected number of fusions still happens.
- **Main objection:** Fusion before profiling is premature, and each fused variant multiplies the tests needed.
- **Learnable:** yes · **Needs first:** P04, P10, P41
- **Source:** [fusion.cu#L2176](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/ggml/src/ggml-cuda/fusion.cu#L2176)

### P15. Recorded CUDA graphs with padded batch sizes
- **From:** TensorRT-LLM, SGLang · **Vote:** 0 / 5 / 0
- **What it does:** Record the decode step once for a few batch sizes and replay it; smaller batches are padded with dummy rows at the end. Cuts launch cost.
- **Main objection:** Frozen pointers and shapes make debugging painful; launch overhead must first be measured as a real cost.
- **Learnable:** yes · **Needs first:** P21
- **Source:** [cuda_graph_runner.py#L1996](https://github.com/NVIDIA/TensorRT-LLM/blob/32ed9556c418ca7f4e7e8c80a16c94978b2eedeb/tensorrt_llm/_torch/pyexecutor/cuda_graph_runner.py#L1996)

### P22. Prefix reuse by chained block hashes
- **From:** vLLM · **Vote:** 1 / 4 / 0
- **What it does:** Each full block is named by a hash of its tokens and the block before it. A new request reuses the longest run of known blocks.
- **Main objection:** Useless without shared prefixes in the workload; reference counting and eviction bugs silently corrupt replies.
- **Learnable:** yes · **Needs first:** P20
- **Source:** [kv_cache_utils.py#L746](https://github.com/vllm-project/vllm/blob/d0c88fdc95b394a9b7da2fbacd9ed9d74c95c2c5/vllm/v1/core/kv_cache_utils.py#L746)

### P26. Plan the next step while the GPU runs this one
- **From:** mini-sglang, SGLang · **Vote:** 0 / 5 / 0
- **What it does:** Launch step N+1 before reading step N's result; the new tokens stay on the GPU. Removes GPU idle gaps; the end of a reply is noticed one step late.
- **Main objection:** Overlapped steps make ordering bugs hard to see; learn the synchronous loop and measure the gap first.
- **Learnable:** yes · **Needs first:** P21
- **Source:** [scheduler.py#L83](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/scheduler.py#L83)

### P29. Force valid JSON with a token mask
- **From:** SGLang (xgrammar) · **Vote:** 0 / 5 / 0
- **What it does:** A grammar marks which tokens are allowed next; the rest are masked before sampling.
- **Main objection:** Writing a grammar engine is a separate compiler project; using a library teaches only the masking step.
- **Learnable:** yes · **Needs first:** P21
- **Source:** [xgrammar_backend.py#L177](https://github.com/sgl-project/sglang/blob/be7b084c2d4c67c6a760e46ae222b9e787ce8d10/python/sglang/srt/constrained/xgrammar_backend.py#L177)

### P30. Draft tokens by copying earlier text, then verify
- **From:** SGLang, llama.cpp · **Vote:** 0 / 5 / 0
- **What it does:** Guess the next tokens from a repeat in the text, check them in one pass, keep the matching ones. No second model needed.
- **Main objection:** It only helps repetitive text and can lower throughput when batches are already full.
- **Learnable:** yes · **Needs first:** P03, P21
- **Source:** [sampling.cpp#L698](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/common/sampling.cpp#L698) · [ngram-map.cpp](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/common/ngram-map.cpp)

### P32. Move cold KV blocks to RAM and back
- **From:** TensorRT-LLM, Dynamo · **Vote:** 0 / 4 / 1
- **What it does:** Evicted blocks are copied to host memory and copied back when the same prefix returns, instead of being recomputed.
- **Main objection:** For a 0.6B model, recomputing prefixes may beat PCIe copies; measure the break-even length first.
- **Learnable:** yes · **Needs first:** P20, P22
- **Source:** [kvcache.md#L457](https://github.com/NVIDIA/TensorRT-LLM/blob/32ed9556c418ca7f4e7e8c80a16c94978b2eedeb/docs/source/features/kvcache.md#L457)

### P33. Snapshots of recurrent state
- **From:** SGLang, llama.cpp · **Vote:** 0 / 4 / 1
- **What it does:** Models with recurrent layers cannot rewind, so the engine saves the state at chosen points, such as each turn. Qwen3-0.6B has none; Qwen4 does.
- **Main objection:** Untestable on Qwen3-0.6B; only matters if the recurrent big model is really attempted.
- **Learnable:** not with Qwen3-0.6B · **Needs first:** P22
- **Source:** [mamba.py#L77](https://github.com/sgl-project/sglang/blob/be7b084c2d4c67c6a760e46ae222b9e787ce8d10/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L77)

### P55. A doctor command
- **From:** mistral.rs · **Vote:** 1 / 4 / 0
- **What it does:** One command checks the driver, CUDA version, GPU, disk space and folders, and prints pass, warning or error with a hint.
- **Main objection:** Only one PC runs this now, so good startup errors cover most of the same problems.
- **Learnable:** yes · **Needs first:** P52
- **Source:** [doctor.rs#L182](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-cli/src/commands/doctor.rs#L182)

### P60. Keep the most used experts on the GPU
- **From:** Strata · **Vote:** 0 / 5 / 0
- **What it does:** Count which experts are used, swap the busiest into GPU memory with limits on how many per step, and save the list for next time.
- **Main objection:** Impossible to exercise with Qwen3-0.6B, and swapping policy needs a working mixture-of-experts engine first.
- **Learnable:** not with Qwen3-0.6B · **Needs first:** P61
- **Source:** [generate.cpp#L20599](https://github.com/Niko1221/Strata/blob/64056e7d70b1a39ab2a69bb5bb33896e881a7bfd/engine/src/program/generate.cpp#L20599)

### P61. CPU and GPU share one layer through mapped flags
- **From:** Strata · **Vote:** 0 / 5 / 0
- **What it does:** The GPU writes a flag, the CPU computes the missing experts while the GPU does its own, then the CPU raises a flag back.
- **Main objection:** Spinning GPU kernels can hit the Windows driver timeout and hang the display while he debugs.
- **Learnable:** as a toy: yes · **Needs first:** P11, P41
- **Source:** [verify_kernels.cu#L2819](https://github.com/Niko1221/Strata/blob/64056e7d70b1a39ab2a69bb5bb33896e881a7bfd/engine/src/kernels/cuda/verify_kernels.cu#L2819)


## Left out (11)

### P06. Compile the model into an engine file first
- **From:** TensorRT-LLM (old design) · **Vote:** 0 / 0 / 5
- **What it does:** An ahead-of-time build step turns the model into an optimised engine file before it can run. NVIDIA used this and later removed it.
- **Why not:** Demands a compiler stack, hides the kernels he wants to write, and NVIDIA itself removed it.
- **Learnable:** no: it needs a compiler stack · **Needs first:** P01
- **Source:** [tensorrt-backend-removal.md](https://github.com/NVIDIA/TensorRT-LLM/blob/32ed9556c418ca7f4e7e8c80a16c94978b2eedeb/docs/source/legacy/tensorrt-backend-removal.md)

### P16. Write kernels in Triton instead of CUDA
- **From:** ExLlamaV3, vLLM, nano-vllm · **Vote:** 0 / 0 / 5
- **What it does:** Python-like code that a compiler turns into GPU kernels: faster to write, less control. On Windows ExLlamaV3 needs a separate Triton package.
- **Why not:** He wants to learn CUDA; Triton hides the hardware and adds a Python toolchain to a C++ engine.
- **Learnable:** yes · **Needs first:** P04
- **Source:** [attention.py#L10](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/layers/attention.py#L10)

### P23. Prefix reuse by a radix tree
- **From:** SGLang · **Vote:** 0 / 0 / 5
- **What it does:** Prompts live in a tree that splits where they diverge; unused leaves are evicted first and nodes can carry extras such as state snapshots.
- **Why not:** Chained hashes give nearly the same reuse with much simpler structures and easier debugging.
- **Learnable:** yes · **Needs first:** P20
- **Source:** [radix_cache.py#L754](https://github.com/sgl-project/sglang/blob/be7b084c2d4c67c6a760e46ae222b9e787ce8d10/python/sglang/srt/mem_cache/radix_cache.py#L754)

### P25. Admit only what is sure to finish
- **From:** TensorRT-LLM · **Vote:** 0 / 0 / 5
- **What it does:** Before admitting a request, count the blocks every running request may still need. Never evicts, but leaves memory unused.
- **Why not:** Wastes memory whenever replies end early, and preemption teaches more while covering the same failure.
- **Learnable:** yes · **Needs first:** P20, P21
- **Source:** [scheduler.py#L2102](https://github.com/NVIDIA/TensorRT-LLM/blob/32ed9556c418ca7f4e7e8c80a16c94978b2eedeb/tensorrt_llm/_torch/pyexecutor/scheduler/scheduler.py#L2102)

### P28. Separate processes for web, tokenizer and engine
- **From:** vLLM, SGLang · **Vote:** 0 / 0 / 5
- **What it does:** Each part runs in its own process and they exchange messages. Avoids Python's lock; adds startup work and harder errors.
- **Why not:** C++ has no global interpreter lock, so processes add messaging and failure modes without the benefit.
- **Learnable:** yes · **Needs first:** P21
- **Source:** [tokenizer_manager.py#L1108](https://github.com/sgl-project/sglang/blob/be7b084c2d4c67c6a760e46ae222b9e787ce8d10/python/sglang/srt/managers/tokenizer_manager.py#L1108)

### P31. Draft tokens with a trained draft layer (MTP)
- **From:** Strata, SGLang · **Vote:** 0 / 1 / 4
- **What it does:** A small extra layer shipped with the model guesses the next tokens. Qwen3-0.6B has no such layer, so it needs another model.
- **Why not:** Qwen3-0.6B has no draft layer, so it cannot be learned or tested on the chosen model.
- **Learnable:** not with Qwen3-0.6B · **Needs first:** P30
- **Source:** [mtp.hpp](https://github.com/Niko1221/Strata/blob/64056e7d70b1a39ab2a69bb5bb33896e881a7bfd/engine/include/strata/core/mtp.hpp)

### P34. Separate GPUs for reading and writing
- **From:** Dynamo, TensorRT-LLM · **Vote:** 0 / 0 / 5
- **What it does:** Prompts are processed on some GPUs and replies on others, with KV memory sent between them.
- **Why not:** Needs several GPUs, so one learner on one card cannot run, profile or verify it.
- **Learnable:** no: needs several GPUs · **Needs first:** P21, P32
- **Source:** [introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models](https://developer.nvidia.com/blog/introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models/) · [disagg-serving.md](https://github.com/NVIDIA/TensorRT-LLM/blob/32ed9556c418ca7f4e7e8c80a16c94978b2eedeb/docs/source/features/disagg-serving.md)

### P35. Split one model across GPUs
- **From:** mini-sglang, nano-vllm · **Vote:** 0 / 0 / 5
- **What it does:** Tensor parallelism: each GPU holds a slice of every layer and they combine results.
- **Why not:** Needs several GPUs; simulating it on one card teaches bookkeeping but no real communication cost.
- **Learnable:** no: needs several GPUs · **Needs first:** P21
- **Source:** [impl.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/distributed/impl.py)

### P51. Change settings automatically to fit
- **From:** llama.cpp · **Vote:** 0 / 1 / 4
- **What it does:** If the model does not fit, shrink the context, then move layers to the CPU. llama.cpp logs the smaller context only at trace level.
- **Why not:** Silent changes ruin benchmarks and surprise users; the memory plan should suggest a fix instead.
- **Learnable:** yes · **Needs first:** P50
- **Source:** [fit.cpp#L280](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/common/fit.cpp#L280)

### P62. Use expert results one step late
- **From:** KTransformers · **Vote:** 0 / 0 / 5
- **What it does:** Some experts' results are added a layer later so the GPU never waits. Its own documentation warns that high settings may introduce noticeable accuracy loss.
- **Why not:** It changes model output to gain speed, undermining comparison with a reference engine.
- **Learnable:** not with Qwen3-0.6B · **Needs first:** P61
- **Source:** [README.md#L563](https://github.com/kvcache-ai/ktransformers/blob/ae67a6b0d5b55a13d557dcd6ee5a8af20e8b7876/kt-kernel/README.md#L563)

### P63. Balance experts across GPUs
- **From:** TensorRT-LLM · **Vote:** 0 / 0 / 5
- **What it does:** Count expert use, then copy or move busy experts between GPUs so none becomes the slowest.
- **Why not:** Needs several GPUs and a mixture-of-experts model, and he has neither in the first project.
- **Learnable:** no: needs several GPUs · **Needs first:** P35
- **Source:** [blog04_Scaling_Expert_Parallelism_in_TensorRT-LLM.md#L370](https://github.com/NVIDIA/TensorRT-LLM/blob/32ed9556c418ca7f4e7e8c80a16c94978b2eedeb/docs/source/blogs/tech_blog/blog04_Scaling_Expert_Parallelism_in_TensorRT-LLM.md#L370)


## Read with care
- P31 lost only because Qwen3-0.6B has no draft layer. It becomes a fair question again if the big model is started.
- P11 and P13 missed core by one vote. P12, P42 and P54 made it by one vote.
- After the vote, P02, P10, P11, P12, P24, P40, P50, P52, P54 and P62 were reworded and some source links corrected, because voters or the checker found them loose. What P12, P13 and P60 need first also changed. No vote was changed.
- Five voters is a small panel, and they are all AI models from one family. Treat a close vote as a question for Luigi.
