> Written by Claude (Opus) on 2026-12-25 from notes by research agents (Sonnet) that read the engines' source code. Checked by a second model: see `R11-check.md`. The text was corrected after the check and the corrections were checked again, so the check quotes some wording that is no longer here.

# R11: What the top inference engines teach us

The question, from the owner: what can we take and learn from each top engine? Tonghe will be built by hand, by one person, to learn the work inference companies do: writing kernels, profiling them, and serving many users. It starts with a small model on one RTX 4070. The big mixture-of-experts model comes later.

The voted list of parts is in `R11-parts-voted.md`. What that list left out, the path from prompt to text, the web API and profiling one kernel, is in `R11-first-steps.md`. This page is the reasoning behind it.

## In short

1. **The serving engines share a small core.** KV memory in blocks, and one loop that decides what runs each step. nano-vllm does both, with the model and layers included, in [about 1,400 lines](https://github.com/GeeeekExplorer/nano-vllm/tree/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm) of Python.
2. **Our recommendation: copy the scheduler from vLLM, kernels and kernel tests from llama.cpp, and the profiling method from NVIDIA.** SGLang and mini-sglang show how to hide the CPU's work so the GPU waits less.
3. **Clear messages are not consistent.** We found good ones and ones that hide the cause, both inside mistral.rs for example. We did not check every engine for this. This is where we think Tonghe can stand out.
4. **Build the slow, correct version first.** All five voters said our list lacked some piece of the plain path from prompt to text (tokenizer, simple forward pass, sampler), and all five put graph recording, fusion and overlapped steps after it.

## Engine by engine

### vLLM
- **Take:** [one rule for every step](https://github.com/vllm-project/vllm/blob/d0c88fdc95b394a9b7da2fbacd9ed9d74c95c2c5/vllm/v1/core/sched/scheduler.py#L799). Each request owes some tokens and each step hands out a budget, running requests first. Batching, long prompts and drafting all fit the same rule.
- **Take:** [the block pool](https://github.com/vllm-project/vllm/blob/d0c88fdc95b394a9b7da2fbacd9ed9d74c95c2c5/vllm/v1/core/block_pool.py#L704), and later [prefix reuse by chained hashes](https://github.com/vllm-project/vllm/blob/d0c88fdc95b394a9b7da2fbacd9ed9d74c95c2c5/vllm/v1/core/kv_cache_utils.py#L746).
- **Take:** [its load test](https://github.com/vllm-project/vllm/blob/d0c88fdc95b394a9b7da2fbacd9ed9d74c95c2c5/vllm/benchmarks/serve.py#L569). One trap: with a limit on open requests, the clock for the first token starts [after the wait](https://github.com/vllm-project/vllm/blob/d0c88fdc95b394a9b7da2fbacd9ed9d74c95c2c5/vllm/benchmarks/serve.py#L1118), so an overloaded server can look fast. Start the clock at the planned arrival time.
- **Leave:** separate processes. The voters see them mostly as a way around Python's lock, which C++ does not have.

### SGLang and mini-sglang
- **Take, later:** [the overlapped loop](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/scheduler.py#L83). The next step is launched before the last result is read, and new tokens stay on the GPU. A setting turns it off, which makes it a good before-and-after experiment.
- **Take, for the big model:** [saved recurrent state](https://github.com/sgl-project/sglang/blob/be7b084c2d4c67c6a760e46ae222b9e787ce8d10/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L77). Recurrent state is overwritten as it goes, so a prompt can be reused only from a point where the state was saved.
- **Leave:** the radix tree. For our use, chained hashes do the same main job with simpler structures. SGLang keeps saved state in its tree; vLLM does it with hashed blocks, which is the version to study for the big model.

### TensorRT-LLM (NVIDIA)
- **Take:** [profiling a chosen range of steps](https://github.com/NVIDIA/TensorRT-LLM/blob/32ed9556c418ca7f4e7e8c80a16c94978b2eedeb/docs/source/developer-guide/perf-analysis.md#L181), with labels on each step.
- **Take, later:** [recorded decode steps with padded batch sizes](https://github.com/NVIDIA/TensorRT-LLM/blob/32ed9556c418ca7f4e7e8c80a16c94978b2eedeb/tensorrt_llm/_torch/pyexecutor/cuda_graph_runner.py#L1996).
- **Learn from its history:** it dropped the step that compiled a model into an engine file and [now loads models directly](https://github.com/NVIDIA/TensorRT-LLM/blob/32ed9556c418ca7f4e7e8c80a16c94978b2eedeb/docs/source/legacy/tensorrt-backend-removal.md).
- **Learn from its trap:** in its newer KV manager, the setting for admitting requests says one thing and [the engine does another](https://github.com/NVIDIA/TensorRT-LLM/blob/32ed9556c418ca7f4e7e8c80a16c94978b2eedeb/docs/source/features/kvcache.md#L158) unless it is set by hand. Tonghe should print the policy in effect.
- **Do not plan on running it on native Windows.** Support there is [deprecated since 0.18](https://github.com/NVIDIA/TensorRT-LLM/blob/32ed9556c418ca7f4e7e8c80a16c94978b2eedeb/docs/source/release-notes.md#L894). We did not look at WSL2.

### llama.cpp
- **Take:** [the kernel test bench](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/tests/test-backend-ops/common.cpp#L1360): random input, GPU against CPU, a check for writes past the end, and a timing mode.
- **Take:** its kernels as a course, from [RMS norm](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/ggml/src/ggml-cuda/norm.cu#L127) to [the tiled matrix multiply](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/ggml/src/ggml-cuda/mmq.cuh#L231), where the quantized formats share one frame. For the first version, start from [the 16-bit float one](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/ggml/src/ggml-cuda/mmf.cuh).
- **Take:** [one engine thread and a queue](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/tools/server/server-queue.cpp#L279), with a cancel when the client leaves.
- **Leave:** settings that change on their own. When memory is short it [shrinks the context and says so only at trace level](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/common/fit.cpp#L557).
- It stays the reference and the baseline, as `PROGRAM.md` says.

### ExLlamaV3
- **Take:** [file errors with the expected and actual size](https://github.com/turboderp-org/exllamav3/blob/4a6d9e2255f475bad2dee41a3e07c7e6783f3733/exllamav3/loader/safetensors.py#L138), and [one line of numbers after a reply](https://github.com/turboderp-org/exllamav3/blob/4a6d9e2255f475bad2dee41a3e07c7e6783f3733/examples/chat.py#L599).
- **Leave:** its structure. The package is about 213,000 lines.
- **Do not assume its speed on our card.** One of its decode speedups, adding up in half precision, is [switched on for one older chip family only](https://github.com/turboderp-org/exllamav3/blob/4a6d9e2255f475bad2dee41a3e07c7e6783f3733/exllamav3/exllamav3_ext/quant/exl3_gemm_inner.cuh#L16), not the RTX 40 series.

### mistral.rs and Ollama
- **Take:** [the memory table from its `tune` command](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/tuning.rs#L482) (the idea only: it refuses GGUF files) and the shape of [this error](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/pipeline/mod.rs#L1391): what was asked, what is available, what to change.
- **Leave:** an unknown GGUF model type that [ends in a crash](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/gguf/content.rs#L146), and Ollama's habit of showing only in [`ollama ps`](https://github.com/ollama/ollama/blob/74d2531df97827c4dad9e3fd1d4954eadd41d9c4/cmd/cmd.go#L1310), not in the chat, that part of the model runs on the CPU.

### Strata and KTransformers (for the big model later)
- **Take:** Strata's [cache of busy experts](https://github.com/Niko1221/Strata/blob/64056e7d70b1a39ab2a69bb5bb33896e881a7bfd/engine/src/program/generate.cpp#L20599) and its [flags between GPU and CPU](https://github.com/Niko1221/Strata/blob/64056e7d70b1a39ab2a69bb5bb33896e881a7bfd/engine/src/kernels/cuda/verify_kernels.cu#L2819).
- **Leave:** KTransformers' deferred experts. Its own page says high settings ["may introduce noticeable accuracy loss"](https://github.com/kvcache-ai/ktransformers/blob/ae67a6b0d5b55a13d557dcd6ee5a8af20e8b7876/kt-kernel/README.md#L563), and our own check of its paper found the output changes. Our rule is the same model with the same math.

## What this changes for the project

- **Strata is the rival to measure, not only llama.cpp.** Its repository holds a Windows run of Qwen4-35B-A3B on an [RTX 4070 Ti with the same Ryzen 5900X](https://github.com/Niko1221/Strata/blob/64056e7d70b1a39ab2a69bb5bb33896e881a7bfd/docs/bench-results/2026-12-06-standard-rtx-4070-ti-20261206T084831Z-8a415bcd/README.md) at 148 to 157 tokens per second with drafting on, and one on a [plain RTX 4070](https://github.com/Niko1221/Strata/blob/64056e7d70b1a39ab2a69bb5bb33896e881a7bfd/docs/bench-results/2026-12-06-community-rtx-4070-qwen4-35b-a3b-ud-q4-k-xl/README.md) (Linux, another processor) at 132.6 with drafting and 103.5 without the draft layer. Our E17 baseline, without drafting, is 74 to 78. These are not a fair comparison: both PCs have 64 GB of RAM, one has a faster card, and the weight files and prompts differ. It is a reason to run Strata on our PC, under our rules, before the big-model work starts.
- **The aim has widened.** On 2026-12-25 the owner asked to start with a small model and to learn kernels, profiling and serving many users. We suggest Qwen3-0.6B. `PROGRAM.md` still describes one person chatting with Qwen4-35B-A3B. This report assumes that stays the later goal; the owner decides, and `PROGRAM.md` should then say so. It also says that AI models write the code, while the owner now means to build Tonghe by hand.
- **Numbers change meaning.** Tokens per second for one chat is not enough once many users are served. Add time to first token, the gap between tokens, and the share of requests that met a target.

## Correction to an earlier note

- R03 and its check cite 24,576 experts from Strata's `HOW_IT_WORKS.md`. That page [describes Qwen3.8-Flash-Next](https://github.com/Niko1221/Strata/blob/64056e7d70b1a39ab2a69bb5bb33896e881a7bfd/docs/HOW_IT_WORKS.md), not our Qwen4 model, which has 10,240 (40 layers of 256).

## Read these first

| Order | File | Why |
|---|---|---|
| 1 | [nano-vllm: scheduler.py](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/scheduler.py) | The whole serving policy in 92 lines |
| 2 | [nano-vllm: block_manager.py](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/block_manager.py) | Blocks and prefix reuse in 120 lines |
| 3 | [llama.cpp: norm.cu](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/ggml/src/ggml-cuda/norm.cu#L127) | A small first kernel, with its faster versions beside it |
| 4 | [llama.cpp: test-backend-ops](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/tests/test-backend-ops/common.cpp#L1360) | How a kernel is proved right, then timed |
| 5 | [vLLM: scheduler.py](https://github.com/vllm-project/vllm/blob/d0c88fdc95b394a9b7da2fbacd9ed9d74c95c2c5/vllm/v1/core/sched/scheduler.py#L799) | The production loop. It serves running requests first; nano-vllm serves waiting ones first |

## How it was done, and its limits

- Five agents read documentation, papers and issues. Ten more read the source of eleven repositories, at the commits linked above. Nothing was run.
- Speed figures are the projects' own or single community reports. The only one we measured is E17.
- The first pass ran out of page fetches. Error texts and issue states that came only from it are left out here.
- MLX-LM, Dynamo and ik_llama.cpp were read from documentation only.
- Five agents voted on 42 parts without seeing each other's votes. All are AI models from one family. Close votes are marked in the list.

