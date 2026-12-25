# R11 fact-check

Checked 2026-12-25 by two agents (Sonnet), who did not write the report or the list, by reading the local clones at the linked commits. Nothing was run.

**What was done with it:** the 4 wrong claims and the partly wrong ones below were corrected in `R11-engine-designs.md` and `R11-parts-voted.md` afterwards. Judgements with no source are now worded as our recommendation. The tables quote the text as it was before that, and the corrected text was checked again: see section 3. File paths start with the owner and name of the repository.

## 1. The report
**Verdict:** the code links are mostly sound (all linked SHAs match the clones), but fix the wrong claims and the overstatements before relying on it. 71 claims: 41 confirmed, 13 partly wrong, 4 wrong, 13 not verifiable.


| Claim (short) | Status | Note or correction | Source |
|---|---|---|---|
| Tonghe is built by hand, by one person, to learn kernels, profiling, serving; small model on an RTX 4070 first, big MoE later | not verifiable | Matches the owner's words as recorded in work/BALLOT.md, which is not one of the project sources. PROGRAM.md says something else: the engine is 'built for one person chatting' and engineering (code) is done by Opus or Fable. The report should flag that PROGRAM.md is out of date on this. | Alexandria PROGRAM.md; BALLOT.md |
| The voted list is in R11-parts-voted.md | confirmed | File exists with 42 voted parts. | Alexandria docs/research/R11-parts-voted.md |
| Engines agree on the core: KV blocks, one loop deciding each step, a test against a trusted reference | not verifiable | No source. nano-vllm has blocks and a loop but I found no tests at all, so the 'reference test' leg is not shown for every engine. | geeeekexplorer/nano-vllm/nanovllm/ |
| nano-vllm does that core in about 1,400 lines of Python | partly wrong | Line count is right (1,450 .py lines, 1,385 without bench.py and example.py) and it has blocks and a scheduler, but no test against a reference. Say it does the blocks and loop, not the test. The link also goes only to scheduler.py (92 lines). | geeeekexplorer/nano-vllm/nanovllm/engine/scheduler.py |
| vLLM has the best scheduler to copy, llama.cpp the best kernels and kernel tests, NVIDIA the best profiling method | not verifiable | Judgement with no comparison behind it. Write it as the author's recommendation. | none |
| SGLang and mini-sglang show how to remove the last idle gaps on the GPU | partly wrong | Overstated. The code says overlap 'can effectively hide CPU latency and improve GPU utilization'. It does not claim to remove all idle time, and nothing was measured. | sgl-project/mini-sglang/python/minisgl/scheduler/scheduler.py:83-106 |
| No engine we read explains itself well | partly wrong | Unsupported universal, and the report's own examples cut against it: mistral.rs and ExLlamaV3 errors state the numbers, and TensorRT-LLM's RequestError names blocks needed and capacity. Say 'we found no engine that does it consistently', or give examples of the failure. | nvidia/tensorrt-llm/docs/source/features/kvcache.md:173-176 |
| The causes are usually known inside the engine and lost on the way to the screen; fixing this costs little | not verifiable | 'Usually' and 'costs little' have no source or estimate. The one linked example (fit.cpp) shows a hidden message, not a pattern. | none |
| All five voters named the plain path from prompt to text as missing | partly wrong | All five named a piece of it (tokenizer, chat template and/or sampler). Only voters 3 and 5 named the whole path with a forward pass (voter 4: 'basic decode loop'). Voters 1 and 2 did not name a forward pass. R11-parts-voted.md has the same overstatement ('in some form'). | votes/v1-v5.json 'missing' |
| All five put graph recording, fusion and overlapped steps after it | confirmed | P14, P15, P26 are 'later' from all five. 'Later' means after the first version; the plain path itself was not on the ballot. | votes JSON |
| vLLM: one rule for every step; each request owes tokens, a budget is handed out, running requests first; covers batching, long prompts, drafting | confirmed | Comment and code at the line support it. | vllm-project/vllm/vllm/v1/core/sched/scheduler.py:799-810 |
| vLLM has a block pool | confirmed |  | vllm-project/vllm/vllm/v1/core/block_pool.py:704 |
| vLLM reuses prefixes by chained block hashes | confirmed |  | vllm-project/vllm/vllm/v1/core/kv_cache_utils.py:746 |
| vLLM's load test (serve.py) | confirmed | Line 569 is the arrival-time generation inside it. | vllm-project/vllm/vllm/benchmarks/serve.py:569 |
| With a limit on open requests the first-token clock starts after the wait, so an overloaded server can look fast | confirmed | TTFT starts inside the semaphore. Worth adding: vLLM also reports 'Client Queue Time' and, at finite rates, 'E2EL incl. Client Queue'; TTFT alone excludes the wait. | vllm-project/vllm/vllm/benchmarks/serve.py:1117-1127,1490-1580 |
| Leave separate processes: they mainly work around Python's lock, which C++ does not have | not verifiable | No source. vLLM's architecture page gives 'separate concerns and maximize throughput' and one worker per GPU; it does not mention the GIL. The vote (P28, 5 x no) supports leaving them out, but not this reason. | vllm-project/vllm/docs/design/arch_overview.md:69 |
| mini-sglang overlapped loop: next step launched before last result is read; new tokens stay on the GPU | confirmed |  | sgl-project/mini-sglang/python/minisgl/scheduler/scheduler.py:98-106, _forward |
| A setting turns overlap off | confirmed | DISABLE_OVERLAP_SCHEDULING. | sgl-project/mini-sglang/python/minisgl/env.py:69; scheduler.py:122 |
| SGLang saves recurrent state | confirmed | Note: the linked MambaComponent is a component of SGLang's radix tree (UnifiedRadixCache), which the next bullet says to leave. vLLM also has a MambaManager under block hashing. | sgl-project/sglang/.../components/mamba.py:77 |
| Qwen4's recurrent state cannot be rewound, so a prompt is reusable only from a saved state | not verifiable | No source linked. R04 only says Qwen4 has Gated DeltaNet layers. Alexandria's own P01-prior-art.md marks 'cannot be truncated' as an unsourced paraphrase. Cite a source or label it as inference. | Alexandria docs/proposals/P01-prior-art.md:156 |
| Leave the radix tree: chained hashes do the same main job with less code | not verifiable | Voters support leaving it (P23, 5 x no). 'Less code' was not shown by any link. See also the dependency noted two rows up. | votes JSON |
| TensorRT-LLM profiles a chosen range of steps, with labels on each step | confirmed | TLLM_PROFILE_START_STOP at the line; NVTX ranges in py_executor.py. | nvidia/tensorrt-llm/docs/source/developer-guide/perf-analysis.md:181 |
| TensorRT-LLM records decode steps with padded batch sizes | confirmed |  | nvidia/tensorrt-llm/tensorrt_llm/_torch/pyexecutor/cuda_graph_runner.py:1996 |
| It dropped the compile-to-engine-file step and now loads models directly | confirmed |  | nvidia/tensorrt-llm/docs/source/legacy/tensorrt-backend-removal.md |
| The admission setting says one thing and the engine does another unless set by hand | partly wrong | True only for the V2 KV cache manager, which the report leaves out: the declared default GUARANTEED_NO_EVICT is run as MAX_UTILIZATION when unset. It is documented and deliberate. Add 'with KV cache manager V2'. | nvidia/tensorrt-llm/docs/source/features/kvcache.md:156-164 |
| Windows support is deprecated since 0.18 | confirmed | Release notes 0.18.0. | nvidia/tensorrt-llm/docs/source/release-notes.md:894 |
| TensorRT-LLM is for reading, not running | partly wrong | Too strong for what is cited. Native Windows is deprecated and installs are tested on Ubuntu; WSL2 or Linux on the same PC was not examined (0.17 notes mention WSL for RTX 50). Say 'not on native Windows'. | nvidia/tensorrt-llm/docs/source/installation/installation-guide.md:46; release-notes.md:913 |
| llama.cpp kernel test bench: random input, GPU vs CPU, check for writes past the end, timing mode | confirmed | Line 1360 is the compare step; sentinels are at 1125-1310, random input at 88, perf mode elsewhere in the file. | ggml-org/llama.cpp/tests/test-backend-ops/common.cpp |
| RMS norm (norm.cu#L889) as the start of the kernel course | partly wrong | The kernel is rms_norm_f32 at line 128. Line 889 is the host function that dispatches to it. | ggml-org/llama.cpp/ggml/src/ggml-cuda/norm.cu:128,889 |
| Tiled matrix multiply where each number format supplies only its own loader | wrong | Each format also selects its own dot-product routine (get_vec_dot), tile height, thread count and config (mmq-vec-dot.cuh, mmq-config-*.cuh). Correct: the tiling skeleton is shared; each format plugs in a loader, a dot product and its tile settings. | ggml-org/llama.cpp/ggml/src/ggml-cuda/mmq.cuh:190-209,242-246 |
| llama.cpp: one engine thread and a queue, cancel when the client leaves | confirmed | Cancel is posted to the front of the queue at lines 617-630. | ggml-org/llama.cpp/tools/server/server-queue.cpp:279,617 |
| When memory is short llama.cpp shrinks the context and says so only at trace level | confirmed | The reduction message is LOG_TRC, and applies only if the user did not set the context. The resulting n_ctx_slot is still printed at info by the server (server-context.cpp:1622), without saying it was reduced. | ggml-org/llama.cpp/common/fit.cpp:557 |
| llama.cpp stays the reference and baseline, as PROGRAM.md says | confirmed |  | Alexandria PROGRAM.md |
| ExLlamaV3 file errors give expected and actual size | confirmed | Header errors. | turboderp-org/exllamav3/exllamav3/loader/safetensors.py:136-151 |
| ExLlamaV3 prints one line of numbers after a reply | confirmed | Only with --show_tps. | turboderp-org/exllamav3/examples/chat.py:599 |
| The ExLlamaV3 package is about 213,000 lines | confirmed | 212,785 lines of .py/.cu/.cuh/.h/.cpp/.hpp under exllamav3/, including blanks and about 19,000 vendored/ROCm lines; Python alone is 116,119. | turboderp-org/exllamav3/exllamav3/ |
| Its tuned half-precision decode path is on for one older chip family only, not RTX 40; so do not assume its speed on our card | partly wrong | What is limited to sm_86 (RTX 30) is one optimisation, half-precision accumulation (comment: ~14% faster at batch 1 on a 3090). RTX 40 still runs the decode kernel with fp32 accumulation. Say 'one decode optimisation'. | turboderp-org/exllamav3/exllamav3/exllamav3_ext/quant/exl3_gemm_inner.cuh:10-20 |
| mistral.rs shows a memory table before loading | partly wrong | The linked auto_tune serves the separate `mistralrs tune` (and quant) commands, not the load path, and it refuses GGUF/GGML files (lines 485-491). The parts list notes the GGUF limit; this report drops it. | ericlbuehler/mistral.rs/mistralrs-core/src/tuning.rs:482; mistralrs-cli/src/commands/tune.rs:48,87 |
| mistral.rs error: what was asked, what is available, what to change | confirmed |  | ericlbuehler/mistral.rs/mistralrs-core/src/pipeline/mod.rs:1391 |
| An unknown GGUF model type ends in a crash in mistral.rs | confirmed | unwrap() on the architecture lookup panics (message 'Unknown GGUF architecture'). Read, not run. | ericlbuehler/mistral.rs/mistralrs-core/src/gguf/content.rs:146-151 |
| Ollama shows CPU/GPU split in `ollama ps`, not in the chat | confirmed | Holds in the clone (found no such notice in the chat code), but the report links no source. Add cmd/cmd.go. | ollama/ollama/cmd/cmd.go:1310-1342 |
| Strata has a cache of busy experts | confirmed |  | niko1221/strata/engine/src/program/generate.cpp:20599 |
| Strata uses flags between GPU and CPU | confirmed |  | niko1221/strata/engine/src/kernels/cuda/verify_kernels.cu:2819 |
| KTransformers: high deferred-expert settings 'may introduce noticeable accuracy loss' | confirmed | Quote is exact and applies to settings 5-7; 1-4 is called the recommended range. | kvcache-ai/ktransformers/kt-kernel/README.md:563 |
| Leave deferred experts because our rule is same model, same math | confirmed | Rule is in PROGRAM.md; the paper check shows deferral changes the math. | Alexandria PROGRAM.md; Tonghe docs/papers/ktransformers-check.md:14 |
| Strata's repo holds a Windows run of Qwen4-35B-A3B on an RTX 4070 Ti with a Ryzen 5900X at 148 to 157 tok/s | confirmed | Medians 157.0 / 151.6 / 148.3 (all samples 139.5-157.4). | niko1221/strata/docs/bench-results/2026-12-06-standard-rtx-4070-ti-.../README.md |
| Our E17 baseline is 74 to 78 | confirmed | 74-76 with batch 2048, 76.5-77.7 with the default batch. | Tonghe results/E17/NOTES.md |
| Not comparable: faster card, twice the RAM, another weight file, drafting on | partly wrong | True of that run, but the report misses a closer one in the same clone: 2026-12-06-community-rtx-4070-qwen4-35b-a3b-ud-q4-k-xl, on a plain RTX 4070 12 GB. Chat decode 132.6 with MTP, 103.5-104.1 without MTP (E17 77.6 without drafting). Still differs: 7800X3D, 64 GB DDR5, Ubuntu, Q4_K_XL, other prompts. This strengthens the recommendation and should be cited. | niko1221/strata/docs/bench-results/2026-12-06-community-rtx-4070-qwen4-35b-a3b-ud-q4-k-xl/README.md |
| Strata is the rival to measure, not only llama.cpp; run it on our PC before the big-model work | confirmed | Reasonable and carried by the evidence, more so with the RTX 4070 run above. | as above |
| First model is now Qwen3-0.6B, by the owner's word on 2026-12-25 | not verifiable | Recorded in work/BALLOT.md and the parts list; no project source (PROGRAM.md) says it. | BALLOT.md:6 |
| PROGRAM.md still names Qwen4-35B-A3B as the goal | confirmed | PROGRAM.md also says the engine is for one person chatting, which conflicts with the many-users direction; the report should raise that too. | Alexandria PROGRAM.md |
| Once many users are served, add time to first token, token gap, share meeting a target | confirmed | These are the metrics of P40; advice, not a measured result. | Alexandria docs/research/R11-parts-voted.md (P40) |
| R03 and its check cite 24,576 experts from HOW_IT_WORKS.md, which describes Qwen3.8-Flash-Next | confirmed | R03 quotes it when describing Strata; it is a scoping point more than an error in R03. | Tonghe docs/research/R03-engines-and-code.md; R03-check.md:40; niko1221/strata/docs/HOW_IT_WORKS.md |
| Our Qwen4 model has 10,240 experts (40 x 256) | confirmed | R05 header count; Strata also reports 10,240. The report gives no source; add R05. | Alexandria docs/research/R05-bytes-per-token.md:17 |
| The KTransformers paper note left open whether deferred experts change the output | wrong | It was already settled. ktransformers-check.md (which the note says wins) confirmed from the paper's text: deferred outputs are added one layer later, 'slight changes in model behavior', average accuracy drop at most 0.5%, decode only. R02-check.md says the same. Delete or rewrite this correction. | Tonghe docs/papers/ktransformers-check.md:14; docs/research/R02-check.md:41 |
| They do change it, by the project's own words above | partly wrong | The conclusion is right but the README line only says settings 5-7 'may introduce noticeable accuracy loss'. Cite the paper check, which is direct evidence. | Tonghe docs/papers/ktransformers-check.md:14 |
| nano-vllm scheduler.py is the whole serving policy in 92 lines | confirmed |  | geeeekexplorer/nano-vllm/nanovllm/engine/scheduler.py |
| nano-vllm block_manager.py: blocks and prefix reuse in 120 lines | confirmed |  | geeeekexplorer/nano-vllm/nanovllm/engine/block_manager.py |
| llama.cpp norm.cu is the smallest complete CUDA kernel | wrong | Not the smallest: norm.cu is 1,161 lines; arange.cu (35), fill.cu (41), scale.cu (68) are complete, simpler ops. Say 'a small first kernel' and link line 128. | ggml-org/llama.cpp/ggml/src/ggml-cuda/ |
| test-backend-ops: how a kernel is proved right, then timed | confirmed | 'Proved' means tested against CPU. | ggml-org/llama.cpp/tests/test-backend-ops/common.cpp |
| vLLM scheduler.py is 'the same loop, grown up' | partly wrong | Not the same policy: nano-vllm serves waiting prompts first and decodes only if there are none; vLLM serves running requests first. Warn the reader, since the report recommends running-first. | geeeekexplorer/nano-vllm/nanovllm/engine/scheduler.py (schedule); vllm-project/vllm/vllm/v1/core/sched/scheduler.py:799 |
| Five agents read docs, papers, issues; ten more read source | not verifiable | No record in the sources given. | none |
| Source of eleven repositories was read, at the commits linked above | partly wrong | Ten repositories are linked (all SHAs match the clones). Ollama, the eleventh, has no link or commit. | report links |
| Nothing was run | not verifiable | Cannot be checked from the sources. | none |
| Speed figures are the projects' own or single community reports. We measured none of them | wrong | The E17 figure (74 to 78 tok/s) quoted in this report is our own measurement. Say 'except E17, which we measured'. | Tonghe results/E17/NOTES.md |
| First pass ran out of page fetches; texts from it are left out | not verifiable |  | none |
| MLX-LM, Dynamo, ik_llama.cpp read from documentation only | not verifiable | No links or notes given. | none |
| Five agents voted on 42 parts | confirmed | 5 vote files, 42 votes each (17 core, 14 later, 11 left out). | votes JSON |
| They voted without seeing each other's votes | not verifiable | Stated in the parts list; not provable from the files. | R11-parts-voted.md |
| All voters are AI models from one family | confirmed | Two Opus, two Sonnet, one Haiku per the parts list. | R11-parts-voted.md |
| Close votes are marked in the list | confirmed | 3-2 core/later votes are marked; no left-out part was close. | R11-parts-voted.md |

## 2. The voted list
Verdict: the tally is sound; a few descriptions and two statements outside the parts need fixing.
36 confirmed, 6 partly wrong, 0 wrong, 0 not verifiable. Vote counts: 42/42 equal to v1-v5; groups 17/14/11 and (close) marks correct. All 42 quoted objections are word-for-word a voter's (P11 and P13 quote a voter who voted core). Sources read statically at the linked commits; web links not checked.

| Part | Status | Note or correction |
|---|---|---|
| P01 | confirmed | mmap at the linked line. |
| P02 | confirmed | Size checks with file, expected and actual confirmed; nano-vllm loader only walks the file's keys. |
| P03 | confirmed | - |
| P04 | confirmed | Sentinels, NMSE and perf mode present. |
| P05 | confirmed | - |
| P06 | confirmed | Removal doc supports it. "Learnable: no" is an effort judgement, not a hardware limit. |
| P10 | partly wrong | "Values still held in registers" and "one read of the data" are true only for the vectorised path (norm.cu ~L190-270). The plain path reads the row twice (sum loop, then scale loop, ~L280-315). v1 raised this and it was not fixed. Line 889 is the launcher; the kernel starts at L127. Say: "In the vectorised path, ... one read of the data." |
| P11 | partly wrong | The linked quants.c#L1437 is the C/AVX2 CPU dot only. llama.cpp has no CUDA Q8_0·Q8_0 dot; its CUDA matmul pairs Q8_0 weights with Q8_1 activations (32 per block, different scale layout). Say the plain (ggml-cpu/quants.c#L494, C not C++) and AVX2 versions come from llama.cpp, and the CUDA step plus the check-each-against-the-previous ladder are Tonghe's own exercise. |
| P12 | partly wrong | (a) Types do not supply "only" a tile loader: each also selects a dot kernel (vec_dot, by SRAM layout; mmq.cuh ~L185-200, L245-246) and a write-back. (b) The linked mmq.cuh is the quantized path and does not support "start with 16-bit floats"; llama.cpp's 16-bit float matmul is ggml-cuda/mmf.cuh. Say "each type supplies its tile loader and picks a dot kernel", and link mmf.cuh for the FP16 start. |
| P13 | confirmed | Needs first was changed from "P04, P20" to "P04"; the closing note does not say so. |
| P14 | confirmed | Linked line shows the fusion entry; the off switch (ggml-cuda.cu:201) and count test (tests/test-fusion.cpp) are elsewhere. |
| P15 | confirmed | - |
| P16 | confirmed | - |
| P20 | confirmed | - |
| P21 | confirmed | - |
| P22 | confirmed | - |
| P23 | confirmed | Linked radix_cache.py shows tree, split, leaf eviction. State snapshots on nodes are in the unified_cache code, not this file. |
| P24 | confirmed | The "batch sizes change rounding" sentence comes from voters, not the linked source. |
| P25 | confirmed | - |
| P26 | confirmed | - |
| P27 | confirmed | Cancel posted to the front: server-queue.cpp:630. |
| P28 | confirmed | - |
| P29 | confirmed | - |
| P30 | confirmed | - |
| P31 | confirmed | - |
| P32 | confirmed | "From: Dynamo" has no source link. |
| P33 | confirmed | - |
| P34 | partly wrong | The first source link has empty text, "[](https://developer.nvidia.com/...)", so it renders invisible. Give it a title. The Dynamo page itself not checked (no web). disagg-serving.md supports the description. |
| P35 | confirmed | impl.py shows only the reduce/gather layer; it is enough with the layer code. |
| P40 | partly wrong | vLLM does not report the "share that met a target". serve.py reports goodput = good requests / duration, in requests per second (L759-761, L860). Say "the rate of requests that met a target", or mark the share as Tonghe's own metric. |
| P41 | confirmed | Batch and token counts in labels are confirmed in py_executor.py:15207, not in the linked doc. "Needs first: nothing" assumes a step loop (G1) exists. |
| P42 | confirmed | - |
| P50 | confirmed | fit.cpp supports the estimate; the "one small table" is Tonghe's design, not shown in the linked lines. |
| P51 | confirmed | Trace claim holds: fit.cpp logs the reduction with LOG_TRC (L557, L566). v4 disputed it. |
| P52 | confirmed | mistral.rs part confirmed (asked, available, remedies). The Rust guide link not checked (no web). |
| P53 | confirmed | - |
| P54 | partly wrong | "The engines open it in a browser": the linked serve.rs only mounts /ui and logs the URL (L203-204); I found no browser launch in mistral.rs or llama.cpp. Say "the engines serve it and you open it in a browser". llama.cpp is named in "From" with no link. |
| P55 | confirmed | Disk and cache-folder checks are in mistralrs-core/src/diagnostics.rs. |
| P60 | confirmed | Needs first was changed from P12 to P61; the closing note does not say so. |
| P61 | confirmed | Linked lines are the wait and publish kernels. |
| P62 | confirmed | Accuracy warning at the linked line; "added a layer later" is shown in kt-kernel/python/experts_base.py. "Never waits" is slightly strong. Reworded after the vote, not listed in the note. |
| P63 | confirmed | - |

### Missing from the ballot
- G1: all five named it (confirmed). "Build it before everything except P04" is wrong: it needs the loader (P01, P02) to have weights, and no voter said this. Say "before any optimised part (P10, P12, P20 onward)".
- G2: named by three (v1, v2, v5): confirmed.
- G3: partly wrong. Nsight Compute was named by two (v1, v3); v4 named only the speed estimate. Three named the estimate.
- G4 (v2) and G5 (v5): one each, confirmed. G5 drops v5's "recorded speed baselines"; v4's deterministic greedy-output regression test appears nowhere.

### Closing notes
- Near-miss and made-by-one statements (P11, P13; P12, P42, P54): correct.
- Incomplete: besides P02, P24, P50, P52, P54, P62 was also reworded, and "Needs first" changed for P13 (dropped P20) and P60 (P12 to P61), not only P12. Votes unchanged: confirmed.
- P31 "only because": fair; v4 and v5 also cite the extra build, which follows from the same cause.
- Not verifiable from the files: the voters' models, roles and isolation.

## 3. Second check, of the corrected text

Checked 2026-12-25 by another agent (Sonnet), on the 39 items marked partly wrong, wrong or not verifiable above, and on new wording and links.

- 30 were fixed. No broken links and no wrong new numbers were found.
- 4 needed another edit, made afterwards: the Strata comparison now says drafting was on and one card is faster; "none of the engines explains itself well" became a narrower claim; TensorRT-LLM is now called unsuitable for native Windows only; and the report now says `PROGRAM.md` still has AI models writing the code.
- 5 describe how the research was done (who read what, that nothing was run). No source can prove them.
- These last four edits were not checked a third time.
