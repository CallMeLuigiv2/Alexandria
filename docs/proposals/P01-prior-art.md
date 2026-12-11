Prior art for P01, gathered by a research agent (Haiku) on 2026-12-11. Checked by a second model (Sonnet) against the sources' own text: see `P01-check.md`. Where the check disagrees with this file, the check wins. In particular, this file's C1 verdict ("probably unavailable") is wrong: the current API works on the first PC (Jiansu, E15c first piece).

How to read this: "Fetched" means I opened the page and the quote is from it. "Snippet" means the claim came only from a search result summary and I did not open the source, so treat it as unverified. "Not found" means my searches did not surface it; it does not mean it does not exist. Searches were web-only; I did not open most full papers.

---

## C1. Mailbox hand-off (CUDA stream memory ops, pinned-memory polling)

**Verdict: the primitive is probably unavailable on this PC; the combined mailbox idea is not found in the literature.**

Closest work:
- NVIDIA CUDA Driver API, Stream Memory Operations (CUDA 11.0 archive): https://docs.nvidia.com/cuda/archive/11.0/cuda-driver-api/group__CUDA__MEMOP.html
  - Fetched. Quotes: "The whole set of operations is disabled by default." / "Users are required to explicitly enable them, e.g. on Linux by passing the kernel module parameter shown below:" / "modprobe nvidia NVreg_EnableStreamMemOPs=1" / "There is currently no way to enable these operations on other operating systems."
  - This covers cuStreamWaitValue32 and cuStreamWriteValue32 (they share the same enable path and the CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS query).
- Current CUDA 13.x driver API page for the same group: https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MEMOP.html
  - Fetched. No OS, Windows or WDDM statement found on that page. So the Linux-only restriction is documented in the 11.0 archive and is not repeated in the current page. I did not confirm whether it was lifted.
- NVIDIA forum, "sudo modprobe nvidia NVreg_EnableStreamMemOPs=1 doesn't work": https://forums.developer.nvidia.com/t/sudo-modprobe-nvidia-nvreg-enablestreammemops-1-doesnt-work/144375 (snippet only; a Linux user could not get the option to take effect; no resolution seen).
- NVIDIA forum, "A100 can't be used for computations": https://forums.developer.nvidia.com/t/a100-can-t-be-used-for-computations/239779 (snippet only). A moderator recommends TCC over WDDM on Windows because WDDM imposes limits such as a kernel execution time cap.

Answer to the key question: **Not found** any NVIDIA statement that stream memory operations work under WDDM. The only OS statement found says there is no way to enable them outside Linux. So on a GeForce card under WDDM, assume they are unavailable until the owner runs the query (cuDeviceGetAttribute with CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS) on this PC.

Pinned-memory polling and measured latency:
- CUDA cudaHostAlloc docs (mapped pinned memory, cudaHostAllocMapped, cudaHostGetDevicePointer): https://developer.download.nvidia.com/compute/DevZone/docs/html/C/doc/html/group__CUDART__MEMORY_g15a3871f15f8c38f5b7190946845758c.html (snippet only).
- NVIDIA forum, "massive hiccups when transferring flags back to host challenging the commonly quoted 2-10us latency": https://forums.developer.nvidia.com/t/massive-hiccups-when-transferring-flags-back-to-host-challenging-the-commonly-quoted-2-10us-latency/20503 (snippet only; platform and driver not clear, not confirmed as Windows).
- NVIDIA forum, "Using GPU<->CPU polling to reduce overhead": https://forums.developer.nvidia.com/t/using-gpu-cpu-polling-to-reduce-overhead/1870.md (snippet only, not read).
- NVIDIA forum, "Change limit of 50% for cudaHostAlloc pinned memory on Windows 10/11": https://forums.developer.nvidia.com/t/change-limit-of-50-for-cudahostalloc-pinned-memory-on-windows-10-11/228235.md (snippet only). Relevant to the RAM budget on this PC: the limit is set by Windows and is not always 50%.
- Persistent kernels with mapped-memory mailboxes in MoE inference: **not found**.
- Measured Windows GPU-to-CPU flag latency on a GeForce card: **not found**. E15c should measure it.

What it leaves open for P01: the Windows answer for wait-value (likely no), the real polling latency on this PC, and the mailbox design itself. The fallback in P01 (a short polling kernel under the 2 s TDR limit) is not covered by any source I found.

Confidence: high that the documented wait-value path is Linux-only as of the 11.0 docs; medium that it is still unavailable on WDDM today; no confidence on latency numbers.

---

## C2. Running CPU and GPU experts of the same MoE layer concurrently

**Verdict: partly done. Several systems place experts on CPU or GPU per layer or per expert. At least HybriMoE and KTransformers describe intra-layer CPU/GPU overlap or balancing. The proposal's claim that running both sides concurrently inside a layer is what it adds needs to be checked against these two papers before it is made.**

Closest work:
- **Fiddler**, arXiv 2402.07033 (ICLR 2025): https://arxiv.org/html/2402.07033v3
  - Fetched, Section 3.2. Quotes: "copy the activations from the GPU memory to CPU memory and execute the expert layer on the CPU" / "instead of copying the weights." / "the output activations are copied back to the GPU after the computation finishes."
  - Does: runs non-resident experts on CPU, copying activations, not weights. Popular experts are placed on GPU by offline profiling.
  - Does not (per fetched text): the section describes the steps in sequence and does not say whether the GPU keeps working while the CPU computes the expert. Not found in the fetched text: any concurrent overlap in one layer.
- **HybriMoE**, arXiv 2504.05897 (DAC 2025): https://arxiv.org/abs/2504.05897
  - Fetched abstract. Quote: "HybriMoE introduces (i) a dynamic intra-layer scheduling strategy to balance workloads across CPU and GPU, (ii) an impact-driven inter-layer prefetching algorithm, and (iii) a score-based caching algorithm."
  - Does: balances work across CPU and GPU inside one layer; prefetches across layers; caches by score. Built on KTransformers. Code: https://github.com/PKU-SEC-Lab/HybriMoE (named in search snippet, not opened).
  - Does not, per the abstract: I did not read the full text to see whether the balancing overlaps the two sides in time or how the outputs are merged. This is the key check.
  - Snippet: reported 1.33x prefill and 1.70x decode over the prior hybrid framework. Not verified.
- **KTransformers**, SOSP 2025 (no arXiv preprint found): https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/ (snippet only; PDF linked from that page, not opened).
  - Snippet: "an asynchronous CPU-GPU scheduler", an "Expert Deferral" overlap mechanism, and CPU utilization raised "from below 75% to nearly 100%". Not verified.
  - Follow-up, arXiv 2606.10493: https://arxiv.org/pdf/2606.10493 (snippet only). Dual-batch attention and MoE overlap across two microbatches. Different overlap (across requests), but close in spirit.
- **llama.cpp `--moe-cache-mib` / `--moe-cache-cpu-share`**: no official docs page opened. Secondary sources (not verified): a GPU cache for RAM-resident experts; a hit runs on GPU with no copy; a miss copies the expert up over PCIe and then runs it on GPU. The cache holds whole experts on the GPU. It does not run cold experts on the CPU, so it does not overlap the two sides. Blog source: https://www.developersdigest.tech/blog/llama-cpp-moe-offload-n-cpu-moe-vs-moe-cache-2026 (snippet only).
- **llama.cpp issue #20757**, "Two-tier GPU+RAM expert cache for MoE offload": https://github.com/ggml-org/llama.cpp/issues/20757
  - Fetched. Opened March 19 2026, closed as completed April 8 2026. Design centres on zero-copy hits and an SSD/mmap cold tier, not on CPU-side expert math. A later comment (July 4 2026, by JigSawPT, per the fetched page) describes a separate prototype that "splits hot and cold experts within a layer, running hot ones from VRAM and cold ones from RAM before merging". Not verified beyond the comment.
- **Adaptive Expert Assignment**, "Efficient CPU-GPU collaborative MoE inference via Adaptive Expert Assignment", arXiv 2610.23006: https://arxiv.org/pdf/2610.23006. Title and authors (Lv, Liao, Xu, Xu, Cheng) read from metadata. Body not readable by my fetch tool. Snippet says it describes Fiddler's collaborative scheme as "the GPU processes its resident experts while the CPU computes the GPU-missed experts in place". Not verified.
- **Apto**, arXiv 2611.01859 (snippet only): dynamic CPU/GPU task distribution on llama.cpp. https://arxiv.org/pdf/2611.01859
- **DALI**, arXiv 2602.03495 (snippet only): argues static whole-expert placement (HybriMoE, Fiddler) costs over 60% of time in PCIe transfers on Mixtral. https://arxiv.org/html/2602.03495v1

Hand-off mechanisms: Fiddler copies activations over PCIe in both directions per expert. HybriMoE and KTransformers use asynchronous CPU-GPU scheduling (details not read). None found uses a shared-memory mailbox with GPU stream waits, which is C1.

What it leaves open for P01: a same-layer concurrent split with a mailbox hand-off, if HybriMoE and KTransformers do not already overlap the two sides at per-layer granularity. Check their full text first.

Confidence: high that Fiddler's text is as quoted; medium for HybriMoE and KTransformers (abstract and snippets only); low for the Adaptive Expert Assignment paper and the llama.cpp cache internals.

---

## C3. Predicting experts before the router runs

**Verdict: (a) already done, with high hit rates reported; (b) closest work uses a draft model, the MTP-head version was not found; (c) partly checked.**

(a) Next-layer router applied to the current hidden state (pre-gating):
- **Pre-gated MoE**, arXiv 2308.12066: https://arxiv.org/html/2308.12066v3 (snippet only). Snippet: "the pre-gate function in the N-th MoE block selects the experts to activate for the (N+1)-th MoE block". This changes the model and needs training, so it is not free.
- **AdapMoE**, arXiv 2408.10284: https://arxiv.org/pdf/2408.10284 (snippet only). Snippet: uses the next layer's gate functions for predictive prefetching; first layer needs a separate predictive gate.
- **HOBBIT**, arXiv 2411.01433: https://arxiv.org/pdf/2411.01433 (snippet only). Snippet: next-layer top-1 prediction accuracy "averaging about 96%" on Mixtral-8x7B, around 90% for the next two or three layers. Not verified.
- **Fate**, arXiv 2502.12224 (snippet only): cross-layer prefetch accuracy 97.15% (snippet, not verified).
- **Read-ME**, arXiv 2410.19123 (snippet only): router-decoupled pre-gating for lookahead scheduling.
- **ProMoE**, arXiv 2410.22134: https://arxiv.org/abs/2410.22134 (snippet only, search summary of v3): a learned predictor with a stride mechanism, prefetch into a GPU cache, and coordination of prefetch and inference to avoid resource conflicts. Reported speedups differ between versions (v3 claims 2.20x and 2.07x vs open-source offloading). Not verified.
- Proposal's signal 1 is therefore **already done** for Mixtral-scale models. Not checked: whether Qwen-style 256-expert, 8-active routers show the same hit rates. That needs E16 on this PC.

(b) Draft model or MTP routing predicting the target's routing:
- **SP-MoE**, arXiv 2510.10302: https://arxiv.org/abs/2510.10302
  - Fetched abstract. Quotes: "combining MoE with SD inflates GPU memory and aggravates CPU-GPU bandwidth contention during multi-token verification." / "speculative expert prefetching that exploits structural correspondence between the draft and target models." / "prefetch likely experts ahead of verification." Reported: "a 1.07-3.5 times TPOT speedup".
  - Does: prefetches target experts from a draft-based prediction before verification, with a cutoff-layer policy.
  - Snippet (not verified, conflicts with the fetched abstract): says SP-MoE combines the draft's attention outputs with the target's layer gates. The fetched page did not say this.
- **Specter**, arXiv 2511.14102: https://arxiv.org/abs/2511.14102
  - Fetched. Title on the arXiv page is "Specter: Fast MoE Inference via Quantization-Enabled Multi-Step Speculative Offloading" (Wang et al.). The search result labelled it "MoE-SpeQ"; the name appears to have changed between versions. Quotes: "Its lightweight quantized draft model runs efficiently on device while preserving high-fidelity expert activation patterns." / "accurate multi-step lookahead over future expert usage." Reported: "an average 1.50x speedup (up to 1.88x)" in TPOT, single-request.
  - Does: a small quantized draft model predicts future expert use for transfers ahead of verification.
  - Not checked: draft size and architecture (not in the abstract).
- **MoE-Spec**, arXiv 2602.16052 (snippet only): budgets experts during verification of a draft tree. Relevant to C4 more than C3.
- **Mellum2 technical report**, arXiv 2605.31268 (snippet only): describes an MTP head as a single extra transformer layer used as a draft model.
- **Not found:** any paper that measures whether an MTP head's (or any draft model's) MoE router output predicts the target model's routing for the same token, using the target's own MTP layer. The nearest are SP-MoE and Specter (draft models, not MTP heads) and they do not report per-layer routing agreement that I could see in the fetched text. This supports the proposal's claim that I2 may be new, but the search was not exhaustive.

(c) Token-identity or n-gram based expert predictors:
- **SiDA-MoE**, arXiv 2310.18859: https://arxiv.org/pdf/2310.18859 (snippet only). Offline-trained hash function (an LSTM with sparse attention and distillation) predicts each token's experts; a parallel thread offloads inactive experts. Snippet claims up to 99% prediction accuracy with under 1% quality loss. Not verified. This is a learned predictor from token embeddings, not a fixed n-gram hash.
- **ExFlow**, arXiv 2401.08383: https://arxiv.org/pdf/2401.08383v2.pdf (snippet only). Defines inter-layer expert affinity as conditional probability across consecutive layers, used for GPU placement to reduce all-to-all traffic in distributed setups. Not a per-token predictor.
- arXiv 2410.17954 (snippet only): predicts expert activations across all layers for offloading; up to 95% accuracy claimed. https://arxiv.org/html/2410.17954
- **Not found:** a fixed hash or n-gram table from recent tokens mapping to early-layer experts in a 256-expert model, as in the proposal's signal 3. SiDA-MoE is the nearest in spirit.

Confidence: high on (a) existence; medium on (b) "not found" (limited search); medium on (c). Hit-rate numbers are all snippets.

---

## C4. Shared host-memory bandwidth between PCIe copies and CPU compute, and schedulers that model it

**Verdict: partly done for the contention observation; a scheduler that prices host-DRAM copies against CPU expert compute was not found in the literature searched.**

- NVIDIA forum, "Bandwidth contention of concurrent H2D & D2H memory copy": https://forums.developer.nvidia.com/t/bandwidth-contention-of-concurrent-h2d-d2h-memory-copy/250140 (snippet only). A user reports concurrent H2D and D2H copies each dropping about 30%; replies blame PCIe, the inter-processor link, or system memory bandwidth. Anecdotal.
- SiGAMMA, RTNS 2017: https://hipert.unimore.it/people/marko/papers/RTNS17.pdf (snippet only). Snippet: "on discrete GPUs, host-device contention is limited to DMA transfers over PCIe", while integrated GPUs share DRAM. This is a relevant caveat: the proposal's L1 (copies and CPU reads share about 50 GB/s) depends on the DMA reads of host DRAM, which the snippet does not contradict, but it does not measure it.
- ETFA 2017 companion (https://hipert.unimore.it/people/marko/papers/ETFA17.pdf, snippet only): CPU-core versus iGPU conflicts on shared-DRAM SoCs. Not the discrete case.
- Ripple, arXiv 2611.01067 (snippet only): shared-memory contention on a GB10 (unified memory). CPU read about 150 GB/s when GPU data fits in L2, about 85 GB/s when it spills to DRAM. Different platform.
- COSM, arXiv 2606.30553 (snippet only): mobile PIM/CPU scheduling, host-mediated transfers contend with CPU workloads on shared DRAM. Mobile, not discrete PCIe.
- Decoupled DMA, PACT 2015: https://users.ece.cmu.edu/~omutlu/pub/decoupled-dma_pact15.pdf (snippet only). IO traffic consumes a significant share of memory bandwidth. General principle, not LLM.
- **Not found:** a scheduler that prices per-expert copy-to-GPU against CPU expert compute on the shared DRAM budget. HybriMoE's intra-layer balancer (C2) may model CPU-GPU cost but I did not check whether it uses a DRAM budget.

Confidence: medium that the contention is real (forum and SiGAMMA); low on the magnitude for this PC; the L1 number of 50 GB/s and the 0.83 to 0.95 ratio in P01 are not something these sources check.

---

## C5. Serving huge n-gram / Engram-style tables from host memory or SSD

**Verdict: partly done. The Engram paper and vLLM already do host-memory storage with prefetch on a side stream. Multi-tier SSD caching with hot rows on GPU was not found in a serving system. llama.cpp's handling of per_layer_token_embd is not verified.**

- **Engram**, arXiv 2601.07372, "Conditional Memory via Scalable Lookup": https://arxiv.org/abs/2601.07372
  - Fetched abstract. Quote: "its deterministic addressing enables runtime prefetching from host memory, incurring negligible overhead."
  - The "under 3%" figure in the proposal came from a search snippet (not verified). The fetched abstract says only "negligible overhead". Check the full text before quoting 3%.
  - Snippet (not verified): the paper describes a multi-level cache hierarchy with frequent rows in GPU HBM or host DRAM and rare rows on NVMe SSD. Check section text.
  - Snippet: the paper says the indices come only from the input token sequence, unlike MoE routing, so the fetch can overlap earlier blocks. This is the proposal's lesson (address known early).
- **vLLM Engram docs**: https://docs.vllm.ai/en/latest/features/engram/
  - Fetched. Quotes: "By default vLLM stores them in pinned host memory." / lookups are served "directly from the Triton kernel through unified virtual addressing (UVA)" / tables are prefetched "on a side CUDA stream so transfers overlap with the compute of preceding layers."
  - Disk offload: "Each step reads that step's rows from the safetensors files on the host." Recently read rows are "served from the OS page cache." So vLLM's disk tier relies on the OS page cache, not a separate managed SSD cache.
  - Docs also describe a confidential-computing variant that "keeps the table in host memory and copies each step's rows to the GPU before the forward."
  - Does NOT (per fetched docs): a managed GPU hot-row cache or an SSD tier with its own eviction policy. This is close to C5's proposed "own the table" design but uses the OS page cache for the cold tier.
- **llama.cpp and Qwen4's per_layer_token_embd**: not verified. Snippet only, from a Gemma 3n (Unsloth) discussion: per_layer_token_embd about 1837 MiB; a user reports Q5_1 breaks output when offloaded to GPU; a maintainer says GPU offload of it is not needed. https://huggingface.co/unsloth/gemma-3n-E4B-it-GGUF/discussions/4 (snippet only). Whether llama.cpp memory-maps this tensor by default: **not found**.
- **Serving systems with SSD tiers for Engram-style tables**: the SemiAnalysis newsletter (https://newsletter.semianalysis.com/p/engrams-embedding-entendre-codesign, paywalled, snippet only) mentions memory-mapped SSD offload and notes that "strong gates do not identify cache-hot rows" (snippet, not verified). I could not read it.
- CXL-based Engram papers, arXiv 2603.10087 and arXiv 2611.37738 (snippets only): tiered CXL memory for Engram tables. Not SSD.
- MTrainS, arXiv 2305.01515: https://arxiv.org/pdf/2305.01515 (snippet only). DRAM and storage-class memory as software-managed caches over SSD-resident embedding tables, for DLRM training. Prior art for the multi-tier cache idea, not LLM serving.

What it leaves open for P01: a managed GPU hot-row cache plus pinned warm tier plus SSD cold tier, for an 11.5 GB table on a 32 GB RAM PC where the OS may evict pages. The proposal's L6 (the table may not stay resident) is a hypothesis; the vLLM docs say the OS page cache is the cold-tier mechanism, which is the case to measure.

Confidence: high for the vLLM docs quotes; medium for the Engram abstract; low for the Engram tier claim and the llama.cpp handling.

---

## C6. Prefill while typing, and rollback of DeltaNet state

**Verdict: keystroke-triggered prefill: not found as a published system (closest is a speech system). DeltaNet state rollback for speculative decoding: partly done, with cost trade-offs documented.**

Prefill while typing:
- **Speculative Prefill**, arXiv 2502.02789: https://arxiv.org/abs/2502.02789 (snippet only). A training-free token-importance method that shortens the prompt to cut time-to-first-token. Different idea (pruning), not incremental prefill.
- **PredGen**, arXiv 2506.15556: https://arxiv.org/abs/2506.15556 (snippet only). Closest idea: generates candidate responses from the first chunk of spoken input and updates guesses as more input arrives. Speech input, not typed text, and it speculates on outputs, not KV prefill.
- OpenAI developer forum request for prefill-only calls that keep a reusable prefill state: https://community.openai.com/t/prefill-only-requests-that-consume-input-tokens-without-decoding/1373480 (snippet only). A request, not a feature.
- **Not found:** an inference engine that prefills the KV cache incrementally from keystrokes with a rollback when the final tokenization differs.

Rollback of recurrent / linear-attention (Gated DeltaNet) state:
- Snippet, search summary: a GDN layer "keeps one fixed-size state matrix that summarizes the whole prefix. It cannot be truncated or partially rolled back the way a KV cache can." No source link for this exact sentence; treat as a paraphrase.
- **HybridSpec**, arXiv 2611.04055: https://arxiv.org/abs/2611.04055
  - Fetched abstract. Quotes: "Each GDN layer must update a recurrent state at every token and recover it at the end of the accepted prefix." / "Block-parallel GDN kernels avoid storing a state after every token and reconstruct the accepted state of every GDN layer in one launch." Reported: "1.75x-1.88x faster than autoregressive decoding" on three GDN-MoE targets (single-request, greedy).
  - Does: avoids per-token state snapshots by reconstructing the accepted state. Abstract does not use the word "rollback".
- **ReplaySSM** (Tri Dao blog, https://tridao.me/blog/2026/replayssm/, snippet only): snapshotting per draft token costs T times more memory traffic per step, where T is the speculative window; proposes caching recent inputs and reconstructing state.
- **TreeWY**, arXiv 2608.20961 and **SpecLA** (snippets only): speculative verification and a runtime separating speculative progress from durable state for linear-attention models.
- Megatron-Core fused recurrent kernel with intermediate_states (https://docs.nvidia.com/megatron-core/developer-guide/latest/apidocs/core/core.ssm.ops.gdp.fused_recurrent.html, snippet only): documents a Gated Delta Product variant, not plain GDN.
- vLLM GitHub issue (https://github.com/randomvariable/vllm/issues/16, snippet only): notes Qwen3.5/3.6 GDN hybrids need persistent buffer-style speculative-window support that is not a small patch.

What it leaves open for P01: a saved state at each word boundary for prefill rollback is the snapshot approach; HybridSpec and ReplaySSM show the cost of snapshotting per token and the reconstruction alternative. Whether saving a state only at word boundaries (not per token) is cheap enough was not found; E-measurement needed. The keystroke trigger itself is not in the literature I found.

Confidence: medium for "not found" on keystroke prefill; high that DeltaNet state cannot be truncated; medium on HybridSpec's approach (abstract only).

---

## Not searched (out of scope for this pass)
- L7 / wake-on-keystroke (P-state and PCIe gen behaviour on Windows): no search run.
- C8 large pages for expert memory on Windows and C9 HAGS: no search run.
- Full texts of HybriMoE, KTransformers, Fiddler Section 3 (intra-layer overlap): only abstracts or one section read. These are the first things to check for C2.
- ProMoE, HOBBIT, AdapMoE, Pre-gated MoE numbers: taken from snippets, not opened.

## Items in P01 the sources contradict or do not support
- P01 says "What we add: the mailbox, and running both sides concurrently inside a layer." HybriMoE's abstract describes intra-layer CPU/GPU balancing, so the "concurrently inside a layer" part is at risk. Check the full text.
- P01 C1 says wait-value "was long limited to Linux". The CUDA 11.0 docs say the operations are "disabled by default" and that "There is currently no way to enable these operations on other operating systems." That is stronger than "long limited": it says no way at all in that release.
- P01 C3 signal 2 ("No paper we read measures this"): consistent with my search. Closest are SP-MoE and Specter (draft models, not MTP heads).
- P01 C5 "under 3%": only seen in a search snippet; the fetched abstract says "negligible overhead".
- P01 C6 "The DeltaNet layers carry a running state, so the engine keeps a snapshot at each word boundary": HybridSpec and ReplaySSM show per-token snapshots are costly; word-boundary snapshots are not covered by any source I found.
