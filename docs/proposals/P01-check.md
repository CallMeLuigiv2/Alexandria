Check of P01 and its prior art by a second model (Sonnet), which wrote neither.

Date: 2026-12-11. I read the full text or the raw page for the sources below, not search summaries. Where I could not, I say so.

## Verdict

P01 is mostly honest and well hedged. It has one arithmetic error that matters (the C1 effect), one wrong paper label (ProMoE), one "measured" label that is not measured (L7), and two "lossless" claims that are too strong. The prior-art file has one wrong verdict (the stream-memory-operations answer) and misses the most relevant competitor to C1 (KTransformers).

Tags: WRONG, OVERCLAIM, BUG, UNVERIFIABLE, PRIVACY, NIT. For source claims: CONFIRMED, WRONG, UNVERIFIABLE.

## A. Prior art, checked against the source text

### A1. HybriMoE, arXiv 2504.05897 (full HTML read)

Question: does it run CPU and GPU experts of the same layer at the same time, and how does it hand off?

**Answer: yes for the first, and the hand-off is only sketched.**

- The scheduler splits one layer's active experts into a GPU queue and a CPU queue: "HybriMoE divides all activated experts into a GPU queue and a CPU queue." The GPU takes experts already cached on the card. The CPU takes uncached experts. A simulation fills "the CPU computation, GPU computation, and data transferring timelines" to pick a plan.
- Its example: "the CPU computes the cached expert E while the GPU processes the uncached expert C". So both sides work on the same layer at once.
- Implementation: "we incorporate parallel execution across CPU, GPU, and PCIe transfers, utilizing fine-grained CUDA stream scheduling." It is built on KTransformers. It does not describe a shared-memory mailbox or a GPU-side wait on host memory.
- Test platform: RTX A6000, a Xeon with 10 cores, models Mixtral-8x7B, DeepSeek-V2-Lite, Qwen2-57B-A14B (8 to 64 routed experts, top-2 to top-8). Nothing near 256 experts.

Effect on P01 C2: "partly done" is right and a little weak. The same-layer concurrent split is published. The text shows it, so "what may be ours" is only the mailbox on Windows and the RAM pricing.

P01-prior-art.md wrote that the abstract alone left this open. It is now closed.

### A2. KTransformers, SOSP 2025 (PDF read)

- CONFIRMED: "an asynchronous CPU-GPU task scheduling mechanism", and "Expert Deferral ... increasing CPU utilization from typically below 75% to almost 100%."
- **Not in P01 or the prior-art file, and important for C1:** "A naive design must synchronize twice per MoE layer, once when the GPU sends activations to the CPU (submit) and again when the CPU returns its results (sync)... KTransformers encapsulates both submit and sync in cudaLaunchHostFunc, which lets CUDA invoke the callbacks inside the current stream. The entire decode path for one token now fits in a single CUDA Graph." They report up to 1.23x decode from this. This is the same problem C1 solves, with a different tool. P01 should compare the mailbox to this, and E15c should test `cudaLaunchHostFunc` inside a graph on Windows.
- Expert Deferral changes the math: deferred experts are applied in the next layer, with "an average model accuracy drop of no more than 0.5%". That is not lossless. P01 does not propose it, so no error, but the comparison should say so.

### A3. Engram, arXiv 2601.07372 (full HTML read)

- CONFIRMED, exact abstract quote: "its deterministic addressing enables runtime prefetching from host memory, incurring negligible overhead."
- The "under 3 percent" figure in the prior-art file came from a snippet. The full text gives a table (Section 6.4, H800, dense 4B and 8B backbones, a 100B table in host memory): 9,031.62 to 8,858.28 tok/s (1.9 percent lower) and 6,315.52 to 6,140.02 tok/s (2.8 percent lower). So "under 3 percent" turns out true, but P01 does not use it. P01 uses only "negligible", which is safe.
- Limits that P01 should keep in mind: dense backbones, not MoE; the table feeds layer 2 and the prefetch hides behind one block of compute; it is the paper's own system, not a shipped one.
- Multi-level cache: **yes, described, but only as design, not as a result.** Section 2.5: "This statistical property motivates a Multi-Level Cache Hierarchy: frequently accessed embeddings can be cached in faster storage tiers (e.g., GPU HBM or Host DRAM), while the long tail of rare patterns resides in slower, high-capacity media (e.g., NVMe SSD)." Section 6.4 says the test "forces all retrievals to traverse the PCIe bus from host memory". So the tiers were not built or measured. P01 C5 says "A managed GPU tier of hot rows over this was not found." That is fair for shipped systems, but C5 should say the Engram paper proposes exactly this tiering (OVERCLAIM of novelty by omission).

### A4. SP-MoE, arXiv 2510.10302 and Specter, arXiv 2511.14102 (full HTML read)

Question: does either measure whether a model's own MTP head, or a draft, routes like the target, per layer?

**Answer: neither measures an MTP head. P01's sentence is CONFIRMED.** The string "MTP" does not occur in either text. SP-MoE even says "structurally different drafters, such as EAGLE-style models, require adapting the predictor."

Details that the prior-art file got partly wrong or missed:
- SP-MoE (the text calls its system SpecMoE) does not use the draft's own router. "The attention output is fed into our predictor, which directly reuses the gating network of the target layer." The prior-art file called this snippet "in conflict" with the abstract. The full text agrees with the snippet. So the snippet was right.
- Specter does measure how well a draft predicts the target's routing, with a different draft: "a quantized version of the target MoE itself (e.g., INT4) serves as an ideal draft predictor." Its Table 6 reports set recall of about 0.93 to 0.96 averaged over layers. That is the nearest published number to P01's idea I2. It is a quantized copy of the target, not an MTP head, and it is averaged, not per layer.
- P01 text "predict experts from a separate draft model" is CONFIRMED for both.

A logic gap in P01 C3 signal 2 (OVERCLAIM): the Qwen4 MTP block is a single layer (`blk.40`) that has its own 256-expert router and shared expert. It makes one routing choice per drafted token. It cannot "predict the main model's routing" for all 40 layers. At best it correlates with some layers. "Hit rate of each signal per layer" (E16) is the right test, but the idea should say the expected win is partial.

### A5. CUDA stream memory operations

- CONFIRMED, raw 11.0 page: "The whole set of operations is disabled by default... There is currently no way to enable these operations on other operating systems."
- **The prior-art file's verdict ("probably unavailable on this PC") is WRONG.** The 11.7 documentation splits the API in two: "V1: The V1 API is disabled by default... There is currently no way to enable these operations on other operating systems." and "V2: The V2 APIs are available by default on all platforms." So the Linux-only text was about V1 only, and V2 has been on all platforms since 11.7. The probe's result (V1 flag 0, V2 flags 1, calls work) fits this. The prior-art agent opened 11.0 and the current page only and did not look between them.
- P01's own wording ("that was the first version of the API, whose support flag still reads 0 here") is CONFIRMED.
- The current CUDA 13 and 12.0 pages say nothing about Windows or WDDM. NVIDIA gives no written promise for WDDM. The evidence for Windows is the measurement only. P01 should say that.

### A6. vLLM Engram page (raw page read)

- CONFIRMED: "By default vLLM stores them in pinned host memory and serves lookups directly from the Triton kernel through unified virtual addressing (UVA), prefetching on a side CUDA stream so transfers overlap with the compute of preceding layers."
- CONFIRMED: disk tier. "Rows that were read recently are served from the OS page cache... A row that is not in the page cache is read from disk." Also: "The read needs the step's token ids, so it waits for the previous step on the GPU." So the disk tier is not prefetched ahead like the host tier. P01 does not claim it is. It could add this.
- NEW and relevant: the page lists Qwen4 MoE architectures as supported (`ple_layer_ids`), so vLLM already handles this model family's n-gram table on CUDA. C5's "own the table" is a Windows, 12 GB, 32 GB RAM answer, not a first.

### A7. Other prior-art items

- Fiddler 2402.07033, CONFIRMED: "copy the activations from the GPU memory to CPU memory and execute the expert layer on the CPU... the output activations are copied back to the GPU after the computation finishes." It adds: "A similar method is used by llama.cpp."
- llama.cpp issue #20757: the page exists and is closed. A July 4, 2026 comment describes "a static, load-time hot/cold split" built on `--n-cpu-moe`, measured on other hardware. The exact words quoted in the prior-art file ("running hot ones from VRAM and cold ones from RAM before merging") do not appear in the text I got. The idea does. The page also shows an expert-cache change merged on May 14, 2026. UNVERIFIABLE as a quote, CONFIRMED in substance.
- ProMoE 2410.22134 (abstract read): "utilizes intermediate results to predict subsequent expert usage" and "proactively fetching experts". It is a learned predictor, not "run the next layer's router on this layer's output." See B3.
- AdapMoE, HOBBIT, Pre-gated MoE, SiDA-MoE, PredGen, HybridSpec: abstract pages exist and match their titles. The specific claims in the prior-art file (hit rates, how each predicts) came from snippets and the abstracts I read do not settle them. UNVERIFIABLE.
- ReplaySSM, Mellum2, TreeWY, SpecLA, Ripple, COSM, CXL Engram papers, the forum posts: not opened by me. UNVERIFIABLE.
- DeltaNet state "cannot be truncated": the prior-art file marks it as an unsourced paraphrase. Fine. HybridSpec's abstract says it avoids storing a state after every token. It does not say snapshots are "costly". P01 C6's "known to be costly per token (HybridSpec, ReplaySSM)" is a stretch for HybridSpec (OVERCLAIM, mild).

### A8. Prior-art file process

The file is honest about snippets. Two wrong verdicts survive in it: A5 above, and the "Items the sources contradict" list item that calls the "concurrently inside a layer" part "at risk" when A1 shows it is not at risk, it is already published. The title says HybriMoE was "built on KTransformers" correctly.

## B. P01's own reasoning and arithmetic

### B1. The limits table: are "measured" items in E15a?

- L1 (50 GB/s, 51 shared, 0.83 to 0.95): CONFIRMED in E15a (50.5 to 51.4 GB/s together, 0.83 to 0.95 stated).
- L2 (100 to 120 us, 25 us small copy): CONFIRMED (121, 100, 118 us; "about 25 us"). Three runs, CPU otherwise idle, spin mode. The notebook itself warns a real engine may see more.
- L7 (**"measured": WRONG label**). E15a measured P8, 210 MHz and PCIe gen 1 at idle. It did not measure how long the card takes to leave P8. The 2 s is the warm-up length the authors chose after a first version measured 229 GB/s while "still waking up". The notebook lists "waking from idle" under experiments not yet run. So "needs about 2 s" is an upper-looking guess and C6 builds on it. Tag: WRONG (the label), the number is UNVERIFIABLE.
- L9 (10,251 vs 10,501 MHz, 2.4 percent): CONFIRMED. 10,251 / 10,501 is 0.976. But it is a clock reading. E15a measured 475 GB/s against the card, not the 2.4 percent in bandwidth. Fine as stated ("runs its memory 2.4 percent slower").
- L3, L4, L8: "known". L3 is from the notebook and R05 (19 of 40 layers). L8 is general Windows behavior. NIT: cite the Windows page.
- L5 (8, 15.8, 23.3): I recomputed 256 x (1 - (1 - 8/256)^k): 8.0, 15.75, 23.26. CONFIRMED, labeled "uniform routing". The "MoESD formula, IDEAS.md" source I could not check. Real routing is skewed, so the union is smaller. Labeled "derived", good.
- L6 is marked "hypothesis". Good.

### B2. C1 expected effect: WRONG endpoint

P01: "21 crossings save about 2 ms per token: from about 11 ms to about 9 ms."

- The saving is right. 21 x (about 100 us minus 5 to 10 us) is about 1.9 to 2.0 ms.
- **The endpoint is wrong.** The 11.0 ms in E15a is a bandwidth ceiling for "in turns". The notebook says hand-offs "come on top": "roughly 1 to 2.5 ms per token". So today's engine would be about 12 to 13.5 ms by this model. With the mailbox it would be about 11.2 ms. The mailbox gets you back to roughly the ceiling. It cannot go below it. "From 11 to 9" counts the hand-off saving against a number that never included the hand-off cost. The right text: "from about 13 ms to about 11 ms".
- Also, the 5 to 10 us per crossing is an estimate built on a flag-only 4.1 us. See the check of the probe. The hidden state, the kernel and the CPU thread wake are not in that figure.
- The wait in the diagram is a GPU-side stream wait, and the CPU side (see "Prior art" A2) can also be done with a host function in a graph. The comparison to that is missing.

### B3. C3 wrongly lists ProMoE (WRONG)

P01 says that running layer L+1's router on layer L's output is "already done in several papers (AdapMoE, HOBBIT, ProMoE; Pre-gated MoE retrains the gate instead)". ProMoE is a learned predictor, per its abstract and per the prior-art file's own description. It does not use the next layer's router. Move it out of this list, or say what it does. Also "measured on models with 8 to 64 experts" is plausible (HybriMoE's table lists 8 and 64) but I did not verify it for the named papers (UNVERIFIABLE).

### B4. C2 numbers

- "3 cold experts = about 4.5 MiB = about 0.09 ms at 50 GB/s": CONFIRMED. R05's 481 MiB over 40 layers x 8 experts is 1.5 MiB per expert. 3 x 1.5 = 4.5 MiB = 4.72 MB. At 50 GB/s that is 0.094 ms. Per-expert size varies (1.42 MiB or 1.63 MiB depending on layer), so "about".
- "A 100 us hand-off would cost more than the work": 100 vs 94 us, true but barely. OK.
- The 178 tok/s ceiling (E15a "fully side by side", 5.6 ms) is for the layer-split placement with GPU and CPU working at the same time. C2 uses a different placement (hot experts in every layer). The ceiling for C2 depends on how skewed expert use is, which nobody has measured (E16). OVERCLAIM: "The side by side ceiling is about 178 tok/s, but taking turns can never reach it" is true for E15a's own placement. For C2's placement the ceiling is unknown. Also C2 still has a per-layer dependency (the CPU result must come back before the add), so within a layer it is max of the two sides plus the hand-off, which E15a's table does not include.
- "40 crossings per token instead of 21": fine (the MTP layer aside).

### B5. C5 arithmetic

- 16 rows x 72 bytes: CONFIRMED. 128 values at 4.5 bits is 576 bits, 72 bytes. IQ4_NL stores 32 values in 18 bytes, which is 4.5 bits, so 4 blocks = 72 B. 16 x 72 = 1,152 B, "about 1.2 KB". The 16 comes from "2 sizes x 8 heads", and the header has 16 head entries (`head_vocab_sizes`). It is an inference, and P01 says so ("an inference from the header"). Good.
- 11.5 GB: 160,003,584 rows x 72 B = 11.52 GB. Consistent with R04-check.
- The table is hashed, so rows collide. "Hot rows may cover most lookups" rests on a general Zipf argument (Engram paper) and on nothing measured for this model. P01 says "may" and lists E15b and E16. Good.

### B6. C4 and C6, "Lossless"

- C1 "Lossless: yes". Justified. Same math, only signalling.
- C2 hedged ("strict level only if..."). Justified, and honest.
- C3 "yes (hints only)". Justified. A wrong hint costs time, not output.
- **C4 "Lossless: yes (placement only)": OVERCLAIM.** Moving an expert between CPU and GPU changes which kernel computes it. CPU and GPU kernels for the same quantized expert round differently (different accumulation order, different activation quantization in the dot product). So placement changes the bits. The measured level (KL bound) applies, as in C2. Say so.
- C5 "yes (same rows, same math)": mostly fine. A GPU gather and add may round differently than the CPU path. NIT.
- **C6 "Lossless: yes, if rollback is exact... the final cache must equal one built from the full message at once":** OVERCLAIM. Prefill in chunks of a different shape gives slightly different floating-point values on GPU kernels, so a bit-equal cache is not a realistic test. Use a tolerance or a KL bound, or restrict the claim to token ids and word boundaries.
- C7 to C9 do not claim lossless. C7 (force-P2 setting) is a real NVIDIA profile option name, as far as I know, but I did not source it. UNVERIFIABLE. C8's "4 KiB pages restart the hardware prefetcher at every page" is the usual explanation and is stated as a hope ("may lift"). With RAM at 3600 MT/s (57.6 GB/s on paper) against 50 measured, there is headroom. OK.

### B7. Other P01 statements

- "Four ways around a slow road" and the lesson from Engram: CONFIRMED against the paper ("indices for the next Engram lookup are fixed once the token sequence is known").
- "Two Windows rules found on the way": see the probe check. The 2 s reset was not tested. OVERCLAIM ("found"). The "force it with a stream query" rule is supported by one observed timeout.
- "Old NVIDIA docs (CUDA 11.0)...": CONFIRMED.
- "4.1 us ... against 100 to 120 us": the two are not the same work. See the probe check (OVERCLAIM).
- Order table: step 1 says "wait-value support on Windows" is still to be established, but the same document says it was checked. NIT: update.
- Status line says "Claims checked by a second model: `P01-check.md`". True once this file exists.

## C. The probe

Full findings are in the notebook review file of the other repository (`docs/reviews/E15c-memops-check.md` in Jiansu). Short list:

- BUG: the "held" test passes even if the wait is a no-op, because the stream query runs after the flag read and is what flushes the queue. The round-trip test does prove the wait holds.
- BUG: `cuStreamSynchronize` has no timeout, so "every wait is bounded" is false.
- BUG: the "release" write of 0xFFFFFFFF cannot release EQ waits.
- OVERCLAIM: median and minimum only. My 5 runs had maxima of 29 to 316 us. The first trial of each batch is polluted by submission delay.
- My 5 runs: median 4.10 us every time. I did not see the 23 us mode.

## D. Privacy

- PRIVACY: P01 names two other programs that live on the same PC: "Padlock's terminal" (C6) and the "Tonghe" engine repo (C1, C6, order table). The instruction is that such names must not appear. If these are public repositories the owner wants named, that is the owner's call. Otherwise replace with "the terminal app" and "the engine".
- PRIVACY: P01 names the sibling research notes by internal ID (R04, R05, E01, E15a to E17, IDEAS.md, PROGRAM.md). These are repository files, not private, but readers will not have all of them. NIT.
- No personal names, user folder paths or drive paths appear in P01, the prior-art file, the probe source or the notebook entry. I searched for them.
- The prior-art file says "the owner" for the PC's user. No name. Fine.
- Hardware and software versions (RTX 4070, driver 610.88, Windows build 26300) are specific. They help reproduction. NIT only.

## What to fix before publishing

1. B2: change "from about 11 ms to about 9 ms" to a before and after that includes the hand-off cost.
2. B3: remove ProMoE from the "next layer's router" list.
3. B1: change L7 from "measured" to "observed idle state; time to wake not measured".
4. A5 and prior-art file: correct the stream-memory-operations verdict. V2 is on all platforms from CUDA 11.7.
5. A2: add KTransformers' `cudaLaunchHostFunc` plus CUDA graph as the main competitor to C1, and plan to test it in E15c.
6. A1: say the same-layer concurrent split is published (HybriMoE), and delete "read the full text first".
7. A3: say Engram proposes the multi-level cache but does not measure it.
8. B6: soften "Lossless" for C4 and C6.
9. C and the probe file: fix the three code faults and report the tail before quoting 4.1 us as a design number.
10. D: decide whether the two program names stay.
