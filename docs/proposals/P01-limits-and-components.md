# P01: The limits we measured, and the components that answer them

**State: draft, 2026-12-11.** Written by the engineering lead (an AI model) from
E15a's measurements and the research notes, then updated with E15c's results
(Jiansu). Prior art: `P01-prior-art.md` (a research agent, Haiku). Claims
checked by a second model: `P01-check.md`; the E15c update: `P01-E15c-check.md`.
Nothing here is a result except where a measurement is named.

## The lesson we borrow

DeepSeek's Engram ([arXiv 2601.07372](https://arxiv.org/abs/2601.07372), January
2026) adds a huge n-gram lookup table to a model and keeps it in slow host
memory. The abstract calls the overhead "negligible"; the paper's Table 4 shows
1.9% and 2.8% lower throughput with every lookup crossing PCIe (P01-check.md).
Its multi-level cache (hot rows in faster memory) is described as a design, not
measured. The trick is not the table. It is
that **the address of every row is known before the row is needed**: it comes
from the last few tokens, not from a computation. So the fetch can start early
and hide behind work that is already running.

Our model has the same kind of table (R04: hashed 2- and 3-token n-grams, 8
heads each, 20.5B parameters, about 11.5 GB, added at layer 2). And the lesson
reaches further than the table. Four ways around a slow road:

1. **Know the address early, fetch ahead.** Turn reads that are only known at
   the last moment into reads known in advance.
2. **Make fewer trips.** When each crossing has a fixed cost, cross less often.
3. **Spend the scarce budget where it buys most.** Some limits are one shared
   budget; schedule against it.
4. **Use what only the whole stack knows.** We own the terminal, the server and
   the engine; each knows things the others can use.

## The limits

| # | Limit | Kind | Source |
|---|---|---|---|
| L1 | RAM gives about 50 GB/s, and the CPU's reads and copies to the GPU **share** it (about 51 GB/s together) | measured | E15a |
| L2 | One CPU-GPU hand-off costs 100 to 120 us on Windows (E15a, measured). In E15c's simulation, about 85 us of a comparable hand-off went with the copy-engine transport (it drops to about 35 us when a kernel moves the data), and about 28 to 35 us is the driver's wait and signalling; why the copy engines cost so much is not known. A mailbox round trip from a thread on logical processor 0 takes about 23 us instead of 4 | measured (E15a), derived from a simulation (E15c); one PC | E15a, E15c |
| L3 | 12 GB of GPU memory against a 30.9 GB model: experts of only about 19 of 40 layers fit | known | E01, R05 |
| L4 | Which experts a layer needs is known only when its router runs | known | R08, papers |
| L5 | Drafting multiplies the CPU's expert reads: the union of experts over 1, 2, 3 positions is about 8, 15.8, 23.3 per layer | derived (uniform routing) | MoESD formula, IDEAS.md |
| L6 | The n-gram table (11.5 GB) is memory-mapped from disk. With 32 GB of RAM it may not stay resident, and a missing page is a disk read | **hypothesis** | R04, memory notes |
| L7 | An idle GPU sleeps (P8, 210 MHz, PCIe gen 1). How long it takes to wake is **not** measured: E15a's 2 s warm-up was enough, a shorter one (5 kernels) was not | measured (state), unknown (time) | E15a |
| L8 | The GPU also drives the desktop: Windows may stop any GPU job that runs longer than about 2 s (TDR) and shares the GPU with the compositor | known | Windows docs |
| L9 | Under CUDA work the GPU runs its memory 2.4% slower (P2: 10,251 vs 10,501 MHz) | measured | E15a |

## The components

### C1. Mailbox hand-off: cross less often, and cheaper (answers L2)

Today each layer whose experts are in RAM does: GPU work, copy down, **wait**,
CPU work, copy up, GPU work. E15c (Jiansu, 2026-12-11) measured where the
100 us goes: about 85 us is the two 8 KiB copies on the GPU's copy engines,
queued between kernels; about 28 to 35 us is the CPU waiting on the driver.
These are derived from a simulation, and why the copy engines cost so much there
is not known. (This section first said the wait was most of it; E15c's
simulation points the other way.)

So C1 has two parts. **The transport:** the hidden state moves by a kernel
reading or writing pinned host memory, never by the copy engines. **The
mailbox** removes the CPU-side waits. All of one token's GPU work is
submitted at once. Where the GPU needs the CPU's result, it waits on a number
in pinned host memory (a CUDA stream "wait value" operation) instead of the CPU
waiting on the GPU. Where the CPU needs the GPU's hidden state, the GPU writes
it straight into pinned memory with a sequence number, and a CPU thread that is
already awake sees it change.

```mermaid
sequenceDiagram
    participant G as GPU stream (whole token submitted once)
    participant M as Pinned mailbox (host RAM)
    participant C as CPU expert threads (already awake)
    G->>M: layer L hidden state + seq = L
    C->>M: sees seq = L, reads hidden state
    C->>C: cold experts of layer L
    C->>M: expert output + done = L
    G->>M: waits until done = L (on the GPU, no driver round trip)
    G->>G: add output, run layer L+1
```

- **Checked on this PC (2026-12-11, Jiansu `bench/memops_check.cpp`, first piece
  of E15c):** the primitive works on Windows with driver 610.88. Old NVIDIA docs
  (CUDA 11.0) said these operations could not be enabled outside Linux; that was
  the first version of the API, whose support flag still reads 0 here. NVIDIA's
  CUDA 11.7 documentation already says "The V2 APIs are available by default on
  all platforms" (P01-check.md). The
  current API's flags (64-bit operations, wait-NOR) read 1, and both calls work:
  the GPU wrote into pinned host memory, and its stream held until the CPU wrote
  the flag. **Round trip (CPU writes a flag, the GPU stream sees it and writes
  back, the CPU sees that): median 4.1 us in 7 of 8 runs of the corrected test,
  about 23 us in the other** (this slower mode shows up in about one run in eight;
  in E15c a thread pinned on logical processor 0 gives the same 18 to 23 us, so
  that is probably it). GPU idle, CPU idle. This is the **signalling** part of a
  hand-off only.
- **Measured in a simulation (E15c, Jiansu `bench/e15c.cpp`, no model; 21 layers,
  the GPU reading 64 MiB and 10 CPU threads reading 12 MiB per layer; GPU and CPU
  strictly in turns):**
  - Transport: the two 8 KiB copies cost the GPU about 115 to 185 us per layer on
    the copy engines and 6 to 8 us by kernel (signal-only test). On their own
    (E15a) such copies take about 3 us each. With the copy engines no mechanism
    helps; the mailbox is even slower.
  - With zero copy, the mailbox in a CUDA graph adds about 11 us per layer above
    the GPU work with no other work (3.4 us above the GPU chain, close to the
    4 us round trip), and about 22 us with the simulated work. The driver wait
    adds 35 and 42 us.
  - The simulated token, today's way against zero copy plus the mailbox graph,
    matched by run and placement: **16 to 21% less** (for example 11.4 to 9.0 ms).
    Most of the gain is the transport; the mailbox saves a further 0.05 to
    0.53 ms, the low end within noise.
  - Not settled: in the quietest cells, more than 10% of tokens were slow (worst
    30 to 44 ms against medians of 8.9 to 10.2 ms) in 6 of 12 zero-copy cells that
    queue the whole token at once, 4 of them run 1's `all_cores` cells, back to
    back. None of 3 such quiet cells with zero copy and the driver wait; in the
    busier runs that kind had slow tokens too. Not explained, and not shown to
    belong to the mailbox itself; E15c-tails will keep every token's time. Best
    guess until then, from 3 quiet cells: zero copy plus the driver wait is the
    safer choice, and the mailbox the faster one.
- **Three rules seen on this PC (Windows, one driver):** the driver collects queued work and sends
  it to the GPU only when forced (seen here: without a stream query after queuing,
  the GPU never saw the waits), so the engine must force it after queuing a token.
  And no wait may stay pending for long: Windows resets a display GPU whose queue
  seems stuck for about 2 s (TDR, L8; known Windows behaviour, not tested here).
  Between tokens, nothing may be left waiting. And the thread that waits for the
  GPU should not run on logical processor 0: there the mailbox round trip took
  about 23 us instead of 4 with the GPU warm (18 instead of 6 from idle), in all
  three E15c runs. Measured for the round trip only; cause not known.
- **Main alternative, raced:** KTransformers (SOSP 2025) hands off with
  `cudaLaunchHostFunc` inside one CUDA graph: the GPU stream calls a CPU function
  at the hand-off point (P01-check.md, from its PDF). E15c raced a re-creation of
  that mechanism, not KTransformers itself. On this Windows PC, in every clean
  zero-copy comparison, it was slower than the plain driver wait: by 0.32 to
  1.0 ms per token inside a graph (10 matched pairs), 0.34 to 1.2 ms without one
  (11 pairs). Why is not tested. This says nothing about Linux, where
  KTransformers runs.
- **Effect (estimate from the simulation):** hand-offs per token go from 2.3 to
  3.6 ms (today's way, measured above the work) to about 0.7 to 1.0 ms with zero
  copy and the driver wait (the quietest cells), or about 0.45 to 0.65 ms with
  the mailbox (which has the open slow-token question). Added to E15a's 11 ms
  "in turns" ceiling, that is about 13.3 to 14.6 ms today, about 11.7 to 12.0 ms
  with zero copy, and about 11.4 to 11.7 ms with the mailbox. This adds a
  simulation's hand-off cost to a ceiling computed for the real model; a real
  engine also overlaps GPU and CPU work. E15b measures the real timeline.
- **Still to measure:** the slow tokens (E15c-tails, with hardware GPU scheduling
  off and on); why logical processor 0 is slow; the layer's last kernel writing
  its output straight into pinned memory (no separate copy kernel); all of it
  under the real model (E15b).
- **Lossless:** strict by design: same math, same order, the transport copies
  the same bytes and only the signalling changes. Byte-exact in the simulation
  (all 8 KiB of 277,200 hops checked), but no engine has run it yet: Tonghe must
  check it token for token.
- **Repo:** Tonghe (engine), E15c in Jiansu.

### C2. Side-by-side layers: CPU and GPU in every layer at once (answers L3, enabled by C1)

Today's placement splits by **layer**: 19 layers' experts on the GPU, 21 in RAM,
and the two processors take turns. E15a puts that ceiling at about 91 tok/s.
E15a's "side by side" ceiling for the same placement is about 178 tok/s, but
taking turns can never reach it. The ceiling for C2's own placement depends on
how unevenly the experts are used (E16 measures that), so it has no number yet.

Split by **expert** instead: in every layer, the hot experts live on the GPU and
the cold ones in RAM. Each layer, the GPU runs attention, the shared expert and
the hot experts while the CPU runs that layer's cold experts **at the same
time**; the outputs are added on the GPU.

```mermaid
flowchart LR
    H[hidden state, layer L] --> A[GPU: attention + router]
    A --> S[GPU: shared expert + hot experts]
    A -->|mailbox, 8 KiB| C[CPU: cold experts of layer L]
    S --> P((add))
    C -->|mailbox| P
    P --> N[layer L+1]
```

- **Why it needs C1:** each layer's CPU part is small (for example 3 cold experts
  = about 4.5 MiB = about 0.09 ms at 50 GB/s), so a 100 us hand-off would cost
  more than the work. With 40 crossings per token instead of 21, the hand-off
  must be cheap.
- **Prior art (P01-prior-art.md): this is partly done.** HybriMoE (arXiv
  2504.05897) describes "a dynamic intra-layer scheduling strategy to balance
  workloads across CPU and GPU", and its full text confirms that the CPU and the
  GPU compute different experts of the same layer at the same time; its hand-off
  is "fine-grained CUDA stream scheduling" (P01-check.md). KTransformers (SOSP
  2025) overlaps the two with an asynchronous scheduler and `cudaLaunchHostFunc`
  in a CUDA graph. Fiddler (arXiv 2402.07033) runs missing experts on the CPU by
  copying activations, not weights. A llama.cpp issue comment describes a static
  hot/cold split made at load time. **So the split itself is done.** What may be
  ours: making the hand-off cheap on Windows (C1: mostly the zero-copy transport,
  then the mailbox), and pricing it against the shared RAM budget (C4).
- **Lossless:** measured level (KL bound). The CPU and GPU kernels for the same
  quantized expert round differently, so which device computes an expert changes
  the result slightly.

### C3. Expert lookahead: fetch the experts before the router asks (answers L4, the Engram lesson)

Experts are not addressed by tokens, so they cannot be fetched as early as
Engram rows. But three signals arrive **before** a layer's router runs:

1. **The previous layer's hidden state through the next layer's router.** The
   router is a small matrix (F32, 80 MiB for all layers); running layer L+1's
   router on layer L's output predicts L+1's experts. **Already done** in several
   papers (AdapMoE, HOBBIT). Others train their own predictor (ProMoE) or retrain
   the gate (Pre-gated MoE).
   Their hit rates were measured on models with 8 to 64 experts; ours has 256.
2. **The draft head's own routing.** Our MTP layer is itself a mixture of
   experts, but it is **one** layer: it makes one routing choice per drafted
   token. So it cannot stand in for all 40 of the main model's layers. The open
   question is narrower: does its choice predict the main model's choice for that
   token in some layers (the last ones are the likeliest)? SP-MoE (arXiv
   2510.10302) reuses the target's gates on the draft's attention output; Specter
   (arXiv 2511.14102) uses a quantized copy of the target as the draft, with about
   0.93 to 0.96 recall. Neither mentions an MTP head (P01-check.md read both).
   Idea I2 is still a possible paper.
3. **A table from n-grams to early-layer experts,** learned from this PC's own
   routing traces. In early layers, expert choice may depend mostly on the
   token itself; if so, the address is known the moment a token is sampled,
   exactly like an Engram row. Nearest prior work: SiDA-MoE (arXiv 2310.18859),
   a learned predictor from token embeddings, not a fixed n-gram table.

A prediction is only a hint: a wrong one wastes a copy, never changes a result.
But a copy is not free (L1, next component), so a hint is acted on only when it
is likely to pay.

- **Must measure first (E16):** hit rate of each signal per layer, on traces from
  real chats.
- **Lossless:** strict, if a hint only moves weights and never changes which
  device computes an expert. If acting on a hint moves the computing to the GPU,
  the measured level (see C2).

### C4. RAM budget scheduler (answers L1)

E15a showed that RAM is one budget. A GB/s spent copying experts to the GPU took
0.83 to 0.95 GB/s from the CPU's own reads. So every copy has a price in CPU time.

The scheduler decides, per layer and per token, between "the CPU computes this
expert" and "copy it to the GPU", by pricing both against the shared budget
with this PC's constants (from Jiansu): copy an expert only when its expected
reuse on the GPU, over the next tokens, saves more RAM traffic than the copy
spends. In prefill (many tokens at once) the answer flips: copying everything
wins, because each copied expert serves hundreds of tokens.

- **Builds on:** ideas I4, I5, I7 (IDEAS.md); llama.cpp's frequency-aware cache
  (E17) as the baseline to beat. Prior art: contention between copies and CPU
  work is known in general (forum reports, work on shared-memory chips); no
  scheduler that prices expert copies against CPU expert reads was found.
- **Lossless:** measured level. Moving an expert between CPU and GPU changes which
  kernel computes it, and the two round differently.

### C5. N-gram row store: own the table instead of memory-mapping it (answers L6, the Engram case itself)

Each token reads 16 rows of 72 bytes (2 n-gram sizes x 8 heads, 128 values each,
4.5 bits per value: R04 check, an inference from the header), about 1.2 KB from
an 11.5 GB table. The addresses depend only on the last three tokens.

Instead of trusting the OS to keep the table in RAM:

- **Hot rows on the GPU.** N-grams follow a steep popularity curve; a few hundred
  MB of the most used rows may cover most lookups. Then the layer-2 addition
  needs no CPU at all for most tokens.
- **Warm rows in pinned RAM, cold rows on the SSD**, with the fetch started the
  moment a token is sampled or drafted (the address is known then), long before
  layer 2 runs.
- **Frees RAM.** The 11.5 GB no longer competes with the experts for the page cache.
- **Prior art:** vLLM already serves Engram tables from pinned host memory, read
  by the GPU directly and prefetched on a side stream; its disk tier relies on the
  OS page cache. A managed GPU tier of hot rows over this was not found.

- **Must measure first (E15b, E16):** page faults per token today; how many
  distinct rows a long chat touches, and the hit rate of a GPU cache by size.
  If the table already stays resident and costs nothing, C5 is dropped.
- **Lossless:** strict if the GPU gathers and adds the rows exactly as the CPU
  path does (to be tested bit for bit); otherwise the measured level.

### C6. Typing-aware engine: prefill while the owner types (answers L7, uses the whole stack)

Padlock's terminal knows when the owner is typing. The engine does not. Joined:

1. **Wake on the first keystroke.** Start a light GPU load so the card leaves
   P8 and the PCIe link returns to gen 4 before Enter (L7: how long waking takes
   is still to be measured).
2. **Prefill as they type.** Send the message so far, up to the last finished
   word, and prefill it while they keep typing. On Enter, only the tail is left.
   If the final text tokenizes differently near the end, roll back to a saved
   state and redo the last tokens. (The DeltaNet layers carry a running state,
   so the engine keeps a snapshot at each word boundary.)

- **Expected effect:** time to first token after Enter drops from "prefill the
  whole message" to "prefill the last word or two". This is the delay a chat
  user feels most.
- **Lossless:** measured level. Prefill in chunks of different sizes runs GPU
  kernels in different shapes, which round slightly differently, so the cache
  will not be bit-equal to one built from the full message at once. Tested by
  comparing the next-token probabilities (KL bound) and outputs.
- **Prior art:** prefill driven by keystrokes was not found (the nearest, PredGen,
  speculates on spoken input). HybridSpec (arXiv 2611.04055) avoids storing a
  DeltaNet state after every token during speculative decoding; we would save one
  only per word. Its size and cost must be measured.
- **Repo:** Padlock (terminal) + Tonghe (server API: "partial prompt" and "commit").

### Small ones

- **C7. Full memory clock (L9).** An NVIDIA driver profile setting (reported as
  "CUDA: force P2 state"; name to confirm)
  can be turned off so CUDA work runs at the full memory clock: up to 2.4% more
  GPU bandwidth. It changes a driver setting, so it is the owner's call.
- **C8. Large pages for experts in RAM.** 4 KiB pages restart the CPU's hardware
  prefetcher at every page; 2 MiB pages may lift the 50 GB/s. Needs the
  "lock pages in memory" right on Windows. Measure in Jiansu first.
- **C9. Hardware-accelerated GPU scheduling.** Off on this PC. May cut the
  hand-off cost (L2). Needs a restart: the owner's call. Test in E15c-tails.

## Order

| Step | What | Why first |
|---|---|---|
| 1 | E15c (Jiansu, no model): **done 2026-12-11** (C1 above). Next, E15c-tails: every token's time, 500+ tokens per cell, HAGS off and on | the choice between the mailbox and the driver wait in C1 (and so C2) depends on it; no model load |
| 2 | E17 (loads the model): llama.cpp's own expert cache on this PC | the baseline every component must beat |
| 3 | E15b + E16 (load the model): one token's timeline; routing traces; n-gram rows and page faults | decide C3, C4, C5 with numbers |
| 4 | Tonghe: C1, then C2 | the biggest structural gain: from "in turns" toward "side by side" |
| 5 | C4, C3, C5 as the measurements justify; C6 with the terminal app | each is a separate proposal with its own check |

Each component goes through the path in `PROGRAM.md`: research and prior art,
schema, statechart for anything with state (C1's mailbox, C6's rollback), a
measurement plan, a check by a second model, then code.
