# P01: The limits we measured, and the components that answer them

**State: draft, 2026-12-11.** Written by the engineering lead (an AI model) from
E15a's measurements and the research notes. Prior art: `P01-prior-art.md`
(a research agent, Haiku). Claims checked by a second model: `P01-check.md`.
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
| L2 | One CPU-GPU hand-off costs 100 to 120 us on Windows; a small copy-and-wait 25 us. Almost all of it is the driver, not the bytes | measured | E15a |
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
CPU work, copy up, GPU work. The wait is where the 100 us goes: the CPU asks
the driver "is it done?", and Windows answers slowly.

The mailbox removes the CPU-side waits. All of one token's GPU work is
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
  cause not known yet). GPU idle, CPU idle. This is the **signalling** part of a
  hand-off only. E15a's full hand-off (100 to 120 us) also moved 8 KiB each way
  and ran a kernel, which take about 6 us on the GPU; its signalling, through the
  driver, is most of the rest.
- **Two Windows rules for the engine:** the driver collects queued work and sends
  it to the GPU only when forced (seen here: without a stream query after queuing,
  the GPU never saw the waits), so the engine must force it after queuing a token.
  And no wait may stay pending for long: Windows resets a display GPU whose queue
  seems stuck for about 2 s (TDR, L8; known Windows behaviour, not tested here).
  Between tokens, nothing may be left waiting.
- **Main alternative to beat:** KTransformers (SOSP 2025) hands off with
  `cudaLaunchHostFunc` inside one CUDA graph: the GPU stream calls a CPU function
  at the hand-off point (P01-check.md, from its PDF). E15c must race the two on
  Windows.
- **Expected effect:** if a crossing drops from about 100 us to about 5 to 10 us,
  21 crossings save about 2 ms per token. E15a's 11 ms "in turns" ceiling leaves
  hand-offs out; with them, about 13 ms, so the mailbox would bring it to about
  11 ms (estimate).
- **Still to measure (E15c):** the round trip while the GPU runs kernels and all
  CPU threads compute; moving the 8 KiB hidden state through the mailbox (a GPU
  write into pinned memory) instead of a separate copy; the 23 us mode.
- **Lossless:** yes. Same math, same order; only the signalling changes.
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
  ours: the mailbox hand-off that makes it cheap on Windows (C1), and pricing it
  against the shared RAM budget (C4).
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
  hand-off cost (L2). Needs a restart: the owner's call. Test in E15c.

## Order

| Step | What | Why first |
|---|---|---|
| 1 | E15c (Jiansu, no model): mailbox round trip under load, the 23 us mode, the mailbox against `cudaLaunchHostFunc` in a CUDA graph, HAGS on vs off (wait-value support: checked, works) | C1 and C2 depend on it; no model load |
| 2 | E17 (loads the model): llama.cpp's own expert cache on this PC | the baseline every component must beat |
| 3 | E15b + E16 (load the model): one token's timeline; routing traces; n-gram rows and page faults | decide C3, C4, C5 with numbers |
| 4 | Tonghe: C1, then C2 | the biggest structural gain: from "in turns" toward "side by side" |
| 5 | C4, C3, C5 as the measurements justify; C6 with the terminal app | each is a separate proposal with its own check |

Each component goes through the path in `PROGRAM.md`: research and prior art,
schema, statechart for anything with state (C1's mailbox, C6's rollback), a
measurement plan, a check by a second model, then code.
