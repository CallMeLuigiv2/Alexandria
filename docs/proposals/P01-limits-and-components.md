# P01: The limits we measured, and the components that answer them

**State: draft, 2026-12-11.** Written by the engineering lead (an AI model) from
E15a's measurements and the research notes, then updated with E15c's and
E15c-diag's results (Jiansu). Prior art: `P01-prior-art.md` (a research agent,
Haiku). Claims checked by a second model: `P01-check.md`; the E15c update:
`P01-E15c-check.md`; the E15c-diag update: `P01-E15c-diag-check.md`.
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
| L2 | One CPU-GPU hand-off costs 100 to 120 us on Windows (E15a, measured). In E15c's simulation, about 85 us of a comparable hand-off went with the copy-engine transport (it drops to about 35 us when a kernel moves the data), and about 28 to 35 us is the driver's wait and signalling. Every change of GPU engine costs 30 to 42 us of GPU time, and a Windows thread on the CPU runs once per change (E15c-diag); a kernel trace shows each change of copy direction as a loop through the CPU of about 35 us (E15c-trace). A mailbox round trip from a thread on logical processor 0 takes about 23 us instead of 4, because Windows runs the GPU's interrupt handlers there (E15c-diag). **With hardware GPU scheduling (HAGS) on** (E15c-hags), the costs move: a stream write after other work costs 17 to 26 us and a satisfied stream wait about as much (a mailbox round trip about 50 to 65 us), every enqueue call about 5 us more, a change between copy directions 8 us, between a kernel and a copy 24 to 30 us; a kernel polling pinned memory still takes 2 us. A hand-off that avoids the queue (a kernel writes the signal into pinned memory, a kernel polls pinned memory to wait) costs 2.7 to 3.1 us per layer there and out (E15d, HAGS on) | measured (E15a, E15c-diag, E15c-trace, E15c-hags, E15d), derived from a simulation (E15c); one PC, HAGS off and on | E15a, E15c, E15c-diag, E15c-trace, E15c-hags, E15d |
| L3 | 12 GB of GPU memory against a 30.9 GB model: experts of only about 19 of 40 layers fit | known | E01, R05 |
| L4 | Which experts a layer needs is known only when its router runs | known | R08, papers |
| L5 | Drafting multiplies the CPU's expert reads: the union of experts over 1, 2, 3 positions is about 8, 15.8, 23.3 per layer | derived (uniform routing) | MoESD formula, IDEAS.md |
| L6 | The n-gram table (11.5 GB) is memory-mapped from disk. With 32 GB of RAM it may not stay resident, and a missing page is a disk read | **hypothesis** | R04, memory notes |
| L7 | An idle GPU sleeps (P8, 210 MHz, PCIe gen 1). How long it takes to wake is **not** measured: E15a's 2 s warm-up was enough, a shorter one (5 kernels) was not. E15c-diag: 5 s of nothing but round trips kept it in P8 (8.7 us per trip against 4.0 warm); in another probe it was in P5 within 200 ms | measured (state), unknown (time) | E15a, E15c-diag |
| L8 | The GPU also drives the desktop: Windows may stop any GPU job that runs longer than about 2 s (TDR) and shares the GPU with the compositor. With HAGS on, the GPU appears to run one program at a time and switch after about 1.2 ms when two have work (inferred from pause sizes, E15d), so a kernel that is always busy (a polling wait) leaves other programs about every other slice | known (TDR), inferred from measurements (slice) | Windows docs, E15d |
| L9 | Under CUDA work the GPU runs its memory 2.4% slower (P2: 10,251 vs 10,501 MHz) | measured | E15a |
| L10 | The CPU itself stops: a slow firmware-TPM request (AMD fTPM; one command type tested) came with every core stopped for about 1.7 ms (29 of 29); without our requests every core stopped about once every 2.6 minutes, 4 of 5 times just before Windows' sign-in service used the TPM; single threads stop for 1 to 5 ms more often, most while a vendor utility polls; once a pinned high-priority thread made no progress for 300 ms (cause not proven) | measured (one PC, one boot, HAGS on) | E15d |

## The components

### C1. Mailbox hand-off: cross less often, and cheaper (answers L2)

Today each layer whose experts are in RAM does: GPU work, copy down, **wait**,
CPU work, copy up, GPU work. E15c (Jiansu, 2026-12-11) measured where the
100 us goes: about 85 us is the two 8 KiB copies on the GPU's copy engines,
queued between kernels; about 28 to 35 us is the CPU waiting on the driver.
These are derived from a simulation. E15c-diag (Jiansu, same day) narrowed down
why the copy engines cost so much: every change of GPU engine (kernel to copy engine, or
one copy direction to the other) costs 30 to 42 us of GPU time and 6.5 to 10 us
of CPU to queue. Each change is a separate piece of work for Windows: a System
thread at priority 16 (fits Windows' GPU scheduler, which runs on the CPU while
hardware GPU scheduling is off) runs once per change. A kernel trace (E15c-trace)
showed the loop for changes of copy direction: the GPU's interrupt on CPU 0, a
DPC, then that thread (it starts in Windows' GPU scheduler module, dxgmms2.sys),
about 35 us per change, about the size of the GPU's wait (42 us, measured in
another run). With hardware GPU scheduling on (E15c-hags), a change between copy
directions costs 8 us and one between a kernel and a copy 24 to 30 us.
(This section first said the wait was most of it; E15c's simulation points the
other way.)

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
  - Slow tokens, mostly explained by E15c-diag (every layer timed; of 1,877 slow
    tokens, 1,601 got one named cause and 276 were spread over several layers):
    one of the engine's pinned threads was off the CPU when it should have run.
    E15c's frequent slow tokens in quiet mailbox cells did not come back (0 of
    500 in both quiet mailbox cells). Under background load, other threads did it: raising the engine's
    threads to `THREAD_PRIORITY_HIGHEST` removed nearly all slow tokens (one run per cell; for
    example 19 / 24 / 21 / 20 slow of 400 under 12 heavy threads, against
    0 / 0 / 2 / 0), with no loss seen for the background threads at the loads
    tested. In `host_func`, the CUDA driver's callback thread did it (below). It
    is not the mailbox itself, so with HAGS off the mailbox stands as the faster
    choice and zero copy with the driver wait as the fallback (with HAGS on, the
    other way round: below).
  - A new cost of the mailbox (E15c-diag): while it waits, the GPU is held for
    other programs. A second program drawing a frame every 16.7 ms saw frames of
    4.3 ms mean and 9.3 ms max during mailbox tokens, against 0.38 and 0.54 ms
    with the driver wait. With HAGS on (E15c-hags): 0.34 and 0.52 ms.
  - **With HAGS on, the mailbox lost its lead (E15c-hags).** Its own operations
    are the slow part: a stream write that follows other work costs 17 to
    26 us, a satisfied stream wait about as much, and its round trip per layer
    (`signal+up`) went from 8.6 to 44.8 us, and the
    simulated token from 8.6 to 9.9 ms (quiet PC, in a graph). The best cell
    with HAGS on is zero copy with the driver wait, 9.0 to 9.3 ms. The change to
    test (E15d): the GPU waits with a kernel that polls pinned memory (2.0 us per
    round trip, no interrupts; with HAGS on, another stream's kernel runs beside
    it in 11 us on average, though a second context's frame takes 4.5 times as
    long; with HAGS off it held another stream back up to 300 ms), and signals by a kernel writing
    pinned memory. So C1 picks its hand-off by the HAGS setting.
  - **E15d (HAGS on) built that hand-off and it is the fastest**: a kernel writes the signal, a
    kernel polls pinned memory to wait and copies the CPU's output in (or the layer's own work
    kernel raises the flag: the "fused" write). Signal and resume take 2.7 to 3.1 us per layer
    (driver sync 11.4 to 13.4, the stream mailbox 34.8 to 48.7), and in a graph it beat driver
    sync in all 27 conditions (14 in turns, 13 side by side; both variants; by 112 to 721 us per
    simulated token). **But it takes GPU time from other programs:** a polling kernel is always
    busy, and with HAGS on the GPU appears to switch between programs only after about 1.2 ms
    (inferred), so another program's frame (the probe's own second context) took 1.6 to 2.4 times
    as long as beside driver sync in turns. So C1 offers both: the kernel hand-off when nothing
    else needs the GPU, driver sync (median 411 to 495 us per token slower in turns, 320 to 384
    side by side) when something does. A GPU-side
    wait must also survive the CPU stopping (L10): when it gives up it is relaunched, it does not
    end the program.
- **Three rules seen on this PC (Windows, one driver):** the driver collects queued work and sends
  it to the GPU only when forced (seen here: without a stream query after queuing,
  the GPU never saw the waits), so the engine must force it after queuing a token.
  And no wait may stay pending for long: Windows resets a display GPU whose queue
  seems stuck for about 2 s (TDR, L8; known Windows behaviour, not tested here).
  Between tokens, nothing may be left waiting. And the thread that waits for the
  GPU should not run on logical processor 0: there the mailbox round trip took
  about 23 us instead of 4 with the GPU warm (18 instead of 6 from idle), in all
  three E15c runs. Cause (E15c-diag): the GPU's interrupts and DPCs are taken on
  logical processor 0, about one per piece of completed work (HAGS off; with
  it on, a round trip from LP 0 is no longer slower: E15c-hags); with a kernel
  that polls host memory instead (no queue operation per trip), LP 0 is as fast
  as the others (2.0 us).
- **Three more, from E15c-diag (same PC, HAGS off):** run the engine's CPU threads
  above normal priority (in one run per cell, it also kept the driver's
  callback thread off the workers' processors, even when that thread was
  placed on one); keep driver
  threads off the workers' processors (or use no per-layer driver callback at
  all); and with HAGS off, do not count on a second stream: in one CUDA context, work in a
  second stream waited for the first stream's work in 36 of 36 cases (with HAGS
  on, it ran at once in 48 of 54: E15c-hags), where
  stream 1 held a wait or ran a 50 ms one-block kernel, even one that touches no memory
  (tiny stream-2 work only; copies not tested; WDDM and this driver cannot be
  told apart here). Plan overlap from the order of one queue.
- **Main alternative, raced:** KTransformers (SOSP 2025) hands off with
  `cudaLaunchHostFunc` inside one CUDA graph: the GPU stream calls a CPU function
  at the hand-off point (P01-check.md, from its PDF). E15c raced a re-creation of
  that mechanism, not KTransformers itself. On this Windows PC, in every clean
  zero-copy comparison, it was slower than the plain driver wait: by 0.32 to
  1.0 ms per token inside a graph (10 matched pairs), 0.34 to 1.2 ms without one
  (11 pairs). Why (E15c-diag): the driver wakes its callback thread for every
  layer, about 35 us before the CPU work can start (59.5 us per layer for
  signal and return, against 37.7 for the driver wait), consistent with a
  thread wake-up (E15c-trace: an interrupt, then two thread wake-ups per layer,
  35 to 41 us). And Windows places that thread per process run (15 slow
  tokens of 500 on a quiet PC in a run where it landed next to a worker); when
  its wait ends it is boosted to priority 9 and, with every processor busy,
  pushes off whatever runs at 8 (E15c-trace). With HAGS on, its tail under load
  followed the same placement, not HAGS (E15c-hags). When
  we set its ideal processor to a worker's, the median simulated token went
  from 10 to 26 to 28 ms under light background load; with the workers at high
  priority, it stayed at 10.3 to 10.5 ms (one run per cell). This says nothing about Linux, where KTransformers
  runs.
- **Effect (estimate from the simulation, HAGS off):** hand-offs per token go from 2.3 to
  3.6 ms (today's way, measured above the work) to about 0.7 to 1.0 ms with zero
  copy and the driver wait (the quietest cells), or about 0.45 to 0.65 ms with
  the mailbox (its slow tokens now mostly explained: E15c-diag). Added to E15a's 11 ms
  "in turns" ceiling, that is about 13.3 to 14.6 ms today, about 11.7 to 12.0 ms
  with zero copy, and about 11.4 to 11.7 ms with the mailbox. This adds a
  simulation's hand-off cost to a ceiling computed for the real model; a real
  engine also overlaps GPU and CPU work. E15b measures the real timeline.
- **Still to measure:** with HAGS on, why each queue operation after other work
  costs 17 to 26 us and each enqueue call 5 us more (a kernel trace with HAGS on, the
  owner's call); the kernel hand-off with HAGS off (a restart, the owner's call);
  whether the 1.2 ms time slice can be changed; why LP 0's round trip is
  shorter just after idle (partly answered in E15c-trace); why an idle GPU sometimes stays in
  P8 for 5 s of round trips and sometimes reaches P5 within 200 ms; all of it
  under the real model (E15b). (Measured in E15d: a CUDA graph launch costs 4 us for 8 kernels
  and 29 to 63 us once it holds memory operations; the layer's last kernel writing its output
  straight into pinned memory is the fused write above.)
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

- **Measured in a simulation (E15d, HAGS on):** per layer the GPU reads 16 MiB, tells the CPU,
  and reads the other 48 MiB while the CPU works. That saved 2,150 to 2,525 us per simulated
  token with driver sync (24 to 27 %; about 23 to 28 % across the hand-offs) against taking
  turns: the GPU work it hides.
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

**A constraint from E15c-diag (this PC, HAGS off):** a second stream in the same
CUDA context did not run beside the first. A one-block kernel waited the whole
50 ms of another stream's kernel, in 36 of 36 cases. So with HAGS off a prefetch
"on a side stream" (here, or C5's Engram rows) would not overlap the layer's
work, unless copy-engine copies behave differently (untested with HAGS off). **With HAGS
on (E15c-hags), it ran at once in 48 of 54 cases** and in the rest before the
first stream finished (tiny work only). **And copies run beside a kernel (E15d,
HAGS on):** a 64 MiB copy to the GPU in a second stream took 2.56 ms (26 GB/s)
beside a 50 ms one-block kernel, which was not slowed. Beside a kernel that
uses the whole GPU it is not tested. Each change of GPU engine costs 30 to 42 us with HAGS
off, 8 to 30 us with it on (C1).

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
  (E17) as the baseline to beat: tuned on this PC it hits 97% of expert uses in decode batches at
  7,552 MiB, and its tuner found a CPU share of 0.5 slower at both sizes it ran (0.95 tied at the
  smaller size). Prior art: contention between copies and CPU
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
- **C9. Hardware-accelerated GPU scheduling.** On since 2026-12-11 (the owner's
  change, with a restart). Measured both ways (E15c-diag off, E15c-hags on). On:
  a second stream runs beside the first, a change between copy directions drops
  from 42 to 8 us, and other programs' frames no longer wait behind our GPU waits
  (beside our big kernels nothing changed). But a
  stream write after other work costs 17 to 26 us (a satisfied wait about as much), and
  every enqueue call about 5 us more. Neither setting wins everything: the engine
  must detect it and pick its hand-off (C1).

## Order

| Step | What | Why first |
|---|---|---|
| 1 | E15c, E15c-diag, E15c-trace, E15c-hags (done 2026-12-11) and E15d (done 2026-12-12) (Jiansu, no model): C1's hand-off with HAGS on is the kernel mailbox, or driver sync when other programs need the GPU; side by side saves about 2,300 us per simulated token; copies run beside a kernel. Left for the owner: the same with HAGS off (a restart) | decides C1's hand-off and whether C3 can prefetch on a side stream; no model load |
| 2 | E17 (loads the model): llama.cpp's own expert cache on this PC: **done 2026-12-12**, 74 to 78 t/s warm with a 7,552 MiB cache and no CPU share (by prompt batch), 59 for the first reply, 557 to 597 t/s reading a long prompt with a prompt batch of 2048 (Tonghe `results/E17/NOTES.md`) | the baseline every component must beat |
| 3 | E15b + E16 (load the model): one token's timeline; routing traces; n-gram rows and page faults | decide C3, C4, C5 with numbers |
| 4 | Tonghe: C1, then C2 | the biggest structural gain: from "in turns" toward "side by side" |
| 5 | C4, C3, C5 as the measurements justify; C6 with the terminal app | each is a separate proposal with its own check |

Each component goes through the path in `PROGRAM.md`: research and prior art,
schema, statechart for anything with state (C1's mailbox, C6's rollback), a
measurement plan, a check by a second model, then code.
