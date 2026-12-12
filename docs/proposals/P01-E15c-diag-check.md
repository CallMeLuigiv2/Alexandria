# P01 E15c-diag update check (alexandria changes)

Checker: Claude Sonnet, fresh; did not write the text or the code; read the result files

Read: `git diff` of alexandria (P01 header, L2, C1, C3 paragraph, C9, Order row 1; EXPERIMENTS.md E15c, E15c-diag, E15c-hags rows; PROGRAM.md W2), the Jiansu notebook entry, and the result files behind it. Details of the notebook checks are in jiansu `docs/reviews/E15c-diag-results-check.md`.

Count: WRONG 0, MISLEADING 5, MINOR 3, CONFIRMED 9.

## WRONG

None in these files. (One privacy leak is in the Jiansu repo: NOTES.md names another program. See the Jiansu check, W2.)

## MISLEADING

A1. C1 "Three rules" bullet (about LP 0): "Windows runs the GPU's interrupt handlers and DPCs on logical processor 0, one per completed operation". The notebook data say one per separate piece of work: 1.03 per operation when completed one at a time, 0.11 to 0.26 when queued 64 at a time. Fix: "about one per piece of work sent to the GPU". (The notebook heading has the same wording.)

A2. C1, first paragraph: "E15c-diag found why the copy engines cost so much", then "fits the numbers but is not shown directly". The second sentence is right and the first is stronger. The notebook shows: a System thread runs once per change, and a change costs 30 to 42 us. It does not show the GPU waits for that thread. Fix: "found what goes with the cost". The EXPERIMENTS E15c-diag row ("copy engines = each change ... runs a CPU-side Windows thread once") is fine.

A3. C1, KTransformers bullet: "Why (E15c-diag): the driver wakes its callback thread for every layer, about 35 us ...". The data show a 35 us `signal` phase against 2.6 us for the driver wait. They do not isolate the wake-up from other driver work. Also "put on a worker's processor, it pushed that worker off, and the median simulated token went from 10 to 26 to 28 ms": those medians came from runs where we set the callback's ideal LP to a worker's LP (one run each). Without that, runs gave about 10 ms (ideal LP 3). Fix: "when we set its ideal processor to a worker's, ...", and "likely: a wake-up".

A4. EXPERIMENTS.md E15c-diag row: "one CUDA context acts as one queue", and "`host_func` = a thread wake-up per layer". The notebook calls the context result "an observation, not an explanation", for tiny stream-2 work only, WDDM not separable from this driver version. Fix: "in one CUDA context a second stream waited for the first (tiny stream-2 work; one PC)" and "`host_func`: a 35 us wait per layer before the CPU work starts, likely a wake-up".

A5. L7 (not changed, now stale in part): "How long it takes to wake is not measured". E15c-diag saw round trips alone leave the GPU in P8 for 5 s in one run (final-e) and in P5 from the first 200 ms in another (final-h-idle). Still not explained. Add a pointer: "E15c-diag: 5 s of round trips did not wake it in one run; in another it was at P5 at once".

## MINOR

a1. C1 "Three more": "36 of 36 cases" is right (3 reps x 6 cases x 2 priorities, repeated with eager loading: 36 of 36 again). Fine, but add "stream 1 held a wait or one small kernel".
a2. C1 "Still to measure" does not list the open items of the notebook that touch C1: the exact place the callback lands, and the P8 vs P5 from-idle difference.
a3. The new C3 paragraph hedges well ("untested: E15d", "HAGS"). Keep it. The notebook's advice 5 should be brought to the same hedge.

## CONFIRMED

- L2 numbers: 30 to 42 us per change (30.05 to 42.66 measured), a thread once per change (0.98-0.99 per copy), 23 us vs 4 us on LP 0 with the cause.
- C1: 6.5 to 10 us of CPU per change; System thread priority 16; the hedge about HAGS off ("fits Windows' GPU scheduler").
- Slow tokens: 1,877 slow tokens, each given a cause; 19 / 24 / 21 / 20 against 0 / 0 / 2 / 0 under 12 heavy threads (all from final-b-noise).
- "No loss seen for the background threads at the loads tested": supported by equal wake-up rates, and the limit (loads needed fewer than the 13 free LPs) is in the notebook.
- Mailbox frame cost: 4.3 ms mean, 9.3 ms max against 0.38 / 0.54 ms (final-g).
- "The thread that waits should not run on LP 0": 2.0 us with the polling kernel, 23 vs 4 us with the queue.
- KTransformers gaps 0.32-1.0 and 0.34-1.2 ms unchanged from E15c; 59.5 vs 37.7 us per layer, 35 us (34.9 vs 2.6) correct.
- Order table row 1, PROGRAM W2, EXPERIMENTS E15c-hags row: consistent with the notebook ("E15c-hags: planned, a restart, the owner's call"). E15c-tails is gone except as history in `P01-E15c-check.md`.
- Staleness: C1 no longer says "not known" for the copy engines, the slow tokens or LP 0; the "Still to measure" list matches the notebook's open items except a2. Nothing in alexandria is stronger than the notebook except A1 to A4.
