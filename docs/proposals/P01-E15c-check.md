# Check of the E15c edits (EXPERIMENTS.md, PROGRAM.md, P01)

Checked against the E15c section of Jiansu's LAB-NOTEBOOK.md and results/E15c/summary.md.

Summary:
- Numbers match the notebook. The two new estimates recompute (13.3 to 14.6 ms; 11.45 to 11.65 ms, shown as 11.5 to 11.7).
- The wording drops caveats in 9 places; the worst: "safe choice", "Lossless: yes, strict", "Windows rules", the L2 row, the KTransformers number.
- Leftovers: C2 still credits "the mailbox" for the cheap hand-off; Order row 1 "why first" is stale; EXPERIMENTS E15c row contradicts itself.

## Arithmetic

- 11.0 + 2.3 = 13.3; 11.0 + 3.6 = 14.6. OK.
- 11.0 + 0.45 = 11.45 and 11.0 + 0.65 = 11.65. The text rounds both up ("11.5 to 11.7"). MINOR: write "about 11.4 to 11.7".
- 0.45 to 0.65 ms is 22 to 30 us per layer times 21 (zero-copy mailbox_graph 22, mailbox 30). 2.3 to 3.6 ms is the notebook's own range. OK.
- 16 to 21%: 11,388 to 8,999 is 21.0%; 10,647 to 8,910 is 16.3%; 10,874 to 8,880 is 18.3%. OK.
- 11, 3.4, 22, 35, 42 us: match the table (10.6, 3.4, 22, 35, 42). OK.
- 0.34 to 1.2 ms: matches the notebook, but see the KTransformers finding.

## Findings

### OVERCLAIM 1: "Until then zero-copy plus the driver wait is the safe choice"
Notebook: slow tokens were counted only in the quietest cells (run 1 and run 3 no_core0), where zero-copy driver_sync had 0 of 3. It says "in the busier runs every kind of cell had some". summary.md shows zero-copy driver_sync with p90/median 3.91 (run 2) and 2.21 (run 3). The notebook also says the probe cannot say how often this happens.
Fix: "zero-copy plus the driver wait showed no frequent slow tokens in the 3 quietest cells (it did in busier runs); the safe choice is only the best guess".

### OVERCLAIM 2: "Lossless: yes, strict ... the transport copies the same bytes"
Strict means token-identical. The notebook only shows that the simulated hops carried the same 8 KiB (277,200 hops, all passed), with made-up work. No engine ran. The planned design (last kernel writes into pinned memory, flag after the write) is not tested at all, and its memory ordering is the risk.
Fix: "Lossless: strict by design (same bytes, same math). Byte-exact in the simulation (277,200 hops). Not yet tested in an engine; to be checked token for token in Tonghe."

### OVERCLAIM 3: "Three Windows rules" and "must not run on logical processor 0"
The LP 0 result is one PC, one driver. The notebook says "cause unknown". It was measured for the mailbox round trip only, not for the driver wait. Calling it a Windows rule makes a one-PC finding general. Also, "23 us instead of 4" is the warm case; from idle it is about 18 against 6.
Fix: "A third rule, on this PC: ... (E15c, mailbox round trip, all three runs; cause not known; other PCs not tested)". Rename to "Windows rules seen on this PC".

### OVERCLAIM 4: L2 row (limits table)
"Most of it (about 85 us) is moving 8 KiB through the GPU's copy engines between kernels; the driver's wait is about 28 to 35 us."
- The 85 us and 28 to 35 us come from a simulation (signal_only, copy engine against zero copy), not from E15a's own hand-off. The row still says "measured".
- The notebook says why the copies cost so much "is not known: the probe has no test that separates the bytes, the copy engines, and the switching between kernels and copies". "Moving 8 KiB" and "between kernels" state a cause. Also the notebook says driver_sync with copy engines is "often faster than the chain alone", so the split is soft.
- The notebook calls the 28 to 35 us "the driver's wait and signalling".
- "A waiting thread on logical processor 0 takes about 23 us per round trip instead of 4" is a mailbox round trip, not a hand-off, and it is the warm figure.
Fix: "About 85 us of the 100 to 120 us went to the two 8 KiB transfers when they were done by the copy engines, and 28 to 35 us to the driver's wait and signalling (E15c simulation, derived; why the copies cost so much is not known). A mailbox round trip from a thread on logical processor 0 takes about 23 us instead of 4." Kind: "measured (E15a), split derived (E15c simulation)".

### OVERCLAIM 5: C1 opening paragraph
"E15c ... measured where the 100 us goes: about 85 us is the two 8 KiB copies on the GPU's copy engines, queued between kernels; about 28 to 35 us is the CPU waiting on the driver." Same issue as L2: simulation, derived subtraction, cause not known; and "and signalling" is dropped. "E15c showed otherwise" is too firm. Fix: "E15c's simulation suggests ... about 85 us is transport by copy engines ... (the cause inside the copy path is not known)".

### OVERCLAIM 6: KTransformers bullet
"it was slower than the plain driver wait in every clean zero-copy comparison (by 0.34 to 1.2 ms per token)".
- The 11 pairs and the 0.34 to 1.2 range are for plain `host_func`. The bullet describes KTransformers as host func inside a CUDA graph, which is `host_func_graph`. In summary.md the graph version is also slower in the 4 clean zero-copy pairs, by about 0.32 to 1.0 ms (run 2 all_cores is 318 us, under the 0.34 floor).
- "Main alternative, raced" and "it" suggest KTransformers was tested. A re-creation of one mechanism was tested, not KTransformers.
Fix: "A re-creation of its mechanism (`cuLaunchHostFunc`, with and without a CUDA graph) was slower than the plain driver wait in every clean zero-copy pair (11 pairs without a graph: 0.34 to 1.2 ms; 4 pairs with a graph: about 0.3 to 1.0 ms)."

### OVERCLAIM 7: "matched it to a thread running on logical processor 0"
Notebook: "This probably explains the slow mode ... The probe does not record where the unpinned thread ran." The number matched a pinned LP 0 thread; nobody saw the unpinned thread on LP 0.
Fix: "E15c found that a thread pinned on logical processor 0 gives the same 23 us; the slow runs probably had the unpinned thread land there (not recorded)".

### OVERCLAIM 8: "the mailbox adds 0.05 to 0.53 ms"
"Adds" reads as a cost. The notebook says the mailbox "saves a further 0.05 to 0.53 ms" and the low end "is below what these medians can separate". Also "the mailbox the faster one" drops this. Fix: "the mailbox saves a further 0.05 to 0.53 ms (the low end is within noise)".

### OVERCLAIM 9: "Effect (estimate)" gives only the mailbox number
"about 11.5 to 11.7 ms with C1". The 0.45 to 0.65 ms is the mailbox case, the one with the unexplained slow tokens, which the notebook says "can cost more than the mailbox saves". The safe choice (zero-copy driver wait, 42 us x 21 = 0.9 ms) gives about 11.9 ms and is not shown. Fix: add "about 11.9 ms with zero copy and the driver wait (the safe case)". Also say this adds a simulation's hand-off cost to a real-model ceiling.

### WRONG 1: EXPERIMENTS.md E15c row
"most of the 100 to 120 us was the copy engines (about 115 to 185 us per layer, against 6 to 8 us by a kernel through pinned memory)". 115 to 185 us is larger than the 100 to 120 us it is part of. These are two different measures (GPU time of two copies in a queued stream, in a simulation; against E15a's hand-off). Also "6 to 8 us" is signal_only only (5.8 to 26.7 in layer_like). Fix: "in the simulation, the two 8 KiB copies cost the GPU 115 to 185 us per layer (6 to 8 us by kernel, signal-only), about 85 us of the hand-off above the work". Also add "Windows, one PC".

### MINOR 1: omitted caveat in "Not settled"
The bullet says "some cells that queue the whole token at once". Notebook: zero-copy layer_like cells, 6 of 12 (4 of them run 1 all_cores, back to back, so placement cannot be told from a passing disturbance), and it is not shown for the mailbox itself ("If the frequent kind holds for the mailbox"). Add one clause.

### MINOR 2: "Measured in a simulation" transport bullet
"115 to 185 us per layer on the copy engines" omits "on their own such copies take about 3 us each (E15a)". Add it.

### MINOR 3: stale leftovers in P01
- C2, prior art bullet: "What may be ours: the mailbox hand-off that makes it cheap on Windows (C1)". E15c says most of the gain is the zero-copy transport; the mailbox adds 0.05 to 0.53 ms. Change to "the zero-copy transport and the mailbox hand-off".
- C2 "Why it needs C1: ... a 100 us hand-off would cost more than the work". Still true as a bound but add that the simulated mailbox costs about 22 us per layer, so 40 crossings is about 0.9 ms per token.
- Order, row 1 "Why first": "C1 and C2 depend on it". E15c is done; the dependency is now E15c-tails.
- Header: "Written ... from E15a's measurements" now also E15c.
- C1 diagram and text say the GPU "writes it straight into pinned memory": E15c tested a separate small kernel doing the copy; the direct write by the layer's last kernel is listed under "Still to measure", but the diagram has no mark of that.
- PROGRAM.md W2: fine. No other E15c mentions found in PROGRAM.md or EXPERIMENTS.md.
