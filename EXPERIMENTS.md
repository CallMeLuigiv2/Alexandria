# Experiments

Numbers are shared across all four repositories. Each experiment is recorded in
the lab notebook of the repository whose code ran it.

| # | Question | Where | State |
|---|---|---|---|
| E00 to E14 | The harness and the model under Ollama: the sandbox, CPU threads, draft depth, context size, attention-cache bits, batch size, memory-mapping, memory use, long chats, Ctrl+C | Padlock `docs/LAB-NOTEBOOK.md` | done (2026-12-09 and 12-10) |
| E15a | What can this PC's RAM, GPU memory and PCIe link really do? No model load | Jiansu `docs/LAB-NOTEBOOK.md` | done 2026-12-11 on the first PC: RAM about 50 GB/s, GPU memory 475 GB/s, pinned PCIe 26.3 GB/s; CPU reads and copies to the GPU share one RAM budget of about 51 GB/s; a CPU-GPU hand-off costs 100 to 120 us |
| E15b | Where does the time of one token and one verify pass go? A timeline. Loads the model | Jiansu | planned |
| E15c | Cheaper CPU-GPU hand-offs: what a hand-off is made of, and five ways to do it (driver wait, `cuLaunchHostFunc`, a mailbox the GPU waits on, both in CUDA graphs), two ways to move the data. No model load | Jiansu `docs/LAB-NOTEBOOK.md` | done 2026-12-11 on the first PC (Windows; a simulated 21-layer token): the two 8 KiB copies cost the GPU 115 to 185 us per layer on the copy engines, 6 to 8 us by a kernel through pinned memory (signal-only); about 85 us of the hand-off was transport; a mailbox round trip from logical processor 0 takes 23 us against 4 us; zero copy plus the mailbox in a graph: 16 to 21% less per simulated token; slow tokens in some cells not explained |
| E15c-tails | Slow tokens of the mailbox: every token's time, 500 or more per cell, hardware GPU scheduling off and on (on needs a restart: the owner's call). No model load | Jiansu | planned |
| E16 | Which experts does the router pick, how much do draft positions overlap, does the MTP layer pick the main model's experts? Loads the model | Tonghe | planned |
| E17 | llama.cpp's own expert cache (`--moe-cache-mib`) tuned on this PC: the baseline Tonghe must beat. Loads the model | Tonghe | planned |
