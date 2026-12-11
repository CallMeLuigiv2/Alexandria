# Experiments

Numbers are shared across all four repositories. Each experiment is recorded in
the lab notebook of the repository whose code ran it.

| # | Question | Where | State |
|---|---|---|---|
| E00 to E14 | The harness and the model under Ollama: the sandbox, CPU threads, draft depth, context size, attention-cache bits, batch size, memory-mapping, memory use, long chats, Ctrl+C | Padlock `docs/LAB-NOTEBOOK.md` | done (2026-12-09 and 12-10) |
| E15a | What can this PC's RAM, GPU memory and PCIe link really do? No model load | Jiansu `docs/LAB-NOTEBOOK.md` | running 2026-12-11 |
| E15b | Where does the time of one token and one verify pass go? A timeline. Loads the model | Jiansu | planned |
| E16 | Which experts does the router pick, how much do draft positions overlap, does the MTP layer pick the main model's experts? Loads the model | Tonghe | planned |
| E17 | llama.cpp's own expert cache (`--moe-cache-mib`) tuned on this PC: the baseline Tonghe must beat. Loads the model | Tonghe | planned |
