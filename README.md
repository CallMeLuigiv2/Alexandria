# Alexandria

The handbook and shared library of four open-source repositories that together
run one big mixture-of-experts model on one consumer PC, as fast as that PC
allows, without changing the model, and safely.

| Repository | What it is |
|---|---|
| [Alexandria](https://github.com/CallMeLuigiv2/Alexandria) | This one: how the project is run, how the parts talk, shared research, the experiment index |
| [Tonghe](https://github.com/CallMeLuigiv2/Tonghe) | Our own inference engine and server, built for one person chatting with a big MoE model on one GPU plus the CPU |
| [Jiansu](https://github.com/CallMeLuigiv2/Jiansu) | The probe: measures any PC, tunes the engine for it, writes a profile for people and AI agents |
| [Padlock](https://github.com/CallMeLuigiv2/Padlock) | The safety net around the model: sandbox, memory guard, GPU lock, terminal app |

Start with [`PROGRAM.md`](PROGRAM.md): the goal, the rules every idea goes
through (proposal, schema, statechart, measurement, a check by a second model),
what "lossless" means, and who does what.

| Here | What |
|---|---|
| `PROGRAM.md` | The handbook |
| `EXPERIMENTS.md` | Every experiment across the four repositories, and where its record is |
| `docs/research/` | Research every repository uses: the hardware (R01), the model (R04, R05), communication (R07), what other engines teach us (R11). Each report sits next to its check by a second model; where they differ, the check wins |
| `docs/research/data/` | Raw data, such as the model file's header |

Research in this project is written by one AI model and checked claim by claim
against its sources by a different one. Nothing is published unchecked.

## Licence

MIT, see `LICENSE`.
