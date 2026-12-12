# baRLatro

Train one reinforcement learning policy across **15 decks × 8 stakes** with [Jackdaw v1.3.0](https://github.com/TylerFlar/jackdaw-balatro/tree/8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975) and PyTorch. The simulator continues into endless mode after a win. No game installation or game assets are required.

[Run in Colab](https://colab.research.google.com/github/hugeson0235/baRLatro/blob/main/notebooks/train.ipynb) · [Read the method](METHOD.md) · [Inspect the tests](tests)

## Training setup

The policy starts from random weights. Each deck and stake gets two simultaneous games, which gives every pair 256 decisions per PPO update. The simulator exposes all legal action types and all legal targets through its factored interface. There are no hard-coded move scores, shopping priorities, top-K lists or limits on consecutive free moves.

The only reward is one point for clearing a blind. With `end_on_win=False` a run that beats the Ante 8 boss continues. A later loss preserves the win. [The method](METHOD.md) describes exactly what the agent sees, how it samples card subsets, how PPO assigns credit and how the model learns from chip outcomes.

## Scaling the new policy

The [checkpoint at update 352](models/best.npz) has seen **10,813,440 decisions** on CPU from a fresh start with γ = 0.99 and λ = 0.95. The simulator continued beyond the Ante 8 boss in each winning game. Both agents played the same 480 progress-check seeds, four per deck and stake.

| Agent | Cleared at least one blind | Mean blinds | Best ante | Wins |
|---|---:|---:|---:|---:|
| [PPO-Clip](models/best.npz) | 466 of 480 | 10.73 | 9 | 4 |
| Random legal actions | 8 of 480 | 0.02 | 1 | 0 |

Both finished all 480 games without truncation. These seeds have been checked repeatedly during training. [The evaluation plan](METHOD.md#scaling-experiment) uses separate games for checkpoint selection and final testing. See the [per-game results and learning log](results/development) and [matching training snapshot](models/best-resume.npz).

## Install

Use Python 3.12 or newer, [rustup](https://rustup.rs/), a C toolchain and Git. The Rust toolchain, dependency graph and simulator revision are pinned. On Linux, create a virtual environment and install the package from the project root.

```bash
git clone https://github.com/hugeson0235/baRLatro.git
cd baRLatro
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install ".[dev]"
```

For a CPU-only machine, install the [CPU build of PyTorch](https://pytorch.org/get-started/locally/) before the last command. For a GPU, use a CUDA-enabled PyTorch build. The simulator runs in Rust on CPU, with policy inference and optimization on the selected device.

## Train from zero

```bash
python -m barlatro.train --device cuda --updates 256 --out runs/fresh
```

Use `--device cpu` for local CPU training. Each update collects 30,720 new decisions by default. The command above runs 7,864,320 decisions. A fresh run always initializes a new policy and optimizer even if published checkpoints are present in the repository. Each output directory must be empty at the start.

The run writes `events.jsonl`, `latest.npz` and `resume.npz`. Validation runs every 32 updates and at the end. The best validation checkpoint for this invocation is stored as `best.npz` and `best-resume.npz`, ordered by wins, mean blinds and mean ante. To continue training from a saved run, provide its full snapshot and a new output directory.

```bash
python -m barlatro.train --resume runs/fresh/resume.npz --updates 128 --out runs/continued
```

The snapshot contains the optimizer, random stream and the current games. The trainer replays those games and checks that their observations match before taking another decision. A model file for evaluation alone cannot resume training.

## Evaluate and inspect decisions

Use a multiple of 120 games for balanced comparisons. The first two commands use identical game seeds. The random agent samples a legal type uniformly, then a legal target uniformly.

```bash
python -m barlatro.evaluate --model models/best.npz --start 25000000 --episodes 1200 --out runs/evaluation
python -m barlatro.evaluate --random --start 25000000 --episodes 1200 --out runs/baseline
python -m barlatro.evaluate --model models/best.npz --deck Painted --stake Gold --episodes 1 --trace runs/game.jsonl
```

`summary.json` breaks down the outcome by deck, stake and pair. `games.csv` records the seed, deck and stake IDs, win, maximum ante, blinds, decisions and truncation for every game. `--trace` records the visible state and chosen move at each step.

## Verify

```bash
ruff check python tests scripts
cargo fmt --check
cargo clippy --release --locked --all-targets -- -D warnings
cargo test --release --locked
python -m pytest -q
```

To enable the optional comparison and replay tests, install the [pinned Jackdaw Python extension](https://github.com/TylerFlar/jackdaw-balatro/tree/8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975) as well. The upstream extension independently checks the actions and outcomes in a trace.

```bash
python -m barlatro.replay runs/game.jsonl
```

Older Red Deck and White Stake experiments remain in [Git history](https://github.com/hugeson0235/baRLatro/tree/1f47587d7aa28b8e283351b644507656a1d9696c). Their action generator, training objective and first-win stopping condition were different. No weights or experience from those experiments initialize this run.

See [third-party notices](THIRD_PARTY_NOTICES.md) for licensing.
