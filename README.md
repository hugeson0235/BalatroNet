# baRLatro

**Which reward helps an agent learn Balatro faster?** Two PPO-Clip policies start from the same random weights and play [Jackdaw](https://github.com/TylerFlar/jackdaw-balatro/tree/8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975) across 15 decks and eight stakes. Each policy learns only from its own games.

[Train on Colab](https://colab.research.google.com/github/hugeson0235/baRLatro/blob/main/notebooks/train.ipynb) · [How training works](METHOD.md) · [Tests](tests)

## Two rewards

| Objective | Pays +1 when the agent first clears | Maximum per ante |
|---|---|---:|
| `blind` | Each Small, Big or Boss blind at that ante number | 3 |
| `ante` | The Boss blind at that ante number | 1 |

Each run remembers which slots it has cleared. Suppose the agent beats the Ante 3 boss, buys **Hieroglyph** and beats the Ante 3 boss again. The second clear earns zero in both experiments, even if the boss changes. A Big blind skipped on the first visit can still earn its first point in the blind experiment. **Petroglyph** follows the same rule.

Losing, skipping and shopping pay zero. A boss clear can pay at most one point. A win is recorded at the Ante 8 boss and play continues into endless mode with `end_on_win=False`. A new game starts with an empty record.

## First matched comparison

Each policy trained for **3,932,160 decisions** on CPU. The table covers the same 480 evaluation games at update 128, four per deck and stake. All games finished. These are early progress checks.

| Reward | Mean distinct blinds | Mean completed antes | Mean decisions per game | Wins |
|---|---:|---:|---:|---:|
| [Blind](models/blind/latest.npz) | 9.069 | 2.581 | 87.6 | 0 |
| [Ante](models/ante/latest.npz) | 0.160 | 0.004 | 1,825.1 | 0 |

The blind policy cleared 8.91 more distinct blinds per game at this checkpoint. The ante policy spent 97.4% of its training decisions sorting or swapping and earned only six points in training. Neither policy won in this evaluation sample.

[Matched results](results/progress) · [Training logs](results/training) · [Resumable snapshots](models) · [Comparison design](METHOD.md#evaluation-and-reproducibility)

Use `--models models` in the comparison command below to evaluate these checkpoints, or `--resume models` in the paired trainer to continue both policies.

## Matched training

Each policy has its own network, optimizer, random stream and 240 games. The two sets of parameters and games are identical at initialization. Each update collects 128 decisions in each game slot. That gives **30,720 decisions per policy** and 256 per deck–stake pair. Games continue across updates. The policies have access to all legal actions, including rearrangements, without strategy scripts, shortlists or move caps.

| Setting | Both policies |
|---|---:|
| Discount γ | 0.99 |
| GAE λ | 0.95 |
| PPO clipping ε | 0.20 |
| Minibatch | 2,560 decisions |
| Epochs per update | Up to 3 |
| Training seed | 1,600,042 |

The [method](METHOD.md) covers the observations, legal moves, critic, chip prediction task, PPO objective and evaluation schedule.

## Start from scratch

The [Colab notebook](https://colab.research.google.com/github/hugeson0235/baRLatro/blob/main/notebooks/train.ipynb) runs both experiments on one GPU. For a local installation, use Python 3.12 or later, Git, [rustup](https://rustup.rs/) and a C toolchain. No game installation, art or account is needed to train locally.

```bash
git clone https://github.com/hugeson0235/baRLatro.git
cd baRLatro
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install ".[dev]"
python -m barlatro.pair --device cpu --updates 32 --out runs/paired
```

For GPU training, install a [CUDA-enabled PyTorch build](https://pytorch.org/get-started/locally/) and use `--device cuda`. The Rust simulator runs on CPU. For fast local CPU training see [building for AVX2](METHOD.md#optional-cpu-acceleration).

Each run writes `events.jsonl`, `latest.npz` and `resume.npz` under the `blind/` and `ante/` directories. A new run always starts with random parameters unless you supply `--resume`. To add the same number of updates to both policies, use a new output directory.

```bash
python -m barlatro.pair --resume runs/paired --updates 32 --out runs/continued
```

To train one objective by itself, use `python -m barlatro.train --reward ante --updates 32 --out runs/ante`. Replace `ante` with `blind` for the other reward.

## Evaluate matched games

Use a multiple of 120 games for balanced comparisons. This example runs ten games per deck–stake pair with each agent. The command checks that the two checkpoints have equal decision counts and the same training settings apart from the reward. It then assigns identical deals to both agents and the random baseline.

```bash
python -m barlatro.compare --models runs/paired --start 25000000 --episodes 1200 --random --out runs/evaluation
```

Each policy gets a `games.csv` and a `summary.json`. The combined `paired.csv` and `paired.json` report differences overall and by deck, stake and pair. Positive differences mean the measured quantity was greater with the blind reward. Training points have different meanings in the two experiments.

Long sequences of free moves can make a full-game evaluation slow. You can train without intermediate evaluation using `--validation-games 0`.

## Inspect and verify

```bash
python -m barlatro.evaluate --model runs/paired/blind/latest.npz --deck Painted --stake Gold --episodes 1 --trace runs/game.jsonl
ruff check python tests
cargo fmt --check
cargo clippy --release --locked --all-targets -- -D warnings
cargo test --release --locked
python -m pytest -q
```

The trace shows the chosen actions, the blind slot and whether each clear was new. With the optional [Jackdaw Python extension](https://github.com/TylerFlar/jackdaw-balatro/tree/8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975) installed, `python -m barlatro.replay runs/game.jsonl` independently checks legality, outcomes and reward accounting.

[Third-party notices](THIRD_PARTY_NOTICES.md)
