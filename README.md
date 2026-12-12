# BalatroNet

How do network size and reward timing affect learning in Balatro? Six PPO-Clip agents play [Jackdaw](https://github.com/TylerFlar/jackdaw-balatro/tree/8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975) across **15 decks and eight stakes**.

[Run on Colab](https://colab.research.google.com/github/hugeson0235/BalatroNet/blob/main/notebooks/train.ipynb) · [Training method](METHOD.md) · [Tests](tests)

## Three sizes, two rewards

| Model | Hidden layers | Parameters per policy | Reward experiments |
|---|---:|---:|---|
| Small | 128 → 128 | 239,438 | Blind and Ante |
| Medium | 256 → 256 | 494,158 | Blind and Ante |
| Large | 512 → 512 | 1,101,902 | Blind and Ante |

Every agent begins with random weights, an empty optimizer and 240 fresh games. At each size the two reward experiments start with identical weights. All sizes begin with the same deals and sampling stream. Each agent learns from its own decisions.

- **Blind** pays +1 the first time the agent clears each Small, Big or Boss slot at an ante number.
- **Ante** pays +1 the first time the agent beats the boss at each ante number. Small and Big blinds pay zero.

A replayed blind or ante pays zero after **Hieroglyph** or **Petroglyph**, even if the boss changes. A previously skipped slot remains eligible for its first clear. This record lasts until game over. The Ante 8 boss counts as a win and `end_on_win=False` keeps the run going into endless mode.

## First comparison

Each policy trained on CPU for **3,932,160 decisions** (128 PPO updates). Every policy and the random baseline played the same **12,000 games**, 100 per deck and stake, starting at seed 24,000,000. All games finished. Blinds and antes count distinct clears per game. Maxima can come from different games.

| Policy | Wins | Win rate | Avg. blinds | Avg. antes | Max blinds | Max antes | Decisions / game |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Small · Blind](results/comparison/small/blind/summary.json) | 2 | 0.017% | 8.441 | 2.385 | 25 | 8 | 87.3 |
| [Small · Ante](results/comparison/small/ante/summary.json) | 0 | 0.000% | 0.193 | 0.178 | 6 | 6 | 53.3 |
| [Medium · Blind](results/comparison/medium/blind/summary.json) | 11 | 0.092% | 8.537 | 2.424 | 27 | 9 | 82.2 |
| [Medium · Ante](results/comparison/medium/ante/summary.json) | 0 | 0.000% | 0.276 | 0.275 | 6 | 6 | 76.7 |
| [Large · Blind](results/comparison/large/blind/summary.json) | 12 | 0.100% | 9.401 | 2.688 | 27 | 9 | 94.7 |
| [Large · Ante](results/comparison/large/ante/summary.json) | 12 | 0.100% | 1.629 | 1.629 | 9 | 9 | 48.4 |
| [Random](results/comparison/random/summary.json) | 0 | 0.000% | 0.015 | 0.001 | 2 | 1 | 24.5 |

The **two Large agents each won 12 games**, on different seeds. Large · Blind averaged 2.688 completed antes per game, versus 1.629 for Large · Ante. The latter took about half as many decisions per game. At all three sizes, the Blind reward led to more completed antes per game at this checkpoint.

Across all 12,000 games, Large · Ante cleared just one distinct non-boss blind. Large · Blind cleared 80,555. The [six replay examples](results/comparison/traces/index.csv) show how play differed. In the two Large wins shown, the Blind agent skipped zero blinds and the Ante agent skipped 18. These are selected examples from the evaluation. Jackdaw independently verified every action, reward and outcome in the traces, including decisions after Ante 8.

We trained each configuration once. Confidence intervals measure uncertainty across deals for these particular agents. [All six results](results/comparison/summary.csv) · [Paired size differences](results/comparison/sizes.csv) · Reward differences for [Small](results/comparison/small/paired.csv), [Medium](results/comparison/medium/paired.csv), [Large](results/comparison/large/paired.csv).

![Distinct blind and boss clears per 1,000 training decisions and share of actions used to sort or swap, by size and reward](results/learning.png)

[Training logs and model hashes](results/training) · [Weights and full training snapshots](models)

To evaluate these checkpoints, replace `runs/sizes` with `models` in the comparison commands below. To continue training from these exact games, use `--resume models` and a fresh output folder.

## What stays fixed

Each agent uses 240 game slots, two per deck and stake. It collects 128 decisions per slot, giving **30,720 decisions per update** and 256 per deck–stake pair. The architectures get equal decision budgets. Larger networks take more compute per decision.

| Setting | Value |
|---|---:|
| Discount γ | 0.99 |
| GAE λ | 0.95 |
| PPO clipping ε | 0.20 |
| Value loss coefficient | 0.5 |
| Entropy coefficient | 0.002 |
| Minibatch | 2,560 decisions |
| Epochs per update | Up to 3 |
| Training seed | 1,600,042 |

The loss combines the clipped policy loss, the value error and the entropy bonus. There is no auxiliary prediction loss.

Jackdaw supplies the legal actions. The learner scores every valid target of the sampled action type. It can skip, buy, sell, sort and swap without strategy scripts, move shortlists or turn caps. [The method](METHOD.md) explains the observations and how PPO assigns credit.

## Run all six from scratch

The [Colab notebook](https://colab.research.google.com/github/hugeson0235/BalatroNet/blob/main/notebooks/train.ipynb) runs the experiment on one GPU. For local training use Python 3.12 or newer, Git, a C toolchain and [rustup](https://rustup.rs/). No game installation or assets are required.

```bash
git clone https://github.com/hugeson0235/BalatroNet.git
cd BalatroNet
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install ".[dev]"
python -m barlatro.pair --size all --device cpu --updates 32 --validation-games 0 --out runs/sizes
```

This gives each agent 983,040 decisions. For GPU training install a [CUDA-enabled PyTorch build](https://pytorch.org/get-started/locally/) and use `--device cuda`. For CPU acceleration see [building for AVX2](METHOD.md#optional-cpu-acceleration).

The trainer writes a folder for each size and reward, such as `runs/sizes/medium/ante/`. Each contains `events.jsonl`, the inference model `latest.npz` and a full training snapshot `resume.npz`. To add 32 updates to every agent with the same settings, provide the previous output and an empty destination.

```bash
python -m barlatro.pair --size all --resume runs/sizes --updates 32 --validation-games 0 --out runs/continued
```

For a single size use `--size small`, `--size medium` or `--size large` with `barlatro.pair`. For one agent use `python -m barlatro.train --size medium --reward ante --out runs/one`.

## Compare on the same games

The following commands use identical seeds for all six agents. A multiple of 120 games gives equal coverage. Whole-game evaluations can be slow when a policy spends many turns rearranging cards.

```bash
for size in small medium large
do
  python -m barlatro.compare --models "runs/sizes/$size" --start 25000000 \
    --episodes 1200 --out "runs/evaluation/$size"
done
python -m barlatro.evaluate --random --start 25000000 --episodes 1200 --out runs/evaluation/random
python scripts/compare_sizes.py --models runs/sizes --results runs/evaluation
```

Compare win rates, distinct blinds, completed antes and decisions per game. Each size gets a `paired.csv` and `paired.json` with differences by deck, stake and pair. Each agent has its own game records and summary. `summary.csv` lists all six agents, including per-game averages, maxima and the first seed to match each maximum. The maxima for distinct blinds and antes can come from different games. `sizes.csv` compares larger and smaller networks on the same deals, separately for each reward.

## Verify

```bash
ruff check python tests scripts
cargo fmt --check
cargo clippy --release --locked --all-targets -- -D warnings
cargo test --release --locked
python -m pytest -q
```

For a decision trace add `--trace runs/game.jsonl` to `barlatro.evaluate` with one episode. With the optional [Jackdaw Python extension](https://github.com/TylerFlar/jackdaw-balatro/tree/8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975) installed, `python -m barlatro.replay runs/game.jsonl` independently checks action legality, reward history and game outcomes.

[Third-party notices](THIRD_PARTY_NOTICES.md)
