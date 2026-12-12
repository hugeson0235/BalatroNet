# BalatroNet

How do network size and reward timing affect learning in Balatro? Six PPO-Clip agents play [Jackdaw](https://github.com/TylerFlar/jackdaw-balatro/tree/8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975) across **15 decks and eight stakes**.

[Run on Colab](https://colab.research.google.com/github/hugeson0235/BalatroNet/blob/main/notebooks/train.ipynb) · [Training method](METHOD.md) · [Tests](tests)

## Three sizes, two rewards

| Model | Hidden layers | Parameters per policy | Reward experiments |
|---|---:|---:|---|
| Small | 128 → 128 | 247,215 | Blind and Ante |
| Medium | 256 → 256 | 508,079 | Blind and Ante |
| Large | 512 → 512 | 1,128,111 | Blind and Ante |

Every agent begins with random weights, an empty optimizer and 240 fresh games. At each size the two reward experiments start with identical weights. All sizes begin with the same deals and sampling stream. Each agent learns from its own decisions.

- **Blind** pays +1 the first time the agent clears each Small, Big or Boss slot at an ante number.
- **Ante** pays +1 the first time the agent beats the boss at each ante number. Small and Big blinds pay zero.

A replayed blind or ante pays zero after **Hieroglyph** or **Petroglyph**, even if the boss changes. A previously skipped slot remains eligible for its first clear. This record lasts until game over. The Ante 8 boss counts as a win and `end_on_win=False` keeps the run going into endless mode.

## First comparison

Each policy trained on CPU for **3,932,160 decisions** (128 PPO updates). Every policy and the random baseline played the same **12,000 games**, 100 per deck and stake, starting at seed 24,000,000. All games finished. Blinds and antes count distinct clears per game. Maxima can come from different games.

| Policy | Wins | Win rate | Avg. blinds | Avg. antes | Max blinds | Max antes | Decisions / game |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Small · Blind](results/comparison/small/blind/summary.json) | 4 | 0.033% | 8.399 | 2.362 | 25 | 8 | 88.4 |
| [Small · Ante](results/comparison/small/ante/summary.json) | 5 | 0.042% | 1.360 | 1.357 | 8 | 8 | 63.8 |
| [Medium · Blind](results/comparison/medium/blind/summary.json) | 12 | 0.100% | 8.964 | 2.554 | 26 | 8 | 98.9 |
| [Medium · Ante](results/comparison/medium/ante/summary.json) | 0 | 0.000% | 0.831 | 0.828 | 7 | 6 | 57.0 |
| [Large · Blind](results/comparison/large/blind/summary.json) | 7 | 0.058% | 8.389 | 2.373 | 27 | 9 | 96.0 |
| [Large · Ante](results/comparison/large/ante/summary.json) | 1 | 0.008% | 1.407 | 1.406 | 8 | 8 | 56.5 |
| [Random](results/comparison/random/summary.json) | 0 | 0.000% | 0.015 | 0.001 | 2 | 1 | 24.5 |

**Medium · Blind** won 12 of 12,000 games, the most at this checkpoint. Each Blind agent cleared more antes per game than its same-size Ante counterpart. The biggest gap was at Medium, with 2.554 versus 0.828. Wins were rare, so the lead in wins alone is weak evidence for choosing a network size.

The reward changed how agents played. Medium · Blind cleared 6.41 distinct non-boss slots per game on average. Medium · Ante cleared 0.003. The two winning [Ante examples](results/comparison/traces/index.csv) each skipped 18 blinds. These six selected traces replayed successfully in Jackdaw, including decisions after winning. The table above counts every game once.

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
| Minibatch | 2,560 decisions |
| Epochs per update | Up to 3 |
| Training seed | 1,600,042 |

Jackdaw supplies the legal actions. The learner scores every valid target of the sampled action type. It can skip, buy, sell, sort and swap without strategy scripts, move shortlists or turn caps. [The method](METHOD.md) explains observations, the auxiliary chip prediction task and how PPO assigns credit.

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

Compare win rates, distinct blinds, completed antes and decisions per game. Each size gets a `paired.csv` and `paired.json` with differences by deck, stake and pair. Each agent has its own game records and summary. `summary.csv` lists all six agents, including per-game averages, maxima and the first seed to match each maximum. `sizes.csv` compares larger and smaller networks on the same deals, separately for each reward.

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
