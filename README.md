# BalatroNet · Transformer

BalatroNet learns to win games in [Jackdaw](https://github.com/TylerFlar/jackdaw-balatro/tree/8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975) with PPO-Clip and generalized advantage estimation (GAE). This branch trains a **1,102,680-parameter Transformer** across all 15 decks and eight stakes.

[Start on KCloud 15](KCLOUD15.md) · [Colab notebook](https://colab.research.google.com/github/hugeson0235/BalatroNet/blob/Transformer/notebooks/train.ipynb) · [Training method](METHOD.md) · [Model](python/barlatro/transformer.py) · [Tests](tests) · [Third-party notices](THIRD_PARTY_NOTICES.md)

## What the model sees

Each decision gets one global token plus one token for every card in hand, Joker, consumable, shop entry and pack card. The sequence grows with the inventory. A hand of 13 cards gets 13 hand tokens. Face-down cards retain their positions while their identities stay hidden. Padding is masked.

| Component | Configuration |
|---|---|
| Encoder | 4 bidirectional, pre-LayerNorm Transformer blocks |
| Attention | 128 dimensions, 4 heads of 32 dimensions each |
| Feed-forward network | 128 → 512 → 128, GELU, zero dropout |
| Order | Sinusoidal position within each area |
| Policy | 23 masked action types, then a 64-dimensional query over legal targets |
| Critic | One scalar value from the global token |

The policy scores every legal target of the sampled type. A ten-card hand with no forced selection has **637** possible plays. The model learns which subsets to play or discard and how to order cards and Jokers. There is no hand-ranking heuristic or auxiliary chip prediction loss.

## Start a fresh GPU run

Use a separate checkout and output directory. On KCloud 15, wait until the previous run has finished and the GPU allocation is available. The [SSH prompt](KCLOUD15.md) includes launch and verification instructions.

Install Git, a C toolchain, [rustup](https://rustup.rs/) and Python 3.12 or newer. The repository pins Rust and Jackdaw. Inside the new environment, install a [CUDA build of PyTorch](https://pytorch.org/get-started/locally/) compatible with the allocated GPU and driver.

```bash
git clone --single-branch --branch Transformer https://github.com/hugeson0235/BalatroNet.git BalatroNet-Transformer
cd BalatroNet-Transformer
python3 -m venv .venv
source .venv/bin/activate
# Install CUDA-enabled PyTorch (>=2.8, <3) in this environment first.
python -m pip install .
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'
```

Run the following inside the GPU allocation using a persistent path for `OUT`. Use a new tmux session on a dedicated VM or the site's job scheduler on a managed cluster.

```bash
OUT="$PWD/runs/transformer-$(date +%Y%m%d-%H%M%S)"
python -u -m barlatro.pair --size transformer --device cuda --threads 3 \
  --curriculum-updates 32768 --checkpoint-every 16 --validation-games 0 \
  --out "$OUT"
```

A fresh run starts at update 0 on White stake. The trainer saves after update 1, every 16 updates and on a clean stop. Milestone backups are under `$OUT/snapshots`. Check progress from another shell with the same `OUT` path.

```bash
cat "$OUT/checkpoint.txt"
tail -n 1 "$OUT/transformer/events.jsonl"
```

The event log includes decisions per second, optimizer steps (`batches`), rewards, wins, KL divergence and peak PyTorch GPU allocation in bytes. The console estimates remaining hours. To stop after the current update, create `$OUT/stop`. To continue a saved Transformer run, add `--resume "$OUT"` and set `--out` to a **new** directory. The trainer restores model weights, Adam state, random streams and unfinished games.

## Rewards and legal moves

| Event | Reward |
|---|---:|
| First clear of a given Ante and Blind slot (Small, Big or Boss) | +0.01 |
| First win, added to the winning clear | +1.00 |
| Skips, repeated clears and Ante progression | 0 |

The winning Boss Blind pays **1.01** and ends the game immediately (`end_on_win=True`). Clearing all 24 Blinds through Ante 8 earns 1.24. Hieroglyph and Petroglyph preserve the record of cleared slots. There are no post-victory rewards.

Jackdaw permits **10 consecutive free moves** across hand swaps, Joker swaps and sorts. A continuous drag counts once and may finish after the tenth move. Any non-free action resets the count.

## Training settings

One rollout contains **30,720 decisions** from 240 games × 128 decisions. Each deck contributes 16 slots. A degree-seven Bernstein curriculum shifts new games from White to Gold across **32,768 rollout updates**, totaling **1,006,632,960 decisions**.

| Setting | Value |
|---|---:|
| Minibatch size | 7,680 |
| Minibatches per epoch | 4 |
| Epochs per rollout | Up to 4 with KL early stopping |
| Optimizer steps per rollout | 4, 8, 12 or 16 |
| Discount γ / GAE λ | 0.99 / 0.95 |
| PPO clip / target KL | 0.20 / 0.012 |
| Adam learning rate | Adaptive, up to 0.0005 |
| Value / entropy coefficients | 0.5 / 0.002 |
| Maximum gradient norm | 1.0 |

## Plot or evaluate a checkpoint

Install the optional plotting dependency with `python -m pip install matplotlib`. To chart Blind clears, wins, stakes and rewards, run the following from the repository.

```bash
python scripts/plot_training.py --training "$OUT" --out "$OUT/training.png"
```

To evaluate across all 120 deck–stake pairs, run the saved policy on a separate set of deals.

```bash
python -m barlatro.evaluate --device cuda --model "$OUT/transformer/latest.npz" \
  --episodes 1200 --out "$OUT/eval-1200"
```

This evaluates ten games per deck–stake pair. Use a fresh report directory for each evaluation. For comparisons, `barlatro.pair` also accepts `--size small`, `medium`, `large` and `all` (the three MLP baselines). The Transformer has 778 more parameters than Large. Their checkpoints use different architectures.
