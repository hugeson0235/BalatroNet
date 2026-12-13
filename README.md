# BalatroNet

Three PPO-Clip policies learn Balatro from scratch in [Jackdaw](https://github.com/TylerFlar/jackdaw-balatro/tree/8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975). Each model has a target of **1,006,632,960 decisions** over 32,768 updates. All three use the same reward and the same White-to-Gold stake curriculum.

[Training method](METHOD.md) · [Colab notebook](https://colab.research.google.com/github/hugeson0235/BalatroNet/blob/main/notebooks/train.ipynb) · [Tests](tests)

| Model | Hidden layers | Trainable parameters |
|---|---:|---:|
| Small | 128 → 128 | 239,438 |
| Medium | 256 → 256 | 494,158 |
| Large | 512 → 512 | 1,101,902 |

## Continue Large on a GPU

This snapshot includes Large at **update 4,821** (148,101,120 decisions), its optimizer and all active games. Use the [GPU transfer guide](GPU.md) to verify the checkpoint and resume training. The commands below for a new run start from scratch.

## Reward

- **+0.01** on the first clear of each Small, Big or Boss blind at a given ante number.
- **+1** on the first victory. A new winning blind therefore pays **1.01**.
- **Zero** for skipped blinds, repeated clears and every action after victory.

Hieroglyph and Petroglyph never reset the record. Even a changed boss at a previously cleared slot pays zero. A skipped slot is still eligible for its first clear. With `end_on_win=False`, play continues after victory. The game can set new records in endless mode without earning more reward. A win after all 24 slots of Antes 1 through 8 pays **1.24 total** for the run.

## Curriculum

Each deck has 16 permanent game slots. Each slot supplies 128 decisions per update, so all 15 decks receive exactly **2,048 decisions each** out of 30,720. A new game uses the current stake assignment. Ongoing games keep their stake until they end.

The first update starts on White. The final update assigns Gold to new games. In between, the eight stake weights follow the degree-seven Bernstein basis. Halfway through training the relative weights from White to Gold are **1, 7, 21, 35, 35, 21, 7**. The [method](METHOD.md) gives the formula and how these weights are distributed across slots.

| Shared setting | Value |
|---|---:|
| Discount γ | 0.99 |
| GAE λ | 0.95 |
| PPO clip ε | 0.20 |
| Minibatch | 2,560 |
| Epochs | Up to 3 |
| Training seed | 1,600,042 |

The objective uses the clipped policy loss, value error and entropy bonus. The network has no chip prediction head. The simulator exposes legal moves without strategy scripts, shortlists or turn caps.

## Train

Use Python 3.12 or newer, Git, a C toolchain and [rustup](https://rustup.rs/). No game installation is required.

```bash
git clone https://github.com/hugeson0235/BalatroNet.git
cd BalatroNet
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install ".[dev,plot]"
python -m barlatro.pair --size all --device cpu --updates 2 --out runs/smoke
```

The smoke test uses the first two updates of the full curriculum. For the complete run, use an empty output directory. The following command runs the three models sequentially within each update.

```bash
OMP_WAIT_POLICY=PASSIVE python -u -m barlatro.pair --size all --device cpu --threads 3 \
  --curriculum-updates 32768 --updates 32768 --checkpoint-every 16 --out runs/bernstein
```

For GPU training use a CUDA-enabled PyTorch build and `--device cuda`. For CPU acceleration see the [native build instructions](METHOD.md#optional-cpu-acceleration).

### Save and continue

Each size has an `events.jsonl` training log, `latest.npz` for inference and `resume.npz` for continuation. The trainer saves after the first update, at the checkpoint interval and at the end. It also preserves milestone snapshots every 512 updates. `checkpoint.txt` records the last update saved for every model. To stop cleanly after the next shared update, create an empty file named `stop` inside the output directory.

```bash
python -m barlatro.pair --size all --device cpu --resume runs/bernstein --out runs/continued
```

Omitting `--updates` on resume runs the remaining curriculum. The snapshot restores the optimizer, sampling stream, active games, stake assignments and reward histories. If a save was interrupted, use a complete directory under `snapshots/` as the resume source.

## Evaluate

Use a saved checkpoint for all three sizes. Evaluation covers all 120 deck–stake combinations equally, regardless of the training curriculum.

```bash
python -m barlatro.compare --models runs/bernstein --episodes 1200 --start 25000000 --random --out runs/evaluation
python scripts/compare_sizes.py --models runs/bernstein --results runs/evaluation
python scripts/plot_training.py --training runs/bernstein --out runs/learning.png
```

The reports include wins, mean reward, decisions per game, distinct blinds and antes cleared, and paired differences between network sizes. `credited_blinds` counts the distinct clears that actually paid the agent.

## Verify

```bash
ruff check python tests scripts
cargo fmt --check
cargo clippy --release --locked --all-targets -- -D warnings
cargo test --release --locked
python -m pytest -q
```

[Third-party notices](THIRD_PARTY_NOTICES.md)
