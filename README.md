# baRLatro

Train and evaluate a Balatro reinforcement learning agent with PyTorch and [Jackdaw](https://github.com/TylerFlar/jackdaw-balatro). The task is to beat Ante 8 on Red Deck at White Stake. Everything runs inside the simulator. No game installation or game assets are required.

[Open the training notebook in Google Colab](https://colab.research.google.com/github/hugeson0235/baRLatro/blob/main/notebooks/train.ipynb). Choose a T4 GPU. The notebook installs the simulator, verifies the model, plays one game and shows how to train, save and resume a policy.

## Quick start

Use Python 3.12 or newer, [rustup](https://rustup.rs/), a C toolchain and Git. The Rust version and the Jackdaw commit are pinned. On Linux, create an isolated environment and install the package.

```sh
git clone https://github.com/hugeson0235/baRLatro.git
cd baRLatro
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install ".[dev]"
```

For a CPU-only installation on Linux, install the [CPU build of PyTorch](https://pytorch.org/get-started/locally/) before the last command. For GPU training, use a CUDA-enabled PyTorch build. The GPU trainer checks for CUDA and exits if it is unavailable.

## Trained policy

The [GPU policy](models/best.npz) has learned from **53,477,376 decisions** on a Colab Tesla T4. It won **2,122 of 4,096 development games (51.8%)** and cleared 22.57 blinds per game. These are intermediate results used during development.

| Agent | Wins | Win rate | Blinds per game |
|---|---:|---:|---:|
| Trained policy | 2,122 | 51.8% | 22.57 |
| Same move generator without learning | 9 | 0.2% | 9.09 |

Both agents play the [same deals](results/development/evaluation.json), beginning with seed 21,000,000. Every game finished within the decision cap. See the [per-game results](results/development), [training history](results/history.json) and separate [Jackdaw CPU reference](results/reference/README.md).

![Sampled training and greedy validation win rates by training stage](results/training.png)

Vouchers such as Hieroglyph can lower the current ante, so a winning game can clear more than 24 blinds. The chart counts every training decision, including training after a selected checkpoint. Stage A ran for 50,331,648 decisions. Stage B started from the higher-scoring of the last two stage A checkpoints, selected over 2,048 comparison games with the updated move generator. The published checkpoint is from stage B at update 128.

Evaluate this checkpoint from the project root. To inspect a game, use `trace` to print the decisions or add `--out runs/example.jsonl` to save details including the visible cards and Jokers.

```sh
python -m barlatro.evaluate --model models/best.npz --start 21000000 \
    --episodes 4096 --out runs/development
python -m barlatro.trace --model models/best.npz --seed 21000004
```

Try a small run on CPU and evaluate the resulting policy.

```sh
python -m barlatro.train --device cpu --out runs/smoke --updates 4 \
    --envs 32 --horizon 32 --minibatch 256 --validation 32 --eval-every 2
python -m barlatro.evaluate --model runs/smoke/best.npz \
    --start 21000000 --episodes 64 --out runs/smoke/evaluation
```

## GPU training

```sh
# Fine-tune with fresh seeds and a new optimizer.
python -m barlatro.train --device cuda --out runs/tune --updates 512 \
    --init models/best.npz --seed 800000 --cuda-graph \
    --learning-rate 0.0002 --entropy 0.013 --validation 512 \
    --eval-every 64 --score-win-weight 16

# Continue from the last validation of that run.
python -m barlatro.train --device cuda --out runs/continued \
    --resume runs/tune/resume.npz --updates 128
```

For a fresh policy, omit `--init`. One default update collects 32,768 decisions across 256 games and optimizes the policy for up to four epochs. The first 512 updates cover 16,777,216 decisions. The Rust simulation runs on CPU threads. The neural network, sampled actions and optimization run on the selected device.

- Set `--seconds` to limit training time. The trainer checks the budget between updates. Validation and checkpoint writes can finish after the cutoff.
- Create an empty file named `STOP` inside the run directory to end the loop after the current update.
- Use a fresh output directory for each run. `--init runs/seed42/best.npz --seed 1000` loads learned weights into a new run with fresh optimizer state and new simulator seeds.
- Copy checkpoints off an ephemeral Colab runtime before releasing it. All checkpoints use NumPy arrays and JSON metadata and can be read with `allow_pickle=False`.

Each run writes `settings.json` and `metrics.jsonl`. Validation also updates three files.

| File | Use |
|---|---|
| `best.npz` | Evaluate the policy with the highest selection score so far. This may be the initial policy. |
| `latest.npz` | Evaluate or fine-tune the most recently validated weights. |
| `resume.npz` | Continue with the run settings, Adam optimizer, random number generators, best model and unfinished games. |

Use a new output directory when resuming. Replay reconstructs each active game and checks the resulting observations against the saved digest. Resume with the same code and hardware where possible. GPU math can differ across machines and runs.

## Agent and evaluation

Jackdaw supplies the rules, the player's observation, action table and transitions. The native extension constructs up to 24 candidates from the legal table, retaining one estimated play per hand type, several discard plans, purchases, consumables and other decisions. Candidate construction uses visible cards, public counts and estimated effects. Extra signals include Joker order, boss abilities, upcoming tags, hand levels and interest on remaining cash. The agent cannot choose omitted legal moves. It does not simulate future draws to select actions.

A shared network scores all candidates. The initial actor follows hand-written scores. Proximal policy optimization (PPO) learns changes to these scores and a state-value function. The reward combines Jackdaw's shaped reward with an extra 0.15 per blind cleared. Evaluation uses actual outcomes and greedy choices.

| Split | Seeds | Purpose |
|---|---|---|
| Training | Each stage starts with a distinct range, then uses `TRAIN{lane_seed}_{episode}` strings | Sampled actions for PPO |
| Validation | 20,000,000 onward | Select by mean blinds cleared + a weighted win rate. Stage A uses 256 games and weight 8. Stage B uses 512 games and weight 16. |
| Development | Deals in the 21 million to 29 million range | Tune the agent and compare candidate policies |
| Test | 10,000,000 through 10,000,999 | Fixed comparison with Jackdaw example agents |

Each evaluation plays one game per seed, ends on the first win and caps episodes at 2,000 decisions. The policy and rules baseline play the same seeds. Win proportions use Wilson 95% intervals. The gains over the rules policy use the paired differences and their normal-approximation 95% intervals. Results characterize this simulator, deck and stake. GPU training can vary across runs.

## Development

```sh
python -m pytest -q
ruff check python tests scripts
cargo test --release --locked
cargo fmt --check
cargo clippy --locked --release -- -D warnings
```

Run `python scripts/verify_results.py` to check the published weights against the training record and recompute the paired statistics from the CSV files. Regenerate the learning curve with `python scripts/plot_results.py` after installing `.[plot]`. After source edits, rebuild with `python -m pip install --no-deps --force-reinstall .`. To also run the optional independent replay test, add a built checkout of Jackdaw v1.3.0 to `PYTHONPATH` when running pytest. That test checks choices, observations, episode boundaries and scores against the upstream Python extension.

The simulator dependency is pinned to [Jackdaw v1.3.0](https://github.com/TylerFlar/jackdaw-balatro/tree/8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975). See [third-party notices](THIRD_PARTY_NOTICES.md).
