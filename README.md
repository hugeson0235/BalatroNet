# baRLatro

Train and evaluate a Balatro reinforcement learning agent with PyTorch and [Jackdaw](https://github.com/TylerFlar/jackdaw-balatro). The task is to beat Ante 8 on Red Deck at White Stake. Everything runs inside the simulator. No game installation or game assets are required.

[Open the training notebook in Google Colab](https://colab.research.google.com/github/hugeson0235/baRLatro/blob/main/notebooks/train.ipynb). Choose a T4 GPU. The notebook installs the simulator, checks the model checksum and shows how to train and download a policy.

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

The [first GPU checkpoint](models/best.npz) was trained on a Colab Tesla T4 for 7,340,032 decisions. On 2,048 development deals it cleared 19.23 blinds per game and won 424 games (20.7%). These deals are used for development. The [training record](results/history.json) includes the model checksum, settings and validation history. A separate [CPU reference](results/reference/README.md) uses the upstream training example.

Evaluate this checkpoint from the project root.

```sh
python -m barlatro.evaluate --model models/best.npz --start 21000000 \
    --episodes 2048 --out runs/development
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
python -m barlatro.train --device cuda --out runs/seed42 --updates 512
```

One default update collects 32,768 decisions across 256 games and optimizes the policy for up to four epochs. The first 512 updates cover 16,777,216 decisions. The Rust simulation runs on CPU threads. The neural network, sampled actions and optimization run on the selected device.

- Set `--seconds` to limit training time. The trainer checks the budget between updates. Validation and checkpoint writes can finish after the cutoff.
- Create an empty file named `STOP` inside the run directory to end the loop after the current update.
- Use a fresh output directory for each run. `--init runs/seed42/best.npz --seed 1000` loads learned weights into a new run with fresh optimizer state and new simulator seeds.
- Copy checkpoints off an ephemeral Colab runtime before releasing it. The compressed NumPy files contain model weights and metadata. Loading them requires no pickled Python objects.

Each run writes `settings.json`, `metrics.jsonl`, `best.npz` and `latest.npz`. The last two are updated on validation. The initial policy can remain the best in a short experiment.

## Agent and evaluation

Jackdaw supplies the rules, the player's observation, action table and transitions. The native extension constructs up to 24 candidates from the legal table, retaining one estimated play per hand type, several discard plans, purchases, consumables and other decisions. Candidate construction uses visible cards, public counts and known effects. The agent cannot choose omitted legal moves. It does not simulate future draws to select actions.

A shared network scores all candidates. The initial actor follows hand-written scores. Proximal policy optimization (PPO) learns changes to these scores and a state-value function. The reward combines Jackdaw's shaped reward with an extra 0.15 per blind cleared. Evaluation uses actual outcomes and greedy choices.

| Split | Seeds | Purpose |
|---|---|---|
| Training | 42 through 297 at first reset, then unique training strings per lane | Sampled actions for PPO |
| Validation | 20,000,000 through 20,000,255 | Select by mean blinds cleared + 8 × win rate |
| Test | 10,000,000 through 10,000,999 | Fixed comparison with Jackdaw example agents |

Each evaluation plays one game per seed, ends on the first win and caps episodes at 2,000 decisions. The policy and rules baseline play the same seeds. Reported blind gain uses the paired difference and its normal-approximation 95% interval. Results characterize this simulator, deck and stake. GPU training can vary across runs.

## Development

```sh
python -m pytest -q
ruff check python tests
cargo fmt --check
cargo clippy --locked --release -- -D warnings
```

After source edits, rebuild with `python -m pip install --no-deps --force-reinstall .`. To also run the optional independent replay test, add a built checkout of Jackdaw v1.3.0 to `PYTHONPATH` when running pytest. That test checks choices, observations, episode boundaries and scores against the upstream Python extension.

The simulator dependency is pinned to [Jackdaw v1.3.0](https://github.com/TylerFlar/jackdaw-balatro/tree/8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975). See [third-party notices](THIRD_PARTY_NOTICES.md).
