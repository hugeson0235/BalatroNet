# baRLatro

Train and evaluate a Balatro reinforcement learning agent with PyTorch and [Jackdaw](https://github.com/TylerFlar/jackdaw-balatro). The task is to beat Ante 8 on Red Deck at White Stake. Everything runs inside the simulator. No game installation or game assets are required.

[Open the training notebook in Google Colab](https://colab.research.google.com/github/hugeson0235/baRLatro/blob/main/notebooks/train.ipynb). Choose a T4 GPU. The notebook installs the simulator, verifies the model, plays one game and shows how to train, save and resume a policy.

## Trained policy

The [published policy](models/best.npz) won **3,609 of 4,096 development games (88.1%)**. Its latest contributing checkpoint reached 225,443,840 training decisions on a Colab Tesla T4. These results guide development. The final test deals remain separate.

| Agent | Wins | Win rate | 95% interval | Blinds per game |
|---|---:|---:|---:|---:|
| Trained policy | 3,609 | 88.1% | 87.1% to 89.1% | 24.31 |
| Same move generator without learning | 101 | 2.5% | 2.0% to 3.0% | 10.96 |

The agents played the [same deals](results/development/evaluation.json), starting at seed 21,000,000. Learning improved the win rate by **85.6 percentage points** (paired 95% interval 84.6 to 86.7 points). Both agents finished every game within the decision cap. The [game records](results/development) include every seed and outcome.

The largest source of losses was **Violet Vessel**. The agent lost 83 of its 499 encounters there, accounting for 17.0% of the 487 losses. The [breakdown](results/development/evaluation.json) covers all blinds and action counts.

![Sampled training and greedy validation win rates by stage](results/training.png)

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

## Evaluate and inspect play

Run these commands from the project root. The first command reproduces the paired evaluation. The second prints a game, one decision at a time. Add `--out runs/example.jsonl` to save each decision with its visible cards and Jokers.

```sh
python -m barlatro.evaluate --model models/best.npz --start 21000000 \
    --episodes 4096 --threads 3 --breakdown --record-actions --out runs/development
python -m barlatro.trace --model models/best.npz --seed 21000000
```

Try a small run on CPU and evaluate the resulting policy.

```sh
python -m barlatro.train --device cpu --out runs/smoke --updates 4 \
    --envs 32 --horizon 32 --minibatch 256 --validation 32 --eval-every 2
python -m barlatro.evaluate --model runs/smoke/best.npz \
    --start 21000000 --episodes 64 --out runs/smoke/evaluation
```

## Replay the recorded games

The [action archive](results/development/actions.npz) stores the Jackdaw action table slots for both agents in seed order. Each CSV gives the move count for each game. Replay uses a separate Jackdaw checkout and requires no policy weights, PyTorch or baRLatro native extension. It checks each slot, episode boundary and final outcome. To regenerate an archive, use `--record-actions` with `--out`.

From the baRLatro project root, with [uv](https://docs.astral.sh/uv/) installed, prepare a sibling checkout. Skip the clone if you already have this revision.

```sh
git clone https://github.com/TylerFlar/jackdaw-balatro.git ../jackdaw-balatro
git -C ../jackdaw-balatro checkout --detach 8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975
(cd ../jackdaw-balatro && uv sync --frozen)
PYTHONPATH=python ../jackdaw-balatro/.venv/bin/python -m barlatro.replay results/development
```

## GPU training

```sh
# Fine-tune with fresh seeds and a new optimizer.
python -m barlatro.train --device cuda --out runs/tune --updates 512 \
    --init models/best.npz --seed 9000042 --cuda-graph \
    --learning-rate 0.000115 --entropy 0.004 --validation 512 \
    --eval-every 64 --score-win-weight 256 --win-mix 0.9 --win-warmup 0 --paired-mix 0.18 --symmetric

# Continue from the last validation of that run.
python -m barlatro.train --device cuda --out runs/continued \
    --resume runs/tune/resume.npz --updates 128
```

For a fresh policy, omit `--init`. One default update collects 32,768 decisions across 256 games and optimizes the policy for up to four epochs. The first 512 updates cover 16,777,216 decisions. The Rust simulation runs on CPU threads. The neural network, sampled actions and optimization run on the selected device.

- Set `--seconds` to limit training time. The trainer checks the budget between updates. Validation and checkpoint writes can finish after the cutoff.
- Create an empty file named `STOP` inside the run directory to end the loop after the current update.
- Use a fresh output directory for each run. `--init runs/seed42/best.npz --seed 1000` loads learned weights into a new run with fresh optimizer state and new simulator seeds.
- Copy checkpoints off an ephemeral Colab runtime before releasing it. All checkpoints use NumPy arrays and JSON metadata and can be read with `allow_pickle=False`.

Each run writes `settings.json` and `metrics.jsonl`. Validation saves the following files.

| File | Use |
|---|---|
| `best.npz` | Evaluate the policy with the highest selection score so far. This may be the initial policy. |
| `latest.npz` | Evaluate or fine-tune the most recently validated weights. |
| `resume.npz` | Continue with the run settings, Adam optimizer, random number generators, best model and unfinished games. |
| `best-resume.npz` | Restore the optimizer and games at the best validation so far. Written on improvement. |

Use a new output directory when resuming. Replay reconstructs each active game and checks the resulting observations against the saved digest. Resume with the same code and hardware where possible. GPU math can differ across machines and runs.

Use the [published training snapshot](models/best-resume.npz) to continue directly from the selected weights. This restores the original hyperparameters and game states.

```sh
python -m barlatro.train --device cuda --out runs/restore \
    --resume models/best-resume.npz --updates 128
```

### Compare checkpoints

Select policies on separate development deals. You can also average weights from checkpoints of the same run. The average records its source hashes and uses the latest input step count. Test it alongside its parents before using it as a warm start.

```sh
python -m barlatro.average runs/tune/best.npz runs/tune/latest.npz \
    --weights 3 1 --out runs/mean.npz
python -m barlatro.choose runs/tune/best.npz runs/tune/latest.npz runs/mean.npz \
    --start 27000000 --episodes 2048 --out runs/choice.json
```

If the best and latest files have identical weights and checksums, skip the average. The comparison evaluates each unique file once.

## How the agent learns

Jackdaw supplies game transitions, a player-view observation and the legal action table. The Rust extension selects up to 24 legal choices. It estimates the score for each hand type, compares discard plans and considers purchases, replacements and consumables. It also remembers the visible Joker effects from before Amber Acorn's shuffle and uses them as an estimate. The shuffled order and future draws remain hidden. The agent cannot choose moves omitted by the generator.

A neural network scores each choice using shared weights. It starts with hand-written preferences and learns adjustments with proximal policy optimization (PPO). The progress reward combines Jackdaw's shaped reward with 0.15 per cleared blind. Beginning in stage C a second value estimate predicts the eventual win. The actor mixes separately normalized advantages for progress and winning. Evaluation uses greedy moves and actual game outcomes.

From stage D onward, the agent tracks the next blind while shopping, evaluates upcoming boss costs and estimates how its purchases can strengthen Constellation and Hologram. It still chooses among legal actions based on visible information. The training pass scores only legal choices, while CUDA graph rollouts keep fixed shapes.

Stage E also remembers the last six scores awarded and the most recent score for each hand type. The agent can compare scores it actually achieved with the chips and hands remaining in the current round, the next blind and the upcoming boss. At update zero the new inputs have zero weights. Training can learn how much to use them.

The [checkpoint comparison](results/progress) follows the releases on the same 4,096 development deals.

In a [controlled CPU experiment](results/objective/README.md), three runs started from the same stage B weights. After 192 updates, the run with a 0.55 win mix won 70.6% of 12,288 development games. The progress-only run won 64.8%, and the run with a 0.85 mix won 68.9%. These results use one training seed per setting.

Stage C stopped after update 2,077 when an unfinished game had no legal move. The training totals include the first 2,016 updates, through the last saved checkpoint. Stage D treats such a game as truncated. The trainer keeps the outcome in the statistics and starts a new game in that slot.

The Colab session ended during stage D. We recovered training records through update 1,664 and weights through update 1,408. We saw at least 143 more updates before the session ended. They are excluded from the totals and from the weights used for stage E.

Stage E starts from an equal average of the stage D weights saved at updates 512, 768 and 1,408. On 4,096 development deals starting at seed 23,240,000, this average won 3,630 games (88.6%). The strongest individual checkpoint in that comparison won 3,518 (85.9%). The [three input files and reproduction commands](results/averaging) let you rebuild the average. The [training history](results/history.json) records all ten candidates and their input hashes.

A [second CPU experiment](results/paired) compared three ways of weighting an extra sampled move. With the original one-sided update, a 0.18 mix led after 64 and 128 updates. After 256 updates it won 83.0% of 8,192 games, close to 83.2% for the control. A 0.45 mix won 76.8%.

Stage E uses `--paired-mix 0.18 --symmetric` during training. The policy samples two legal actions independently from the same observation. It commits to the first action before seeing the results. When the actions differ, a temporary copy of the simulator plays the second. The win critic estimates the chance of success after each action and uses the actual result for a game that has ended. The difference adds equal and opposite signals to the scores of the two sampled actions. The first action also receives the advantage estimated from the subsequent trajectory. Only the first action advances the game. Evaluation never tries alternative outcomes.

### Training record

The [training history](results/history.json) covers 238,026,752 sampled decisions and 1,203,140 training games, including one that ended early.

The chart counts all archived training, including work after a checkpoint chosen for transfer. Step numbers track the selected sequence of checkpoints. An average inherits the highest step number of its inputs. The published policy is from stage E, update 0. The published snapshot starts this stage with the selected weights and a fresh optimizer. The history records the settings, source revisions, validation results and transfer comparisons. Each transfer uses the next stage’s move generator and the same deals for all candidates.

| Stage | Hardware | Starting step | New decisions | Games | Validation games | Win weight | Win mix | Paired mix |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | Tesla T4 | New policy | 50,331,648 | 300,997 | 256 | 8 | 0 | 0 |
| B | Tesla T4 | 49,283,072 | 67,108,864 | 350,911 | 512 | 16 | 0 | 0 |
| C | Tesla T4 | 116,391,936 | 66,060,288 | 316,135 | 1,024 | 64 | 0.55 | 0 |
| D | Tesla T4 | 179,306,496 | 54,525,952 | 235,097 | 1,536 | 128 | 0.9 | 0 |
| E | CPU | 225,443,840 | 0 | 0 | 1,536 | 256 | 0.9 | 0.18 |

The selection score is mean blinds cleared plus the win weight times the fraction won. The win mix sets the share of the actor’s advantage that comes from the win objective after warm-up. The paired mix controls how much of that signal comes from comparing two actions. Vouchers such as Hieroglyph can lower the current ante, so winning games can clear more than 24 blinds.

| Split | Seeds | Purpose |
|---|---|---|
| Training | Each stage starts with a distinct range, then uses `TRAIN{lane_seed}_{episode}` strings | Sample moves for PPO |
| Validation | 20,000,000 onward | Rank checkpoints within each stage |
| Development | 21 million to 29 million | Tune the policy and compare transfers |
| Test | 10,000,000 through 10,000,999 | Compare against [Jackdaw reference agents](results/reference/README.md) |
| Holdout | 30,000,000 through 30,009,999 | Estimate the final win rate on fresh deals |

Each evaluation plays one game per seed, ends on the first win and caps episodes at 2,000 decisions. The policy and rules baseline play the same seeds. Win proportions use Wilson 95% intervals. The gains over the rules policy use the paired differences and their normal-approximation 95% intervals. Results characterize this simulator, deck and stake. GPU training can vary across runs.

## Development

```sh
python -m pytest -q
ruff check python tests scripts
cargo test --release --locked
cargo fmt --check
cargo clippy --locked --release -- -D warnings
```

Run `python scripts/verify_results.py` to verify the model, restore the training snapshot on CPU and recompute the paired statistics from the CSV files. Regenerate the learning curve with `python scripts/plot_results.py` after installing `.[plot]`. After source edits, rebuild with `python -m pip install --no-deps --force-reinstall .`. To also run the optional independent replay test, add a built checkout of Jackdaw v1.3.0 to `PYTHONPATH` when running pytest. That test checks choices, observations, episode boundaries and scores against the upstream Python extension.

The simulator dependency is pinned to [Jackdaw v1.3.0](https://github.com/TylerFlar/jackdaw-balatro/tree/8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975). See [third-party notices](THIRD_PARTY_NOTICES.md).
