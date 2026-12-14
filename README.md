# BalatroNet

BalatroNet trains a policy to play Balatro using PPO-Clip and generalized advantage estimation (GAE). The [Jackdaw simulator](https://github.com/TylerFlar/jackdaw-balatro/tree/8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975) supplies legal actions across all 15 decks and eight stakes.

[Training method](METHOD.md) · [Colab notebook](https://colab.research.google.com/github/hugeson0235/BalatroNet/blob/main/notebooks/train.ipynb) · [Tests](tests) · [Third-party notices](THIRD_PARTY_NOTICES.md)

## Rewards

| First occurrence in a run | Reward |
|---|---:|
| Clear a Small, Big or Boss Blind at a given Ante | +0.01 |
| Win the run | +1.00 |

A Boss Blind pays the same **0.01** as any other Blind. The win bonus brings the winning clear to **1.01**. Clearing all 24 Blinds through Ante 8 earns **1.24** in total.

Skipping a Blind earns zero. Hieroglyph and Petroglyph preserve the record of cleared slots, even if the boss changes. With `end_on_win=True`, the winning move earns its full reward and ends the game immediately. The next decision in that training slot starts a fresh game.

## Free moves

Joker swaps, hand-card swaps and hand sorts share Jackdaw's limit of **10 consecutive free moves**. Each sort or continuous drag counts once. The agent can finish the tenth drag. Playing, discarding or taking any other non-free action resets the count. All legal play and discard combinations remain available.

## Train Large on a GPU

Use Python 3.12+, Git, a C toolchain and [rustup](https://rustup.rs/). The repository pins the Rust toolchain. In the virtual environment below, install a [CUDA build of PyTorch](https://pytorch.org/get-started/locally/) compatible with your GPU driver.

```bash
git clone --depth 1 --branch main https://github.com/hugeson0235/BalatroNet.git
cd BalatroNet
python3 -m venv .venv
source .venv/bin/activate
# Install CUDA-enabled PyTorch here, then build BalatroNet.
python -m pip install .
python -c 'import torch; print(torch.cuda.get_device_name(0))'
```

Start with an empty output directory. Resuming requires a checkpoint with the same rewards and free-move limit. The trainer saves after the first update and every 16 updates thereafter.

```bash
python -u -m barlatro.pair --size large --device cuda --out runs/large
```

## Training settings

Large uses two 512-unit hidden layers. Small and Medium use two layers of 128 and 256 units respectively. Select a model with `--size small`, `medium` or `large`. Use `--size all` to train all three sequentially within each update.

Each update collects **30,720 new decisions** from 240 parallel game slots, with 128 decisions per slot and 16 slots per deck. Each epoch shuffles all 30,720 decisions into 4 minibatches of 7,680. PPO takes one optimizer step per minibatch, up to 16 steps per rollout.

A degree-seven Bernstein curriculum blends the eight stakes from White to Gold over **32,768 updates**, totaling **1,006,632,960 decisions per model**.

| Parameter | Value |
|---|---:|
| Discount γ | 0.99 |
| GAE λ | 0.95 |
| PPO clip ε | 0.20 |
| Minibatch | 7,680 |
| Epochs per update | Up to 4 |
