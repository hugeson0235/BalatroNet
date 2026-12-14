# KCloud 15 fresh-start prompt

Paste this into the coding agent on your SSH connection to KCloud 15 after the current run finishes.

```text
Start one fresh BalatroNet Transformer training run on my assigned KCloud 15 GPU. Check the scheduler, my processes, tmux and GPU usage first. If the previous run or another Transformer run is active, leave it running, report its status and stop here. Preserve all current worktrees, environments, logs and checkpoints. Respect the GPU allocation and site job limits. If there is no usable CUDA allocation, report the blocker and do not fall back to CPU.

Clone only the exact branch Transformer from https://github.com/hugeson0235/BalatroNet.git into a new directory on persistent storage. Record git rev-parse HEAD. Read README.md and METHOD.md. Use an isolated Python 3.12+ environment with compatible CUDA-enabled PyTorch >=2.8,<3 and NumPy. Build and install this checkout with the pinned Rust toolchain using the command "python -m pip install .". Check nvidia-smi and torch.cuda.is_available() inside the allocation. Confirm the installed Transformer has 1,102,680 parameters.

Start from update 0 with fresh weights, Adam state and games. Never load a checkpoint or pass --resume. Use the scheduler if required, or a new detached tmux session on an allocated VM. Choose a unique, empty persistent OUTPUT_DIR. Save stdout and stderr to a separate log outside OUTPUT_DIR. Launch this command once, replacing OUTPUT_DIR with its absolute path.

python -u -m barlatro.pair --size transformer --device cuda --threads 3 --curriculum-updates 32768 --checkpoint-every 16 --validation-games 0 --out OUTPUT_DIR

Preserve all defaults. The run uses 240 games × 128 decisions, minibatches of 7,680, up to 4 epochs, PPO-Clip with gamma 0.99 and GAE lambda 0.95, equal deck coverage and a Bernstein curriculum from White to Gold over 32,768 updates. Check that the only rewards are 0.01 per unique Blind and 1 for the first win, with end_on_win=True and a shared limit of 10 consecutive free moves.

Verify that transformer/events.jsonl begins with a CUDA start at update 0 and has a completed update with finite metrics, 30,720 decisions and 4, 8, 12 or 16 optimizer steps. Check that checkpoint.txt reaches at least 1 and transformer/resume.npz opens with numpy.load(..., allow_pickle=False). Confirm the job is still running. Report the commit, GPU, peak PyTorch allocation, job ID or tmux name, log and output paths, current update, throughput and rough ETA. Leave the job running without continuous monitoring. If startup fails, report the exact failure and preserve its logs.
```
