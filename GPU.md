# Continue Large on a Linux GPU

The CPU run stopped cleanly after update **4,821** with **148,101,120 decisions**. Its last full save is `resume/large/resume.npz`. The first GPU update should be **4,822**. The training target remains 32,768 updates, or 1,006,632,960 decisions. Only Large (512 → 512) resumes.

## Get the checkpoint

Run these commands on your assigned server. Use the GPU allocation and job scheduler specified by your administrator. A login node may have no GPU. If the server already has a training directory, check for progress there before creating another run.

```bash
git clone --depth 1 --branch large-kcloud-1 https://github.com/hugeson0235/BalatroNet.git BalatroNet-Large
cd BalatroNet-Large
sha256sum --check --quiet SHA256SUMS
nvidia-smi
```

The tag includes the training code and its portable CPython extension for x86-64 Linux with glibc 2.28 or newer. The simulator was built from the repository's Rust source for the Python 3.12 stable ABI. The [dependency notices](THIRD_PARTY_NOTICES.md) apply. No local Rust build is needed on that platform.

Use your allocated environment's CPython 3.12 or newer with NumPy 1.26 to below 3 and CUDA-enabled PyTorch 2.8 to below 3. If you need to install them, activate a personal virtual environment and use the [PyTorch installation selector](https://pytorch.org/get-started/locally/) for the driver on your server. Avoid changing system drivers. To select a Python executable, set `export PYTHON=/path/to/python` or activate your environment and use the command below.

```bash
export PYTHON="$(command -v python3)"
bash run.sh check
```

The check validates SHA-256 hashes and CUDA availability, restores the model and Adam state, replays all 240 active games and checks reward accounting. It runs a forward pass without training. Allow time for the game histories to replay. An offline CPU check is available with `bash run.sh cpu-check`. Training requires CUDA.

## Start once

On a dedicated GPU VM with tmux, run the following from this directory after the check succeeds.

```bash
tmux new-session -d -s balatronet-large -c "$PWD" -e "PYTHON=$PYTHON" 'bash run.sh start'
tail -f runs/from-4821.log
```

If your tmux version lacks `-e`, open an interactive session with `tmux new -s balatronet-large`, activate the same Python environment there, and run `bash run.sh start`. On a scheduled cluster, use the site's GPU job submission process to execute `bash run.sh start` from this directory with the same environment. Respect the allocation's time and resource limits.

The log should identify CUDA, the restored update and the target. Confirm `runs/from-4821/checkpoint.txt` reaches at least 4822. The trainer saves after its first new update, every 16 updates and at shutdown. Press Ctrl+C to exit `tail`. It leaves the detached tmux job running.

The original [PPO-Clip method](METHOD.md) and White-to-Gold curriculum continue from the checkpoint. CPU and GPU floating-point results can differ. The launcher does not reset the optimizer, start a new curriculum or train Small or Medium.

## Pause and resume

To finish the current update and save, run `touch runs/from-4821/stop` in another shell from the project directory. Wait until the trainer exits. If the allocation ends unexpectedly, use the latest complete save in persistent storage.

```bash
bash run.sh check runs/from-4821
bash run.sh start runs/from-4821
```

Launch the second command in tmux or your GPU job. The output directory name uses the restored update, so future resumes should use the newest verified directory. The launcher refuses to reuse an existing output directory. The original download stays unchanged.

## Prompt for an agent on the server

> Continue only BalatroNet Large on my assigned GPU. Check for an existing run first. If this is the first transfer, clone https://github.com/hugeson0235/BalatroNet.git with depth 1 at tag large-kcloud-1 and follow GPU.md. Use a compatible user environment, verify CUDA with bash run.sh check, then launch bash run.sh start through the required scheduler or in tmux on a dedicated VM. Resume from update 4821 with 148,101,120 decisions, or a verified newer local checkpoint. Preserve all settings and the 32,768-update target. Do not start from scratch or fall back to CPU. Confirm a new checkpoint beyond the restored update, then report the GPU, session or job ID, update, checkpoint path and ETA. Leave it running without continuous monitoring.
