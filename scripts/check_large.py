"""Validate a Large snapshot on the chosen device without updating the model."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from barlatro import _native
from barlatro.train import Trainer


def check(device, root):
    if device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit(
                "CUDA unavailable. Check the GPU allocation, driver and PyTorch build."
            )
        print("GPU", torch.cuda.get_device_name(0))
    torch.set_num_threads(3)
    with TemporaryDirectory() as scratch:
        trainer = Trainer.resume(root / "large/resume.npz", scratch, device, 3)
        if (
            trainer.cfg.size != "large"
            or trainer.cfg.curriculum_updates != 32768
            or trainer.updates != int((root / "checkpoint.txt").read_text())
            or trainer.steps != 30720 * trainer.updates
            or len(trainer.optim.state) != len(list(trainer.net.parameters()))
        ):
            raise ValueError("Inconsistent Large checkpoint or optimizer state")
        trainer.net.eval()
        with torch.no_grad():
            obs = torch.as_tensor(trainer.frame[:, _native.META :], device=device)
            values = trainer.net.encode(obs)[2]
            if values.numel() != 240 or not torch.isfinite(values).all().item():
                raise ValueError("Invalid restored network output")
        print(
            f"Restored Large on {device} at update {trainer.updates:,} of 32,768 "
            f"({trainer.steps:,} decisions). Adam and all 240 games loaded. "
            "No training step taken."
        )


if __name__ == "__main__":
    check("cpu" if sys.argv[1] == "cpu-check" else "cuda", Path(sys.argv[2]))
