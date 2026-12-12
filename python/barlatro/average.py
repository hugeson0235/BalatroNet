"""Make a weighted average of checkpoints from one training trajectory."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import torch

from .policy import load_policy, save_policy


@torch.no_grad()
def average(paths: list[Path], out: Path, weights: list[float] | None = None) -> str:
    """Mix related policies on CPU, retaining the parent hashes and step counts.

    Use checkpoints from the same run. Independent policies need not have
    aligned features. The result counts decisions through the latest parent
    once. It is suitable for inference or a fresh optimizer.
    """
    if len(paths) < 2:
        raise ValueError("Supply at least two checkpoints")
    if out.exists():
        raise FileExistsError(out)
    if weights is None:
        weights = [1.0] * len(paths)
    if len(weights) != len(paths) or not all(math.isfinite(w) and w > 0 for w in weights):
        raise ValueError("Specify one positive finite weight per checkpoint")
    total = math.fsum(weights)
    used = 0.0
    parents = []
    result = None
    architecture = None
    seed = None
    for path, weight in zip(paths, weights, strict=True):
        data = path.read_bytes()
        agent, info = load_policy(io.BytesIO(data), upgrade=True)
        signature = (info["format"], info["hidden"], info.get("hardware"), info.get("seed"))
        if info["format"] < 2 or "seed" not in info or "parents" in info:
            raise ValueError("Use original training checkpoints from version 2 or later")
        if result is None:
            result = agent
            architecture = signature
            seed = info["seed"]
        else:
            if signature != architecture:
                raise ValueError("Expected matching models from the same run")
            state = agent.state_dict()
            for name, value in result.state_dict().items():
                value.lerp_(state[name], weight / (used + weight))
        parents.append(
            {
                "sha256": hashlib.sha256(data).hexdigest(),
                "step": info["steps"],
                "weight": weight / total,
            }
        )
        used += weight
    if len({p["sha256"] for p in parents}) != len(paths):
        raise ValueError("Duplicate source checkpoint")
    return save_policy(result, out, max(p["step"] for p in parents), seed=seed, parents=parents)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policies", nargs="+", type=Path)
    parser.add_argument("--weights", nargs="+", type=float, help="Relative weights in input order")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    digest = average(args.policies, args.out, args.weights)
    print(json.dumps({"file": args.out.name, "sha256": digest}, indent=2))


if __name__ == "__main__":
    main()
