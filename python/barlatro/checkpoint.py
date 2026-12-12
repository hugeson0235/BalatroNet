"""Portable training snapshots. Use best.npz for inference instead."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from typing import TYPE_CHECKING

import numpy as np
import torch

from ._native import META, Batch
from .policy import unpack

if TYPE_CHECKING:
    from .train import Trainer


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _observation_id(tr: Trainer) -> str:
    # Transition statistics are consumed at the end of the previous rollout.
    return _digest(tr.frame[:, META:].tobytes())


def save_progress(tr: Trainer) -> None:
    """Snapshot immediately after validation, when latest.npz is up to date."""
    current = (tr.out / "latest.npz").read_bytes()
    best = (tr.out / "best.npz").read_bytes()
    info = {
        "version": 1,
        "settings": asdict(tr.cfg),
        "steps": tr.step_count,
        "updates": tr.update_count,
        "initial_steps": tr.initial_steps,
        "initial_sha256": tr.initial_digest,
        "lr": tr.lr,
        "best_summary": tr.best_summary,
        "best_score": tr.best_score,
        "current_digest": _digest(current),
        "best_digest": _digest(best),
        "observation_digest": _observation_id(tr),
        "episodes": tr.sim.episodes(),
    }
    data = {
        "manifest": np.frombuffer(json.dumps(info, allow_nan=False).encode(), np.uint8),
        "current": np.frombuffer(current, np.uint8),
        "cpu_rng": torch.get_rng_state().numpy(),
    }
    if current != best:
        data["best"] = np.frombuffer(best, np.uint8)
    if tr.device.type == "cuda":
        data["cuda_rng"] = torch.cuda.get_rng_state(tr.device).numpy()
    for name, param in tr.model.named_parameters():
        state = tr.optim.state.get(param)
        if state:
            for key in ("step", "exp_avg", "exp_avg_sq"):
                data[f"{name}.{key}"] = state[key].detach().cpu().numpy()
    temp = tr.out / "resume.tmp"
    with temp.open("wb") as f:
        np.savez(f, **data)
    temp.replace(tr.out / "resume.npz")
    # Preserve the exact optimizer and active games behind the best policy.
    if current == best:
        temp.write_bytes((tr.out / "resume.npz").read_bytes())
        temp.replace(tr.out / "best-resume.npz")


def read_manifest(data) -> tuple[dict, bytes, bytes]:
    info = json.loads(data["manifest"].tobytes())
    if info["version"] != 1:
        raise ValueError("Unsupported training snapshot version")
    current = data["current"].tobytes()
    best = data["best"].tobytes() if "best" in data else current
    if _digest(current) != info["current_digest"] or _digest(best) != info["best_digest"]:
        raise ValueError("Policy digest mismatch")
    return info, current, best


def restore_progress(tr: Trainer, data, info: dict, current: bytes, best: bytes) -> None:
    """Replay each unfinished game and verify its observation before continuing."""
    cfg = tr.cfg
    tr.initial_steps, tr.initial_digest = info["initial_steps"], info["initial_sha256"]
    tr.update_count = info["updates"]
    if (
        tr.step_count != info["steps"]
        or tr.step_count != tr.initial_steps + tr.update_count * cfg.envs * cfg.horizon
    ):
        raise ValueError("Inconsistent training step count")
    tr.sim = Batch(
        list(range(cfg.seed, cfg.seed + cfg.envs)),
        threads=cfg.threads,
        episodes=[(n, slots) for n, slots in info["episodes"]],
    )
    tr.frame = unpack(tr.sim.observe())
    if _observation_id(tr) != info["observation_digest"]:
        raise ValueError("Replay did not recover the saved observations")
    tr.best_score = info["best_score"]
    tr.best_summary = info["best_summary"]
    tr.lr = info["lr"]
    if not 0 < tr.lr <= cfg.learning_rate:
        raise ValueError("Invalid saved learning rate")
    for group in tr.optim.param_groups:
        group["lr"] = tr.lr
    if tr.update_count:
        for name, param in tr.model.named_parameters():
            for key in ("step", "exp_avg", "exp_avg_sq"):
                value = torch.from_numpy(data[f"{name}.{key}"])
                expected = () if key == "step" else param.shape
                if (
                    value.shape != expected
                    or value.dtype != torch.float32
                    or not torch.isfinite(value).all()
                ):
                    raise ValueError(f"Invalid Adam state for {name}.{key}")
                tr.optim.state[param][key] = value.to(tr.device)
    torch.set_rng_state(torch.from_numpy(data["cpu_rng"]))
    if tr.device.type == "cuda" and "cuda_rng" in data:
        torch.cuda.set_rng_state(torch.from_numpy(data["cuda_rng"]), tr.device)
    (tr.out / "latest.npz").write_bytes(current)
    (tr.out / "best.npz").write_bytes(best)
    tr.settings.update(
        initial_steps=tr.initial_steps,
        initial_sha256=tr.initial_digest,
        resumed_at_step=tr.step_count,
        resumed_sha256=info["current_digest"],
    )
    (tr.out / "settings.json").write_text(json.dumps(tr.settings, indent=2) + "\n")
    tr.record("resume", best=tr.best_summary)
    save_progress(tr)
