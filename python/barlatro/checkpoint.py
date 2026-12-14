"""Safe NumPy policy files and portable Adam + active game snapshots."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from . import _native as n
from . import rewards
from .curriculum import OBJECTIVE
from .policy import MODELS, architecture, make_policy, state_input
from .sample import rows

SCHEMA = "barlatro-bernstein-1"
RULES = {
    "action_version": n.ACTION_VERSION,
    "end_on_win": n.END_ON_WIN,
    "max_free_moves": n.MAX_FREE_MOVES,
    "credit": "once_per_ante_number_and_blind_slot_through_first_win",
    "blind_reward": rewards.BLIND / 100,
    "ante_reward": 0.0,
    "win_bonus": rewards.WIN / 100,
    "post_victory_reward": 0.0,
    "curriculum": "bernstein_degree_7",
    "all_targets": True,
}


def observation_id(tr):
    return hashlib.sha256(state_input(tr.net, tr.sim, tr.frame).tobytes()).hexdigest()


def credit_id(tr):
    keys = json.dumps((tr.sim.credited(), tr.sim.reward_state()), separators=(",", ":")).encode()
    return hashlib.sha256(keys).hexdigest()


def write(path, info, arrays):
    tmp = path.with_suffix(".partial")
    meta = np.frombuffer(
        json.dumps(info, allow_nan=False, separators=(",", ":")).encode(), np.uint8
    )
    with tmp.open("wb") as f:
        np.savez_compressed(f, manifest=meta, **arrays)
    tmp.replace(path)


def save(tr):
    meta = {
        "schema": SCHEMA,
        "rules": RULES,
        "settings": asdict(tr.cfg),
        **architecture(tr.cfg.size),
        "updates": tr.updates,
        "steps": tr.steps,
    }
    data = {k: v.detach().cpu().numpy() for k, v in tr.net.state_dict().items()}
    write(tr.out / "latest.npz", meta, data)
    meta.update(
        lr=tr.lr,
        rng=tr.rng.bit_generator.state,
        episodes=tr.sim.episodes(),
        games=tr.sim.games(),
        observation=observation_id(tr),
        credited=credit_id(tr),
    )
    for name, param in tr.net.named_parameters():
        for key, value in tr.optim.state.get(param, {}).items():
            data[f"optim.{name}.{key}"] = value.detach().cpu().numpy()
    write(tr.out / "resume.npz", meta, data)


def metadata(data):
    info = json.loads(data["manifest"].tobytes())
    if info.get("schema") != SCHEMA or info.get("rules") != RULES:
        raise ValueError("Incompatible model or environment")
    if info.get("settings", {}).get("reward") != OBJECTIVE:
        raise ValueError("Missing or invalid reward objective")
    size = info["settings"].get("size")
    if size not in MODELS or any(info.get(k) != v for k, v in architecture(size).items()):
        raise ValueError("Missing or inconsistent model architecture")
    return info


def read(data, key, shape):
    arr = data[key]
    if arr.dtype != np.float32 or arr.shape != shape or not np.isfinite(arr).all():
        raise ValueError("Invalid tensor " + key)
    return torch.from_numpy(arr)


def weights(net, data):
    net.load_state_dict({k: read(data, k, p.shape) for k, p in net.state_dict().items()})


def load(path, device="cpu"):
    with np.load(Path(path), allow_pickle=False) as data:
        info = metadata(data)
        net = make_policy(info["settings"]["size"])
        net.reward = info["settings"]["reward"]
        weights(net, data)
        return net.to(device).eval()


def resume(cls, path, out, device, threads):
    from .train import Settings

    with np.load(Path(path), allow_pickle=False) as data:
        info = metadata(data)
        if "episodes" not in info:
            raise ValueError("A resume archive is required for training")
        if threads is not None:
            info["settings"]["threads"] = threads
        tr = cls(Settings(**info["settings"]), out, device)
        tr.updates = info["updates"]
        if tr.steps != info["steps"] or tr.updates < 0:
            raise ValueError("Inconsistent step count")
        weights(tr.net, data)
        tr.sim = tr._simulator(
            [(count, [(i, e, h) for i, e, h in actions]) for count, actions in info["episodes"]],
            games=[tuple(game) for game in info["games"]],
        )
        tr.frame = rows(tr.sim.observe())
        if observation_id(tr) != info["observation"]:
            raise ValueError("Replay mismatch in saved games")
        if credit_id(tr) != info["credited"]:
            raise ValueError("Replay mismatch in first-clear accounting")
        tr.lr = info["lr"]
        if not 0 < tr.lr <= tr.cfg.learning_rate:
            raise ValueError("Invalid learning rate")
        for group in tr.optim.param_groups:
            group["lr"] = tr.lr
        if tr.updates:
            for name, p in tr.net.named_parameters():
                for field in ("step", "exp_avg", "exp_avg_sq"):
                    v = read(data, f"optim.{name}.{field}", () if field == "step" else p.shape)
                    tr.optim.state[p][field] = v.to(device)
        tr.rng.bit_generator.state = info["rng"]
        return tr
