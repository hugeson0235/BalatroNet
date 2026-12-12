"""A masked residual actor and a state-value head for Jackdaw decisions."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from ._native import ACTION_VERSION, CENTERS, META, OPTIONS, STATE, WIDTH

FORMAT = 1
ROW = META + STATE + OPTIONS * WIDTH
FEATURES = ROW - META


def unpack(buffer: bytearray) -> np.ndarray:
    return np.frombuffer(buffer, dtype=np.float32).reshape(-1, ROW)


def split(x: Tensor) -> tuple[Tensor, Tensor]:
    return x[:, :STATE], x[:, STATE:].reshape(-1, OPTIONS, WIDTH)


def prior(x: Tensor) -> Tensor:
    """Scores of the untrained rules policy, restricted to legal options."""
    _, moves = split(x)
    return moves[:, :, 4].masked_fill(moves[:, :, 0] == 0, -1e9)


class Policy(nn.Module):
    """Use the same scoring network for every candidate, regardless of its slot.

    Identity embeddings are shared between owned items, the shop, packs, and
    candidate targets. The initial actor reproduces the hand-crafted prior.
    """

    def __init__(self, hidden: int = 256):
        super().__init__()
        self.hidden = hidden
        self.item = nn.Embedding(CENTERS + 1, 16, padding_idx=0)
        self.kind = nn.Embedding(23, 12)
        self.combo = nn.Embedding(17, 8, padding_idx=0)
        self.boss = nn.Embedding(32, 8, padding_idx=0)
        self.state = nn.Sequential(
            nn.Linear(614 + 3 + 8 + 8 * 16 + 1 + 28, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.query = nn.Linear(hidden, 96)
        self.key = nn.Linear(12 + 16 + 8 + 28, 96)
        self.score = nn.Sequential(nn.SiLU(), nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 1))
        self.value = nn.Sequential(nn.Linear(hidden, 128), nn.SiLU(), nn.Linear(128, 1))
        for layer in (self.score[-1], self.value[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        scale = torch.ones(614)
        scale[[12, 18, 19, 27, 28]] = torch.tensor([0.2, 0.08, 0.08, 0.2, 0.2])
        for column in (1, 2, 3):
            scale[30 + column : 90 : 5] = 0.15
        scale[223:226] = 0.1
        scale[609:614] = torch.tensor([1 / 8, 1 / 5, 1 / 2, 1 / 10, 1 / 5])
        self.register_buffer("scale", scale)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        state, moves = split(x)
        legal = moves[:, :, 0] > 0
        ids = self.item(state[:, 614:636].long())
        # Preserve joker order. Other inventory groups are pooled separately.
        inventory = torch.cat(
            (ids[:, :5].flatten(1), ids[:, 5:7].sum(1), ids[:, 7:17].sum(1), ids[:, 17:].sum(1)), 1
        )
        boss = self.boss(state[:, 636].long())
        continuous = moves[:, :, 4:].clamp(-8, 8)
        summary = continuous.amax(1)
        features = torch.cat(
            (
                (state[:, :614] * self.scale).clamp(-5, 5),
                state[:, 637:640],
                boss,
                inventory,
                legal.sum(1, keepdim=True).float() / OPTIONS,
                summary,
            ),
            1,
        )
        h = self.state(features)
        context = self.query(h)
        action = torch.cat(
            (
                self.kind(moves[:, :, 1].long()),
                self.item(moves[:, :, 2].long()),
                self.combo(moves[:, :, 3].long()),
                continuous,
            ),
            2,
        )
        delta = self.score(self.key(action) + context[:, None, :]).squeeze(-1)
        logits = moves[:, :, 4] + 6 * (delta.float() / 6).tanh()
        return logits.masked_fill(~legal, -1e9), self.value(h).squeeze(-1).float()


def save_policy(model: Policy, file: Path, steps: int, **metadata) -> str:
    """Write a portable inference checkpoint. Arrays only, no pickled Python."""
    info = dict(
        format=FORMAT,
        action_version=ACTION_VERSION,
        steps=steps,
        hidden=model.hidden,
        features=FEATURES,
        **metadata,
    )
    arrays = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    data = io.BytesIO()
    np.savez_compressed(data, **arrays, _metadata=json.dumps(info, sort_keys=True))
    buffer = data.getvalue()
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(file.suffix + ".tmp")
    tmp.write_bytes(buffer)
    tmp.replace(file)
    return hashlib.sha256(buffer).hexdigest()


def load_policy(file: str | Path, device: str | torch.device = "cpu") -> tuple[Policy, dict]:
    with np.load(file, allow_pickle=False) as arrays:
        info = json.loads(str(arrays["_metadata"]))
        if (info["format"], info["action_version"], info["features"]) != (
            FORMAT,
            ACTION_VERSION,
            FEATURES,
        ):
            raise ValueError("Incompatible policy format, action version, or move features")
        if not 1 <= info["hidden"] <= 2048:
            raise ValueError("Invalid hidden layer size")
        model = Policy(info["hidden"])
        weights = {k: torch.from_numpy(arrays[k]) for k in model.state_dict()}
        if not all(torch.isfinite(t).all() for t in weights.values()):
            raise ValueError("Checkpoint contains non-finite parameters")
        model.load_state_dict(weights, strict=True)
    return model.to(device).eval(), info
