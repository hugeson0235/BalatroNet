"""A masked residual actor and a state-value head for Jackdaw decisions."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn

from ._native import ACTION_VERSION, BLINDS, CENTERS, META, OPTIONS, STATE, TAGS, WIDTH

FORMAT = 5
V4_FEATURES = 736 + 24 * 80
V3_FEATURES = 704 + 24 * 64
V2_FEATURES = 672 + 24 * 48
OLD_FEATURES = 640 + 24 * 32
ROW = META + STATE + OPTIONS * WIDTH
FEATURES = ROW - META


def unpack(buffer: bytearray) -> np.ndarray:
    return np.frombuffer(buffer, dtype=np.float32).reshape(-1, ROW)


def split(x: Tensor) -> tuple[Tensor, Tensor]:
    return x[:, :STATE], x[:, STATE:].reshape(-1, OPTIONS, WIDTH)


def _fixed_features(moves: Tensor) -> Tensor:
    """Continuous inputs, with presence indicators in the two ID columns."""
    return torch.cat(
        (
            moves[..., 4:63].clamp(-8, 8),
            (moves[..., 63:64] > 0).float(),
            moves[..., 64:79].clamp(-8, 8),
            (moves[..., 79:] > 0).float(),
        ),
        -1,
    )


def _base(moves: Tensor) -> Tensor:
    return moves[..., 4] + moves[..., 47] + moves[..., 62] + moves[..., 78]


class RolloutInputs(NamedTuple):
    state: Tensor
    moves: Tensor
    legal: Tensor
    summary: Tensor
    base: Tensor


def prior(x: Tensor) -> Tensor:
    """Scores of the untrained rules policy, restricted to legal options."""
    _, moves = split(x)
    return _base(moves).masked_fill(moves[:, :, 0] == 0, -1e9)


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
        self.boss = nn.Embedding(max(32, BLINDS + 1), 8, padding_idx=0)
        self.tag = nn.Embedding(TAGS + 1, 8, padding_idx=0)
        # Original features, then boss, two tags, additional jokers,
        # economic information, projections, and purchase interactions.
        context_width = (
            614 + 3 + 8 + 8 * 16 + 1 + 28 + 8 + 16 + 16 + 26 + 16 + 32 + 16 + 32 + 16 + 32
        )
        self.state = nn.Sequential(
            nn.Linear(context_width, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.query = nn.Linear(hidden, 96)
        self.key = nn.Linear(12 + 16 + 8 + WIDTH - 4 + 16 + 16, 96)
        self.score = nn.Sequential(nn.SiLU(), nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 1))
        self.value = nn.Sequential(nn.Linear(hidden, 128), nn.SiLU(), nn.Linear(128, 2))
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

    def score_moves(self, moves: Tensor, continuous: Tensor, context: Tensor) -> Tensor:
        action = torch.cat(
            (
                self.kind(moves[..., 1].long()),
                self.item(moves[..., 2].long()),
                self.combo(moves[..., 3].long()),
                continuous[..., :60],
                self.item(moves[..., 63].long()),
                continuous[..., 60:],
                self.item(moves[..., 79].long()),
            ),
            -1,
        )
        return self.score(self.key(action) + context).squeeze(-1)

    def _context(self, state: Tensor, legal: Tensor, summary: Tensor) -> Tensor:
        ids = self.item(state[:, 614:636].long())
        # Preserve joker order. Other inventory groups are pooled separately.
        inventory = torch.cat(
            (ids[:, :5].flatten(1), ids[:, 5:7].sum(1), ids[:, 7:17].sum(1), ids[:, 17:].sum(1)), 1
        )
        boss = self.boss(state[:, 636].long())
        features = torch.cat(
            (
                (state[:, :614] * self.scale).clamp(-5, 5),
                state[:, 637:640],
                boss,
                inventory,
                legal.sum(1, keepdim=True).float() / OPTIONS,
                summary[:, :28],
                self.boss(state[:, 640].long()),
                self.tag(state[:, 641:643].long()).flatten(1),
                self.item(state[:, 643:646].long()).sum(1),
                state[:, 646:672].clamp(-5, 5),
                summary[:, 28:44],
                state[:, 672:704].clamp(-5, 5),
                summary[:, 44:60],
                state[:, 704:736].clamp(-5, 5),
                summary[:, 60:],
                state[:, 736:768].clamp(-5, 5),
            ),
            1,
        )
        return self.state(features)

    @staticmethod
    def prepare(x: Tensor) -> RolloutInputs:
        """Reuse only policy-independent inputs over the PPO epochs.

        Clipping and presence indicators are monotone, so we can reduce the
        raw moves first. Keep the large move table as a view of the rollout.
        """
        state, moves = split(x)
        return RolloutInputs(
            state, moves, moves[..., 0] > 0, _fixed_features(moves.amax(1)), _base(moves)
        )

    def _packed(
        self, h: Tensor, moves: Tensor, legal: Tensor, base: Tensor, indices: Tensor | None
    ) -> Tensor:
        row, col = torch.where(legal)
        chosen = moves[row if indices is None else indices[row], col]
        values = self.score_moves(chosen, _fixed_features(chosen), self.query(h)[row])
        delta = values.new_zeros(legal.shape).index_put((row, col), values)
        return (base + 6 * (delta.float() / 6).tanh()).masked_fill(~legal, -1e9)

    def prepared(self, data: RolloutInputs, indices: Tensor) -> tuple[Tensor, Tensor]:
        """Gather the legal moves directly, skipping padded slots when shuffling."""
        legal = data.legal[indices]
        h = self._context(data.state[indices], legal, data.summary[indices])
        logits = self._packed(h, data.moves, legal, data.base[indices], indices)
        return logits, self.value(h).float()

    def win_probability(self, x: Tensor) -> Tensor:
        """Evaluate afterstates during training, without computing action scores."""
        state, moves = split(x)
        h = self._context(state, moves[..., 0] > 0, _fixed_features(moves.amax(1)))
        return self.value(h).float()[:, 1].sigmoid()

    def forward(self, x: Tensor, *, dual: bool = False) -> tuple[Tensor, Tensor]:
        """Return action logits and reward value, optionally including a win logit."""
        data = self.prepare(x)
        h = self._context(data.state, data.legal, data.summary)
        if torch.is_grad_enabled() or (x.device.type == "cpu" and x.size(0) >= 32):
            logits = self._packed(h, data.moves, data.legal, data.base, None)
        else:
            # GPU rollouts have fixed shapes to allow CUDA graph replay.
            delta = self.score_moves(
                data.moves, _fixed_features(data.moves), self.query(h)[:, None, :]
            )
            logits = (data.base + 6 * (delta.float() / 6).tanh()).masked_fill(~data.legal, -1e9)
        values = self.value(h).float()
        return logits, values if dual else values[:, 0]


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


def load_policy(
    file: str | Path | io.BytesIO, device: str | torch.device = "cpu", *, upgrade: bool = False
) -> tuple[Policy, dict]:
    """Load matching weights, with an explicit opt-in for a v1 through v4 warm start.

    Older policies lack coefficients for the additional
    state and move features. Zero padding preserves the learned linear maps on
    the original columns. The updated candidate generator can still change play.
    """
    with np.load(file, allow_pickle=False) as arrays:
        info = json.loads(str(arrays["_metadata"]))
        version = (info["format"], info["features"])
        legacy = (
            version in ((1, OLD_FEATURES), (2, V2_FEATURES), (3, V3_FEATURES), (4, V4_FEATURES))
            and upgrade
        )
        if info["action_version"] != ACTION_VERSION or (
            not legacy and version != (FORMAT, FEATURES)
        ):
            raise ValueError("Incompatible policy format, action version, or move features")
        if not 1 <= info["hidden"] <= 2048:
            raise ValueError("Invalid hidden layer size")
        model = Policy(info["hidden"])
        weights = {}
        for key, param in model.state_dict().items():
            if legacy and info["format"] == 1 and key == "tag.weight":
                weights[key] = param
                continue
            w = torch.from_numpy(arrays[key])
            if legacy and key in ("state.0.weight", "key.weight"):
                state_width, action_width = {
                    1: (782, 64),
                    2: (864, 80),
                    3: (912, 112),
                    4: (960, 144),
                }[info["format"]]
                expected = state_width if key == "state.0.weight" else action_width
                if w.ndim != 2 or w.shape[1] != expected:
                    raise ValueError(f"Invalid legacy input width for {key}")
                w = nn.functional.pad(w, (0, param.shape[1] - expected))
            if legacy and info["format"] < 3 and key in ("value.2.weight", "value.2.bias"):
                w = torch.cat((w, torch.zeros_like(w)), dim=0)
            if w.shape != param.shape or w.dtype != param.dtype:
                raise ValueError(f"Invalid shape or data type for {key}")
            weights[key] = w
        if not all(torch.isfinite(t).all() for t in weights.values()):
            raise ValueError("Checkpoint contains non-finite parameters")
        model.load_state_dict(weights, strict=True)
    return model.to(device).eval(), info
