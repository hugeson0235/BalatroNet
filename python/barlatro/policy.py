"""A neural distribution over legal action types and their complete target sets."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from . import _native as n
from .sample import dense_draw, draw, groups

DEPTH = 32


def small(head, scale):
    nn.init.normal_(head.weight, std=scale)
    nn.init.zeros_(head.bias)
    return head


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.fast_cpu = n.CPU_SIMD
        self.ids = nn.Embedding(n.CENTERS + 1, 16, padding_idx=0)
        self.blind = nn.Embedding(n.BLINDS + 1, 10, padding_idx=0)
        self.trunk = nn.Sequential(
            nn.Linear(840, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.kind = small(nn.Linear(128, n.KINDS), 0.006)
        self.critic = small(nn.Linear(128, 1), 0.003)
        self.query = small(nn.Linear(128, n.KINDS * DEPTH), 0.012)
        self.item = nn.Embedding(n.CENTERS + 1, DEPTH, padding_idx=0)
        self.project = nn.Linear(62, DEPTH)
        self.chips = nn.Sequential(nn.Linear(128 + DEPTH, 48), nn.SiLU(), nn.Linear(48, 1))
        for emb in (self.item, self.ids, self.blind):
            with torch.no_grad():
                emb.weight[1:].normal_(0.0, 0.10)

    @property
    def device(self):
        return self.kind.weight.device

    def encode(self, obs):
        """Policy input excludes all transition metadata and environment seeds."""
        mask, raw = obs.split([n.KINDS, n.STATE], 1)
        centers = self.ids(raw[:, 720:744].long())
        zones = [x.sum(1) for x in centers.split([6, 3, 10, 5], 1)]
        board = torch.cat(
            (mask, raw[:, :719], raw[:, 744:], self.blind(raw[:, 719].long()), *zones), 1
        )
        context = self.trunk(board)
        logits = self.kind(context).float().masked_fill(mask == 0, -1e9)
        value = self.critic(context).squeeze(1).float()
        return context, logits, value

    @property
    def use_cpu_kernel(self):
        return (
            self.fast_cpu and self.device.type == "cpu" and self.kind.weight.dtype == torch.float32
        )

    def _queries(self, context, kinds):
        query = self.query(context).reshape(-1, n.KINDS, DEPTH)
        return query.gather(1, kinds[:, None, None].expand(-1, 1, DEPTH)).squeeze(1)

    def scores(self, context, kinds, features, owner):
        """All encodings and scores for a batch, using PyTorch on any device."""
        chosen = self._queries(context, kinds)
        ids = features[:, 62].long() + 256 * features[:, 63].long()
        hidden = self.project(features[:, :62].float() * (1.0 / 64.0))
        encoded = nn.functional.silu(hidden + self.item(ids))
        logits = (chosen.index_select(0, owner) * encoded).sum(1).float()
        return encoded, logits

    def _group_scores(self, context, kinds, features, owner, picks=None):
        """Each segment holds all targets for one type, grouped in batch order."""
        if self.use_cpu_kernel and not torch.is_autocast_enabled("cpu"):
            from .cpu import target_scores

            return target_scores(
                self._queries(context, kinds),
                self.project,
                self.item,
                features,
                torch.bincount(owner, minlength=len(kinds)),
                picks,
            )
        x, scores = self.scores(context, kinds, features, owner)
        selected = x.index_select(0, picks) if picks is not None else None
        return selected, scores

    def loss_inputs(self, obs, kinds, features, owner, picks):
        """Joint log probability, entropy estimate, value and learned chip prediction."""
        h, logits, v = self.encode(obs)
        types = logits.log_softmax(1)
        kind_logp = types.gather(1, kinds[:, None]).squeeze(1)
        kind_entropy = -(types.exp() * types).sum(1)
        x, scores = self._group_scores(h, kinds, features, owner, picks)
        # A stable segmented log-softmax, with one segment per sampled type.
        zeros = torch.zeros_like(v)
        high = zeros.scatter_reduce(0, owner, scores.detach(), "amax", include_self=False)
        z = scores - high.index_select(0, owner)
        e = z.exp()
        total = zeros.scatter_add(0, owner, e)
        log_z = total.log()
        target_logp = z.index_select(0, picks) - log_z
        target_entropy = log_z - zeros.scatter_add(0, owner, z * e) / total
        chip_input = torch.cat((h, x), 1)
        prediction = self.chips(chip_input).squeeze(1).float()
        return kind_logp + target_logp, kind_entropy + target_entropy, v, prediction


@dataclass
class Sample:
    kinds: np.ndarray
    counts: np.ndarray
    choices: np.ndarray
    features: np.ndarray
    values: np.ndarray
    logp: np.ndarray


@torch.inference_mode()
def act(net, env, frame, uniforms):
    device = net.device
    obs = torch.as_tensor(frame[:, n.META :], device=device)
    h, logits, values = net.encode(obs)
    kinds, logp = dense_draw(logits.cpu().numpy(), uniforms[0])
    counts, buf = env.targets(kinds.tolist())
    features = np.frombuffer(buf, np.uint8).reshape(-1, n.WIDTH)
    start, owner = groups(counts)
    _, scores = net._group_scores(
        h,
        torch.as_tensor(kinds, device=device),
        torch.as_tensor(features, device=device),
        torch.as_tensor(owner, device=device),
    )
    choices, conditional = draw(scores.cpu().numpy(), start, owner, uniforms[1])
    return Sample(
        kinds, np.asarray(counts), choices, features, values.cpu().numpy(), logp + conditional
    )
