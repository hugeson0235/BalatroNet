"""A shared, bidirectional encoder for one Jackdaw decision at a time."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from . import _native as n
from .policy import ActorCritic, small

DIM = 128
HEADS = 4
LAYERS = 4
FF = 512
QUERY = 64
ENTITY_DIMS = (15, 15, 7, 9, 15)
GLOBAL = 310
ARCHITECTURE = {
    "version": 1,
    "dim": DIM,
    "heads": HEADS,
    "layers": LAYERS,
    "feedforward": FF,
    "query": QUERY,
    "global": GLOBAL,
    "entity_dims": list(ENTITY_DIMS),
    "position": "sinusoidal_per_zone",
    "dropout": 0.0,
}


class Block(nn.Module):
    """Pre-normalization and full attention, with no temporal or causal mask."""

    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(DIM)
        self.qkv = nn.Linear(DIM, 3 * DIM)
        self.out = nn.Linear(DIM, DIM)
        self.norm2 = nn.LayerNorm(DIM)
        self.ff = nn.Sequential(nn.Linear(DIM, FF), nn.GELU(), nn.Linear(FF, DIM))

    def forward(self, x, valid):
        b, length, _ = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, length, 3, HEADS, DIM // HEADS)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=valid)
        x = x + self.out(y.transpose(1, 2).reshape(b, length, DIM))
        return x + self.ff(self.norm2(x))


class TransformerPolicy(ActorCritic):
    size = "transformer"
    tokenized = True
    # Independent of the number of candidates. Normalization is across *all*
    # targets for the decision, even if it spans several scoring chunks.
    chunk_size = 65_536

    def __init__(self):
        super().__init__()
        self.global_input = nn.Linear(GLOBAL, DIM)
        self.project = nn.ModuleList(nn.Linear(width, DIM) for width in ENTITY_DIMS)
        self.zone = nn.Embedding(len(ENTITY_DIMS) + 1, DIM)
        self.ids = nn.Embedding(n.CENTERS + 1, DIM, padding_idx=0)
        self.blind = nn.Embedding(n.BLINDS + 1, DIM, padding_idx=0)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.norm = nn.LayerNorm(DIM)
        self.kind = small(nn.Linear(DIM, n.KINDS), 0.006)
        self.critic = small(nn.Linear(DIM, 1), 0.003)
        self.query = small(nn.Linear(DIM, n.KINDS * QUERY), 0.012)
        self.card = nn.Linear(DIM, QUERY, bias=False)
        self.source = nn.Linear(DIM, QUERY, bias=False)
        self.neighbor = nn.Linear(DIM, QUERY, bias=False)
        self.count = nn.Embedding(6, QUERY)
        for emb in (self.zone, self.ids, self.blind, self.count):
            nn.init.normal_(emb.weight, std=0.1)
        with torch.no_grad():
            self.ids.weight[0].zero_()
            self.blind.weight[0].zero_()
        # Position restarts at zero in each area, with no learned length cap.
        freq = torch.exp(torch.arange(0, DIM, 2) * (-math.log(10_000.0) / DIM))
        self.register_buffer("frequency", freq, persistent=False)
        self.register_buffer("roles", torch.tensor([0, 0, 0, 0, 0, 1, 2]), persistent=False)

    def encode(self, obs):
        mask = obs[:, : n.KINDS]
        board = self.global_input(obs[:, :GLOBAL]) + self.blind(obs[:, GLOBAL].long())
        board = board + self.zone.weight[0]
        rows = obs[:, n.TOKEN_PREFIX :].reshape(len(obs), -1, n.TOKEN_WIDTH)
        zone, ids = rows[:, :, 15].long(), rows[:, :, 16].long()
        angles = rows[:, :, 17:18] * self.frequency
        position = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-2)
        tokens = self.zone(zone) + self.ids(ids) + 0.1 * position
        for k, layer in enumerate(self.project, start=1):
            tokens = tokens + layer(rows[:, :, : layer.in_features]) * (zone == k).unsqueeze(-1)
        x = torch.cat((board[:, None], tokens), dim=1)
        # SDPA accepts True keys. The global token remains valid even in an empty shop.
        valid = F.pad(zone != 0, (1, 0), value=True)[:, None, None, :]
        for layer in self.blocks:
            x = layer(x, valid)
        h = self.norm(x)
        logits = self.kind(h[:, 0]).float().masked_fill(mask == 0, -1e9)
        return h, logits, self.critic(h[:, 0]).squeeze(1).float()

    def _score(self, table, queries, refs, owner):
        # Each candidate references up to five cards, a source entity, and
        # (for swaps) its neighbour. Pool the active roles without padding
        # the set of candidates to the largest target group in a minibatch.
        n_tokens = (table.shape[0] - 1) // 3
        length = n_tokens // len(queries)
        local = refs[:, :7].long()
        absolute = local + owner[:, None] * length + self.roles * n_tokens
        ids = absolute.masked_fill(local == 0, 0)
        pooled = F.embedding_bag(ids, table, mode="sum", padding_idx=0)
        keys = F.silu(pooled + self.count(refs[:, 7].long()))
        return (keys * queries.index_select(0, owner)).sum(-1).float() / math.sqrt(QUERY)

    def scores(self, h, kinds, features, owner):
        queries = self.query(h[:, 0]).view(len(h), n.KINDS, QUERY)
        queries = queries.gather(1, kinds[:, None, None].expand(-1, 1, QUERY)).squeeze(1)
        cards = h[:, 1:].reshape(-1, DIM)
        table = torch.cat(
            (cards.new_zeros(1, QUERY), self.card(cards), self.source(cards), self.neighbor(cards))
        )
        if len(features) <= self.chunk_size:
            return self._score(table, queries, features, owner)

        parts = []
        for start in range(0, len(features), self.chunk_size):
            sl = slice(start, start + self.chunk_size)
            args = (table, queries, features[sl], owner[sl])
            if torch.is_grad_enabled():
                # Recompute each chunk's intermediate activations during backward.
                parts.append(
                    checkpoint(self._score, *args, use_reentrant=False, preserve_rng_state=False)
                )
            else:
                parts.append(self._score(*args))
        return torch.cat(parts)
