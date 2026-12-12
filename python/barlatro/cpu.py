"""Grouped CPU target scoring with an immutable table per rollout."""

from functools import lru_cache

import torch

from . import _native as n


@lru_cache(maxsize=2)
def _pool(threads):
    return n.TargetOps(threads)


def _tensor(buf):
    return torch.frombuffer(buf, dtype=torch.float32)


def _bytes(t):
    return t.detach().numpy().tobytes()


def _pack(project, embedding, query):
    return torch.cat([project.weight.t(), project.bias[None, :], embedding.weight, query], 0)


class _Scorer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, params, table, ix):
        ctx.pool = _pool(torch.get_num_threads())
        stats, ctx.tape = ctx.pool.train(_bytes(params), table, ix.tolist())
        return _tensor(stats).reshape(-1, 2)

    @staticmethod
    def backward(ctx, stats):
        gradient = ctx.pool.backward(ctx.tape, _bytes(stats))
        return _tensor(gradient).reshape(-1, 32), None, None


def train_targets(query, project, embedding, table, ix):
    params = _pack(project, embedding, query)
    scores = _Scorer.apply(params, table, ix)
    return scores.unbind(1)


def target_scores(query, project, embedding, features, counts):
    """Inference only. Return one score for every legal target."""
    params = _pack(project, embedding, query)
    out = _pool(torch.get_num_threads()).score(_bytes(params), features.tobytes(), list(counts))
    return _tensor(out)
