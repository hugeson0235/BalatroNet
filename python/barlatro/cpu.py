"""CPU-only acceleration for ragged target projections. Matches the PyTorch path."""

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


class _Scorer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, params, features, counts, picks):
        ctx.pool = _pool(torch.get_num_threads())
        ctx.data = _bytes(features)
        scores, selected, ctx.tape = ctx.pool.score(
            _bytes(params), ctx.data, counts.tolist(), picks.tolist()
        )
        return _tensor(selected).reshape(-1, 32), _tensor(scores)

    @staticmethod
    def backward(ctx, dy, ds):
        gradient = ctx.pool.backward(ctx.tape, ctx.data, _bytes(ds), _bytes(dy))
        return _tensor(gradient).reshape(-1, 32), None, None, None


def target_scores(query, project, embedding, features, counts, picks):
    packed = torch.cat([project.weight.t(), project.bias[None, :], embedding.weight, query], 0)
    if picks is not None:
        return _Scorer.apply(packed, features, counts, picks)
    out, _, _ = _pool(torch.get_num_threads()).score(
        _bytes(packed), _bytes(features), counts.tolist()
    )
    return None, _tensor(out)
