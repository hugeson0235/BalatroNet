"""Scheduling completed evaluation games must preserve seeds, draws and outcomes."""

from itertools import pairwise

import numpy as np
import pytest
import torch
from barlatro import _native as n
from barlatro.evaluate import evaluate
from barlatro.policy import Policy
from barlatro.sample import counter_uniforms


def test_counter_by_lane():
    seeds = [110, 201, 303, 400, 501]
    steps = [0, 4, 55, 500, 2123456789]
    batched = counter_uniforms(seeds, np.array(steps), 85307)
    ref = np.concatenate(
        [counter_uniforms([s], t, 85307) for s, t in zip(seeds, steps, strict=True)], 1
    )
    np.testing.assert_array_equal(batched, ref)


@pytest.mark.parametrize("neural", [False, True])
def test_reuse_has_identical_game_traces(neural):
    torch.set_num_threads(1)
    torch.manual_seed(108)
    agent = Policy() if neural else None

    def roll(reuse):
        traces = []
        ticks = []
        games = evaluate(
            agent,
            7801,
            125,
            batch=23,
            threads=1,
            trace=traces.append,
            progress=lambda done, total: ticks.append((done, total)),
            reuse=reuse,
        )
        assert ticks[-1] == (125, 125) and all(a[0] < b[0] for a, b in pairwise(ticks))
        return games, sorted(traces, key=lambda t: (t["seed"], t["step"]))

    assert roll(True) == roll(False)


def test_cannot_replace_live_lanes_or_training_games():
    for auto in (False, True):
        env = n.Batch([1], [(1, 1)], threads=1, auto=auto)
        with pytest.raises(ValueError, match="completed"):
            env.refill([0], [7], [(1, 1)])
        with pytest.raises(ValueError):
            env.refill([100], [12], [(1, 1)])
        with pytest.raises(ValueError):
            env.refill([0], [], [(1, 1)])
