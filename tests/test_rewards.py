"""Reward ablation uses paired random initialization, legal moves and the same transitions."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from barlatro import _native as n
from barlatro.sample import rows
from barlatro.train import Settings, Trainer, reward_events


def test_two_exclusive_objectives():
    with pytest.raises(ValueError, match="reward"):
        Settings(reward="bonus")
    tape = np.zeros((6, 1, n.META), dtype=np.float32)
    tape[[0, 1, 2, 5], 0, n.FIRST_BLIND] = 1
    tape[[2, 5], 0, n.FIRST_ANTE] = 1
    tape[:, 0, 12] = 1
    tape[[2, 4, 5], 0, 13] = 1
    assert reward_events(tape, "blind").ravel().tolist() == [1, 1, 1, 0, 0, 1]
    assert reward_events(tape, "ante").ravel().tolist() == [0, 0, 1, 0, 0, 1]


def test_same_initial_policy_and_rollout(tmp_path):
    torch.set_num_threads(1)
    params = {"envs": 120, "horizon": 32, "minibatch": 240, "epochs": 1, "threads": 1}
    a, b = [Trainer(Settings(reward=r, **params), tmp_path / r, "cpu") for r in ("blind", "ante")]
    assert not a.optim.state and not b.optim.state
    for x, y in zip(a.net.parameters(), b.net.parameters(), strict=True):
        assert torch.equal(x, y)
    for x, y in zip(a.collect()[0][:5], b.collect()[0][:5], strict=True):
        np.testing.assert_array_equal(x, y)
    b.save()
    clone = Trainer.resume(b.out / "resume.npz", tmp_path / "resumed", "cpu")
    assert clone.cfg.reward == "ante"
    assert clone.sim.credited() == b.sim.credited()


def test_ante_eight_credit_survives_resume():
    data = json.loads(Path(__file__).with_name("ante8.json").read_text())
    games = [(data["deck"], data["stake"])]
    seeds = [data["seed"]]
    b = n.Batch(seeds, games, threads=1)
    seen = set()
    for kind, choice in data["selections"]:
        b.targets([kind])
        info = b.describe(0, choice)
        key = (info["ante"], info["slot"])
        x = rows(b.step([choice]))[0]
        first = bool(x[12]) and key not in seen
        if first:
            seen.add(key)
        assert bool(x[n.FIRST_BLIND]) == first
        assert bool(x[n.FIRST_ANTE]) == (first and info["slot"] == "Boss")
        assert x[10] == len(seen)
        assert x[11] == sum(slot == "Boss" for _, slot in seen)
    assert len(seen) > 8 and x[11] == 8 and x[4] == 1 and not x[1]
    restored = n.Batch(seeds, games, threads=1, episodes=b.episodes())
    assert set(restored.credited()[0]) == seen
    assert restored.credited() == b.credited()
