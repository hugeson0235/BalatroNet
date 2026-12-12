"""Replay choices against the upstream Python extension when available."""

from pathlib import Path

import numpy as np
import pytest
import torch
from barlatro._native import ACTION_VERSION, META, Batch
from barlatro.policy import load_policy, prior, unpack

core = pytest.importorskip("jackdaw._core", reason="Optional upstream replay check")


@pytest.mark.parametrize("trained", [False, True], ids=["rules", "trained"])
@torch.inference_mode()
def test_replay_in_jackdaw(trained):
    assert core.ACTION_VERSION == ACTION_VERSION
    torch.set_num_threads(1)
    if trained:
        path = Path(__file__).resolve().parents[1] / "models" / "best.npz"
        agent = load_policy(path, upgrade=True)[0]
    seeds = list(range(7200, 7232))
    batch = Batch(seeds, auto=False)
    frame = unpack(batch.observe())
    games, data = {}, {}
    for lane, seed in enumerate(seeds):
        game = core.GymEnv("b_red", 1, str(seed), None, seed, 2000, True, "sparse", None, 10)
        data[lane], _ = game.reset("b_red", 1, str(seed), None, seed)
        games[lane] = game
    for _ in range(2000):
        obs = torch.from_numpy(frame[:, META:])
        logits = agent(obs)[0] if trained else prior(obs)
        choices = logits.argmax(1).tolist()
        next_events = {}
        for lane, game in games.items():
            np.testing.assert_array_equal(
                frame[lane, META : META + core.GYM_OBS_LEN], np.frombuffer(data[lane], np.float32)
            )
            slots = batch.action_indices(lane)
            assert all(0 <= index < game.n_actions for index in slots)
            slot = slots[choices[lane]]
            data[lane], _, term, trunc, _, outcome, unsupported, refused = game.step(slot)
            assert not unsupported and not refused
            assert bool(term or trunc) == (outcome is not None)
            if outcome is not None:
                ante, blinds, won = outcome
                next_events[lane] = [blinds, ante, won, game.episode_length, trunc]
        frame = unpack(batch.step(choices))
        assert set(np.flatnonzero(frame[:, 1])) == set(next_events)
        for lane, event in next_events.items():
            np.testing.assert_array_equal(frame[lane, 2:7], event)
            del games[lane]
        if not games:
            break
    assert not games
