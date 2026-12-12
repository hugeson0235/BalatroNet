"""Replay choices against the upstream Python extension when available."""

import numpy as np
import pytest
import torch
from barlatro._native import ACTION_VERSION, META, Batch
from barlatro.policy import prior, unpack

core = pytest.importorskip("jackdaw._core", reason="Optional upstream replay check")


def test_replay_in_jackdaw():
    assert core.ACTION_VERSION == ACTION_VERSION
    torch.set_num_threads(1)
    seeds = list(range(7200, 7232))
    batch = Batch(seeds, auto=False)
    frame = unpack(batch.observe())
    games, data = {}, {}
    for lane, seed in enumerate(seeds):
        game = core.GymEnv("b_red", 1, str(seed), None, seed, 2000, True, "sparse", None, 10)
        data[lane], _ = game.reset("b_red", 1, str(seed), None, seed)
        games[lane] = game
    for _ in range(2000):
        choices = prior(torch.from_numpy(frame[:, META:])).argmax(1).tolist()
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
