"""The training curriculum preserves deck slots, live games and resume state."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from barlatro import _native as n
from barlatro.curriculum import distribution, planned_stakes, progress
from barlatro.sample import rows
from barlatro.train import Settings, Trainer, reward_events


def test_bernstein_endpoints_and_central_weights():
    assert progress(0, 4096) == 0 and progress(4095, 4096) == progress(5000, 4096) == 1
    assert distribution(0) == (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert distribution(1) == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    np.testing.assert_allclose(distribution(0.5), np.array([1, 7, 21, 35, 35, 21, 7, 1]) / 128)
    for p in np.linspace(0, 1, 51):
        probs = distribution(float(p))
        assert sum(probs) == pytest.approx(1)
        assert sum(k * w for k, w in enumerate(probs)) == pytest.approx(7 * p)
        stakes = np.array(planned_stakes(240, float(p)))
        assert max(abs(np.bincount(stakes, minlength=9)[1:] - 240 * np.array(probs))) <= 1
        for deck in range(15):
            sub = stakes[deck::15]
            assert (
                len(sub) == 16
                and max(abs(np.bincount(sub, minlength=9)[1:] - 16 * np.array(probs))) <= 1 + 1e-12
            )
    with pytest.raises(ValueError):
        progress(1, 1)
    with pytest.raises(ValueError):
        planned_stakes(241, 0.5)
    with pytest.raises(ValueError):
        distribution(1.1)


def test_change_stakes_only_on_next_game_and_resume(tmp_path):
    torch.set_num_threads(1)
    cfg = Settings(envs=120, horizon=32, epochs=1, minibatch=480, threads=1, curriculum_updates=3)
    t = Trainer(cfg, tmp_path / "live", "cpu")
    assert all(s == 1 for _, s in t.sim.games())
    r = t.update()
    assert r["stake_decisions"] == [3840] + [0] * 7
    before = t.sim.games()
    t.sim.next_stakes([8] * 120)
    assert t.sim.games() == before
    with pytest.raises(ValueError):
        t.sim.next_stakes([0] * 120)
    r = t.update()
    assert r["curriculum_progress"] == 0.5
    assert sum(r["stake_decisions"]) == 3840 and sum(r["stake_decisions"][1:]) > 0
    assert [d for d, s in t.sim.games()] == list(range(1, 16)) * 8
    assert r["reward"] == pytest.approx(
        0.01 * r["credited_blinds"] + 0.05 * r["credited_antes"] + r["win_events"]
    )
    t.save()
    b = Trainer.resume(t.out / "resume.npz", tmp_path / "again", "cpu")
    assert b.sim.games() == t.sim.games()
    assert b.sim.reward_state() == t.sim.reward_state()
    ra, rb = t.update(), b.update()
    for key in (
        "stake_decisions",
        "reward",
        "win_events",
        "actions",
        "credited_blinds",
        "credited_antes",
    ):
        assert ra[key] == rb[key]
    assert ra["curriculum_progress"] == 1 and ra["stake_decisions"][-1] > 0
    for x, y in zip(t.net.parameters(), b.net.parameters(), strict=True):
        assert torch.equal(x, y)


def test_winning_blind_stops_payments_without_stopping_game():
    d = json.loads(Path(__file__).with_name("ante8.json").read_text())
    games = [(d["deck"], d["stake"])]
    b = n.Batch([d["seed"]], games, threads=1)
    log = []
    for action, choice in d["selections"]:
        b.targets([action])
        log.append(rows(b.step([choice]))[0].copy())
    a = np.stack(log)
    r = reward_events(a)
    assert r[-1] == pytest.approx(1.06)
    assert r.sum() == pytest.approx(1 + 0.01 * a[-1, 10] + 0.05 * 8)
    assert a[-1, 4] and not a[-1, 1]
    restored = n.Batch([d["seed"]], games, threads=1, episodes=b.episodes())
    assert restored.reward_state() == b.reward_state() == [(int(a[-1, 10]), True)]
    rng = np.random.default_rng(240)
    x = a[-1]
    while not x[1]:
        k = int(rng.choice(np.flatnonzero(x[n.META : n.META + n.KINDS])))
        counts, _ = restored.targets([k])
        x = rows(restored.step([int(rng.integers(counts[0]))]))[0]
        assert reward_events(x) == 0 and not x[n.FIRST_WIN]
    assert restored.reward_state() == [(0, False)]
