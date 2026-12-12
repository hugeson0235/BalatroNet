"""Recorded action traces are the original Jackdaw table slots, in seed order."""

import hashlib
import json
import sys

import numpy as np
import pytest
import torch
from barlatro import evaluate
from barlatro.policy import Policy, save_policy


def run_evaluation(monkeypatch, tmp_path):
    model = tmp_path / "small.npz"
    save_policy(Policy(hidden=32), model, 0)
    args = [
        "evaluate",
        "--start",
        "66271",
        "--episodes",
        "5",
        "--threads",
        "1",
        "--model",
        str(model),
        "--out",
        str(tmp_path),
        "--record-actions",
    ]
    monkeypatch.setattr(sys, "argv", args)
    evaluate.main()
    return json.loads((tmp_path / "evaluation.json").read_text())


def test_collecting_slots_keeps_every_seed_and_stops_at_the_step_limit():
    seeds = [4, 5, 6, 7, 8]
    torch.set_num_threads(1)
    actions = []
    rows = evaluate.evaluate(None, seeds, threads=1, batch=2, max_steps=8, actions=actions)
    expected = evaluate.evaluate(None, seeds, threads=1, batch=2, max_steps=8)
    np.testing.assert_array_equal(rows, expected)
    assert len(actions) == len(seeds)
    for moves, row in zip(actions, rows, strict=True):
        assert moves.dtype == np.uint16
        assert len(moves) == row[4] <= 8


def test_reader_rejects_corruption_and_missing_decisions(tmp_path, monkeypatch):
    report = run_evaluation(monkeypatch, tmp_path)
    from barlatro.replay import load_actions

    logs = load_actions(tmp_path, report)
    assert set(logs) == {"rules", "ppo"}
    path = tmp_path / "actions.npz"
    np.savez_compressed(path, rules=logs["rules"][1][1:], ppo=logs["ppo"][1])
    with pytest.raises(ValueError, match="checksum"):
        load_actions(tmp_path, report)
    report["action_log"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="length"):
        load_actions(tmp_path, report)


def test_replay_both_agents_in_stock_jackdaw(tmp_path, monkeypatch):
    core = pytest.importorskip("jackdaw._core")
    report = run_evaluation(monkeypatch, tmp_path)
    from barlatro.replay import load_actions, replay

    logs = load_actions(tmp_path, report)
    for rows, slots in logs.values():
        replay(core, rows, slots, report["max_steps"])
        bad = slots.copy()
        bad[0] = core.MAX_ACTIONS
        with pytest.raises(ValueError, match="illegal slot"):
            replay(core, rows, bad, report["max_steps"])
        wrong = rows.copy()
        wrong[0, 3] = 1 - wrong[0, 3]
        with pytest.raises(ValueError, match="outcome"):
            replay(core, wrong, slots, report["max_steps"])
