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


def voucher_game():
    """Replay legal decisions that redeem both vouchers and revisit both bosses."""
    data = json.loads(Path(__file__).with_name("vouchers.json").read_text())
    inputs = [data["seed"]], [tuple(data["game"])]
    b = n.Batch(*inputs, threads=1)
    trace = []
    vouchers = []
    repeats = []
    for i, (kind, pick) in enumerate(data["selections"]):
        b.targets([kind])
        info = b.describe(0, pick)
        x = rows(b.step([pick]))[0]
        trace.append(
            {
                "step": i + 1,
                "seed": data["seed"],
                "game": data["game"],
                **info,
                "cleared": bool(x[12]),
                "first_blind": bool(x[n.FIRST_BLIND]),
                "first_ante": bool(x[n.FIRST_ANTE]),
                "won": bool(x[4]),
                "done": bool(x[1]),
                "truncated": bool(x[6]),
            }
        )
        if kind == 12 and info["target"] in ("Hieroglyph", "Petroglyph"):
            vouchers.append([info["target"], i, info["ante"], info["slot"]])
            # Rebuild each live lane exactly where remembered credit matters most.
            after = n.Batch(*inputs, threads=1, episodes=b.episodes())
            assert after.credited() == b.credited()
            np.testing.assert_array_equal(x[n.META :], rows(after.observe())[0, n.META :])
            b = after
        if x[12] and not x[n.FIRST_BLIND]:
            repeats.append((len(vouchers), info["ante"], info["slot"]))
            assert x[n.FIRST_ANTE] == 0
    assert vouchers == data["vouchers"]
    assert [v[0] for v in vouchers] == ["Hieroglyph", "Petroglyph"]
    assert [(when, slot) for when, _, slot in repeats] == [
        (i, slot) for i in (1, 2) for slot in ("Small", "Big", "Boss")
    ]
    assert x[1] and not x[6] and b.credited() == [[]]
    assert x[[2, 10, 14, 11]].tolist() == data["counts"] == [20, 14, 6, 4]
    return trace


def test_both_vouchers_allow_revisits_without_new_points():
    trace = voucher_game()
    assert sum(d["first_blind"] for d in trace) == 14
    assert sum(d["first_ante"] for d in trace) == 4


@pytest.mark.parametrize("objective,field", [("blind", "first_blind"), ("ante", "first_ante")])
def test_upstream_checks_voucher_credit(tmp_path, objective, field):
    pytest.importorskip("jackdaw._core")
    from barlatro.replay import verify

    records = [{**d, "objective": objective, "reward": float(d[field])} for d in voucher_game()]
    trace = tmp_path / "vouchers.jsonl"

    def write():
        trace.write_text("".join(json.dumps(row) + "\n" for row in records))

    write()
    summary = verify(trace)
    assert (
        summary["blinds"] == 20 and summary["unique_blinds"] == 14 and summary["unique_antes"] == 4
    )
    duplicate = next(
        d for d in records if d["cleared"] and not d["first_blind"] and d["slot"] == "Boss"
    )
    duplicate["reward"] = 1.0
    write()
    with pytest.raises(ValueError, match="Transition mismatch"):
        verify(trace)
