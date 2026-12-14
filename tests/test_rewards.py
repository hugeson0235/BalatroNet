"""Once-only clear rewards and independent voucher checks."""

import json
from pathlib import Path

import numpy as np
import pytest
from barlatro import _native as n
from barlatro.sample import rows
from barlatro.train import Settings, reward_events


def test_only_first_blind_and_victory_pay_even_on_ante_completion():
    with pytest.raises(ValueError, match="reward"):
        Settings(reward="blind_ante_win")
    tape = np.zeros((6, 1, n.META), np.float32)
    tape[[0, 1, 2], 0, n.CREDITED_BLIND] = 1
    tape[[1, 2, 4], 0, n.FIRST_ANTE] = 1
    tape[2, 0, n.FIRST_WIN] = 1
    tape[:, 0, n.FIRST_BLIND] = 1
    tape[2:, 0, 4] = 1
    np.testing.assert_allclose(reward_events(tape).ravel(), [0.01, 0.01, 1.01, 0, 0, 0])


def test_full_eight_ante_run_without_skips():
    tape = np.zeros((24, n.META), np.float32)
    tape[:, n.CREDITED_BLIND] = 1
    tape[2::3, n.FIRST_ANTE] = 1
    tape[-1, n.FIRST_WIN] = 1
    rewards = reward_events(tape)
    assert rewards.dtype == np.float32
    np.testing.assert_allclose(rewards[:-1], 0.01)
    assert rewards[-1] == pytest.approx(1.01)
    assert rewards.sum() == pytest.approx(1.24)


def test_ante_eight_credit_survives_resume():
    data = json.loads(Path(__file__).with_name("ante8.json").read_text())
    games = [(data["deck"], data["stake"])]
    seeds = [data["seed"]]
    b = n.Batch(seeds, games, threads=1)
    seen = set()
    for i, (kind, choice) in enumerate(data["selections"]):
        if i == len(data["selections"]) - 1:
            b = n.Batch(seeds, games, threads=1, episodes=b.episodes())
            assert set(b.credited()[0]) == seen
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
    assert len(seen) > 8 and x[11] == 8 and x[4] == 1 and x[1]
    assert reward_events(x) == pytest.approx(1.01)
    assert b.credited() == [[]]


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
                "credited_blind": bool(x[n.CREDITED_BLIND]),
                "credited_ante": bool(x[n.CREDITED_BLIND] and x[n.FIRST_ANTE]),
                "first_win": bool(x[n.FIRST_WIN]),
                "reward": round(float(reward_events(x)), 2),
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
    assert sum(d["credited_ante"] for d in trace) == 4
    assert sum(d["reward"] for d in trace) == pytest.approx(0.14)
    assert all(d["reward"] == 0 for d in trace if d["cleared"] and not d["first_blind"])


def test_upstream_checks_voucher_credit(tmp_path):
    pytest.importorskip("jackdaw._core")
    from barlatro.replay import verify

    records = [{**d, "objective": "blind_win"} for d in voucher_game()]
    assert sum(r["reward"] for r in records) == pytest.approx(0.14)
    trace = tmp_path / "vouchers.jsonl"

    def write():
        trace.write_text("".join(json.dumps(row) + "\n" for row in records))

    write()
    summary = verify(trace)
    assert summary["credited_antes"] == 4 and summary["reward"] == 0.14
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
