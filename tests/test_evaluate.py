import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from barlatro import policy
from barlatro.evaluate import evaluate, summarize
from barlatro.games import schedule


def test_batch_independent_random_sampling():
    one = evaluate(None, 20, 12, batch=1)
    multiple = evaluate(None, 20, 12, batch=8)
    assert one == multiple
    assert len(one) == 12
    assert [v["seed"] for v in one] == list(range(20, 32))
    assert [tuple(r["game"]) for r in one] == schedule(12)


def test_summary():
    outcomes = evaluate(None, 70, 120, batch=120)
    s = summarize(outcomes)
    assert s["games"] == 120
    assert len(s["by_pair"]) == 120
    assert s["wins"] == sum(x["won"] for x in outcomes)
    assert s["truncated"] == 0


def evaluate_fixture(monkeypatch, filename):
    game = json.loads(Path(__file__).with_name(filename).read_text())
    moves = iter(game["selections"])

    def act(net, env, obs, u):
        kind, pick = next(moves)
        env.targets([kind])
        return SimpleNamespace(choices=np.array([pick]))

    monkeypatch.setattr(policy, "act", act)
    deck, stake = game["game"] if "game" in game else (game["deck"], game["stake"])
    trace = []
    (result,) = evaluate(
        SimpleNamespace(eval=lambda: None),
        game["seed"],
        1,
        deck=deck,
        stake=stake,
        trace=trace.append,
    )
    assert len(trace) == len(game["selections"])
    return result, trace


def test_voucher_game_counts_antes_without_an_extra_reward(monkeypatch):
    result, trace = evaluate_fixture(monkeypatch, "vouchers.json")
    assert result["bosses"] == 6
    assert result["credited_antes"] == 4
    assert result["credited_blinds"] == 14
    assert result["reward"] == 0.14
    assert sum(step["reward"] for step in trace) == pytest.approx(result["reward"])
    assert [step["reward"] for step in trace if step["credited_ante"]] == [0.01] * 4


def test_winning_trace_ends_at_victory(monkeypatch, tmp_path):
    result, trace = evaluate_fixture(monkeypatch, "ante8.json")
    assert result["won"] and not result["truncated"]
    assert result["steps"] == len(trace)
    assert trace[-1]["first_win"] and trace[-1]["done"] and trace[-1]["reward"] == 1.01
    assert result["reward"] == pytest.approx(1 + 0.01 * result["credited_blinds"])
    assert sum(step["reward"] for step in trace) == pytest.approx(result["reward"])
    pytest.importorskip("jackdaw._core")
    from barlatro.replay import verify

    path = tmp_path / "win.jsonl"
    path.write_text("".join(json.dumps(step) + "\n" for step in trace))
    replayed = verify(path)
    assert replayed["wins"] == 1 and replayed["reward"] == result["reward"]
