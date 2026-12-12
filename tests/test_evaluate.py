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
