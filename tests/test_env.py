"""Cross-check full factorization against Jackdaw's own Python binding."""

from collections import Counter
from itertools import combinations, product

import numpy as np
import pytest
from barlatro import _native as n
from barlatro.games import deck_key, schedule


def rows(x):
    return np.frombuffer(x, np.float32).reshape(-1, n.META + n.KINDS + n.STATE)


def test_schedule_and_initial_positions():
    games = schedule(240)
    assert Counter(games) == Counter({p: 2 for p in product(range(1, 16), range(1, 9))})
    b = n.Batch(list(range(240)), games)
    x = rows(b.observe())
    assert (x[:, n.META + 2] == 1).all()
    assert ((x[:, n.META + n.KINDS + 696 :][:, :15].argmax(1) + 1) == np.array(games)[:, 0]).all()
    assert ((x[:, n.META + n.KINDS + 711 :][:, :8].argmax(1) + 1) == np.array(games)[:, 1]).all()
    assert b.games() == games
    for invalid in [[(1, 9)], [(0, 1)], [(16, 1)], []]:
        with pytest.raises(ValueError):
            n.Batch([1], invalid)


def test_painted_all_combinations_and_unlimited_free_actions():
    b = n.Batch([571], [(12, 1)], auto=False)
    b.targets([2])
    x = rows(b.step([0]))
    assert x[0, 5] == 1
    assert x[0, n.META] == 1
    for kind in [0, 1]:
        counts, buf = b.targets([kind])
        assert counts == [637] and len(buf) == 637 * n.WIDTH
        expected = [(kind, None, list(h)) for k in range(1, 6) for h in combinations(range(10), k)]
        assert b.choices(0) == expected
    for _ in range(50):
        b.targets([17])
        x = rows(b.step([0]))
        assert x[0, n.META + 17] and x[0, 0] == 0
    assert x[0, 5] == 51
    with pytest.raises(ValueError):
        b.targets([7])
    with pytest.raises(ValueError):
        b.step([0])


def test_upstream_offers_and_step_identical():
    c = pytest.importorskip("jackdaw._core")
    random = np.random.default_rng(42)
    for seed, (deck, stake) in enumerate(schedule(120), 101):
        env = c.GymEnv(
            deck_key(deck),
            stake,
            str(seed),
            None,
            seed,
            2**63 - 1,
            False,
            "blind_progress",
            None,
            None,
        )
        b = n.Batch([seed], [(deck, stake)], threads=1, auto=False)
        x = rows(b.observe())
        for _ in range(48):
            legal = np.flatnonzero(x[0, n.META : n.META + n.KINDS])
            stock = env.action_table()
            assert {a[0] for a in stock} == set(legal)
            kind = int(random.choice(legal))
            counts, buf = b.targets([kind])
            actual = b.choices(0)
            assert counts[0] == len(actual) > 0
            assert len(buf) == counts[0] * n.WIDTH
            lookup = {(k, e, tuple(h or [])) for k, e, h in actual}
            assert len(lookup) == len(actual)
            assert all((k, e, tuple(h or [])) in lookup for k, e, h in stock if k == kind)
            pick = int(random.integers(len(actual)))
            assert env.offers(*actual[pick])
            _, r, done, truncated, *_ = env.step_factored(*actual[pick])
            x = rows(b.step([pick]))
            assert tuple(x[0, :2]) == (max(0.0, r), done or truncated)
            assert x[0, 4] == env.episode_won
            if done or truncated:
                break


def test_restore_after_auto_reset():
    games = schedule(16)
    b = n.Batch(list(range(16)), games)
    rng = np.random.default_rng(390)
    for _ in range(100):
        x = rows(b.observe())
        kinds = [int(rng.choice(np.flatnonzero(z))) for z in x[:, n.META : n.META + n.KINDS]]
        cnt, _ = b.targets(kinds)
        b.step(rng.integers(cnt).tolist())
    assert sum(k for k, h in b.episodes()) > 0
    b2 = n.Batch(list(range(16)), games, episodes=b.episodes())
    assert b2.games() == games
    np.testing.assert_array_equal(rows(b.observe())[:, n.META :], rows(b2.observe())[:, n.META :])


def test_ante_eight_is_an_event_not_a_reset():
    """A recorded decision trace is a test input only. No weights or training data are loaded."""
    import json
    from pathlib import Path

    data = json.loads(Path(__file__).with_name("ante8.json").read_text())
    games = [(data["deck"], data["stake"])]
    seeds = [data["seed"]]
    b = n.Batch(seeds, games, threads=1)
    events = 0
    for kind, choice in data["selections"]:
        b.targets([kind])
        x = rows(b.step([choice]))[0]
        assert not x[1]
        events += int(x[8])
    assert events == 1 and x[8] == 1 and x[4] == 1 and x[3] >= 9 and x[0] == 1
    b2 = n.Batch(seeds, games, threads=1, episodes=b.episodes())
    np.testing.assert_array_equal(x[n.META :], rows(b2.observe())[0, n.META :])
    # An eventual endless loss does not erase a victory or pay for it again.
    rng = np.random.default_rng(240)
    while not x[1]:
        k = int(rng.choice(np.flatnonzero(x[n.META : n.META + n.KINDS])))
        cnt, _ = b2.targets([k])
        x = rows(b2.step([int(rng.integers(cnt[0]))]))[0]
        assert x[0] >= x[7] and x[4] == 1 and not x[8] and not x[6]
    assert b2.episodes() == [(1, [])]
