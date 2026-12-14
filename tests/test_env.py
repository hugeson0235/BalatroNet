"""Cross-check full factorization against Jackdaw's own Python binding."""

import json
from collections import Counter
from itertools import combinations, product
from pathlib import Path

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


def test_painted_keeps_all_combinations_and_caps_repeated_swaps():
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
    for _ in range(10):
        b.targets([17])
        x = rows(b.step([0]))
        assert x[0, 0] == 0
    assert x[0, 5] == 11 and not x[0, 1] and not x[0, 6]
    assert not x[0, n.META + 15 : n.META + 21].any()
    for kind in [0, 1]:
        assert b.targets([kind])[0] == [637]
    with pytest.raises(ValueError):
        b.targets([17])
    with pytest.raises(ValueError):
        b.step([0])
    b.targets([1])  # A discard restores the free moves.
    x = rows(b.step([0]))
    assert x[0, n.META + 17 : n.META + 21].all()


def test_shared_free_move_limit_preserves_the_last_drag_across_resume():
    data = json.loads(Path(__file__).with_name("vouchers.json").read_text())
    args = [data["seed"]], [tuple(data["game"])]
    b = n.Batch(*args, threads=1)

    def free_moves():
        mask = rows(b.observe())[0, n.META : n.META + n.KINDS]
        return {n.ACTIONS[k] for k in range(15, 21) if mask[k]}

    # Play up to a hand with two Jokers, where all six free actions are legal.
    for kind, pick in data["selections"]:
        b.targets([kind])
        b.step([pick])
        if len(free_moves()) == 6:
            break
    assert len(free_moves()) == 6
    for kind in [15, 16] * 3 + [19, 20]:
        b.targets([kind])
        b.step([0])
    # The ninth free move carries a card three slots left. Reversing starts the tenth.
    for slot in [3, 2, 1]:
        b.targets([17])
        b.step([slot - 1])
    assert len(free_moves()) == 6
    b.targets([18])
    b.step([0])
    assert free_moves() == {"SwapHandRight"}
    b = n.Batch(*args, threads=1, episodes=b.episodes())
    for slot in range(1, 7):
        assert free_moves() == {"SwapHandRight"}
        b.targets([18])
        assert b.choices(0) == [(18, slot, None)]
        b.step([0])
    assert not free_moves()
    b.targets([1])
    b.step([0])
    assert len(free_moves()) == 6


def test_upstream_offers_and_step_identical():
    c = pytest.importorskip("jackdaw._core")
    assert n.MAX_FREE_MOVES == c.DEFAULT_MAX_FREE_MOVES == 10
    random = np.random.default_rng(42)
    for seed, (deck, stake) in enumerate(schedule(120), 101):
        env = c.GymEnv(
            deck_key(deck),
            stake,
            str(seed),
            None,
            seed,
            2**63 - 1,
            True,
            "blind_progress",
            None,
            c.DEFAULT_MAX_FREE_MOVES,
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


def test_evaluation_finishes_at_the_winning_clear():
    """A recorded decision trace is a test input only. No weights or training data are loaded."""
    data = json.loads(Path(__file__).with_name("ante8.json").read_text())
    games = [(data["deck"], data["stake"])]
    seeds = [data["seed"]]
    b = n.Batch(seeds, games, threads=1, auto=False)
    for step, (kind, choice) in enumerate(data["selections"], 1):
        b.targets([kind])
        x = rows(b.step([choice]))[0]
        final = step == len(data["selections"])
        assert bool(x[1]) == bool(x[n.FIRST_WIN]) == bool(x[4]) == final
    assert not x[6] and x[n.CREDITED_BLIND] and x[n.FIRST_ANTE]
    assert x[5] == len(data["selections"])
    assert b.reward_state() == [(int(x[10]), True)]
