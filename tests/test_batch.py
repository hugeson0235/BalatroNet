"""The native batch must preserve Jackdaw legality and episode boundaries."""

import json

import numpy as np
import pytest
import torch
from barlatro._native import META, OPTIONS, STATE, WIDTH, Batch
from barlatro.evaluate import Breakdown, evaluate, paired_gain, summarize, win_interval
from barlatro.policy import Policy, prior, split, unpack
from barlatro.trace import trace
from barlatro.train import sample


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    torch.set_num_threads(1)


@pytest.mark.parametrize("args", [([],), ([1], 0), ([1], 65), ([1], 1, True, 0)])
def test_bad_input(args):
    with pytest.raises(ValueError):
        Batch(*args)


def test_rejected_choice_does_not_advance_other_lanes():
    batch = Batch([1, 7])
    before = batch.observe()
    with pytest.raises(ValueError, match="unmasked"):
        batch.step([0, len(batch.action_indices(1))])
    with pytest.raises(ValueError, match="unmasked"):
        batch.step([0])
    with pytest.raises(ValueError):
        batch.action_indices(2)
    assert batch.observe() == before


def test_terminal_event_is_emitted_once_and_training_resets():
    fixed = Batch([3], auto=False, max_steps=1)
    train = Batch([3], auto=True, max_steps=1)
    for batch in [fixed, train]:
        event = unpack(batch.step([0]))[0]
        assert event[1:7].tolist() == [1, 0, 1, 0, 1, 1]
    assert fixed.action_indices(0) == []
    assert not unpack(fixed.step([0]))[0, :META].any()
    assert train.action_indices(0) == [0, 1]
    assert unpack(train.step([0]))[0, 1] == 1


def test_reproducible_moves_and_padding_across_threads():
    seeds = [26, 5, 101, 992, 776]
    a, b = (Batch(seeds, threads=threads, max_steps=47) for threads in [1, 3])
    rng = np.random.default_rng(12)
    for _ in range(115):
        assert a.observe() == b.observe()
        frame = unpack(a.observe())
        assert frame.shape == (len(seeds), META + STATE + OPTIONS * WIDTH)
        assert np.isfinite(frame).all()
        _, moves = split(torch.from_numpy(frame[:, META:]))
        choices, slots = [], []
        for lane, row in enumerate(moves):
            actions = a.action_indices(lane)
            assert 1 <= len(actions) == len(set(actions)) <= OPTIONS
            assert (row[: len(actions), 0] == 1).all()
            assert not row[len(actions) :].any()
            choice = int(rng.integers(len(actions)))
            choices.append(choice)
            slots.append(actions[choice])
        after = a.step(choices)
        assert after == b.step(choices)
        np.testing.assert_array_equal(unpack(after)[:, 7], slots)


def test_initial_policy_uses_the_prior_and_masks_padding():
    torch.manual_seed(32)
    batch = Batch(list(range(32)))
    x = torch.from_numpy(unpack(batch.step([0] * 32))[:, META:])
    logits, values = Policy()(x)
    torch.testing.assert_close(logits, prior(x))
    assert (values == 0).all()
    _, moves = split(x)
    assert (logits.softmax(1)[moves[:, :, 0] == 0] == 0).all()
    ids, lp = sample(logits)
    assert (moves[torch.arange(32), ids, 0] == 1).all()
    assert torch.isfinite(lp).all()


def test_training_only_scores_legal_moves_and_preserves_gradients():
    torch.manual_seed(53)
    batch = Batch([32, 51, 99, 8])
    x = torch.from_numpy(unpack(batch.step([0] * 4))[:, META:])
    model = Policy()
    with torch.no_grad():
        model.score[-1].weight.normal_(std=0.1)
        model.value[-1].weight.normal_(std=0.1)
        expected = model(x, dual=True)

    counts = []
    hook = model.key.register_forward_pre_hook(
        lambda _, inputs: counts.append(inputs[0].numel() // inputs[0].size(-1))
    )
    logits, values = model(x, dual=True)
    hook.remove()
    torch.testing.assert_close((logits, values), expected)
    legal = split(x)[1][:, :, 0] > 0
    (logits[legal].square().mean() + values.square().mean()).backward()
    for layer in (model.state[0], model.value[-1], model.query, model.key):
        assert torch.isfinite(layer.weight.grad).all()
        assert layer.weight.grad.abs().sum() > 0
    assert counts == [legal.sum().item()]


def test_fixed_seed_evaluation_and_caps():
    seeds = [517, 71, 12, 8, 39, 71, 21]
    rules = evaluate(None, seeds, threads=1, batch=4)
    initial = evaluate(Policy().eval(), seeds, threads=3, batch=3)
    np.testing.assert_array_equal(rules, initial)
    np.testing.assert_array_equal(rules[:, 0], seeds)
    np.testing.assert_array_equal(rules[1], rules[5])
    assert summarize(rules)["episodes"] == len(seeds)
    assert summarize(rules)["truncated"] == 0
    capped = evaluate(None, seeds[:1], max_steps=1)
    assert summarize(capped)["blinds_sem"] is None
    assert summarize(capped)["truncated"] == 1
    with pytest.raises(ValueError):
        evaluate(None, [])


def test_in_progress_games_resume_after_multiple_resets():
    seeds = [37, 41, 66, 90]
    live = Batch(seeds, threads=2, max_steps=11)
    rng = np.random.default_rng(13)
    for _ in range(30):
        live.step([int(rng.integers(len(live.action_indices(i)))) for i in range(len(seeds))])
    snapshot = live.episodes()
    assert all(count >= 2 for count, _ in snapshot)
    same = Batch(seeds, threads=1, max_steps=11, episodes=snapshot)
    np.testing.assert_array_equal(
        unpack(live.observe())[:, META:], unpack(same.observe())[:, META:]
    )
    for _ in range(27):
        action = [int(rng.integers(len(live.action_indices(i)))) for i in range(len(seeds))]
        assert live.step(action) == same.step(action)
    with pytest.raises(ValueError):
        Batch(seeds, episodes=snapshot[:-1])
    with pytest.raises(RuntimeError):
        Batch([1], episodes=[(0, [9999])])
    with pytest.raises(ValueError):
        Batch([1], auto=False).episodes()


def test_trace_reproduces_the_evaluation_result():
    seed = 555
    agent = Policy().eval()
    history = list(trace(agent, seed))
    stats = evaluate(agent, [seed])[0]
    assert len(history) == stats[4]
    assert json.loads(json.dumps(history, allow_nan=False)) == history
    assert all(not row["done"] for row in history[:-1])
    assert history[0]["action"] == "SelectBlind"
    for row in history:
        assert all(0 <= i < len(row["hand"]) for i in row["cards"])
        assert 0 < row["confidence"] <= 1
    end = history[-1]
    assert end["done"] and end["blinds"] == stats[1] and end["won"] == stats[3]
    assert not end["truncated"]
    assert next(trace(None, seed, max_steps=1))["truncated"]


def test_uncertainty_and_pairing():
    assert win_interval(0, 100) == pytest.approx([0.0, 0.0369935], abs=1e-6)
    assert win_interval(100, 100) == pytest.approx([0.9630065, 1.0], abs=1e-6)
    assert win_interval(50, 100) == pytest.approx([0.4038315, 0.5961685], abs=1e-6)
    diff = paired_gain(np.array([-1, 0, 1, 1]))
    assert diff["improved"] == 2 and diff["worsened"] == 1 and diff["mean"] == 0.25
    with pytest.raises(ValueError):
        win_interval(2, 1)


def test_blind_breakdown_counts_live_decisions_once():
    seeds = list(range(70, 103))
    events = Breakdown()
    report = evaluate(None, seeds, batch=16, breakdown=events)
    np.testing.assert_array_equal(report, evaluate(None, seeds, batch=16))
    stats = events.summary()
    assert sum(stats["actions"].values()) == int(report[:, 4].sum())
    losses = sum(v["losses"] for v in stats["blinds"].values())
    assert losses + int(report[:, 3].sum()) == len(report)
    encounters = sum(v["encounters"] for v in stats["blinds"].values())
    assert stats["actions"]["SelectBlind"] == encounters
    assert "Unknown" not in stats["blinds"]
    assert stats["other_losses"] == 0
    stopped = Breakdown()
    evaluate(None, seeds, max_steps=1, breakdown=stopped)
    assert not sum(stopped.losses.values())


@pytest.mark.parametrize("skip_first", [False, True])
def test_shop_forecasts_the_next_blind_select_screen(skip_first):
    # A shop's raw on-deck slot can still refer to the round just played.
    batch = Batch(list(range(32)), threads=1)
    frame = unpack(batch.observe())
    visits = set()
    for step in range(100):
        x = torch.from_numpy(frame[:, META:])
        state, moves = split(x)
        choices = prior(x).argmax(1)
        if skip_first and step == 0:
            assert (moves[:, 1, 1] == 3).all()
            choices.fill_(1)
        leaving = moves[torch.arange(32), choices, 1] == 6
        frame = unpack(batch.step(choices.tolist()))
        if leaving.any():
            after = torch.from_numpy(frame[:, META:])[leaving]
            assert (after[:, 0] == 1).all()
            boss = after[:, 9]
            torch.testing.assert_close(state[leaving, 667], boss)
            torch.testing.assert_close(state[leaving, 669], boss * state[leaving, 668])
            visits.update(after[:, 7:10].argmax(1).tolist())
        if visits == {0, 1, 2}:
            break
    assert visits == {0, 1, 2}


def test_paired_training_uses_the_same_pre_move_state_and_keeps_the_main_episode():
    seeds = [72, 91, 53, 11, 50]
    primary = Batch(seeds, threads=1, max_steps=57)
    paired = Batch(seeds, threads=2, max_steps=57)
    rng = np.random.default_rng(445)
    seen = 0
    for step in range(62):
        # A fresh copy of the primary episode provides an independent reference.
        other = Batch(seeds, auto=True, threads=1, max_steps=57, episodes=primary.episodes())
        choices = [
            rng.integers(len(primary.action_indices(i)), size=2).tolist() for i in range(len(seeds))
        ]
        expected = primary.step([a for a, _ in choices])
        alternative = unpack(other.step([b for _, b in choices]))
        actual, rows, counter = paired.paired_step(choices)
        assert actual == expected
        assert primary.episodes() == paired.episodes()
        assert rows == [i for i, (a, b) in enumerate(choices) if a != b]
        obs = unpack(counter)
        seen += len(rows)
        np.testing.assert_array_equal(obs[:, :META], alternative[rows, :META])
        live = obs[:, 1] == 0
        np.testing.assert_array_equal(obs[live], alternative[rows][live])
    assert seen > 0


def test_paired_training_handles_identical_choices_and_rejects_illegal_ones():
    evaluation = Batch([12, 17], auto=False)
    with pytest.raises(ValueError, match="training"):
        evaluation.paired_step([[0, 1], [1, 1]])
    batch = Batch([12, 17])
    initial = batch.observe()
    for choices in ([[0, 1]], [[3, 0], [0, 0]], [[0, 0], [0, 5]]):
        with pytest.raises(ValueError):
            batch.paired_step(choices)
        assert batch.observe() == initial
    main, changed, other = batch.paired_step([[0, 0], [0, 0]])
    assert main == evaluation.step([0, 0])
    assert changed == [] and unpack(other).shape == (0, META + STATE + OPTIONS * WIDTH)


def test_recent_scores_follow_actual_plays_and_clear_on_reset():
    batch = Batch([551], max_steps=4)
    frame = unpack(batch.step([0]))
    assert STATE >= 768
    assert not frame[0, META + 736 : META + 758].any()
    # A scored hand is visible after it has been played, including a blind clear.
    moves = split(torch.from_numpy(frame[:, META:]))[1][0]
    position = int(torch.nonzero((moves[:, 0] > 0) & (moves[:, 1] == 0))[0, 0])
    hand = int(moves[position, 3]) - 1
    # Jackdaw stores log2(1 + chips) in its player observation.
    before = np.exp2(frame[0, META + 19]) - 1
    after = unpack(batch.step([position]))
    scored = np.exp2(after[0, META + 19]) - 1 - before
    history = after[0, META + 736 : META + 768]
    assert scored > 0
    assert history[hand] == pytest.approx(np.log1p(scored) / 10, rel=1e-5)
    assert history[12] == history[hand]
    assert np.count_nonzero(history[:12]) == 1
    assert not history[13:18].any()
    recovered = Batch([551], max_steps=4, episodes=batch.episodes())
    np.testing.assert_array_equal(unpack(recovered.observe())[:, META:], after[:, META:])
    batch.step([0])
    end = unpack(batch.step([0]))
    assert end[0, 1] == 1
    assert not end[0, META + 736 : META + 758].any()
