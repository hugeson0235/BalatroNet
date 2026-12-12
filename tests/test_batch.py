"""The native batch must preserve Jackdaw legality and episode boundaries."""

import numpy as np
import pytest
import torch
from barlatro._native import META, OPTIONS, STATE, WIDTH, Batch
from barlatro.evaluate import evaluate, summarize
from barlatro.policy import Policy, prior, split, unpack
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
