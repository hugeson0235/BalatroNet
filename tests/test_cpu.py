"""The optional CPU kernel must keep all targets, scores and gradients."""

import numpy as np
import pytest
import torch
from barlatro import _native as n
from barlatro.policy import Policy
from barlatro.sample import groups


@pytest.mark.parametrize("seed", [101, 102])
def test_full_target_cpu_equivalence(seed):
    from barlatro.cpu import target_scores

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    lengths = rng.integers(1, 250, size=190)
    lengths[:4] = [1, 1, 637, 2000]
    start, owner = groups(lengths)
    picked = torch.from_numpy(start + rng.integers(lengths))
    f = rng.integers(0, 128, (len(owner), 64), dtype=np.uint8)
    f[rng.random(f.shape) < 0.65] = 0
    ids = rng.integers(0, n.CENTERS + 1, len(owner), dtype="<u2")
    ids[rng.random(len(ids)) < 0.92] = 0
    f[:, 62:64] = ids.view(np.uint8).reshape(-1, 2)
    weights = Policy()
    q = torch.randn(len(start), 32, requires_grad=True)
    x = torch.from_numpy(f)
    sel, s = target_scores(q, weights.project, weights.item, x, lengths, picked)
    ref = torch.nn.functional.silu(
        weights.project(x[:, :62].float() / 64)
        + weights.item(torch.from_numpy(ids.astype(np.int64)))
    )
    gold = (ref * q.index_select(0, torch.from_numpy(owner))).sum(1)
    torch.testing.assert_close(sel, ref[picked], atol=3e-6, rtol=1e-5)
    torch.testing.assert_close(s, gold, atol=2e-5, rtol=2e-5)
    d = torch.randn_like(sel) / len(sel)
    e = torch.randn_like(s) / len(sel)
    tensors = (q, weights.project.weight, weights.project.bias, weights.item.weight)
    actual = torch.autograd.grad((s, sel), tensors, (e, d))
    expected = torch.autograd.grad((gold, ref[picked]), tensors, (e, d))
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, atol=8e-5, rtol=2e-4)
    with torch.no_grad():
        _, test = target_scores(q, weights.project, weights.item, x, lengths, None)
    assert torch.equal(s, test)


def test_policy_loss_matches_on_a_complete_batch():
    from barlatro.games import schedule
    from barlatro.policy import act
    from barlatro.sample import rows

    torch.manual_seed(2027)
    rng = np.random.default_rng(512)
    policy = Policy()
    env = n.Batch(list(range(120)), schedule(120), threads=1)
    env.targets([2] * 120)
    frame = rows(env.step([0] * 120))
    obs = torch.from_numpy(frame[:, n.META :].copy())
    policy.fast_cpu = True
    s = act(policy, env, frame, rng.random((2, 120)))
    start, owner = groups(s.counts)
    args = tuple(torch.from_numpy(a) for a in (s.kinds, s.features, owner, start + s.choices))
    outputs, gradients = [], []
    for fast in (False, True):
        policy.fast_cpu = fast
        out = policy.loss_inputs(obs, *args)
        grad = torch.autograd.grad(sum(t.mean() for t in out), tuple(policy.parameters()))
        outputs.append(torch.stack(out).detach())
        gradients.append(torch.cat([x.flatten() for x in grad]))
    torch.testing.assert_close(*outputs, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(*gradients, atol=1e-5, rtol=1e-4)
    np.testing.assert_allclose(outputs[1][0], s.logp, atol=2e-5)


def test_target_ops_reject_invalid_shapes_and_choices():
    ops = n.TargetOps(1)
    params = bytes((62 + 1 + n.CENTERS + 1 + 2) * 32 * 4)
    with pytest.raises(ValueError, match="group count"):
        ops.score(params, bytes(128), [2, 0])
    with pytest.raises(ValueError, match="group size"):
        ops.score(params, bytes(128), [1, 2])
    with pytest.raises(ValueError, match="outside group"):
        ops.score(params, bytes(128), [1, 1], [1, 0])
    with pytest.raises(ValueError, match="target ID"):
        ops.score(params, bytes(126) + b"\xff\xff", [1, 1])
