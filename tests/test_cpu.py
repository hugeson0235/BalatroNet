"""Numerical agreement between CPU SIMD and full PyTorch target distributions."""

import numpy as np
import pytest
import torch
from barlatro import _native as n
from barlatro.policy import Policy
from barlatro.sample import groups


@pytest.mark.parametrize("seed", [411, 412])
def test_grouped_cpu_probabilities_and_gradients(seed):
    from barlatro.cpu import target_scores, train_targets

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    counts = rng.integers(1, 250, size=150)
    counts[:4] = [1, 1, 637, 2000]
    starts, owner = groups(counts)
    local_picks = rng.integers(counts)
    f = rng.integers(0, 200, (len(owner), 64), dtype=np.uint8)
    f[rng.random(f.shape) < 0.65] = 0
    ids = rng.integers(0, n.CENTERS + 1, len(owner), dtype="<u2")
    ids[rng.random(len(ids)) < 0.92] = 0
    f[:, 62:64] = ids.view(np.uint8).reshape(-1, 2)
    weights = Policy()

    # Group addresses may be shuffled and may appear multiple times.
    ix = np.r_[rng.permutation(len(counts)), [0, 1, 2, 10, 4]]
    table = n.TargetTable(f.tobytes(), counts.tolist(), local_picks.tolist())
    q = torch.randn(len(ix), 32, requires_grad=True)
    selected, logp, ent = train_targets(q, weights.project, weights.item, table, ix)
    base, row = groups(counts[ix])
    source = np.arange(len(row)) + (starts[ix] - base)[row]
    x = torch.from_numpy(f[source])
    picked = base + local_picks[ix]
    target = torch.nn.functional.silu(
        weights.project(x[:, :62].float() / 64)
        + weights.item(torch.from_numpy(ids[source].astype(np.int64)))
    )
    gold = (target * q.index_select(0, torch.from_numpy(row))).sum(1)
    split = [s.log_softmax(0) for s in gold.split(counts[ix].tolist())]
    lp = torch.cat(split)[picked]
    entropy = torch.stack([-(s.exp() * s).sum() for s in split])
    z = target[picked]
    ref = (z, lp, entropy)
    out = (selected, logp, ent)
    for a, b in zip(out, ref, strict=True):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
    with torch.no_grad():
        s = target_scores(q, weights.project, weights.item, x.numpy(), counts[ix])
    torch.testing.assert_close(s, gold, atol=2e-5, rtol=2e-5)
    upstream = tuple(torch.randn_like(t) / len(t) for t in out)
    params = (q, weights.project.weight, weights.project.bias, weights.item.weight)
    actual = torch.autograd.grad(out, params, upstream)
    expected = torch.autograd.grad(ref, params, upstream)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, atol=4e-6, rtol=5e-5)


def test_invalid_groups_are_rejected():
    with pytest.raises(ValueError, match="group"):
        n.TargetTable(bytes(128), [2, 0], [0, 0])
    with pytest.raises(ValueError, match="target"):
        n.TargetTable(bytes(128), [1, 2], [0, 0])
    with pytest.raises(ValueError, match="choice"):
        n.TargetTable(bytes(128), [1, 1], [1, 0])
    with pytest.raises(ValueError, match="target ID"):
        n.TargetTable(bytes(126) + b"\xff\xff", [1, 1], [0, 0])
    with pytest.raises(ValueError, match="index"):
        t = n.TargetTable(bytes(64), [1], [0])
        n.TargetOps(1).train(bytes((62 + 1 + n.CENTERS + 1 + 1) * 32 * 4), t, [1])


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
        if fast:
            table = n.TargetTable(s.features.tobytes(), s.counts.tolist(), s.choices.tolist())
            out = policy.loss_inputs(obs, args[0], packed=(table, np.arange(len(s.kinds))))
        else:
            out = policy.loss_inputs(obs, *args)
        grad = torch.autograd.grad(sum(t.mean() for t in out), tuple(policy.parameters()))
        outputs.append(torch.stack(out).detach())
        gradients.append(torch.cat([x.flatten() for x in grad]))
    torch.testing.assert_close(*outputs, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(*gradients, atol=1e-5, rtol=1e-4)
    np.testing.assert_allclose(outputs[1][0], s.logp, atol=2e-5)
