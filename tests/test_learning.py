import numpy as np
import torch
from barlatro import _native as n
from barlatro.games import schedule
from barlatro.policy import Policy, act
from barlatro.sample import groups, rows
from barlatro.train import Settings, Trainer, advantages


def test_all_pair_defaults():
    cfg = Settings()
    assert cfg.discount == 0.99
    assert cfg.gae_lambda == 0.95
    assert cfg.clip == 0.2
    assert cfg.envs == 240
    assert cfg.horizon == 128
    assert cfg.envs * cfg.horizon // 15 == 2048
    assert cfg.curriculum_updates == 32768


def test_ragged_probability_and_gradient():
    torch.manual_seed(1)
    net = Policy()
    env = n.Batch(list(range(120)), schedule(120))
    env.targets([2] * 120)
    frame = rows(env.step([0] * 120))
    obs = torch.from_numpy(frame[:, n.META :].copy())
    s = act(net, env, frame, np.random.default_rng(7).random((2, 120)))
    assert s.counts.max() > 500
    start, owner = groups(s.counts)
    to = torch.as_tensor
    logp, entropy, v = net.loss_inputs(
        obs, to(s.kinds), to(s.features), to(owner), to(start + s.choices)
    )
    np.testing.assert_allclose(v.detach(), s.values, atol=2e-5)
    np.testing.assert_allclose(logp.detach(), s.logp, atol=4e-5)
    assert torch.isfinite(entropy).all() and (entropy > 0).all()
    (logp.mean() + v.mean() + entropy.mean()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    assert np.all(frame[np.arange(120), n.META + s.kinds] == 1)
    env.step(s.choices.tolist())


def test_gae_stops_at_both_win_and_loss():
    rewards = np.array([[0.01, 0], [1.06, 0], [0.06, 0.01]], np.float32)
    done = np.array([[0, 0], [1, 1], [0, 0]], np.float32)
    value = np.zeros((4, 2), np.float32)
    value[-1] = [3, 4]
    a = advantages(rewards, done, value, 1.0)
    np.testing.assert_allclose(a, [[1.07, 0], [1.06, 0], [3.06, 4.01]])


def test_fresh_and_exact_resume(tmp_path):
    torch.set_num_threads(1)
    cfg = Settings(envs=120, horizon=4, minibatch=240, epochs=1, threads=1)
    t = Trainer(cfg, tmp_path / "one", "cpu")
    assert t.steps == 0 and not t.optim.state
    t.update()
    t.save()
    assert t.steps == 480
    t2 = Trainer.resume(t.out / "resume.npz", tmp_path / "two", "cpu")
    assert t2.steps == t.steps
    assert t2.sim.episodes() == t.sim.episodes()
    assert t2.sim.games() == t.sim.games()
    t.update()
    t2.update()
    for a, b in zip(t.net.parameters(), t2.net.parameters(), strict=True):
        assert torch.equal(a, b)


def test_discount_does_not_shorten_or_cross_an_episode():
    r = np.array([[0.0], [1.0], [3.0]], np.float32)
    end = np.array([[0.0], [1.0], [0.0]], np.float32)
    v = np.array([[0.0], [0.0], [0.0], [4.0]], np.float32)
    a = advantages(r, end, v, 1.0, 0.95)
    np.testing.assert_allclose(a, [[0.95], [1.0], [6.8]], rtol=1e-6)


def test_rollout_and_update_have_only_ppo_targets(tmp_path):
    torch.set_num_threads(1)
    cfg = Settings(envs=120, horizon=4, minibatch=240, epochs=1, threads=1)
    trainer = Trainer(cfg, tmp_path / "learner", "cpu")
    inputs, events = trainer.collect()
    assert inputs[-1].shape == (480, 3)
    assert not hasattr(cfg, "aux_weight")
    assert (cfg.value_weight, cfg.entropy, cfg.target_kl) == (0.5, 0.002, 0.012)
    assert events["max_unique_antes"] <= events["max_unique_blinds"]
    metrics = trainer.learn(*inputs)
    assert set(metrics) == {"pg", "value", "entropy", "kl", "clipped", "gradient", "lr", "batches"}
    assert all(np.isfinite(x) for x in metrics.values())


def test_ppo_gradient_and_kl_stopping_without_other_terms(tmp_path):
    torch.set_num_threads(1)
    cfg = Settings(envs=120, horizon=2, epochs=3, minibatch=240, threads=1)
    tr = Trainer(cfg, tmp_path / "gradient", "cpu")
    tr.net.fast_cpu = False
    data, _ = tr.collect()
    states, kinds, features, counts, picks, targets = data
    starts, owner = groups(counts)
    logp, entropy, value = tr.net.loss_inputs(
        *map(torch.as_tensor, (states, kinds, features, owner, starts + picks))
    )
    # Exercise clipping on both sides, with positive and negative advantages.
    multiplier = np.resize(np.array([1.6, 0.4, 1.07, 0.93], np.float32), len(kinds))
    targets[:, 0] = logp.detach().numpy() - np.log(multiplier)
    targets[:, 1] = np.resize([1, -1, -1, 1], len(kinds))
    old, adv, returns = torch.as_tensor(targets).unbind(1)
    ratio = (logp - old).exp()
    objective = torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2))
    loss = -objective.mean() + 0.5 * (value - returns).square().mean() - 0.002 * entropy.mean()
    expected = torch.autograd.grad(loss, tuple(tr.net.parameters()))
    norm = torch.cat([x.flatten() for x in expected]).norm()
    scale = (1 / (norm + 1e-6)).clamp(max=1)
    # Hold parameters constant so only the log-ratios determine the stopping epoch.
    tr.optim.param_groups[0]["lr"] = 0.0
    result = tr.learn(*data)
    assert result["kl"] > 2 * cfg.target_kl and result["batches"] == 1
    for p, want in zip(tr.net.parameters(), expected, strict=True):
        torch.testing.assert_close(p.grad, want * scale, atol=3e-6, rtol=2e-5)
    targets[:, 0] = logp.detach().numpy()
    targets[:24, 0] -= np.log(1.25)
    tr.optim.param_groups[0]["lr"] = 0.0
    result = tr.learn(*data)
    assert result["kl"] < 2 * cfg.target_kl < result["clipped"]
    assert result["batches"] == 3
