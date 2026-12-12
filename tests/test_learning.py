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
    assert cfg.envs * cfg.horizon // 120 == 256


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
    logp, entropy, v, aux = net.loss_inputs(
        obs, to(s.kinds), to(s.features), to(owner), to(start + s.choices)
    )
    np.testing.assert_allclose(v.detach(), s.values, atol=2e-5)
    np.testing.assert_allclose(logp.detach(), s.logp, atol=4e-5)
    assert torch.isfinite(entropy).all() and (entropy > 0).all()
    (logp.mean() + v.mean() + entropy.mean() + aux.mean()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    assert np.all(frame[np.arange(120), n.META + s.kinds] == 1)
    env.step(s.choices.tolist())


def test_gae_continues_at_win_and_resets_at_loss():
    rewards = np.array([[1, 0], [1, -1], [0, 1]], np.float32)
    done = np.array([[0, 0], [0, 1], [1, 0]], np.float32)
    value = np.zeros((4, 2), np.float32)
    value[-1] = [3, 4]
    a = advantages(rewards, done, value, 1.0)
    np.testing.assert_array_equal(a, [[2, -1], [1, -1], [0, 5]])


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
