"""End-to-end CPU regression tests for the GPU training path."""

import copy
import hashlib
import json
import sys

import numpy as np
import pytest
import torch
from barlatro import evaluate, train
from barlatro._native import META, Batch
from barlatro.average import average
from barlatro.choose import choose
from barlatro.policy import Policy, load_policy, save_policy, unpack
from barlatro.train import Settings, Trainer, gae, targets


def small(**overrides):
    defaults = {
        "envs": 8,
        "horizon": 16,
        "minibatch": 64,
        "epochs": 2,
        "eval_every": 2,
        "validation": 8,
    }
    return Settings(**(defaults | overrides))


@pytest.mark.parametrize(
    "override",
    [
        {"envs": 0},
        {"minibatch": 12},
        {"validation": 0},
        {"gamma": -1},
        {"target_kl": -0.02},
        {"entropy": -1},
        {"seed": -1},
        {"win_mix": 1.01},
        {"win_lambda": -0.01},
        {"win_warmup": -1},
        {"paired_mix": 0.2},
        {"win_mix": 0.9, "symmetric": True},
        {"paired_mix": -0.1, "win_mix": 0.8},
        {"paired_mix": 1.01, "win_mix": 0.8},
    ],
)
def test_sanity_checks(override):
    with pytest.raises(ValueError):
        small(**override)


def test_overlapping_seeds(tmp_path):
    with pytest.raises(ValueError, match="overlap"):
        Trainer(tmp_path, small(validation_start=44), "cpu")


def test_advantages_cut_off_on_lane_resets_and_bootstrap_live_states():
    v = torch.tensor([[0.0, 1.0], [20.0, 2.0], [10.0, 3.0]])
    reward = torch.tensor([[3.0, 2.0], [4.0, 1.0], [1.0, 3.0]])
    done = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    bootstrap = torch.tensor([64.0, 4.0])
    # With lambda=1 the target equals discounted rewards through the first
    # terminal, or the discounted bootstrap when the horizon ends first.
    a = gae(reward, done, v, bootstrap, gamma=0.5, lam=1.0)
    torch.testing.assert_close(a + v, torch.tensor([[3.0, 2.5], [20.5, 1.0], [33.0, 5.0]]))
    one_step = gae(reward, done, v, bootstrap, gamma=0.5, lam=0.0)
    torch.testing.assert_close(one_step + v, torch.tensor([[3.0, 3.0], [9.0, 1.0], [33.0, 5.0]]))


@pytest.mark.parametrize("module", [evaluate, train])
def test_report_uses_exact_bytes_loaded(tmp_path, monkeypatch, module):
    # A concurrent trainer may replace the file in the middle of this call.
    source = tmp_path / "latest.npz"
    digest = save_policy(Policy(hidden=32), source, 128)

    def read_then_replace(*args, **kwargs):
        result = load_policy(*args, **kwargs)
        save_policy(Policy(hidden=32), source, 256)
        return result

    monkeypatch.setattr(module, "load_policy", read_then_replace)
    if module is train:
        trainer = Trainer(tmp_path / "new", small(), "cpu", init=source)
        assert trainer.initial_steps == 128
        assert trainer.initial_digest == digest
    else:
        args = ["evaluate", "--model", str(source), "--episodes", "1", "--out", str(tmp_path)]
        monkeypatch.setattr(sys, "argv", args)
        evaluate.main()
        report = json.loads((tmp_path / "evaluation.json").read_text())
        assert report["policy"]["steps"] == 128
        assert report["policy_sha256"] == digest


def test_training_checkpoints_and_warm_start(tmp_path):
    cfg = small()
    trainer = Trainer(tmp_path / "first", cfg, "cpu")
    weights = trainer.model.score[-1].weight.detach().clone()
    report = trainer.run(1, verbose=False)
    assert report["last"]["step"] == 128
    assert (trainer.out / "best.npz").exists()
    report = trainer.run(1, verbose=False)
    assert not torch.equal(weights, trainer.model.score[-1].weight)
    assert trainer.update_count == 2
    assert trainer.step_count == 256
    assert np.isfinite(report["last"]["value_loss"])
    path = trainer.out / "latest.npz"
    assert report["validation"][0]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    restored, meta = load_policy(path)
    assert meta["steps"] == 256 and not restored.training
    x = trainer.x[0]
    with torch.no_grad():
        torch.testing.assert_close(trainer.model(x), restored(x), rtol=0, atol=0)
    records = [
        json.loads(line) for line in (trainer.out / "metrics.jsonl").read_text().splitlines()
    ]
    assert [row["event"] for row in records] == ["validation", "train", "train", "validation"]
    with pytest.raises(FileExistsError):
        Trainer(trainer.out, cfg, "cpu")
    warm = Trainer(tmp_path / "second", small(seed=1000), "cpu", init=path)
    assert warm.step_count == 256 and warm.update_count == 0 and not warm.optim.state
    (warm.out / "STOP").touch()
    assert warm.run(5, verbose=False)["last"] is None
    assert warm.step_count == 256


def test_invalid_checkpoint_is_rejected(tmp_path):
    file = tmp_path / "policy.npz"
    model = Policy()
    save_policy(model, file, 16)
    with np.load(file, allow_pickle=False) as weights:
        arrays = dict(weights)
    info = json.loads(str(arrays["_metadata"]))
    info["action_version"] = -1
    arrays["_metadata"] = json.dumps(info)
    np.savez(file, **arrays)
    with pytest.raises(ValueError, match="Incompatible"):
        load_policy(file)
    with torch.no_grad():
        model.value[-1].weight[0, 0] = float("nan")
    save_policy(model, file, 100)
    with pytest.raises(ValueError, match="non-finite"):
        load_policy(file)


@pytest.mark.parametrize(
    ("mix", "paired", "symmetric"),
    [(0.0, 0.0, False), (0.55, 0.0, False), (0.85, 0.3, False), (0.85, 0.3, True)],
)
def test_resume_matches_continuous_training(tmp_path, mix, paired, symmetric):
    cfg = small(horizon=48, win_mix=mix, paired_mix=paired, symmetric=symmetric)
    original = Trainer(tmp_path / "a", cfg, "cpu")
    original.run(2, verbose=False)
    snapshot = tmp_path / "saved.npz"
    snapshot.write_bytes((original.out / "resume.npz").read_bytes())
    old_best = (original.out / "best.npz").read_bytes()
    best_archive = original.out / "best-resume.npz"
    with np.load(best_archive, allow_pickle=False) as archive:
        assert archive["current"].tobytes() == old_best
        assert "best" not in archive
    original.run(2, verbose=False)
    restored = Trainer.resume(snapshot, tmp_path / "b", "cpu")
    assert restored.update_count == 2
    assert (restored.out / "resume.npz").is_file()
    assert (restored.out / "best.npz").read_bytes() == old_best
    restored.run(2, verbose=False)
    assert restored.best_summary == original.best_summary
    assert restored.step_count == original.step_count
    assert restored.sim.episodes() == original.sim.episodes()
    assert restored.lr == original.lr
    np.testing.assert_array_equal(restored.frame, original.frame)
    torch.testing.assert_close(
        restored.model.state_dict(), original.model.state_dict(), atol=0, rtol=0
    )
    torch.testing.assert_close(
        restored.optim.state_dict(), original.optim.state_dict(), atol=0, rtol=0
    )


def test_corrupt_snapshot_rejected(tmp_path):
    tr = Trainer(tmp_path / "a", small(), "cpu")
    tr.validate()
    with np.load(tr.out / "resume.npz", allow_pickle=False) as data:
        arrays = dict(data)
    arrays["current"][0] ^= 1
    bad = tmp_path / "broken.npz"
    np.savez(bad, **arrays)
    with pytest.raises(ValueError, match="digest"):
        Trainer.resume(bad, tmp_path / "b", "cpu")


def test_v1_upgrade_keeps_existing_columns_and_zeros_new_inputs(tmp_path):
    model = Policy()
    file = tmp_path / "original.npz"
    save_policy(model, file, 128)
    with np.load(file, allow_pickle=False) as data:
        arrays = dict(data)
    del arrays["tag.weight"]
    for key in ("value.2.weight", "value.2.bias"):
        arrays[key] = arrays[key][:1]
    arrays["state.0.weight"] = arrays["state.0.weight"][:, :782]
    arrays["key.weight"] = arrays["key.weight"][:, :64]
    meta = json.loads(str(arrays["_metadata"]))
    meta.update(format=1, features=1408)
    arrays["_metadata"] = json.dumps(meta)
    np.savez(file, **arrays)
    with pytest.raises(ValueError, match="Incompatible"):
        load_policy(file)
    new, _ = load_policy(file, upgrade=True)
    for key, end in [("state.0.weight", 782), ("key.weight", 64)]:
        w = new.state_dict()[key]
        assert not w[:, end:].any()
        np.testing.assert_array_equal(w[:, :end].numpy(), arrays[key])


def test_win_targets_use_only_terminal_outcomes_and_bootstrap_unfinished_games():
    cfg = small(win_mix=1.0, win_warmup=0, win_lambda=1.0)
    trans = torch.zeros((4, 2, 5))
    # The first lane wins after 2 decisions, then loses a new game.
    trans[1, 0, 1] = 1.0
    trans[1, 0, 4] = 1.0
    trans[3, 0, 1] = 1.0
    trans[2, 1, 1] = 1.0
    trans[:, :, 0] = torch.tensor([[0.0, 0.0], [0.5, 4.0], [0.0, 2.0], [1.0, 10.0]])
    values = torch.zeros((4, 2, 2))
    values[:, :, 1] = torch.tensor([[-2.0, 1.0], [0.0, 3.0], [2.0, 1.0], [-2.0, -1.0]])
    bootstrap = torch.tensor([[1.0, 8.0], [2.0, 0.0]])
    actor, returns = targets(trans, values, bootstrap, cfg, 0)
    torch.testing.assert_close(
        returns[:, 1].view(4, 2), torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.5]])
    )
    trans[:, :, 0] += 5.0
    another, new_returns = targets(trans, values, bootstrap, cfg, 0)
    torch.testing.assert_close(actor, another)
    assert not torch.equal(returns[:, 0], new_returns[:, 0])
    assert torch.isfinite(actor).all()


def test_upgrade_from_v2_preserves_both_actor_and_old_critic(tmp_path):
    torch.manual_seed(73)
    model = Policy().eval()
    with torch.no_grad():
        model.score[-1].weight.uniform_(-0.1, 0.1)
        model.value[-1].weight.uniform_(-0.1, 0.1)
        model.state[0].weight[:, 864:] = 0.0
        model.key.weight[:, 80:] = 0.0
    path = tmp_path / "v2.npz"
    save_policy(model, path, 256)
    with np.load(path, allow_pickle=False) as data:
        real = dict(data)
    meta = json.loads(str(real["_metadata"]))
    meta.update(format=2, features=1824)
    real["_metadata"] = json.dumps(meta)
    real["state.0.weight"] = real["state.0.weight"][:, :864]
    real["key.weight"] = real["key.weight"][:, :80]
    for key in ("value.2.weight", "value.2.bias"):
        real[key] = real[key][:1]
    np.savez(path, **real)
    new, _ = load_policy(path, upgrade=True)
    trainer = Trainer(tmp_path / "train", small(), "cpu")
    frame = torch.from_numpy(trainer.frame[:, META:])
    torch.testing.assert_close(model(frame), new(frame), atol=0, rtol=0)
    assert not new(frame, dual=True)[1][:, 1].any()


def test_packed_candidate_scoring_matches_dense_outputs_and_gradients():
    torch.manual_seed(125)
    agent = Policy()
    with torch.no_grad():
        agent.score[-1].weight.uniform_(-0.25, 0.25)
    batch = Batch(list(range(68, 132)))
    sample = torch.from_numpy(unpack(batch.step([0] * 64))[:, META:])
    full = agent(sample)[0]
    dense = torch.cat([agent(part)[0] for part in sample.split(16)], 0)
    torch.testing.assert_close(full, dense, rtol=1e-5, atol=2e-6)
    slot = full.detach().argmax(1)

    def gradient(logits):
        agent.zero_grad(set_to_none=True)
        logits.log_softmax(1).gather(1, slot[:, None]).mean().backward()
        return {
            name: p.grad.detach().clone()
            for name, p in agent.named_parameters()
            if p.grad is not None
        }

    torch.testing.assert_close(gradient(full), gradient(dense), rtol=1e-4, atol=1e-6)


def test_choice_deduplicates_identical_snapshots_and_breaks_ties_by_order(tmp_path):
    torch.set_num_threads(1)
    a, b, c = (tmp_path / name for name in ("a.npz", "b.npz", "c.npz"))
    model = Policy()
    expected = save_policy(model, a, 1)
    b.write_bytes(a.read_bytes())
    save_policy(model, c, 2)
    winner, report = choose([a, b, c], start=17, count=3, weight=64.0, threads=1)
    assert len(report["candidates"]) == 2
    assert winner == a
    assert report["selected_sha256"] == expected
    assert report["candidates"][0]["score"] == report["candidates"][1]["score"]
    with pytest.raises(ValueError):
        choose([a], start=0, count=3, weight=-1.0)
    with pytest.raises(ValueError):
        choose([], start=0, count=3, weight=8.0)


def test_average_preserves_lineage_and_uses_shared_training_steps(tmp_path):
    torch.set_num_threads(1)
    a, b, dst = (tmp_path / name for name in ("1.npz", "2.npz", "mean.npz"))
    model = Policy()
    dig_a = save_policy(model, a, 32768, seed=42, hardware="CPU")
    with torch.no_grad():
        model.score[-1].weight.fill_(0.4)
    dig_b = save_policy(model, b, 65536, seed=42, hardware="CPU")
    with pytest.raises(ValueError, match="positive finite"):
        average([a, b], dst, [0.0, 1.0])
    with pytest.raises(ValueError, match="Duplicate"):
        average([a, a], dst)
    other = tmp_path / "other.npz"
    save_policy(model, other, 98304, seed=99, hardware="CPU")
    with pytest.raises(ValueError, match="same run"):
        average([a, other], dst)
    digest = average([a, b], dst, [3.0, 1.0])
    result, info = load_policy(dst)
    assert info["steps"] == 65536
    assert info["parents"] == [
        {"sha256": dig_a, "step": 32768, "weight": 0.75},
        {"sha256": dig_b, "step": 65536, "weight": 0.25},
    ]
    torch.testing.assert_close(result.score[-1].weight, model.score[-1].weight * 0.25)
    assert result.state_dict()["scale"].equal(model.state_dict()["scale"])
    _, report = choose([dst], start=12, count=2, weight=64.0)
    assert report["selected_sha256"] == digest
    assert report["candidates"][0]["parents"] == info["parents"]
    with pytest.raises(FileExistsError):
        average([a, b], dst)


def test_v3_transfer_preserves_actor_and_both_critics(tmp_path):
    torch.manual_seed(223)
    model = Policy().eval()
    with torch.no_grad():
        model.score[-1].weight.uniform_(-0.1, 0.1)
        model.value[-1].weight.uniform_(-0.1, 0.1)
        model.state[0].weight[:, 912:] = 0.0
        model.key.weight[:, 112:] = 0.0
    path = tmp_path / "old.npz"
    save_policy(model, path, 256)
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    meta = json.loads(str(arrays["_metadata"]))
    meta.update(format=3, features=2240)
    arrays["_metadata"] = json.dumps(meta)
    arrays["state.0.weight"] = arrays["state.0.weight"][:, :912]
    arrays["key.weight"] = arrays["key.weight"][:, :112]
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="Incompatible"):
        load_policy(path)
    new, _ = load_policy(path, upgrade=True)
    sim = Batch(list(range(219, 258)))
    x = torch.from_numpy(unpack(sim.step([0] * 39))[:, META:])
    torch.testing.assert_close(model(x, dual=True), new(x, dual=True), atol=0, rtol=0)
    arrays["key.weight"] = arrays["key.weight"][:, :111]
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="legacy input"):
        load_policy(path, upgrade=True)


def test_v4_transfer_preserves_actor_and_both_critics(tmp_path):
    torch.manual_seed(223)
    model = Policy().eval()
    with torch.no_grad():
        model.score[-1].weight.uniform_(-0.1, 0.1)
        model.value[-1].weight.uniform_(-0.1, 0.1)
        model.state[0].weight[:, 960:] = 0.0
        model.key.weight[:, 144:] = 0.0
    path = tmp_path / "old.npz"
    save_policy(model, path, 256)
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    meta = json.loads(str(arrays["_metadata"]))
    meta.update(format=4, features=2656)
    arrays["_metadata"] = json.dumps(meta)
    arrays["state.0.weight"] = arrays["state.0.weight"][:, :960]
    arrays["key.weight"] = arrays["key.weight"][:, :144]
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="Incompatible"):
        load_policy(path)
    new, _ = load_policy(path, upgrade=True)
    sim = Batch(list(range(219, 258)))
    x = torch.from_numpy(unpack(sim.step([0] * 39))[:, META:])
    torch.testing.assert_close(model(x, dual=True), new(x, dual=True), atol=0, rtol=0)
    arrays["key.weight"] = arrays["key.weight"][:, :143]
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="legacy input"):
        load_policy(path, upgrade=True)


def test_colab_replay_matches_saved_log_score_bits():
    # A short lane from a Tesla T4 snapshot. The trainer hashes observations
    # byte for byte. A one-bit log1pf change between glibc 2.39 and 2.41
    # made it impossible to resume this episode on the other host.
    saved = [0, 398, 337, 153, 0, 5, 2, 5, 2, 0, 2, 0, 172, 0, 1, 0, 199, 199, 0, 2, 5, 2, 0, 0]
    batch = Batch([200267], threads=1, episodes=[(179, saved)])
    state = unpack(batch.observe())[0, META:]
    assert state[673].view(np.uint32) == 0x3F4BF418


def test_paired_advantage_uses_both_outcomes_and_keeps_the_value_targets():
    # The two lanes have different terminal times. Unchanged decisions have
    # zero difference and are absent from the compact list of alternatives.
    trans = torch.zeros((2, 2, 5))
    trans[0, 0, 1] = trans[0, 0, 4] = 1
    trans[0, 1, 1] = 1
    values = torch.zeros(2, 2, 2)
    bootstrap = torch.zeros(2, 2)
    bootstrap[1, 1] = torch.logit(torch.tensor(0.9))
    rows = torch.tensor([0, 1, 3])
    chances = torch.tensor([0.4, 0.75, 1.0])
    cfg = small(win_mix=1.0, paired_mix=1.0, win_warmup=0)
    actor, critic = targets(trans, values, bootstrap, cfg, 12, paired=(rows, chances))
    _, ordinary = targets(trans, values, bootstrap, small(win_mix=1.0, win_warmup=0), 12)
    diff = torch.tensor([0.60, -0.75, 0.0, -0.10])
    torch.testing.assert_close(actor, (diff - diff.mean()) / diff.std(unbiased=False))
    torch.testing.assert_close(critic, ordinary)
    with pytest.raises(ValueError, match="paired"):
        targets(trans, values, bootstrap, cfg, 12)


def test_win_predictions_match_the_dual_critic_and_skip_the_action_head():
    torch.manual_seed(4)
    model = Policy()
    x = torch.from_numpy(unpack(Batch([5, 7, 11]).observe())[:, META:])
    with torch.no_grad():
        model.value[-1].weight.normal_(std=0.1)
        expected = model(x, dual=True)[1][:, 1].sigmoid()
        calls = []
        handle = model.key.register_forward_hook(lambda *args: calls.append(True))
        actual = model.win_probability(x)
        handle.remove()
    torch.testing.assert_close(actual, expected)
    assert not calls


def test_paired_training_rollout_branches_once_per_changed_move(tmp_path):
    cfg = small(win_mix=0.8, paired_mix=0.35, win_warmup=0)
    trainer = Trainer(tmp_path / "paired", cfg, "cpu")
    record = trainer.update()
    assert 0 < record["alternatives"] < cfg.envs * cfg.horizon
    assert record["step"] == cfg.envs * cfg.horizon
    assert np.isfinite(record["kl"])


def test_symmetric_actor_uses_opposite_effects_and_unchanged_critic():
    trans = torch.zeros((1, 3, 5))
    trans[0, :, 1] = 1
    trans[0, 0, 4] = 1
    value = torch.zeros(1, 3, 2)
    boot = torch.zeros(3, 2)
    cfg = small(win_mix=1.0, paired_mix=1.0, symmetric=True, win_warmup=0)
    paired = (torch.tensor([0, 1]), torch.tensor([0.25, 0.35]))
    actor, critic = targets(trans, value, boot, cfg, 0, paired=paired)
    _, single = targets(trans, value, boot, small(win_mix=1.0), 0)
    effect = torch.tensor([0.75, -0.35, 0.0])
    expected = effect / effect.square().mean().sqrt() * 0.5
    torch.testing.assert_close(actor, torch.stack((expected, -expected), dim=1))
    torch.testing.assert_close(critic, single)
    assert torch.isfinite(actor).all()


def test_symmetric_sampler_logs_both_choices_and_handles_repetitions(tmp_path):
    cfg = small(win_mix=0.9, paired_mix=0.18, symmetric=True, win_warmup=0)
    trainer = Trainer(tmp_path, cfg, "cpu")
    advantage, returns = trainer.rollout()
    assert advantage.shape == (cfg.envs * cfg.horizon, 2)
    assert returns.shape == advantage.shape
    act = trainer.actions.flatten(0, 1)
    different = act[:, 0] != act[:, 1]
    assert trainer.alternatives == different.sum() > 0
    assert not advantage[~different, 1].count_nonzero()
    with torch.no_grad():
        logits, _ = trainer.model(trainer.x.flatten(0, 1))
        expected = logits.log_softmax(1).gather(1, act)
        torch.testing.assert_close(trainer.lp.flatten(0, 1), expected, rtol=1e-4, atol=1e-5)


def test_shuffled_actor_uses_current_parameters_and_matches_forward():
    torch.manual_seed(7)
    online = Policy(32)
    with torch.no_grad():
        online.score[-1].weight.uniform_(-0.3, 0.3)
        online.value[-1].weight.uniform_(-0.1, 0.1)
    normal = copy.deepcopy(online)
    sim = Batch(list(range(470, 502)), threads=1)
    frames = [unpack(sim.observe())[:, META:]]
    for _ in range(6):
        frames.append(unpack(sim.step([0] * 32))[:, META:])
    x = torch.from_numpy(np.concatenate(frames))
    packed = online.prepare(x)
    for _ in range(2):
        # Force a new embedding table between minibatches. A stale graph or
        # caching the output of a learned layer must fail this comparison.
        with torch.no_grad():
            online.kind.weight.add_(0.5)
            normal.kind.weight.add_(0.5)
        idx = torch.randint(len(x), size=(73,))
        target = normal(x[idx], dual=True)
        got = online.prepared(packed, idx)
        torch.testing.assert_close(got, target, rtol=0, atol=0)
        for model, (logits, values) in zip([normal, online], [target, got], strict=True):
            model.zero_grad(set_to_none=True)
            (logits.softmax(1).square().sum() + values.square().mean()).backward()
        for left, right in zip(online.parameters(), normal.parameters(), strict=True):
            torch.testing.assert_close(left.grad, right.grad, rtol=0, atol=0)
