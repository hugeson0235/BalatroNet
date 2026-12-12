"""End-to-end CPU regression tests for the GPU training path."""

import hashlib
import json

import numpy as np
import pytest
import torch
from barlatro.policy import Policy, load_policy, save_policy
from barlatro.train import Settings, Trainer, gae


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
