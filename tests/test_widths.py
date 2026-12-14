import numpy as np
import pytest
import torch
from barlatro.checkpoint import load, metadata
from barlatro.policy import Policy
from barlatro.train import Settings, Trainer


@pytest.mark.parametrize("size,width", [("small", 128), ("medium", 256), ("large", 512)])
def test_size_changes_both_layers_and_all_context_heads(size, width, tmp_path):
    torch.set_num_threads(1)
    net = Policy(size)
    assert (net.trunk[0].in_features, net.trunk[0].out_features) == (840, width)
    assert (net.trunk[3].in_features, net.trunk[3].out_features) == (width, width)
    assert net.kind.in_features == net.query.in_features == net.critic.in_features == width
    assert not hasattr(net, "chips")
    assert (
        sum(p.numel() for p in net.parameters()) == {128: 239438, 256: 494158, 512: 1101902}[width]
    )
    assert net.project.out_features == 32
    cfg = Settings(size=size, envs=120, horizon=3, minibatch=120, epochs=1, threads=1)
    t = Trainer(cfg, tmp_path / "run", "cpu")
    assert t.steps == 0 and not t.optim.state
    assert t.net.size == size
    t.update()
    t.save()
    model = load(t.out / "latest.npz")
    clone = Trainer.resume(t.out / "resume.npz", tmp_path / "resume", "cpu")
    assert clone.cfg == cfg and model.reward == "blind_win" and model.size == size
    with np.load(t.out / "latest.npz", allow_pickle=False) as d:
        assert metadata(d)["hidden"] == [width, width]
        rules = metadata(d)["rules"]
        assert rules["max_free_moves"] == 10
        assert rules["blind_reward"] == 0.01
        assert rules["ante_reward"] == 0.0
        assert rules["win_bonus"] == 1.0
    for left, right in zip(t.net.parameters(), model.parameters(), strict=True):
        assert torch.equal(left, right)
    t.update()
    clone.update()
    for left, right in zip(t.net.parameters(), clone.net.parameters(), strict=True):
        assert torch.equal(left, right)


def test_invalid_size_rejected():
    with pytest.raises(ValueError):
        Settings(size="wrong")
    with pytest.raises(ValueError):
        Policy("wrong")


def test_all_sizes_start_with_matched_deals(tmp_path):
    from barlatro.pair import initial_state, prepare_sizes

    torch.set_num_threads(1)
    runs = prepare_sizes(tmp_path / "sizes", "cpu", 1)
    assert list(runs) == ["small", "medium", "large"]
    assert len({initial_state(run)["observation"] for run in runs.values()}) == 1
    assert len({initial_state(run)["weights"] for run in runs.values()}) == 3
    assert len({p.data_ptr() for tr in runs.values() for p in tr.net.parameters()}) == sum(
        len(list(t.net.parameters())) for t in runs.values()
    )
    for size, n in (("small", 239438), ("medium", 494158), ("large", 1101902)):
        a = runs[size]
        assert sum(p.numel() for p in a.net.parameters()) == n
        assert a.steps == 0 and not a.optim.state
    restored = prepare_sizes(tmp_path / "again", "cpu", 1, tmp_path / "sizes")
    for key in runs:
        assert restored[key].cfg == runs[key].cfg
        assert initial_state(restored[key]) == initial_state(runs[key])
