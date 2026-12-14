"""End-to-end coverage for the variable-size actor and critic."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from barlatro import _native as n
from barlatro.checkpoint import load, metadata
from barlatro.evaluate import evaluate
from barlatro.games import schedule
from barlatro.policy import act, make_policy
from barlatro.sample import groups, rows
from barlatro.train import Settings, Trainer


def model():
    torch.set_num_threads(1)
    torch.manual_seed(271)
    return make_policy("transformer")


def observations(batch):
    return np.frombuffer(batch.tokens(), np.float32).reshape(len(batch.games()), -1)


def test_architecture_and_dynamic_padding():
    net = model().eval()
    assert sum(p.numel() for p in net.parameters()) == 1_102_680
    assert n.TOKEN_PREFIX == 311 and n.TOKEN_WIDTH == 18
    assert n.REFERENCE_WIDTH == 8
    seeds = [11, 12]
    batch = n.Batch(seeds, [(1, 1), (12, 1)], tokenized=True)
    bare = observations(batch)
    assert bare.shape == (2, n.TOKEN_PREFIX)
    batch.targets([2, 2])
    batch.step([0, 0])
    obs = torch.from_numpy(observations(batch))
    entities = obs[:, n.TOKEN_PREFIX :].view(2, -1, n.TOKEN_WIDTH)
    assert entities.shape == (2, 10, 18)
    assert (entities[:, :, 15] == 1).sum(1).tolist() == [8, 10]
    assert not entities[:, :, 13].any()
    assert not obs[:, n.KINDS + 211 : n.KINDS + 235].any()
    with torch.no_grad():
        _, logits, v = net.encode(obs)
        _, single, sv = net.encode(obs[:1, : -2 * n.TOKEN_WIDTH])
    torch.testing.assert_close(single[0], logits[0], atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(sv, v[:1], atol=2e-6, rtol=1e-5)


def test_token_references_preserve_every_legal_choice():
    batch = n.Batch([3], [(12, 1)], tokenized=True)
    batch.targets([2])
    batch.step([0])
    for kind in [0, 1, 17, 18, 19, 20]:
        counts, buf = batch.targets([kind])
        refs = np.frombuffer(buf, np.int32).reshape(-1, n.REFERENCE_WIDTH)
        assert len(refs) == counts[0]
        if kind in (0, 1):
            assert len(refs) == 637
        for ref, (_, i, cards) in zip(refs, batch.choices(0), strict=True):
            assert ref[7] == len(cards or [])
            assert ref[:5].tolist() == [c + 1 for c in cards or []] + [0] * (5 - ref[7])
            if i is not None:
                assert ref[5:7].tolist() == [i + 1, i if kind == 17 else i + 2]
            else:
                assert not ref[5:7].any()


@pytest.mark.parametrize("fixture", ["ante8.json", "vouchers.json"])
def test_item_targets_and_transitions_match_jackdaw_on_complete_runs(fixture):
    data = json.loads(Path(__file__).with_name(fixture).read_text())
    game = tuple(data["game"]) if "game" in data else (data["deck"], data["stake"])
    args = [data["seed"]], [game]
    batch = n.Batch(*args, auto=False, tokenized=True)
    baseline = n.Batch(*args, auto=False)
    seen = set()
    for kind, choice in data["selections"]:
        entities = observations(batch)[0, n.TOKEN_PREFIX :].reshape(-1, n.TOKEN_WIDTH)
        counts, refs = batch.targets([kind])
        expected, raw = baseline.targets([kind])
        assert counts == expected
        refs = np.frombuffer(refs, np.int32).reshape(-1, n.REFERENCE_WIDTH)
        assert (refs[:, :7] >= 0).all() and (refs[:, :7] <= len(entities)).all()
        # The MLP adapter independently resolves each item through the game's
        # original area, including separate shop stock, voucher and booster indices.
        src = refs[:, 5]
        if src.any():
            seen.add(n.ACTIONS[kind])
            ids = np.frombuffer(raw, "<u2").reshape(-1, n.WIDTH // 2)[:, -1]
            np.testing.assert_array_equal(entities[src - 1, 16], ids)
        frame = rows(batch.step([choice]))
        base = rows(baseline.step([choice]))
        np.testing.assert_array_equal(frame[:, : n.META + n.KINDS], base[:, : n.META + n.KINDS])
    assert frame[0, 1] == 1
    if fixture == "ante8.json":
        assert {"OpenBooster", "PickPackCard", "RedeemVoucher", "BuyCard", "UseConsumable"} <= seen


def test_ppo_log_probability_and_chunked_gradient():
    net = model()
    b = n.Batch(list(range(15)), schedule(15, stake=1), tokenized=True)
    b.targets([2] * 15)
    frame = rows(b.step([0] * 15))
    uniforms = np.random.default_rng(5).random((2, 15))
    uniforms[0, :6] = 0.0
    s = act(net, b, frame, uniforms)
    start, owner = groups(s.counts)
    inputs = tuple(map(torch.as_tensor, (s.state, s.kinds, s.features, owner, start + s.choices)))
    assert s.counts.max() >= 637
    lp, entropy, v = net.loss_inputs(*inputs)
    np.testing.assert_allclose(lp.detach(), s.logp, atol=3e-5)
    np.testing.assert_allclose(v.detach(), s.values, atol=3e-5)
    (lp.mean() + entropy.mean() + v.mean()).backward()
    expected = [p.grad.clone() for p in net.parameters()]
    net.zero_grad()
    net.chunk_size = 113
    lp2, ent2, v2 = net.loss_inputs(*inputs)
    torch.testing.assert_close(lp2, lp)
    torch.testing.assert_close(ent2, entropy)
    (lp2.mean() + ent2.mean() + v2.mean()).backward()
    for p, grad in zip(net.parameters(), expected, strict=True):
        torch.testing.assert_close(p.grad, grad, atol=3e-5, rtol=1e-4)
    assert net.card.weight.grad.abs().sum() > 0


def test_transformer_checkpoint_and_evaluation(tmp_path):
    torch.set_num_threads(1)
    cfg = Settings(size="transformer", envs=15, horizon=8, epochs=2, minibatch=60, threads=1)
    t = Trainer(cfg, tmp_path / "test", "cpu")
    step = t.update()
    assert step["batches"] in (2, 4)
    assert np.isfinite(step["gradient"]) and step["gradient"] > 0
    t.save()
    with np.load(t.out / "latest.npz", allow_pickle=False) as f:
        manifest = metadata(f)
        assert manifest["transformer"]["heads"] == 4
    # Head count can change attention semantics without changing weight shapes.
    manifest["transformer"]["heads"] = 8
    with pytest.raises(ValueError, match="architecture"):
        metadata({"manifest": np.frombuffer(json.dumps(manifest).encode(), np.uint8)})
    clone = Trainer.resume(t.out / "resume.npz", tmp_path / "next", "cpu")
    assert clone.sim.episodes() == t.sim.episodes()
    a, b = t.update(), clone.update()
    assert a["reward"] == b["reward"] and a["actions"] == b["actions"]
    for left, right in zip(t.net.parameters(), clone.net.parameters(), strict=True):
        assert torch.equal(left, right)
    restored = load(t.out / "latest.npz")
    assert restored.size == "transformer"
    results = evaluate(restored, 32001, 6, batch=4, threads=1)
    assert len(results) == 6 and all(not x["truncated"] for x in results)
