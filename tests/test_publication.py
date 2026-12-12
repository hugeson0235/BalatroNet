"""Exercise the publication checks on an actual training snapshot."""

import hashlib
import json
import runpy
from pathlib import Path

import numpy as np
import pytest
from barlatro.train import Settings, Trainer


def test_publication_rejects_unreplayable_game_even_with_a_matching_checksum(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "verify_results.py"
    check_snapshot = runpy.run_path(str(script))["check_snapshot"]
    cfg = Settings(envs=4, horizon=8, minibatch=16, validation=4, threads=1, epochs=1)
    trainer = Trainer(tmp_path / "run", cfg, "cpu")
    trainer.update()
    valid = trainer.validate()
    snapshot = trainer.out / "resume.npz"
    info = {
        "file": str(snapshot),
        "steps": 32,
        "updates": 1,
        "sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        "best_sha256": valid["sha256"],
    }
    check_snapshot(info, valid["sha256"])

    # Swap one active game for a different, individually valid episode.
    with np.load(snapshot, allow_pickle=False) as data:
        arrays = dict(data)
    manifest = json.loads(arrays["manifest"].tobytes())
    manifest["episodes"][0] = [1, []]
    arrays["manifest"] = np.frombuffer(json.dumps(manifest).encode(), np.uint8)
    np.savez(snapshot, **arrays)
    info["sha256"] = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="Replay"):
        check_snapshot(info, valid["sha256"])


def test_objective_comparison_rejects_changes_to_matched_deals(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "verify_results.py"
    check_trial = runpy.run_path(str(script))["check_trial"]
    weights = tmp_path / "initial.npz"
    weights.write_bytes(b"reference policy")
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    cfg = {"initial_sha256": digest, "initial_steps": 128, "envs": 4, "horizon": 8}
    rows = {
        "initial": {"wins": 1, "step": 128, "sha256": digest},
        "mix_0": {"wins": 1, "step": 160},
        "mix_55": {"wins": 2, "step": 160},
        "mix_85": {"wins": 1, "step": 160},
    }
    checks = [{"first_seed": 121, "update": 1, "episodes": 2, "results": rows}]
    (tmp_path / "trial.json").write_text(
        json.dumps({"settings": cfg, "mixes": [0.0, 0.55, 0.85], "checks": checks})
    )
    path = tmp_path / "wins.csv"
    first = "update,seed,initial,mix_0,mix_55,mix_85\n1,121,1,0,1,1\n"
    path.write_text(first + "1,122,0,1,1,0\n")
    check_trial(tmp_path, {digest: 128}, "win_mix")
    path.write_text(first + "1,121,0,1,1,0\n")
    with pytest.raises(ValueError, match="seed"):
        check_trial(tmp_path, {digest: 128}, "win_mix")
    path.write_text(first + "1,122,0,1,0,0\n")
    with pytest.raises(ValueError, match="win"):
        check_trial(tmp_path, {digest: 128}, "win_mix")


def history_check():
    script = Path(__file__).resolve().parents[1] / "scripts" / "verify_results.py"
    check = runpy.run_path(str(script))["check_history"]
    meta = {"steps": 64}
    cfg = {"initial_steps": 0, "envs": 4, "horizon": 8, "eval_every": 2, "validation": 4}
    window = {
        "updates": 2,
        "update": 2,
        "wins": 1,
        "episodes": 2,
        "step": 64,
        "seconds": 1.0,
        "truncated": 0,
    }
    record = {
        "blinds": 2.0,
        "episodes": 4,
        "wins": 1,
        "win_rate": 0.25,
        "score": 4.0,
        "truncated": 0,
    }
    totals = {"decisions": 64, "updates": 2, "episodes": 2, "wins": 1, "truncated": 0}
    stage = {
        "name": "A",
        "settings": cfg,
        "train": [window],
        "totals": totals,
        "validation": [
            dict(record, step=0, update=0, sha256="start", best=True),
            dict(record, step=64, update=2, sha256="end", best=False),
        ],
    }
    model = {"metadata": meta, "sha256": "end", "stage": "A", "validation_update": 2}
    report = {"model": model, "totals": totals.copy(), "stages": [stage]}
    return lambda: check(report, "end", meta), report, stage


def test_history_does_not_credit_updates_lost_on_interruption():
    check, _, stage = history_check()
    check()
    stage["interruption"] = {
        "completed_updates": 3,
        "archived_updates": 2,
        "discarded_decisions": 32,
    }
    check()
    stage["interruption"]["discarded_decisions"] = 64
    with pytest.raises(ValueError, match="discarded"):
        check()


def test_history_counts_alternative_moves_separately():
    check, report, stage = history_check()
    stage["settings"]["paired_mix"] = 0.2
    stage["totals"]["alternatives"] = report["totals"]["alternatives"] = 9
    stage["train"][0]["alternatives"] = 9
    check()
    report["totals"]["alternatives"] = 10
    with pytest.raises((AssertionError, ValueError), match="alternatives"):
        check()
    report["totals"]["alternatives"] = 9
    stage["settings"]["paired_mix"] = 0.0
    with pytest.raises(ValueError, match="alternate"):
        check()
    stage["settings"]["paired_mix"] = 0.2
    stage["train"][0]["alternatives"] = 65
    with pytest.raises(ValueError, match="alternate"):
        check()


def test_paired_trial_counts_extra_simulations_separately(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "verify_results.py"
    check_trial = runpy.run_path(str(script))["check_trial"]
    weights = tmp_path / "initial.npz"
    weights.write_bytes(b"reference policy")
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    cfg = {"initial_sha256": digest, "initial_steps": 128, "envs": 4, "horizon": 8}
    rows = {
        "initial": {"wins": 0, "step": 128, "sha256": digest},
        "mix_0": {
            "wins": 1,
            "step": 160,
            "alternatives": 0,
            "training_games": 2,
            "training_truncations": 0,
        },
        "mix_18": {
            "wins": 1,
            "step": 160,
            "alternatives": 8,
            "training_games": 1,
            "training_truncations": 0,
        },
    }
    trial = {
        "settings": cfg,
        "parameter": "paired_mix",
        "mixes": [0.0, 0.18],
        "checks": [{"first_seed": 121, "update": 1, "episodes": 1, "results": rows}],
    }
    path = tmp_path / "trial.json"
    path.write_text(json.dumps(trial))
    (tmp_path / "wins.csv").write_text("update,seed,initial,mix_0,mix_18\n1,121,0,1,1\n")
    check_trial(tmp_path, {digest: 128}, "paired_mix")
    rows["mix_18"]["alternatives"] = 33
    path.write_text(json.dumps(trial))
    with pytest.raises(ValueError, match="alternative"):
        check_trial(tmp_path, {digest: 128}, "paired_mix")
    rows["mix_18"]["alternatives"] = 8
    rows["mix_0"]["alternatives"] = 2
    path.write_text(json.dumps(trial))
    with pytest.raises(ValueError, match="paired"):
        check_trial(tmp_path, {digest: 128}, "paired_mix")


def test_progress_comparison_rejects_unknown_weights_and_wrong_deals(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "verify_results.py"
    check_progress = runpy.run_path(str(script))["check_progress"]
    model = {
        "release": "A",
        "revision": "abc1234",
        "policy_sha256": "mock",
        "episodes": 2,
        "decisions": 32,
        "rules": 1,
        "wins": 2,
    }
    (tmp_path / "models.json").write_text(json.dumps([model]))
    path = tmp_path / "wins.csv"
    path.write_text("seed,A_rules,A_ppo\n21000000,0,1\n21000001,1,1\n")
    check_progress(tmp_path, {"mock": 32})
    with pytest.raises(ValueError, match="checkpoint"):
        check_progress(tmp_path, {"other": 32})
    path.write_text("seed,A_rules,A_ppo\n21000001,1,1\n21000001,0,1\n")
    with pytest.raises(ValueError, match="seed"):
        check_progress(tmp_path, {"mock": 32})


def test_release_average_checks_parents_and_result(tmp_path):
    from barlatro.average import average
    from barlatro.policy import Policy, save_policy

    script = Path(__file__).resolve().parents[1] / "scripts" / "verify_results.py"
    check_blend = runpy.run_path(str(script))["check_blend"]
    files = [tmp_path / name for name in ("a.npz", "b.npz")]
    parents = [save_policy(Policy(16), p, i, seed=7) for i, p in enumerate(files, 1)]
    target = tmp_path / "initial.npz"
    digest = average(files, target, [2, 1])
    entry = {
        "sha256": digest,
        "parents": [
            {"sha256": key, "weight": weight}
            for key, weight in zip(parents, [2 / 3, 1 / 3], strict=True)
        ],
    }
    check_blend(tmp_path, entry, digest)
    entry["parents"].reverse()
    entry["parents"][0]["weight"], entry["parents"][1]["weight"] = 2 / 3, 1 / 3
    with pytest.raises(ValueError, match="weights"):
        check_blend(tmp_path, entry, digest)
    files[0].write_bytes(b"damaged")
    with pytest.raises(ValueError, match="parent"):
        check_blend(tmp_path, entry, digest)
