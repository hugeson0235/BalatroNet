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
    check_objective = runpy.run_path(str(script))["check_objective"]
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
    (tmp_path / "trial.json").write_text(json.dumps({"settings": cfg, "checks": checks}))
    path = tmp_path / "wins.csv"
    first = "update,seed,initial,mix_0,mix_55,mix_85\n1,121,1,0,1,1\n"
    path.write_text(first + "1,122,0,1,1,0\n")
    check_objective(tmp_path, {digest: 128})
    path.write_text(first + "1,121,0,1,1,0\n")
    with pytest.raises(ValueError, match="seed"):
        check_objective(tmp_path, {digest: 128})
    path.write_text(first + "1,122,0,1,0,0\n")
    with pytest.raises(ValueError, match="win"):
        check_objective(tmp_path, {digest: 128})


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
