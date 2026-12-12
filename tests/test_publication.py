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
