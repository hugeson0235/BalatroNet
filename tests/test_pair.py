import json

import numpy as np
import pytest


def test_pair_command_starts_together_and_resumes(tmp_path, capsys):
    from barlatro.pair import main

    a, b = tmp_path / "a", tmp_path / "b"
    opts = ["--device", "cpu", "--threads", "1", "--updates", "1", "--validation-games", "0"]
    main([*opts, "--out", str(a)])

    def read(folder, method):
        return [json.loads(s) for s in (folder / method / "events.jsonl").read_text().splitlines()]

    blind, ante = read(a, "blind"), read(a, "ante")
    for k in ("weights", "observation", "credited"):
        assert blind[0][k] == ante[0][k]
    for events, key in ((blind, "unique_blinds"), (ante, "unique_antes")):
        assert events[1]["steps"] == 30720
        assert events[1]["reward"] == events[1][key]
    for x in ["blinds", "bosses", "unique_blinds", "unique_antes", "episodes", "actions"]:
        assert blind[1][x] == ante[1][x]
    main([*opts, "--out", str(b), "--resume", str(a)])
    for objective in ("blind", "ante"):
        rows = read(b, objective)
        assert rows[0]["event"] == "resume" and rows[0]["update"] == 1
        assert rows[1]["steps"] == 61440
        with np.load(b / objective / "resume.npz", allow_pickle=False) as file:
            manifest = json.loads(file["manifest"].tobytes())
            assert manifest["settings"]["reward"] == objective
            assert manifest["steps"] == 61440
    with pytest.raises(SystemExit):
        main([*opts, "--out", str(b)])
