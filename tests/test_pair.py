import json

import numpy as np
import pytest


def test_command_starts_at_white_and_resumes(tmp_path):
    from barlatro.pair import main

    a, b = tmp_path / "a", tmp_path / "b"
    opts = [
        "--size",
        "small",
        "--device",
        "cpu",
        "--threads",
        "1",
        "--updates",
        "1",
        "--validation-games",
        "0",
    ]
    main([*opts, "--out", str(a)])
    main([*opts, "--out", str(b), "--resume", str(a)])
    for index, folder in enumerate((a, b)):
        logs = [json.loads(r) for r in (folder / "small" / "events.jsonl").read_text().splitlines()]
        assert logs[0]["event"] == ("resume" if index else "start")
        row = logs[1]
        assert row["steps"] == (index + 1) * 30720
        assert row["batches"] in (4, 8, 12, 16)  # KL stopping occurs between epochs.
        assert (
            row["reward"]
            == (row["credited_blinds"] + 5 * row["credited_antes"] + 100 * row["win_events"]) / 100
        )
        assert row["curriculum_progress"] == index / 32767
        assert (folder / "checkpoint.txt").read_text().strip() == str(index + 1)
        with np.load(folder / "small" / "resume.npz", allow_pickle=False) as data:
            info = json.loads(data["manifest"].tobytes())
            assert info["settings"]["reward"] == "blind_ante_win"
            assert info["settings"]["minibatch"] == 7680
            assert info["settings"]["epochs"] == 4
            assert info["settings"]["curriculum_updates"] == 32768
            assert info["steps"] == row["steps"]
    with pytest.raises(SystemExit):
        main([*opts, "--out", str(b)])
