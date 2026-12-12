import json

import pytest
from barlatro import evaluate, train


def test_cli_evaluation_replay(tmp_path, capsys):
    file = tmp_path / "decisions.jsonl"
    evaluate.main(
        [
            "--random",
            "--start",
            "151",
            "--episodes",
            "12",
            "--batch",
            "4",
            "--deck",
            "Painted",
            "--stake",
            "Gold",
            "--trace",
            str(file),
            "--out",
            str(tmp_path / "metrics"),
        ]
    )
    report = json.loads((tmp_path / "metrics" / "summary.json").read_text())
    assert report["games"] == 12 and report["rules"]["end_on_win"] is False
    assert len(report["by_pair"]) == 1
    assert len((tmp_path / "metrics" / "games.csv").read_text().splitlines()) == 13
    pytest.importorskip("jackdaw._core")
    from barlatro.replay import verify

    assert verify(file)["games"] == 12
    text = file.read_text()
    first = json.loads(text.splitlines()[0])
    assert first["cards"] is None
    first["reward"] += 10.0
    file.write_text(json.dumps(first) + "\n" + text.split("\n", 1)[1])
    with pytest.raises(ValueError):
        verify(file)


def test_fresh_training_command_then_resume(tmp_path, capsys):
    dst = tmp_path / "fresh"
    train.main(
        [
            "--device",
            "cpu",
            "--updates",
            "1",
            "--envs",
            "120",
            "--epochs",
            "1",
            "--horizon",
            "4",
            "--minibatch",
            "240",
            "--out",
            str(dst),
            "--validation-games",
            "120",
        ]
    )
    assert (dst / "best.npz").exists()
    args = [
        "--device",
        "cpu",
        "--updates",
        "1",
        "--resume",
        str(dst / "resume.npz"),
        "--validation-games",
        "0",
    ]
    dst2 = tmp_path / "resumed"
    train.main(args + ["--out", str(dst2)])
    info = [json.loads(line) for line in (dst2 / "events.jsonl").read_text().splitlines()]
    assert [r["steps"] for r in info if r["event"] == "update"] == [960]
    with pytest.raises(SystemExit):
        train.main(["--device", "cpu", "--out", str(dst)])
