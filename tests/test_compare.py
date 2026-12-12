import json

import pytest
from barlatro import compare
from barlatro.train import Settings, Trainer


def games(kind):
    values = [(True, True), (True, False), (True, False), (False, True), (False, False)]
    return [
        {
            "seed": i,
            "game": [1, 1],
            "won": bool(x[kind]),
            "unique_blinds": 10 - kind + i,
            "unique_antes": 2 + i,
            "ante": 4 + i,
            "steps": 70 + i,
            "truncated": False,
        }
        for i, x in enumerate(values)
    ]


def test_paired_statistics():
    blind, ante = games(0), games(1)
    info = compare.paired(blind, ante)
    assert info["games"] == 5
    assert info["larger_only"] == 2 and info["smaller_only"] == 1
    assert info["both"] == 1 and info["neither"] == 1
    assert info["win_difference"] == pytest.approx(0.2)
    assert info["unique_blinds_difference"] == 1
    assert info["unique_antes_difference"] == 0
    assert info["win_difference_95"][0] < 0.2 < info["win_difference_95"][1]
    assert compare.paired(blind, blind)["win_difference_95"][0] < 0
    assert compare.paired(blind, blind)["win_difference_95"][1] > 0
    assert info["discordance_p"] == pytest.approx(1.0)
    assert compare.discordance_p(0, 8) == pytest.approx(2.0**-7)
    assert compare.discordance_p(1024, 1024) == 1
    with pytest.raises(ValueError, match="matched"):
        compare.paired(blind, ante[::-1])
    with pytest.raises(ValueError, match="matched"):
        compare.paired(blind, ante[:-1])
    with pytest.raises(ValueError, match="seed"):
        compare.paired(blind + blind, ante + ante)


def test_compare_command(tmp_path, capsys):
    for mode in ("small", "medium", "large"):
        trainer = Trainer(Settings(size=mode), tmp_path / mode, "cpu")
        trainer.save()
    out = tmp_path / "report"
    args = ["--models", str(tmp_path), "--out", str(out), "--episodes", "120", "--random"]
    compare.main(args)
    p = json.loads((out / "large-vs-small" / "paired.json").read_text())
    assert p["steps_per_policy"] == 0
    assert p["overall"]["win_difference"] == 0
    assert len(p["decks"]) == 15 and len(p["stakes"]) == 8 and len(p["pairs"]) == 120
    for policy in ("small", "medium", "large", "random"):
        assert len((out / policy / "games.csv").read_text().splitlines()) == 121
    with pytest.raises(SystemExit):
        compare.main(args)
    # Mismatched checkpoints must fail before either policy is evaluated.
    trainer.cfg = Settings(size="large", discount=0.98)
    trainer.save()
    with pytest.raises(ValueError, match="settings"):
        compare.main(
            ["--models", str(tmp_path), "--out", str(tmp_path / "mismatch"), "--episodes", "120"]
        )
