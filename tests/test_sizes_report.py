import runpy
from pathlib import Path

import pytest

api = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "compare_sizes.py"))


def games(wins, blinds):
    return [
        {
            "seed": 100 + i,
            "game": (i + 1, 1),
            "won": x,
            "unique_blinds": y,
            "unique_antes": y // 3,
            "ante": 1 + y // 3,
            "steps": 50 + y,
            "truncated": False,
        }
        for i, (x, y) in enumerate(zip(wins, blinds, strict=True))
    ]


def test_size_difference_paired_by_game():
    a = games([1, 0, 1], [9, 2, 8])
    b = games([1, 0, 0], [8, 1, 7])
    result = api["difference"]("large", "small", "ante", a, b)
    assert result["larger_only"] == 1 and result["smaller_only"] == 0
    assert result["win_rate_difference"] == pytest.approx(1 / 3)
    assert result["unique_blinds_difference"] == 1
    assert result["unique_blinds_lo"] == result["unique_blinds_hi"] == 1
    assert result["unique_antes_difference"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="matched"):
        api["difference"]("large", "small", "ante", a, b[::-1])


def test_no_comparison_across_different_budgets_or_seeds():
    data = {"steps": 217, "first_seed": 21, "stream": 7, "games": 120, "rules": {}}
    for field in ("steps", "first_seed", "stream", "games", "rules"):
        with pytest.raises(ValueError, match="same"):
            api["validate"]([data, {**data, field: 0}])
    api["validate"]([data, data.copy()])


def test_maxima_can_occur_in_different_games():
    rows = [
        {"seed": 11, "unique_blinds": 20, "unique_antes": 6},
        {"seed": 12, "unique_blinds": 9, "unique_antes": 9},
        {"seed": 13, "unique_blinds": 20, "unique_antes": 4},
    ]
    assert api["maxima"](rows) == {
        "max_unique_blinds": 20,
        "max_unique_blinds_seed": 11,
        "max_unique_antes": 9,
        "max_unique_antes_seed": 12,
    }
