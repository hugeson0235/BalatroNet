"""A degree-seven Bernstein blend for White through Gold."""

from bisect import bisect_right
from itertools import accumulate
from math import comb

UPDATES = 32768
OBJECTIVE = "blind_ante_win"


def progress(completed, duration=UPDATES):
    """Update one uses White, the final one uses Gold. Additional updates stay Gold."""
    if duration < 2 or completed < 0:
        raise ValueError("Use nonnegative completed updates and a duration of at least two")
    return min(1.0, completed / (duration - 1))


def distribution(p):
    """Probability of drawing each of the eight ordered stakes."""
    if not 0 <= p <= 1:
        raise ValueError("Curriculum progress must lie in [0,1]")
    return tuple(comb(7, k) * p**k * (1 - p) ** (7 - k) for k in range(8))


def planned_stakes(count, p, rotation=0):
    """One quantile per deck per stratum, with rotating offsets for rounding.

    This does not consume the policy RNG. Lanes 0, 15, ... use the first deck.
    Changes apply only when a new game starts.
    """
    if count <= 0 or count % 15:
        raise ValueError("Training requires equal slots for each of the 15 decks")
    cuts = tuple(accumulate(distribution(p)))[:-1]
    return [
        1 + bisect_right(cuts, (15 * (i // 15) + (i + rotation) % 15 + 0.5) / count)
        for i in range(count)
    ]
