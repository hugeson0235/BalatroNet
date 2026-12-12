"""Stable one-based deck and stake IDs for training, evaluation and replay."""

from __future__ import annotations

DECKS = (
    "Red",
    "Blue",
    "Yellow",
    "Green",
    "Black",
    "Magic",
    "Nebula",
    "Ghost",
    "Abandoned",
    "Checkered",
    "Zodiac",
    "Painted",
    "Anaglyph",
    "Plasma",
    "Erratic",
)
STAKES = ("White", "Red", "Green", "Black", "Blue", "Purple", "Orange", "Gold")
Game = tuple[int, int]


def _select(value: str | int, choices: tuple[str, ...], kind: str) -> list[int]:
    text = str(value).strip().lower().removesuffix(" " + kind)
    if kind == "deck":
        text = text.removeprefix("b_")
    if text == "all":
        return list(range(1, len(choices) + 1))
    for i, name in enumerate(choices, 1):
        if text in (str(i), name.lower()):
            return [i]
    raise ValueError(f"Unknown {kind} {value!r}. Choose all or one of {', '.join(choices)}")


def schedule(
    count: int, deck: str | int = "all", stake: str | int = "all", *, offset: int = 0
) -> list[Game]:
    """Cycle through all combinations independent of evaluation batch size.

    The 15 and 8 IDs are coprime. Advancing both axes each time visits all
    120 pairs exactly once per cycle. A fixed axis has period one.
    """
    decks = _select(deck, DECKS, "deck")
    stakes = _select(stake, STAKES, "stake")
    if count < 0 or offset < 0:
        raise ValueError("Negative game count or offset")
    return [(decks[i % len(decks)], stakes[i % len(stakes)]) for i in range(offset, offset + count)]


def deck_key(deck_id: int) -> str:
    return "b_" + DECKS[deck_id - 1].lower()


def names(game: Game) -> tuple[str, str]:
    deck, stake = game
    return DECKS[deck - 1] + " Deck", STAKES[stake - 1] + " Stake"


def add_game_arguments(parser, *, single=False):
    parser.add_argument(
        "--deck", default="red" if single else "all", help="Deck name, number (1-15) or all"
    )
    parser.add_argument(
        "--stake", default="white" if single else "all", help="Stake name, number (1-8) or all"
    )
