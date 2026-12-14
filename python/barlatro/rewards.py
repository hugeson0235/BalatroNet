"""Rewards for first clears through the first victory, in hundredths of a point."""

from . import _native as n

BLIND = 1
WIN = 100


def credited_ante(metadata):
    """Count first Boss Blind clears for reporting only."""
    return metadata[..., n.FIRST_ANTE] * metadata[..., n.CREDITED_BLIND]


def total(blinds, wins):
    """Add first Blind clears and victories before converting to points."""
    return (BLIND * blinds + WIN * wins) / 100
