"""Rewards for first clears through the first victory, in hundredths of a point."""

from . import _native as n

BLIND = 1
ANTE = 5
WIN = 100


def credited_ante(metadata):
    # A new boss must also qualify for blind credit to earn the ante bonus.
    return metadata[..., n.FIRST_ANTE] * metadata[..., n.CREDITED_BLIND]


def total(blinds, antes, wins):
    """Accept either event arrays or counts. Add all bonuses before converting to points."""
    return (BLIND * blinds + ANTE * antes + WIN * wins) / 100
