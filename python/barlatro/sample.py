"""Sampling from legal types and variable-length target distributions."""

import numpy as np

from . import _native as n


def rows(buffer):
    return np.frombuffer(buffer, np.float32).reshape(-1, n.META + n.KINDS + n.STATE)


def groups(counts):
    counts = np.asarray(counts, dtype=np.int64)
    start = np.cumsum(counts) - counts
    owner = np.repeat(np.arange(len(counts)), counts)
    return start, owner


def draw(logits, start, owner, uniform):
    """Stable inverse CDF per segment. Return local offsets and log probabilities."""
    high = np.maximum.reduceat(logits, start)
    exp = np.exp(logits - high[owner], dtype=np.float64)
    cdf = np.empty(len(exp) + 1)
    cdf[0] = 0
    np.cumsum(exp, out=cdf[1:])
    begins = cdf[start]
    mass = np.diff(np.append(begins, cdf[-1]))
    # nextafter prevents a rounded boundary point falling into the next row.
    p = np.minimum(begins + uniform * mass, np.nextafter(begins + mass, begins))
    index = np.searchsorted(cdf[1:], p, side="right")
    return index - start, (logits[index] - high - np.log(mass)).astype(np.float32)


def dense_draw(logits, uniform):
    """Masked type logits may be -inf. Always sample an available type."""
    high = logits.max(1)
    cdf = np.exp(logits - high[:, None], dtype=np.float64).cumsum(1)
    total = cdf[:, -1]
    index = (cdf <= np.minimum(total * uniform, np.nextafter(total, 0.0))[:, None]).sum(1)
    return index, (logits[np.arange(len(index)), index] - high - np.log(total)).astype(np.float32)


def counter_uniforms(seeds, step, stream):
    """Two SplitMix64 variates per decision, independent of the evaluation batch."""
    # A live evaluation batch can contain games at different steps. Advance
    # each lane by the same two SplitMix64 increments as the scalar path.
    if np.ndim(step):
        seeds = np.asarray(seeds, dtype=np.uint64) + np.asarray(step, dtype=np.uint64) * np.uint64(
            0x3C6EF372FE94F82A
        )
        step = 0
    offset = (int(stream) + (2 * int(step) + 1) * 0x9E3779B97F4A7C15) % (1 << 64)
    x = (
        np.asarray(seeds, dtype=np.uint64)[None, :]
        + np.asarray([offset, (offset + 0x9E3779B97F4A7C15) % (1 << 64)], dtype=np.uint64)[:, None]
    )
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB
    return ((x ^ (x >> 31)) >> 11).astype(np.float64) * (2.0**-53)
