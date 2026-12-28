"""Random numbers looked up by key instead of drawn in sequence.

A draw depends only on the seed, a stream name and the keys of the thing it describes (a SKU, a store, a day). So the
window length, the batch size and the presence of other SKUs can't change it. No random state exists to be mutated.
"""
from __future__ import annotations

from zlib import crc32

import numpy as np

_STEP = np.uint64(0x9E3779B97F4A7C15)
_S30, _S27, _S31, _S11 = (np.uint64(x) for x in (30, 27, 31, 11))
_M1, _M2 = np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)


def _mix(h: np.ndarray) -> np.ndarray:
    """The splitmix64 finalizer."""
    h = (h ^ (h >> _S30)) * _M1
    h = (h ^ (h >> _S27)) * _M2
    return h ^ (h >> _S31)


def _key(k) -> np.ndarray:
    return np.atleast_1d(np.asarray(k)).astype(np.int64).astype(np.uint64)


def _unit(h: np.ndarray) -> np.ndarray:
    return (h >> _S11) * 2.0 ** -53


def prefix(seed: int, stream: str, *keys) -> np.ndarray:
    """The part of a draw fixed by its first keys. `follow(prefix(..., a), b)` equals `uniform(..., a, b)`."""
    h = _mix(np.array([seed], np.uint64) * _STEP + np.uint64(crc32(stream.encode())))
    for k in keys:
        h = _mix((h ^ _mix(_key(k) + _STEP)) + _STEP)
    return h


def follow(h: np.ndarray, key) -> np.ndarray:
    return _unit(_mix((h ^ _mix(_key(key) + _STEP)) + _STEP))


def uniform(seed: int, stream: str, *keys) -> np.ndarray:
    """Values in [0, 1), one for each combination of the broadcast integer keys."""
    return _unit(prefix(seed, stream, *keys))


def normal(seed: int, stream: str, *keys) -> np.ndarray:
    """Standard normal values, by the Box-Muller transform."""
    a, b = uniform(seed, stream + " a", *keys), uniform(seed, stream + " b", *keys)
    return np.sqrt(-2 * np.log1p(-a)) * np.cos(2 * np.pi * b)


def integers(low: int, high: int, seed: int, stream: str, *keys) -> np.ndarray:
    """Whole numbers from low up to, not including, high."""
    return low + np.floor(uniform(seed, stream, *keys) * (high - low)).astype(np.int64)


def exponential(seed: int, stream: str, *keys) -> np.ndarray:
    return -np.log1p(-uniform(seed, stream, *keys))
