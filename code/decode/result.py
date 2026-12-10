"""Common coordinate result and query-mask convention."""
from dataclasses import dataclass
import numpy as np


@dataclass
class CoordinateResult:
    uv: np.ndarray
    valid: np.ndarray
    solution_count: np.ndarray  # -1 overlap, 0 none, 1 unique, >=2 ambiguous


def query_mask(phases, mask=None):
    q = np.asarray(phases, float)
    if q.shape[-1:] != (2,):
        raise ValueError("Expected phases (...,2)")
    valid = np.isfinite(q).all(axis=-1)
    if mask is not None:
        if np.shape(mask) != valid.shape:
            raise ValueError("Mask shape must match phase pixels")
        valid &= np.asarray(mask, bool)
    return q, valid


def coordinate_result(uv, counts=None, mask=None):
    values, finite = query_mask(uv, mask)
    counts = finite.astype(np.int32) if counts is None else np.asarray(counts, np.int32).copy()
    if counts.shape != finite.shape:
        raise ValueError("Solution counts must match coordinate pixels")
    # Preserve overlap/multiple states, but an invalid input is not a solution.
    counts[(counts == 1) & ~finite] = 0
    if mask is not None:
        counts[~np.asarray(mask, bool)] = 0
    valid = (counts == 1) & finite
    return CoordinateResult(np.where(valid[..., None], values, np.nan), valid, counts)
