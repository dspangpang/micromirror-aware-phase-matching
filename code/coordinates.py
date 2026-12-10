"""Logical mirror IDs and nominal/actual Diamond projector coordinates."""
import numpy as np


def mirror_positions(logical_xy, mode="actual"):
    """Map integer (...,2) mirror IDs to native projector coordinate units."""
    ids = np.asarray(logical_xy)
    if mode not in ("actual", "nominal"):
        raise ValueError("positions must be actual or nominal")
    if ids.shape[-1:] != (2,) or not np.isfinite(ids).all() or np.any(ids != np.floor(ids)):
        raise ValueError("Expected finite integer mirror IDs (...,2)")
    x, y = ids[..., 0], ids[..., 1]
    return np.stack((2 * x + (y % 2 if mode == "actual" else .5), y), axis=-1).astype(float)


def mirror_centres(height, width, mode="actual"):
    if int(height) != height or int(width) != width or min(height, width) < 1:
        raise ValueError("Positive integer mirror dimensions required")
    y, x = np.indices((int(height), int(width)))
    return mirror_positions(np.stack((x, y), axis=-1), mode)


def row_offset(y):
    """Piecewise-linear stagger extension between integer rows."""
    value = np.mod(np.asarray(y, float), 2.)
    return np.where(value <= 1., value, 2. - value)


def nominal_to_actual(uv):
    """Explicit coordinate-conversion control; never applied implicitly."""
    out = np.asarray(uv, float).copy()
    if out.shape[-1:] != (2,):
        raise ValueError("Expected coordinates (...,2)")
    out[..., 0] += row_offset(out[..., 1]) - .5
    return out
