"""Neighbour topology selects mirror IDs; coordinate labels are assigned later."""
import numpy as np


def cell_indices(x, y, shape, topology="diamond"):
    """Return selected query indices and (cells,4,2) logical mirror IDs.

    Diamond anchors are native hole centres. Logical anchors are compact-image
    top-left IDs. Neither branch assigns nominal or actual coordinate labels.
    """
    height, width = shape
    x, y = np.asarray(x, np.int64), np.asarray(y, np.int64)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("Matched one-dimensional cell anchors required")
    if topology == "diamond":
        ok = (x % 2 != y % 2) & (x >= 1) & (x < 2*width-1) & (y >= 1) & (y < height-1)
        j = np.flatnonzero(ok)
        u = np.stack((x[j], x[j]+1, x[j], x[j]-1), axis=1)
        v = np.stack((y[j]-1, y[j], y[j]+1, y[j]), axis=1)
        return j, np.stack(((u-v % 2)//2, v), axis=-1)
    if topology == "logical":
        ok = (x >= 0) & (x < width-1) & (y >= 0) & (y < height-1)
        j = np.flatnonzero(ok)
        lx = np.stack((x[j], x[j]+1, x[j]+1, x[j]), axis=1)
        ly = np.stack((y[j], y[j], y[j]+1, y[j]+1), axis=1)
        return j, np.stack((lx, ly), axis=-1)
    raise ValueError("Neighbourhood must be diamond or logical")
