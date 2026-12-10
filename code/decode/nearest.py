"""Joint two-phase nearest reference centre; distance ties stay ambiguous."""
import numpy as np
from .result import query_mask, coordinate_result


class NearestCentreDecoder:
    def __init__(self, reference, *, positions="actual"):
        from scipy.spatial import cKDTree
        cloud = reference.phases.reshape(-1, 2)
        finite = np.isfinite(cloud).all(1)
        if not finite.any():
            raise ValueError("Reference contains no finite phase pairs")
        self.tree = cKDTree(cloud[finite])
        self.positions = reference.positions(positions).reshape(-1, 2)[finite]

    def decode(self, phases, *, mask=None, chunk_size=16384):
        q, valid = query_mask(phases, mask)
        if isinstance(chunk_size, bool) or int(chunk_size) != chunk_size or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        flat = q.reshape(-1, 2)
        uv, count = np.full(flat.shape, np.nan), np.zeros(len(flat), np.int32)
        ids = np.flatnonzero(valid.ravel())
        for start in range(0, len(ids), chunk_size):
            j = ids[start:start+chunk_size]
            distance, index = self.tree.query(flat[j], k=2, workers=1)
            ambiguous = abs(distance[:, 1]-distance[:, 0]) <= 1e-12
            uv[j] = self.positions[index[:, 0]]
            count[j] = np.where(ambiguous, 2, 1)
        return coordinate_result(uv.reshape(q.shape), count.reshape(q.shape[:-1]), valid)
