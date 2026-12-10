"""Reference-only coarse localization and phase-compatible candidate cells."""
from dataclasses import dataclass
import numpy as np
from .lut import build_luts, interpolate_luts
from .neighbours import cell_indices
from .groups import PhaseCellGroups


@dataclass
class CandidateCells:
    query_ids: np.ndarray
    logical_ids: np.ndarray
    phases: np.ndarray  # (cells,2,4)


class CandidateSearch:
    def __init__(self, reference, neighbourhood="diamond"):
        if neighbourhood not in ("diamond", "logical"):
            raise ValueError("Neighbourhood must be diamond or logical")
        self.reference, self.neighbourhood = reference, neighbourhood
        # Always seed in actual native coordinates. Changing vertex labels
        # therefore leaves the coarse position and selected mirror IDs fixed.
        self.luts = build_luts(reference, tolerance=1e-9)
        self.groups = tuple(PhaseCellGroups(reference, k, neighbourhood) for k in range(2))

    def seed(self, phases):
        return interpolate_luts(phases, self.reference.axes, self.luts,
                                rule="mean", clamp=True, anchored=True)

    def candidates(self, query, seed, radius=0, production=True, *, native_window=False):
        q, seed = np.asarray(query, float), np.asarray(seed, float)
        if q.ndim != 2 or q.shape[1] != 2 or seed.shape != q.shape:
            raise ValueError("Matched query and seed arrays (N,2) required")
        if isinstance(radius, bool) or int(radius) != radius or radius < 0:
            raise ValueError("Search radius must be a nonnegative integer")
        finite = np.isfinite(q).all(1) & np.isfinite(seed).all(1)
        safe = np.where(np.isfinite(seed), seed, 0.)
        if native_window and self.neighbourhood == "logical":
            sy = np.floor(safe[:, 1]-.5).astype(np.int64)
            sx = np.floor((safe[:, 0]-1.5)/2).astype(np.int64)
        else:
            sy = np.floor(safe[:, 1]).astype(np.int64)
            sx = np.floor(safe[:, 0] if self.neighbourhood == "diamond" else (safe[:, 0]-.5)/2).astype(np.int64)
        extent = 1 + int(radius) if production else int(radius)
        x0, x1 = sx-extent, sx+extent+1
        y0, y1 = sy-extent, sy+extent+1
        if native_window:
            if self.neighbourhood == "diamond":
                x0, x1 = np.floor(safe[:,0])-radius, np.ceil(safe[:,0])+radius
                y0, y1 = np.floor(safe[:,1])-radius, np.ceil(safe[:,1])+radius
            else:
                x0 = np.ceil((np.floor(safe[:,0])-radius-1.5)/2)
                x1 = np.floor((np.ceil(safe[:,0])+radius-1.5)/2)
                y0 = np.ceil(np.floor(safe[:,1])-radius-.5)
                y1 = np.floor(np.ceil(safe[:,1])+radius-.5)
        elif production:
            if self.neighbourhood == "diamond":
                x1 = np.ceil(safe[:,0]).astype(np.int64)+extent
            y1 = np.ceil(safe[:,1]).astype(np.int64)+extent
        bounds = [np.asarray(v,np.int64) for v in (x0,x1,y0,y1)]
        bounds[1] = np.where(finite,bounds[1],bounds[0]-1)
        # Each phase selects its groups, then spatially restricts their members.
        # Intersect cell identities before constructing either phase contour.
        keys = []
        area = self.groups[0].area
        for k, index in enumerate(self.groups):
            qi, ci = index.query(q[:,k],bounds)
            keys.append(qi*area+ci)
        common = np.intersect1d(*keys,assume_unique=True)
        query_ids, cell_ids = common//area, common % area
        width = self.groups[0].width
        x, y = cell_ids % width, cell_ids//width
        # Preserve the deterministic local-cell order used by contour merging.
        order = np.lexsort((query_ids,x-sx[query_ids],y-sy[query_ids]))
        query_ids, x, y = query_ids[order], x[order], y[order]
        _, logical_ids = cell_indices(x,y,self.reference.shape,self.neighbourhood)
        phases = self.reference.cell_phases(logical_ids)
        # Rounded group membership never replaces each cell's exact phase range.
        compatible = np.all((q[query_ids] >= phases.min(2)-1e-9) &
                            (q[query_ids] <= phases.max(2)+1e-9),axis=1)
        return CandidateCells(query_ids[compatible],logical_ids[compatible],phases[compatible])



def phase_candidates(phases, reference_phases):
    """Complete phase-space search for explicitly supplied sparse cells."""
    from scipy.spatial import cKDTree
    low, high = reference_phases.min(2), reference_phases.max(2)
    finite = np.isfinite(reference_phases).all(axis=(1, 2))
    cell_ids = np.flatnonzero(finite)
    if not len(cell_ids) or not len(phases):
        return np.empty(0, int), np.empty(0, int)
    middle = (low[finite]+high[finite])/2
    radius = float(np.linalg.norm((high[finite]-low[finite])/2, axis=1).max())+1e-8
    candidates = cKDTree(middle).query_ball_point(phases, radius)
    qi = np.repeat(np.arange(len(phases)), [len(v) for v in candidates])
    ci = cell_ids[np.concatenate(candidates).astype(int)]
    ok = np.all((phases[qi] >= low[ci]-1e-9) & (phases[qi] <= high[ci]+1e-9), axis=1)
    return qi[ok], ci[ok]
