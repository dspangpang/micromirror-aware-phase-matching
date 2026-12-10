"""Compose reference search, neighbour IDs, coordinate labels and contour solving."""
import numpy as np
from coordinates import mirror_positions
from .reference import PhaseReference
from .result import CoordinateResult, coordinate_result, query_mask
from .search import CandidateSearch, phase_candidates
from ._contours import solve_cells


class FourNeighbourDecoder:
    def __init__(self, reference_phases, axes=None, *, neighbourhood="diamond", positions="actual",
                 search="production", radius=3, interpolation="edge_contours"):
        """Arrays (H,W,2) + axes, or a reusable PhaseReference.

        Default: actual Diamond neighbours/positions, reference mean-LUT seed,
        phase-group lookup, radius 0 then 1, edge contours. Changing positions alone preserves IDs.
        """
        if isinstance(reference_phases, PhaseReference):
            if axes is not None:
                raise ValueError("PhaseReference already declares its axes")
            reference = reference_phases
        else:
            reference = PhaseReference(reference_phases, axes)
        minimum_height = 3 if neighbourhood == "diamond" else 2
        if reference.shape[0] < minimum_height or reference.shape[1] < 2:
            raise ValueError("Reference is too small for the selected neighbourhood")
        if positions not in ("actual", "nominal") or search not in ("production", "expanded", "fixed"):
            raise ValueError("Use actual/nominal positions and production/expanded/fixed search")
        if interpolation not in ("edge_contours", "joint_triangles_lr"):
            raise ValueError("Unsupported cell interpolation")
        if isinstance(radius, bool) or int(radius) != radius or radius < 0:
            raise ValueError("Search radius must be a nonnegative integer")
        self.phase_reference = reference
        self.reference = np.moveaxis(reference.phases, -1, 0)
        self.axes = reference.axes
        self.positions, self.search, self.radius = positions, search, int(radius)
        self.interpolation = interpolation
        self.searcher = CandidateSearch(reference, neighbourhood)

    def decode(self, phases, *, mask=None, chunk_size=16384, seed=None):
        q, finite = query_mask(phases, mask)
        if isinstance(chunk_size, bool) or int(chunk_size) != chunk_size or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        shape, flat = q.shape[:-1], q.reshape(-1, 2)
        if seed is not None:
            seed = np.asarray(seed, float)
            if seed.shape != q.shape:
                raise ValueError("Explicit seed must match query phases")
            seed = seed.reshape(-1, 2)
            finite &= np.isfinite(seed).all(1).reshape(shape)
        out, counts = np.full(flat.shape, np.nan), np.zeros(len(flat), np.int32)
        ids = np.flatnonzero(finite.ravel())
        for start in range(0, len(ids), chunk_size):
            j = ids[start:start+chunk_size]
            values = flat[j]
            initial = self.searcher.seed(values) if seed is None else seed[j]
            if self.search in ("expanded", "fixed"):
                uv, cc = self._pass(values, initial, self.radius, False, native_window=self.search == "fixed")
            else:
                first = 2 if self.interpolation == "joint_triangles_lr" else 0
                uv, cc = self._pass(values, initial, first)
                retry = (cc == 0) | (cc == -1)
                if first == 0 and retry.any():
                    vv, dd = self._pass(values[retry], initial[retry], 1)
                    dd[cc[retry] == -1] = -1
                    vv[dd != 1] = np.nan
                    uv[retry], cc[retry] = vv, dd
            out[j], counts[j] = uv, cc
        return coordinate_result(out.reshape(q.shape), counts.reshape(shape), finite)

    def _pass(self, query, seed, radius, production=True, *, native_window=False):
        cells = self.searcher.candidates(query, seed, radius, production, native_window=native_window)
        height, width = self.phase_reference.shape
        return solve_cells(query, cells.query_ids, mirror_positions(cells.logical_ids, self.positions), cells.phases,
                           bounds=(2*width, height), merge_epsilon=1e-5 if production else 1e-8,
                           triangles=self.interpolation == "joint_triangles_lr")


def decode_arbitrary_cells(phases, vertices, reference_phases, *, mask=None, triangles=False):
    """Sparse-reference diagnostics using all compatible cells, with no truth seed.

    vertices: (cells,4,2), reference_phases: (cells,2,4). SciPy accelerates only
    candidate search; contour solving and ambiguity rules are shared above.
    """
    q, finite = query_mask(phases, mask)
    vertices, refs = np.asarray(vertices, float), np.asarray(reference_phases, float)
    if vertices.ndim != 3 or vertices.shape[1:] != (4, 2) or refs.shape != (len(vertices), 2, 4):
        raise ValueError("Expected vertices (cells,4,2) and reference phases (cells,2,4)")
    flat = q.reshape(-1, 2)
    ids = np.flatnonzero(finite.ravel())
    qi, ci = phase_candidates(flat[ids], refs)
    uv, counts = solve_cells(flat, ids[qi], vertices[ci], refs[ci],
                             merge_epsilon=1e-8, triangles=triangles)
    return coordinate_result(uv.reshape(q.shape), counts.reshape(q.shape[:-1]), finite)
