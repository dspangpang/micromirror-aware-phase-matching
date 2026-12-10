"""Vectorized port of current contour and scale-aware segment predicates.

No new inverse model is substituted for the edge-contour method. In particular,
the current coincident-edge early return and saddle connection are preserved.
"""
import numpy as np

POSITION_EPS = 1e-8
ANGULAR_EPS = 1e-12
PARAMETER_EPS = 1e-10
DEGENERATE_LENGTH = 1e-12
PHASE_EPS = 1e-9


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def on_segment(p, a, b):
    ab = b - a
    length = np.linalg.norm(ab, axis=-1)
    direction = ab / np.maximum(length[..., None], DEGENERATE_LENGTH)
    along = np.sum((p - a) * direction, axis=-1)
    regular = ((abs(cross(direction, p - a)) <= POSITION_EPS) &
               (along >= -POSITION_EPS) & (along <= length + POSITION_EPS))
    return np.where(length <= DEGENERATE_LENGTH,
                    np.linalg.norm(p - a, axis=-1) <= POSITION_EPS, regular)


def intersections(a0, a1, b0, b1):
    """Broadcastable; kind 0=none, 1=unique, 2=overlapping."""
    a0, a1, b0, b1 = np.broadcast_arrays(a0, a1, b0, b1)
    finite = np.isfinite(np.stack((a0, a1, b0, b1), axis=-2)).all(axis=(-1, -2))
    r, s, delta = a1 - a0, b1 - b0, b0 - a0
    nr, ns = np.linalg.norm(r, axis=-1), np.linalg.norm(s, axis=-1)
    rd, sd = r / np.maximum(nr[..., None], DEGENERATE_LENGTH), s / np.maximum(ns[..., None], DEGENERATE_LENGTH)
    kind = np.zeros(nr.shape, np.int8)
    point = np.full(a0.shape, np.nan)
    small_r, small_s = nr <= DEGENERATE_LENGTH, ns <= DEGENERATE_LENGTH
    ok = finite & small_r & on_segment(a0, b0, b1)
    kind[ok], point[ok] = 1, a0[ok]
    ok = finite & ~small_r & small_s & on_segment(b0, a0, a1)
    kind[ok], point[ok] = 1, b0[ok]
    regular = finite & ~small_r & ~small_s
    sine = cross(rd, sd)
    parallel = regular & (abs(sine) <= ANGULAR_EPS)
    collinear = (parallel & (abs(cross(rd, delta)) <= POSITION_EPS) &
                 (abs(cross(rd, b1 - a0)) <= POSITION_EPS) &
                 (abs(cross(sd, a0 - b0)) <= POSITION_EPS) &
                 (abs(cross(sd, a1 - b0)) <= POSITION_EPS))
    p0, p1 = np.sum(delta * rd, axis=-1), np.sum((b1 - a0) * rd, axis=-1)
    low, high = np.maximum(0., np.minimum(p0, p1)), np.minimum(nr, np.maximum(p0, p1))
    ok = collinear & (high >= low - POSITION_EPS)
    overlap = ok & (high - low > POSITION_EPS)
    kind[overlap] = 2
    ok &= ~overlap
    pp = a0 + np.clip(.5 * (low + high), 0., nr)[..., None] * rd
    kind[ok], point[ok] = 1, pp[ok]
    safe_sine = np.where(abs(sine) > ANGULAR_EPS, sine, 1.)
    along_r, along_s = cross(delta, sd) / safe_sine, cross(delta, rd) / safe_sine
    tr, ts = POSITION_EPS + PARAMETER_EPS * nr, POSITION_EPS + PARAMETER_EPS * ns
    ok = (regular & ~parallel & (along_r >= -tr) & (along_r <= nr + tr) &
          (along_s >= -ts) & (along_s <= ns + ts))
    pp = a0 + np.clip(along_r, 0., nr)[..., None] * rd
    kind[ok], point[ok] = 1, pp[ok]
    return kind, point


def contours(vertices, phases, query, triangles=False):
    """M polygons -> M x S x 2 endpoints x XY, missing segments are NaN."""
    if triangles:
        return np.concatenate([_polygon(vertices[:, t], phases[:, t], query, False)
                               for t in ([0, 1, 3], [2, 3, 1])], axis=1)
    return _polygon(vertices, phases, query, True)


def _polygon(vertices, phases, query, saddle):
    m, nv = phases.shape
    result = np.full((m, nv, 2, 2), np.nan)
    counts = np.zeros(m, int)
    finite = np.isfinite(phases).all(1)
    finite &= np.all(abs(phases - np.roll(phases, -1, axis=1)) < np.pi, axis=1)
    crossings = np.full((m, nv, 2), np.nan)
    whole = np.zeros((m, nv), bool)
    for edge in range(nv):
        nxt = (edge + 1) % nv
        p0, p1 = phases[:, edge], phases[:, nxt]
        whole[:, edge] = finite & (abs(p0 - query) <= PHASE_EPS) & (abs(p1 - query) <= PHASE_EPS)
        j = np.flatnonzero(whole[:, edge])
        result[j, counts[j], 0] = vertices[j, edge]
        result[j, counts[j], 1] = vertices[j, nxt]
        counts[j] += 1
        ok = (finite & ~whole[:, edge] & (query >= np.minimum(p0, p1)) &
              (query <= np.maximum(p0, p1)) & (abs(p1 - p0) > PHASE_EPS))
        j = np.flatnonzero(ok)
        t = np.clip((query[j] - p0[j]) / (p1[j] - p0[j]), 0., 1.)
        crossings[j, edge] = vertices[j, edge] + t[:, None] * (vertices[j, nxt] - vertices[j, edge])
    no_whole = ~whole.any(1)
    unique = np.full_like(crossings, np.nan)
    nc = np.zeros(m, int)
    for edge in range(nv):
        p = crossings[:, edge]
        duplicate = np.any(np.linalg.norm(unique - p[:, None], axis=-1) <= POSITION_EPS, axis=1)
        j = np.flatnonzero(no_whole & np.isfinite(p).all(1) & ~duplicate)
        unique[j, nc[j]] = p[j]
        nc[j] += 1
    for number in (1, 2):
        j = np.flatnonzero(nc == number)
        result[j, 0, 0] = unique[j, 0]
        result[j, 0, 1] = unique[j, number - 1]
    if saddle:
        side = (phases.mean(1) >= query) == (phases[:, 0] >= query)
        for choose, edge_pairs in [(True, ((0, 1), (2, 3))), (False, ((3, 0), (1, 2)))]:
            j = np.flatnonzero((nc == 4) & (side == choose))
            for slot, (e0, e1) in enumerate(edge_pairs):
                result[j, slot, 0] = crossings[j, e0]
                result[j, slot, 1] = crossings[j, e1]
    return result


def collect_roots(n, query_ids, roots, overlapping_ids=(), merge_epsilon=POSITION_EPS):
    uv = np.full((n, 2), np.nan)
    counts = np.zeros(n, np.int16)
    overlap = np.zeros(n, bool)
    overlap[np.asarray(overlapping_ids, int)] = True
    if len(query_ids):
        order = np.argsort(query_ids, kind="stable")
        ids, roots = np.asarray(query_ids)[order], np.asarray(roots)[order]
        while len(ids):
            first = np.r_[True, ids[1:] != ids[:-1]]
            group_ids, locations = ids[first], roots[first]
            uv[group_ids[counts[group_ids] == 0]] = locations[counts[group_ids] == 0]
            counts[group_ids] += 1
            group = np.cumsum(first) - 1
            keep = np.linalg.norm(roots - locations[group], axis=1) > merge_epsilon
            ids, roots = ids[keep], roots[keep]
    counts[overlap] = -1
    uv[counts != 1] = np.nan
    return uv, counts


def solve_cells(query, query_ids, vertices, reference_phases, *, bounds=None,
                merge_epsilon=1e-5, triangles=False):
    """Intersect both phase contours inside each already-selected cell.

    This solver does not select mirrors, position labels or search windows.
    reference_phases: (cells,2,4); vertices: (cells,4,2).
    """
    query = np.asarray(query, float)
    ids = np.asarray(query_ids, np.int64)
    vertices, phases = np.asarray(vertices, float), np.asarray(reference_phases, float)
    if query.ndim != 2 or query.shape[1] != 2 or ids.ndim != 1:
        raise ValueError("Expected query (N,2) and cell query IDs (M,)")
    if vertices.shape != (len(ids), 4, 2) or phases.shape != (len(ids), 2, 4):
        raise ValueError("Expected matched four-vertex cells and two reference phases")
    if np.any(ids < 0) or np.any(ids >= len(query)):
        raise ValueError("Cell query IDs out of range")
    if not len(ids):
        return np.full(query.shape, np.nan), np.zeros(len(query), np.int32)
    segments = [contours(vertices, phases[:, g], query[ids, g], triangles) for g in range(2)]
    kind, point = intersections(segments[0][:, :, None, 0], segments[0][:, :, None, 1],
                                segments[1][:, None, :, 0], segments[1][:, None, :, 1])
    match = np.nonzero(kind == 1)
    roots, root_ids = point[match], ids[match[0]]
    if bounds is not None:
        width, height = bounds
        bounded = (roots[:, 0] >= 0) & (roots[:, 0] <= width-1) & (roots[:, 1] >= 0) & (roots[:, 1] <= height-1)
        roots, root_ids = roots[bounded], root_ids[bounded]
    overlapping = ids[np.any(kind == 2, axis=(1, 2))]
    return collect_roots(len(query), root_ids, roots, overlapping, merge_epsilon=merge_epsilon)
