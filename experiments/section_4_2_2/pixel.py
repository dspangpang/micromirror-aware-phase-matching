"""Extract the displayed camera query and its two solutions from the plane simulation."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


CELL = np.array([[647, 463], [648, 464], [647, 465], [646, 464]])


def extract(root, folder):
    sys.path.insert(0, str(root / "code"))
    from decode import PhaseReference
    from decode._contours import contours, solve_cells
    from decode.lut import build_luts, interpolate_luts
    from io_utils import load_frames, read_manifest

    receipt = json.loads((folder / "receipt.json").read_text())
    if receipt["status"] != "COMPLETE":
        raise ValueError("This figure requires the completed planar imaging run.")
    for name in ("truth.npz", "ReferenceLUT.npz", "FourNeighbour.npz", "patterns/sequence.json"):
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != receipt["products_sha256"][name]:
            raise ValueError(f"Archived input has changed: {name}")
    manifest = read_manifest(folder / "patterns/sequence.json")
    frames = load_frames(folder / "patterns", manifest, verify_hashes=True)
    ref = PhaseReference.from_frames(frames, manifest)
    angles = [group["angle_deg"] for group in manifest["groups"]]
    if angles != [-67.5, 22.5]:
        raise ValueError(f"Unexpected fringe directions: {angles}")
    with (
        np.load(folder / "truth.npz") as truth,
        np.load(folder / "ReferenceLUT.npz") as lookup,
        np.load(folder / "FourNeighbour.npz") as four,
    ):
        true_uv, lut_uv, four_uv = (x["projector_uv"] for x in (truth, lookup, four))
        valid = truth["input_valid"] & four["valid"]
        common = valid & lookup["valid"]
        queries, camera = truth["phases"], truth["camera_xy"]

    # The cell was first selected using a pixel with median relative gain among
    # four-neighbour wins. The displayed pixel was then selected for legibility.
    lut_error = np.linalg.norm(lut_uv - true_uv, axis=1)
    four_error = np.linalg.norm(four_uv - true_uv, axis=1)
    wins = np.flatnonzero(common & (four_error < lut_error))
    gains = 1 - four_error[wins] / lut_error[wins]
    first = wins[np.argmin(abs(gains - np.median(gains)))]
    mid = CELL.mean(axis=0)
    local = np.abs(four_uv - mid).sum(axis=1) < 1 - 1e-8
    if not local[first] or camera[first].tolist() != [3313, 1172]:
        raise ValueError("The initial query does not identify the recorded cell.")

    vertices = CELL - mid
    phases = ref.phases[CELL[:, 1], CELL[:, 0] // 2].T
    candidates = []
    for index in np.flatnonzero(valid & local):
        q = queries[index]
        segments = []
        for k in range(2):
            parts = contours(vertices[None], phases[k][None], q[k : k + 1])[0]
            segments.extend(parts[np.isfinite(parts).all(axis=(1, 2))])
        if len(segments) != 2:
            continue
        uv, count = solve_cells(q[None], np.array([0]), CELL[None], phases[None])
        if count.item() != 1 or not np.allclose(uv[0], four_uv[index], atol=1e-8, rtol=0):
            continue
        points = np.vstack([vertices, *segments, uv[0] - mid])
        i, j = np.triu_indices(len(points), k=1)
        clearance = np.linalg.norm(points[i] - points[j], axis=1).min()
        candidates.append((clearance, index, segments, uv[0]))
    if not candidates:
        raise ValueError("No distinct drawable query in the selected cell.")
    _, index, segments, solved_four = max(candidates, key=lambda value: value[0])
    if index != 15127 or camera[index].tolist() != [3316, 1173] or not common[index]:
        raise ValueError("Selected query differs from the approved figure.")
    q = queries[index]
    tables = build_luts(ref)
    solved_lut = interpolate_luts(q[None], ref.axes, tables)[0]
    np.testing.assert_allclose(solved_lut, lut_uv[index], atol=1e-8, rtol=0)
    tab = tables[1]
    upper = int(np.searchsorted(tab["phase"], q[1]))
    knots = slice(upper - 1, upper + 1)
    s_query = np.interp(q[1], tab["phase"][knots], tab["midpoint"][knots])
    np.testing.assert_allclose(s_query, ref.axes[1] @ solved_lut, atol=1e-9, rtol=0)

    patch = np.s_[461:468, 321:326]
    (first_phase_frame,) = [
        i
        for i, frame in enumerate(manifest["frames"])
        if frame["kind"] == "phase" and frame["step"] == 0 and frame["group"] == 1
    ]
    return dict(
        source=folder.name,
        angles_deg=angles,
        coordinate_domain="native projector coordinates (u right, v down)",
        camera_xy=camera[index].astype(int).tolist(),
        index=int(index),
        selection="Within the cell of the median relative improvement among four-neighbour wins, choose the pixel with the largest minimum separation between vertices, edge crossings and intersection.",
        cell_selection_camera_xy=camera[first].astype(int).tolist(),
        query=q.tolist(),
        cell=CELL.tolist(),
        axes=ref.axes.tolist(),
        vertex_phases=phases.tolist(),
        local_segments=(np.asarray(segments) + mid).tolist(),
        positions=dict(
            Truth=true_uv[index].tolist(),
            ReferenceLUT=solved_lut.tolist(),
            FourNeighbour=solved_four.tolist(),
        ),
        lookup_q2=dict(
            phase_knots=tab["phase"][knots].tolist(),
            projected_knots=tab["midpoint"][knots].tolist(),
            projected_position=float(s_query),
        ),
        phase_frame=manifest["frames"][first_phase_frame]["file"],
        centres=ref.positions("actual")[patch].reshape(-1, 2).astype(int).tolist(),
        gray_levels=frames[first_phase_frame][patch].ravel().tolist(),
    )


