"""Full-area evaluation from the registered linear camera frames."""

import os
from pathlib import Path

import numpy as np
from io_utils import load_calibration
from patterns import linear_phase_model
from scipy.ndimage import gaussian_filter
from simulation import read_exr

import dense as d
import optical_model as op
from capture_checks import verified_capture
from generate import HERE as exp
from generate import read
from model_geometry import points_for
from reduce import native

here = Path(os.environ["FIG2_OUTPUT"])
cfg = d.cfg
z = 250.0  # Frontoparallel plane depth in mm.


def rms(v):
    return float(np.sqrt(np.mean(v * v)))


def get_float(name, arm):
    folder = d.archive_dir(name) / arm
    manifest = verified_capture(folder)
    x0, y0, x1, y1 = read(folder / "inputs/roi.json")["crop"]
    corner = np.array([x0, y0])
    frames = np.stack(
        [
            read_exr(manifest.parent / f"proj_{j:05d}/camera_000_float.exr").astype(
                float
            )
            for j in range(8)
        ]
    )
    assert frames.shape == (8, y1 - y0, x1 - x0) and np.isfinite(frames).all()
    return np.r_[corner, corner + np.array(frames.shape[-2:])[::-1]], frames.reshape(
        8, *frames.shape[-2:]
    )


def roi(cal):
    K = cal.camera_matrix

    def bins(lo, hi):
        u = np.arange(int(np.floor(lo + 0.5)), int(np.floor(hi + 0.5)) + 1)
        w = (np.minimum(hi, u + 0.5) - np.maximum(lo, u - 0.5)) / (hi - lo)
        keep = w > 0
        u, w = u[keep], w[keep]
        assert (w > 0).all() and abs(w.sum() - 1) < 1e-12
        return u, w

    bounds = np.array([[65.0, 95.0], [-15.0, 15.0]]) * K[0, 0] / z + K[:2, 2, None]
    u, a = bins(*bounds[0])
    v, b = bins(*bounds[1])
    return u, v, np.outer(b, a)


def measure(arg):
    """Triangulate each assignment separately, then subtract centre from input."""
    name, bucket, projector = arg
    fd = exp / "protocol" / name
    geo = read(fd / "calibration.json")
    mp = read(fd / "projector_mapping.json")
    cal = load_calibration(
        fd / "calibration.json", projector_mapping=fd / "projector_mapping.json"
    )
    scale = 1 / (np.sqrt(2) * cal.projector_matrix[0, 0])
    origxy, _, _ = points_for(cfg["scene"], geo)
    seq = read(fd / "nominal/inputs/phase-law.json")
    grad, offset = linear_phase_model(seq)
    u, v, wt = roi(cal)
    xx, yy = np.meshgrid(u, v)
    xy = np.c_[xx.ravel(), yy.ravel()]
    uv = native(op.projector_coordinates(xy, geo), mp)
    branch = uv @ grad.T + offset
    assert projector == "float"
    frames = [get_float(name, arm) for arm in ("actual", "nominal")]
    inv = np.linalg.inv(grad)
    outrows = []
    check = np.ravel_multi_index((origxy[:, 1] - v[0], origxy[:, 0] - u[0]), wt.shape)
    for case in bucket:
        cond = case["id"]
        s = case["parameters"]["sigma_c"]
        obs = []
        np.savez_compressed(here / "qa/roi" / f"{cond}.npz", u=u, v=v, weight=wt)
        for crop, frames8 in frames:
            assert frames8.shape == (8, crop[3] - crop[1], crop[2] - crop[0])
            x, y = (xy - crop[:2]).T
            assert min(
                x.min(),
                y.min(),
                frames8.shape[2] - 1 - x.max(),
                frames8.shape[1] - 1 - y.max(),
            ) >= int(4 * s + 0.5)
            a = (
                gaussian_filter(frames8, (0, s, s), mode="reflect", truncate=4)
                if s
                else frames8
            )[:, y, x]
            assert np.isfinite(a).all() and a.min() >= 0 and a.max() < 1
            obs.append(a.reshape(2, 4, -1))
        for bits, mode in [(8, "8bit"), (10, "10bit"), (12, "12bit"), (None, "float")]:
            mc, mi = [
                op.phase_on_branch(
                    a if bits is None else np.rint(a * (2**bits - 1)), branch
                )
                for a in obs
            ]

            def z_of(phase):
                # Parallel axes, 150 mm baseline, Z = 250 mm; output in micrometres.
                dx, dy = ((phase - branch) @ inv.T).T
                a = 0.6 - scale * dx
                b = -scale * dy
                return 150000.0 * a / (a * a + b * b)

            dz = z_of(mi) - z_of(mc)
            np.save(here / "qa" / "obs" / (cond + "_" + mode + ".npy"), dz)
            ii = np.unique(np.r_[check, np.linspace(0, len(xy) - 1, 400, dtype=int)])
            original = (
                op.one_setting(
                    cal, xy[ii], grad, offset, mc[ii], mi[ii], linearize=False
                )
                * 1000
            )
            err = float(np.max(abs(dz[ii] - original)))
            assert err < 1e-6
            outrows.append(
                dict(
                    condition=cond,
                    projector=projector,
                    camera=mode,
                    pixels=len(xy),
                    area_blender_um=np.sqrt(np.sum(wt.ravel() * dz**2)),
                    sample_blender_um=rms(dz[check]),
                    check_abs_max_um=err,
                )
            )
    return outrows
