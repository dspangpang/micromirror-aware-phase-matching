"""Optical geometry, float patterns and white-field scaling for the six sweeps.
The extra model samples use the baseline white field, never reconstructed depths.
"""

import hashlib
import os
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import numpy as np
from io_utils import load_calibration, matrix
from patterns import axis_for_angle, linear_phase_model
from scipy.ndimage import map_coordinates
from simulation import read_exr

from generate import HERE as E
from generate import read
from model_geometry import conditions, pattern_config

cfg = read(E / "sweep.json")
default = cfg["baseline"]
scene = cfg["scene"]
fields = ["period_mm", "sigma_p", "angle_deg", "sigma_c", "fc_mm", "fp_mm"]
modes = [(8, "8bit"), (10, "10bit"), (12, "12bit"), (None, "float")]
anchors = conditions(cfg)
proto = E / "protocol"
baseline = proto / "baseline"
mapping = read(baseline / "projector_mapping.json")
orig_geom = read(baseline / "calibration.json")
orig_cal = load_calibration(
    baseline / "calibration.json", projector_mapping=baseline / "projector_mapping.json"
)

ARCHIVE = Path(os.environ["FIG2_CAPTURES"])


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def archive_dir(name):
    return ARCHIVE / name


@lru_cache(maxsize=25)
def white(name):
    folder = archive_dir(name) / "nominal"
    receipt = read(folder / "completed.json")
    (f,) = (folder / "render").glob("*/render_manifest.json")
    assert sha(f) == receipt["sha256"]
    meta = read(f)
    assert meta["status"] == "COMPLETE"
    key = "proj_00008/camera_000_float.exr"
    hashes = {
        item["path"]: item["sha256"]
        for group in meta["artifacts"].values()
        if isinstance(group, list)
        for item in group
        if isinstance(item, dict) and "path" in item and "sha256" in item
    }
    assert sha(f.parent / key) == hashes[key]
    data = read_exr(f.parent / key).astype(float)
    crop = np.array(read(folder / "inputs/roi.json")["crop"])
    assert data.shape == tuple((crop[2:] - crop[:2])[::-1])
    return data, crop[:2]


def geom_for(p):
    g = deepcopy(orig_geom)
    c = deepcopy(orig_cal)
    for dev, key, pitch in [
        ("camera_000", "fc_mm", 3.45),
        ("Projector", "fp_mm", 7.56),
    ]:
        if p[key] == default[key]:
            continue
        d = g["devices"][dev]
        f = p[key] / (pitch / 1000.0)
        K = matrix(d["K"])
        K[0, 0] = K[1, 1] = f
        d["K"]["data"] = K.flatten().tolist()
        d["P"]["data"] = (K @ matrix(d["world_to_device"])).flatten().tolist()
        if dev == "camera_000":
            c.camera_matrix = K
        else:
            c.projector_matrix = K
    return g, c


class Patterns:
    """Materialize only carrier cells accessed in the original quadrature.
    Match patterns.generate_matched origin extrema on even and odd rows.
    """

    shape = (16, 1482, 1481)

    def __len__(self):
        return self.shape[0]

    def __init__(self, p):
        design = pattern_config(cfg, p)
        xmax, ymax = design["width"] - 1, design["height"] - 1
        assert (xmax, ymax) == (911, 1139)
        extrema = np.array(
            [
                (2 * x + shift, y)
                for x in [0, xmax]
                for y in [0, 1, ymax - 1, ymax]
                for shift in (y % 2, 0.5)
            ]
        )
        self.groups = []
        for g in design["groups"]:
            a = axis_for_angle(g["angle_deg"])
            self.groups.append(
                dict(
                    g,
                    axis=a,
                    projection_origin=(extrema @ a).min(),
                    pattern_design="diamond_nominal_sine",
                )
            )
        self.grad, self.offset = linear_phase_model(
            dict(groups=self.groups, coordinate_domain="diamond_dmd")
        )

    def __getitem__(self, idx):
        _, v, u = idx
        U = u + v - 569
        V = v - u + 569
        assert V.min() >= 0 and V.max() < 1140 and U.min() >= 0 and U.max() < 1824
        imgs = []
        for horizontal in (U - (V % 2) + 0.5, U):
            for group in self.groups:
                a = group["axis"]
                r = np.maximum(
                    horizontal * a[0] + V * a[1] - group["projection_origin"], 0.0
                )
                phase = 2.0 * np.pi * r / group["period_px"]
                for j in range(4):
                    imgs.append(
                        (
                            (127.5 * np.sin(phase + 2.0 * np.pi * j / 4) + 127.5)
                            / 255.0
                        ).astype(np.float32)
                    )
        return np.stack(imgs)


def archive_tex(name):
    files = []
    for arm in ("nominal", "actual"):
        folder = archive_dir(name) / arm / "inputs"
        h = read(folder / "float-textures.json")
        for i in range(8):
            key = f"proj_{i:05d}.exr"
            f = folder / "float-projection" / key
            assert sha(f) == h[key]["sha256"]
            a = read_exr(f)
            assert a.dtype == np.float32 and a.min() >= 0 and a.max() <= 1
            files.append(a)
    return np.stack(files)


def radiometry(support, cal, name=None):
    w, crop = white(name or "baseline")
    if name or np.array_equal(cal.camera_matrix, orig_cal.camera_matrix):
        idx = support - crop
        assert np.all(idx >= 0) and np.all(idx < np.array(w.shape)[::-1])
        return w[idx[:, 1], idx[:, 0]]
    # Backproject to the same plane, then sample the reference white image.
    # The common frontoparallel pinhole geometry gives this exact coordinate map.
    c = orig_cal.camera_matrix[:2, 2]
    coords = (
        c
        + (support - c) * orig_cal.camera_matrix[0, 0] / cal.camera_matrix[0, 0]
        - crop
    )
    assert np.all(coords >= 0) and np.all(coords <= np.array(w.shape)[::-1] - 1)
    return map_coordinates(w, coords[:, ::-1].T, order=1, prefilter=False)
