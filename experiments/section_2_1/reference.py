"""Independent control at the original 256 pixels in each registered condition.
Direct archived EXR textures with camera-square integration and the
SVD triangulator. The full-area scan uses its analytic derivative.
"""

import numpy as np
from scipy.ndimage import gaussian_filter

import dense as d
import matched as m
import optical_model as op
from area_cameras import get_float
from model_geometry import points_for
from reduce import native


def check(batch):
    record, cases = batch
    p = next(r["parameters"] for r in cases if not r["parameters"]["sigma_c"])
    g, cal = d.geom_for(p)
    xy, _, jac = points_for(d.scene, g)
    tex = d.Patterns(p)
    archived = d.archive_tex(record)
    pts, inv = op.sensor_points(xy, max(q["parameters"]["sigma_c"] for q in cases))
    pp = op.projector_coordinates(pts, g)
    s = p["sigma_p"]
    if s:
        # Higher-order direct integration, without separability or cached kernels.
        raw = op.gaussian_aperture(archived.astype(float), pp, s, jac, order=10)
    else:
        y, x = np.indices((1140, 912))
        u = x - y // 2 + 569
        v = x + (y + 1) // 2
        pitch = (np.array(d.mapping["carrier_to_native_homography"])[:2, :2] @ jac)[
            0, 0
        ]
        raw = op.exact_zero_aperture(
            archived[:, v, u].astype(float), native(pp, d.mapping), pitch
        )
    raw *= d.radiometry(pts, cal, record)
    branch = (
        native(op.projector_coordinates(xy, g), d.mapping) @ tex.grad.T + tex.offset
    )
    frames = []
    for arm in ("nominal", "actual"):
        crop, images = get_float(record, arm)
        frames.append((crop[:2], images.reshape(2, 4, *images.shape[-2:])))
    rows = []
    for case in cases:
        cond = case["id"]
        c = case["parameters"]["sigma_c"]
        calc = op.convolved_samples(raw, inv, c)
        observed = []
        for corner, ff in frames:
            x, y = (xy - corner).T
            images = (
                gaussian_filter(ff, (0, 0, c, c), mode="reflect", truncate=4)
                if c
                else ff
            )
            observed.append(images[:, :, y, x].reshape(8, -1))
        for bits, mode in d.modes:
            result = []
            for z, lin in [(calc, True), (np.vstack(observed), False)]:
                intensity = np.rint(z * (2**bits - 1)) if bits else z
                nom, ctr = [
                    op.phase_on_branch(t.reshape(2, 4, -1), branch)
                    for t in np.split(intensity, 2)
                ]
                result.append(
                    1000
                    * op.one_setting(
                        cal, xy, tex.grad, tex.offset, ctr, nom, linearize=lin
                    )
                )
            got = np.load(m.here / "qa" / f"control_{cond}_{mode}.npy")
            errs = np.max(abs(np.asarray(result) - got), axis=1)
            rows.append(
                dict(
                    condition=cond,
                    camera=mode,
                    n=len(xy),
                    max_model_delta_um=errs[0],
                    max_blender_delta_um=errs[1],
                )
            )
    print("verified", record, flush=True)
    return rows
