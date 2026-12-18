"""Check representative intermediates with the direct quadrature."""

import numpy as np

import dense as d
import matched as m
import optical_model as op
from model_geometry import points_for
from reduce import native


def verify(pair):
    i, x = pair
    p = {**d.default, d.fields[i]: x}
    tex, geo, uv, vals = m.signals(p, i, None)
    cal, grid, jac, pp, _, shape, wt, idx = geo
    g, _ = d.geom_for(p)
    xy = points_for(d.scene, g)[0]
    assert (
        np.max(abs(uv[idx] - native(op.projector_coordinates(xy, g), d.mapping))) < 1e-8
    )
    take = np.unique(np.r_[0, len(idx) - 1, np.arange(0, len(idx), 5)])
    sup, inv = op.sensor_points(xy[take], p["sigma_c"])
    pp2 = op.projector_coordinates(sup, g)
    q = max(8, int(np.ceil(0.58 / p["sigma_p"]))) + (16 if p["sigma_p"] < 0.1 else 4)
    chunk = max(8, min(256, 64000 // (q * q)))
    parts = [
        op.gaussian_aperture(tex, pp2[j : j + chunk], p["sigma_p"], jac, order=q)
        for j in range(0, len(pp2), chunk)
    ]
    raw = np.concatenate(parts, axis=1) * d.radiometry(sup, cal, None)
    control = op.convolved_samples(raw, inv, p["sigma_c"]).T
    test = vals[idx[take]]
    mx = float(np.max(abs(test - control)))
    count = sum(
        int((np.rint(test * b) != np.rint(control * b)).sum())
        for b in (255, 1023, 4095)
    )
    return dict(
        field=d.fields[i],
        x=x,
        order=q,
        signals=test.size,
        max_normalized_intensity_delta=mx,
        quantizer_differences=count,
    )


PAIRS = [
    (1, 0.005),
    (0, 0.66528),
    (0, 0.85176),
    (1, 0.01),
    (1, 0.05),
    (1, 0.12),
    (1, 0.87),
    (2, 17.5),
    (2, 72.5),
    (3, 0.55),
    (3, 1.775),
    (4, 8.05),
    (4, 13.65),
    (5, 4.01),
    (5, 9.99),
]
