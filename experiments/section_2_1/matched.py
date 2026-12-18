"""Evaluate Eq. (1) with the same camera response as the paired reconstruction."""

import os
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix
from scipy.special import ndtr

import dense as d
import optical_model as op
from area_cameras import roi
from model_geometry import points_for
from reduce import native

here = Path(os.environ["FIG2_OUTPUT"])


def zero_support(X, Y, h):
    # Exact rectangle-diamond overlap, integrating the four triangular quadrants.
    u = np.rint(X).astype(int)
    v = np.rint(Y).astype(int)
    assert h < 1
    out = []

    def halves(z):
        return [
            (np.maximum(z - h / 2, 0.0), np.maximum(z + h / 2, 0.0)),
            (np.maximum(-z - h / 2, 0.0), np.maximum(-z + h / 2, 0.0)),
        ]

    def triangle(x, y):
        return 0.5 * np.maximum(1 - y[:, None] - x[None, :], 0.0) ** 2

    for i, j in product(range(-1, 2), repeat=2):
        a = u + i
        b = v + j
        weight = 0.0
        for left, right in halves(X - a):
            for t, z in halves(Y - b):
                weight = (
                    weight
                    + triangle(left, t)
                    - triangle(right, t)
                    - triangle(left, z)
                    + triangle(right, z)
                )
        weight *= ((a[None, :] + b[:, None]) % 2 == 0) / (h * h)
        out.append((weight, a, b))
    assert abs(sum(t[0] for t in out) - 1).max() < 1e-11
    return out


def geom(p, pad=0):
    g, cal = d.geom_for(p)
    xy, _, jac = points_for(d.scene, g)
    u, v, wt = roi(cal)
    idx = np.ravel_multi_index((xy[:, 1] - v[0], xy[:, 0] - u[0]), wt.shape)
    xx, yy = np.meshgrid(
        np.arange(u[0] - pad, u[-1] + pad + 1), np.arange(v[0] - pad, v[-1] + pad + 1)
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    pp = op.projector_coordinates(grid, g)
    uv = native(pp, d.mapping)
    return cal, grid, jac, pp, uv, xx.shape, wt, idx


def weights(geo, sigma, order):
    _, _, jac, pp, _, shape, _, _ = geo
    ny, nx = shape
    centres = pp.reshape(ny, nx, 2)
    cx = np.r_[centres[:0:-1, 0, 0], centres[0, :, 0]]
    cy = np.r_[centres[0, :, 1], centres[1:, -1, 1]]
    iy, ix = np.ogrid[:ny, :nx]
    qx = (ix - iy + ny - 1).ravel()
    qy = (ix + iy).ravel()
    assert (
        np.abs(cx[qx] - pp[:, 0]).max() < 1e-9
        and np.abs(cy[qy] - pp[:, 1]).max() < 1e-9
    )
    x, w = leggauss(order)
    off = np.array(list(product(x, x))) @ jac.T / 2
    gw = np.outer(w, w).ravel() / 4
    radius = int(np.ceil(9 * sigma + np.max(np.abs(off))))

    def make(c, o):
        idx = np.floor(c + 0.5).astype(int)[:, None] + np.arange(-radius, radius + 1)
        delta = (idx[:, :, None] - (c[:, None, None] + o)) / sigma
        res = ndtr(delta + 0.5 / sigma) - ndtr(delta - 0.5 / sigma)
        assert np.max(abs(res.sum(1) - 1)) < 1e-12
        return idx, res

    ix, wx = make(cx, off[:, 0])
    iy, wy = make(cy, off[:, 1])
    return ix, wx, qx, iy, wy, qy, gw


def patch(ix, iy):
    y, x = np.mgrid[iy.min() : iy.max() + 1, ix.min() : ix.max() + 1]
    return y, x


@lru_cache(None)
def fixed_operator():
    geo = geom(d.default)
    ix, wx, qx, iy, wy, qy, gw = weights(geo, d.default["sigma_p"], 8)
    y, x = patch(ix, iy)
    ix = ix - ix.min()
    iy = (iy - iy.min()) * x.shape[1]
    N = len(qx)
    nn = ix.shape[1] ** 2
    vals = np.empty((N, nn))
    idx = np.empty((N, nn), np.int32)
    for i in range(0, N, 1024):
        t = slice(i, i + 1024)
        vals[t] = ((wy[qy[t]] * gw) @ wx[qx[t]].transpose(0, 2, 1)).reshape(-1, nn)
        idx[t] = (iy[qy[t], :, None] + ix[qx[t], None, :]).reshape(-1, nn)
    assert np.max(abs(vals.sum(1) - 1)) < 1e-12
    mat = csr_matrix(
        (vals.ravel(), idx.ravel(), np.arange(N + 1, dtype=np.int32) * nn),
        shape=(N, x.size),
    )
    mat.eliminate_zeros()
    return geo, (y, x), mat


def separable(geo, pat, sig, record, order):
    # At 45 degrees each channel depends on one carrier index and
    # the parity of the other. Verify this identity on the actual float32 samples.
    ix, wx, qx, iy, wy, qy, gw = weights(geo, sig, order)
    y, x = patch(ix, iy)
    tex = texture(pat, y, x, record)
    ix = ix - x.min()
    iy = iy - y.min()
    dest = np.empty((len(qx), 16))

    def group(img, idx, ww, q, other, wo, qo, channels):
        assert np.array_equal(img, img[:, np.arange(img.shape[1]) % 2, :])
        coef0 = (img[:, 0, :] + img[:, 1, :]) * 0.5
        coef1 = (img[:, 0, :] - img[:, 1, :]) * 0.5
        parity = np.einsum("ijk,ij->ik", wo, 1.0 - 2 * (other % 2)) * gw
        mean = ww @ gw
        for a, b, k in zip(coef0, coef1, channels):
            dest[:, k] = np.einsum("ij,ij->i", mean, a[idx])[q]
            if np.any(b):
                wave = np.einsum("ijk,ij->ik", ww, b[idx])
                dest[:, k] += (wave @ parity.T)[q, qo]

    xx = [0, 1, 2, 3, 8, 9, 10, 11]
    yy = [4, 5, 6, 7, 12, 13, 14, 15]
    group(tex[xx], ix, wx, qx, iy, wy, qy, xx)
    group(tex[yy].transpose(0, 2, 1), iy, wy, qy, ix, wx, qx, yy)
    return dest


def texture(pat, y, x, record):
    a = pat[:, y, x]
    if record:
        np.testing.assert_array_equal(a, d.archive_tex(record)[:, y, x])
    return a.astype(float)


def raw_zero(geo, pat, record):
    cal, _, jac, pp, uv, shape, wt, _ = geo
    shape = (*shape, 2)
    width = (np.array(d.mapping["carrier_to_native_homography"])[:2, :2] @ jac)[0, 0]
    raw = np.zeros((len(uv), 16))
    arch = d.archive_tex(record)
    for w, a, b in zero_support(
        uv.reshape(shape)[0, :, 0], uv.reshape(shape)[:, 0, 1], width
    ):
        ix = (a[None, :] - b[:, None]) // 2 + 569
        iy = (a[None, :] + b[:, None]) // 2
        t = pat[:, iy, ix]
        assert np.array_equal(t, arch[:, iy, ix])
        raw += w.ravel()[:, None] * t.reshape(16, -1).T
    return raw


@lru_cache(None)
def cam_support():
    geo = geom(d.default, 8)
    cal, grid, jac, pp, uv, shape, wt, idx = geo
    raw = separable(geo, d.Patterns(d.default), 0.2, "baseline", 8)
    return geo, (raw * d.radiometry(grid, cal, "baseline")[:, None]).reshape(*shape, 16)


def signals(p, i, record, orderplus=0):
    tex = d.Patterns(p)
    if i == 3:
        geo, raw = cam_support()
        sig = p["sigma_c"]
        arr = (
            gaussian_filter(raw, (sig, sig, 0), mode="reflect", truncate=4)
            if sig
            else raw
        )
        uv = geo[4].reshape(*geo[5], 2)[8:-8, 8:-8].reshape(-1, 2)
        vals = arr[8:-8, 8:-8].reshape(-1, 16)
    else:
        if i in (0, 2):
            geo, (y, x), mat = fixed_operator()
            raw = mat @ np.ascontiguousarray(
                texture(tex, y, x, record).reshape(16, -1).T
            )
        else:
            geo = geom(p)
            sig = p["sigma_p"]
            q = (
                max(8, int(np.ceil(0.58 / sig))) + (8 if sig < 0.1 else 0) + orderplus
                if sig
                else 0
            )
            raw = (
                separable(geo, tex, sig, record, q)
                if sig
                else raw_zero(geo, tex, record)
            )
        cal, grid, _, _, uv = geo[:5]
        vals = raw * d.radiometry(grid, cal, record)[:, None]
    return tex, geo, uv, vals


def evaluate(job):
    """Evaluate Eq. (1) for a sweep coordinate and all camera precisions."""
    i, x, case = job
    p = {**d.default, d.fields[i]: x}
    cond = case["id"] if case else ""
    if case:
        assert p == case["parameters"]
    tex, geo, uv, vals = signals(p, i, case["raw_source"] if case else None)
    cal, grid, _, _, _, shape, wt, idx = geo
    assert vals.min() > -1e-12 and vals.max() < 1
    np.maximum(vals, 0, out=vals)
    branch = uv @ tex.grad.T + tex.offset
    scale = 1.0 / (np.sqrt(2.0) * cal.projector_matrix[0, 0])
    inv = np.linalg.inv(tex.grad)

    out = []
    for bits, name in d.modes:
        a = np.rint(vals * (2**bits - 1)) if bits else vals
        z = (a[:, 1::4] - a[:, 3::4]) + 1j * (a[:, 0::4] - a[:, 2::4])
        assert np.min(abs(z)) > 1e-6
        phase = np.angle(z).reshape(-1, 2, 2) - branch[:, None, :]
        phase -= 2 * np.pi * np.rint(phase / (2 * np.pi))
        assert np.max(abs(phase)) < np.pi / 2
        cx, cy = (phase[:, 1, :] @ inv.T).T
        dx, dy = ((phase[:, 0, :] - phase[:, 1, :]) @ inv.T).T
        a = 0.6 - scale * cx
        b = -scale * cy
        # Analytic depth row of the ray-intersection Jacobian at the centre
        # assignment. The baseline-to-depth ratio is 150/250, in mm.
        dz = (
            (150000.0 * scale)
            * ((a * a - b * b) * dx + 2 * a * b * dy)
            / ((a * a + b * b) ** 2)
        )

        def rms(z):
            return float(np.sqrt(wt.ravel() @ (z**2)))

        obs = here / "qa/obs" / f"{cond}_{name}.npy"
        row = dict(
            parameter=d.fields[i],
            x=x,
            condition=cond,
            camera=name,
            pixels=wt.size,
            area_um=rms(dz),
            sample_um=float(np.sqrt(np.mean(dz[idx] ** 2))),
            blender_um="",
            gap_um="",
            pixel_residual_rms_um="",
        )
        if case:
            measured = np.load(obs)
            row.update(
                blender_um=rms(measured),
                gap_um=abs(rms(measured) - rms(dz)),
                pixel_residual_rms_um=rms(measured - dz),
            )
            if cond != "baseline" or i == 0:
                np.save(here / "qa/pred" / f"{cond}_{name}.npy", dz)
                np.save(
                    here / "qa" / f"control_{cond}_{name}.npy",
                    np.array([dz[idx], measured[idx]]),
                )
        out.append(row)
    return out


def jobs(counts):
    reg = []
    extras = []
    for i, n in enumerate(counts):
        col = d.fields[i]
        xx = d.cfg["sweeps"][col]
        grid = (
            {
                round(float(a), 12): float(a)
                for a in np.linspace(min(xx), max(xx), n + 1)
            }
            if n
            else {}
        )
        for x in xx:
            p = {**d.default, col: float(x)}
            (case,) = [r for r in d.anchors if r["parameters"] == p]
            grid.pop(round(float(x), 12), None)
            reg.append((i, float(x), case))
        extras.extend([(i, x, None) for x in grid.values()])
    return reg, extras


# Grid intervals, in dense.fields order. Include all matched values exactly.
COUNTS = [672, 200, 720, 320, 480, 1200]
