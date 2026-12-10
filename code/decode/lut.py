"""Independent one-dimensional phase lookup and shared reference-only seeds."""
import numpy as np
from .result import query_mask, coordinate_result


def build_luts(reference, *, positions="actual", tolerance=1e-10):
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("LUT tolerance must be finite and nonnegative")
    coordinates = reference.positions(positions).reshape(-1, 2)
    result = []
    for g in range(2):
        phase = reference.phases[..., g].ravel()
        valid = np.isfinite(phase)
        phase, projection = phase[valid], coordinates[valid] @ reference.axes[g]
        if not len(phase):
            raise ValueError("Reference contains no finite samples")
        order = np.argsort(phase, kind="stable")
        p, s = phase[order], projection[order]
        start = np.r_[0, np.flatnonzero(np.diff(p) > tolerance) + 1]
        end = np.r_[start[1:], len(p)]
        if np.any(p[end - 1] - p[start] > tolerance):
            anchored = []
            for a, b in zip(start, end):
                while a < b:
                    anchored.append(a)
                    a = np.searchsorted(p, p[a] + tolerance, side="right")
            start = np.asarray(anchored)
            end = np.r_[start[1:], len(p)]
        low, high = np.minimum.reduceat(s, start), np.maximum.reduceat(s, start)
        result.append(dict(phase=(p[start] + p[end - 1]) / 2,
                           first_phase=p[start], midpoint=(low + high) / 2,
                           mean=np.add.reduceat(s, start) / (end - start),
                           low=low, high=high, count=end - start))
    return result


def interpolate_luts(phases, axes, luts, *, rule="midpoint", clamp=False, anchored=False):
    if rule not in ("midpoint", "mean"):
        raise ValueError("LUT rule must be midpoint or mean")
    q, _ = query_mask(phases)
    flat = q.reshape(-1, 2)
    kw = {} if clamp else dict(left=np.nan, right=np.nan)
    projection = [np.interp(flat[:, g], luts[g]["first_phase" if anchored else "phase"],
                            luts[g][rule], **kw) for g in range(2)]
    return np.linalg.solve(axes, np.asarray(projection)).T.reshape(q.shape)


class LookupDecoder:
    def __init__(self, reference, *, positions="actual", rule="midpoint", clamp=False):
        self.reference, self.rule, self.clamp = reference, rule, clamp
        if rule not in ("midpoint", "mean") or not isinstance(clamp, bool):
            raise ValueError("Use rule=midpoint/mean and a boolean clamp")
        self.luts = build_luts(reference, positions=positions)

    def decode(self, phases, *, mask=None):
        q, valid = query_mask(phases, mask)
        uv = interpolate_luts(q, self.reference.axes, self.luts, rule=self.rule, clamp=self.clamp)
        return coordinate_result(uv, mask=valid)
