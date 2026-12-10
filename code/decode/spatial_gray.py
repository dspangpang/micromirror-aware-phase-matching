"""Recorded black/white boundary guard and anchor-based Gray order recovery."""
import numpy as np
from scipy.ndimage import binary_erosion, maximum_filter

from .phase import group_measurements


def sample_domain(black, white, roi, reference, radius):
    """Include reliable neighbours outside the evaluation ROI when recovering its pixels."""
    contrast = np.asarray(white, dtype=np.int16) - np.asarray(black, dtype=np.int16)
    support = contrast >= reference["min_contrast"]
    guard = reference["boundary_guard_px"]
    span = int(np.ceil(guard))
    dy, dx = np.ogrid[-span:span+1, -span:span+1]
    core = binary_erosion(support, structure=dx*dx + dy*dy <= guard**2, border_value=1)
    neighbourhood = maximum_filter(roi, size=2*radius+1, mode="constant", cval=False)
    return np.nonzero(core & neighbourhood)


def recover_group(frames, black, white, y, x, target, shape, settings):
    """Correct weak Gray orders against the upper median of fixed reliable anchors."""
    result = group_measurements(frames, black, white, ordered_steps=True)
    reliable = result.valid & (result.gray_margin >= settings["min_bit_decision_margin"])
    reliable &= result.modulation.astype(np.float32) >= settings["min_modulation"]
    if settings["min_sinusoidal_fit"] != 0:
        raise ValueError("The released measured protocol requires min_sinusoidal_fit = 0")
    phase = np.full(len(x), np.nan)
    phase[reliable] = result.absolute[reliable]
    weak = np.flatnonzero(target & result.valid & ~reliable)
    if len(weak) and settings["recover_low_confidence"]:
        radius = settings["recovery_radius_px"]
        anchors = np.full((shape[0]+2*radius, shape[1]+2*radius), np.nan)
        anchors[y[reliable]+radius, x[reliable]+radius] = phase[reliable]
        offsets = np.arange(2*radius+1)
        dy, dx = np.meshgrid(offsets, offsets, indexing="ij")
        max_order = settings["recovery_max_period_offset"]
        jumps = 2*np.pi*np.arange(-max_order, max_order+1)
        for begin in range(0, len(weak), 8192):
            ids = weak[begin:begin+8192]
            neighbours = np.sort(anchors[y[ids,None]+dy.ravel(), x[ids,None]+dx.ravel()], axis=1)
            counts = np.isfinite(neighbours).sum(axis=1)
            median = neighbours[np.arange(len(ids)), counts//2]
            candidates = result.absolute[ids,None] + jumps
            residuals = np.abs(candidates - median[:,None])
            best = residuals.argmin(axis=1)
            keep = (counts >= 2) & (residuals[np.arange(len(ids)), best] <= settings["recovery_max_residual_rad"])
            phase[ids[keep]] = candidates[np.flatnonzero(keep), best[keep]]
    return phase[target]
