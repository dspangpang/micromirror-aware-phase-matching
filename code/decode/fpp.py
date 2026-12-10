"""Direct phase-to-coordinate inversion; independent of camera calibration."""
import numpy as np


def phase_to_coordinate(absolute_phase, period_px, projection_origin=0.):
    """Traditional single-axis FPP: s=period*phase/(2*pi)+origin.

    s is the projection along the declared phase-gradient axis. At 0/90 degrees
    it is respectively U/V; oblique s alone does not determine both coordinates.
    """
    if not np.isfinite([period_px,projection_origin]).all() or period_px <= 0:
        raise ValueError("Period must be positive; period/origin must be finite")
    return np.asarray(absolute_phase,float)*period_px/(2*np.pi)+projection_origin


def decode_fpp(phases, gradient, offset=None):
    """Invert two nonparallel affine phases; arrays use (..., 2).

    phase = gradient @ [U,V] + offset. No lookup, geometric fitting or
    row-parity correction is applied to the traditional baseline.
    """
    phase, gradient = np.asarray(phases, float), np.asarray(gradient, float)
    offset = np.zeros(2) if offset is None else np.asarray(offset, float)
    if phase.shape[-1:] != (2,) or gradient.shape != (2,2) or offset.shape != (2,):
        raise ValueError("Expected phases (...,2), gradient (2,2), offset (2,)")
    if not np.isfinite(gradient).all() or not np.isfinite(offset).all() or np.linalg.cond(gradient) > 1e12:
        raise ValueError("Phase gradients must be finite and nonparallel")
    return np.linalg.solve(gradient, (phase - offset).reshape(-1,2).T).T.reshape(phase.shape)
