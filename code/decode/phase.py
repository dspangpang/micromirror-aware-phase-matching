"""Four-step demodulation and SDK-compatible complementary-Gray unwrapping."""
from dataclasses import dataclass
import numpy as np


@dataclass
class PhaseResult:
    absolute: np.ndarray
    wrapped: np.ndarray
    modulation: np.ndarray
    gray_margin: np.ndarray
    valid: np.ndarray


def gray_to_binary(bits):
    value = np.zeros(bits.shape[1:], np.int64)
    for bit in np.logical_xor.accumulate(bits, axis=0):
        value = (value << 1) | bit.astype(np.int64)
    return value


def group_measurements(frames, black, white, *, ordered_steps=False):
    """Return unfiltered demodulation and Gray order for spatial confidence recovery."""
    f = np.asarray(frames, float)
    black, white = np.asarray(black, float), np.asarray(white, float)
    if f.ndim < 2 or not 6 <= len(f) <= 35 or f.shape[1:] != black.shape or white.shape != black.shape:
        raise ValueError("Expected four phase frames, 1..30 Gray bits, complement, and matching references")
    # Explicit trig sums preserve the SDK convention even at zero crossings.
    delta = 2 * np.pi * np.arange(4) / 4
    if ordered_steps:
        # The recorded scalar decoder accumulates in frame order. BLAS can reassociate
        # nearly cancelling sums, altering the candidate phase for weak pixels.
        cosine, sine = np.zeros_like(f[0]), np.zeros_like(f[0])
        for step, angle in enumerate(delta):
            cosine += f[step] * np.cos(angle)
            sine += f[step] * np.sin(angle)
    else:
        cosine = np.tensordot(np.cos(delta), f[:4], axes=1)
        sine = np.tensordot(np.sin(delta), f[:4], axes=1)
    wrapped = np.mod(np.arctan2(cosine, sine), 2 * np.pi)
    wrapped = np.where(wrapped >= 2 * np.pi, 0., wrapped)
    modulation = np.hypot(cosine, sine) / 2
    # OpenCV addWeighted(...CV_8U) rounds the global midpoint to nearest even.
    threshold = np.rint((black + white) / 2)
    bits = f[4:] > threshold
    k1 = gray_to_binary(bits[:-1])
    k2 = (gray_to_binary(bits) + 1) // 2
    order = np.where(wrapped <= np.pi / 2, k2,
                     np.where(wrapped < 3 * np.pi / 2, k1, k2 - 1))
    margin = np.min(abs(f[4:] - threshold), axis=0)
    valid = np.isfinite(f).all(0) & np.isfinite(black) & np.isfinite(white)
    return PhaseResult(wrapped + 2 * np.pi * order, wrapped, modulation, margin, valid)


def decode_group(frames, black, white, *, mask=None, min_modulation=0., min_gray_margin=0.):
    """Input (4+N+1, ...), using the shared black/white reference pair.

    k1=GrayToBinary(N bits), k2=(GrayToBinary(N bits+complement)+1)//2.
    The SDK's [0,2*pi) branch uses k2, k1, k2-1 at pi/2 and 3*pi/2.
    Quality gates are explicit and default to rejecting undefined phase only.
    """
    if min_modulation < 0 or min_gray_margin < 0 or not np.isfinite([min_modulation, min_gray_margin]).all():
        raise ValueError("Quality thresholds must be nonnegative and finite")
    result = group_measurements(frames, black, white)
    valid = result.valid & (np.asarray(white) > np.asarray(black))
    valid &= (result.modulation > max(min_modulation, 1e-12)) & (result.gray_margin >= min_gray_margin)
    if mask is not None:
        if np.shape(mask) != valid.shape:
            raise ValueError("mask shape must match the camera pixels")
        valid &= np.asarray(mask, bool)
    return PhaseResult(np.where(valid, result.absolute, np.nan), np.where(valid, result.wrapped, np.nan),
                       result.modulation, result.gray_margin, valid)


def decode_sequence(frames, manifest, **quality):
    """Decode ordered frames without assuming camera and projector image sizes match."""
    f = np.asarray(frames)
    if manifest.get("phase_shift_steps") != 4:
        raise ValueError("Only four-step phase shifting is supported")
    if len(f) != len(manifest["frames"]):
        raise ValueError("Frame count does not match the explicit sequence manifest")
    results = []
    for group in manifest["groups"]:
        start, count = group["start"], group["count"]
        if count != 4 + group["gray_bits"] + 1 or not 0 <= start <= len(f) - count:
            raise ValueError("Invalid phase-group range")
        results.append(decode_group(f[start:start + count], f[manifest["black_index"]],
                                   f[manifest["white_index"]], **quality))
    return results

