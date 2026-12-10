"""SDK sine-pattern convention; four phase frames, N Gray bits, one complement.

Pixel values are truncated to uint8 as in fringe_generator_common.cpp.
Angles describe phase-gradient directions. Periods/origins use the selected
design coordinates: logical (x,y) or actual Diamond (2*x+y%2,y).
"""
from dataclasses import dataclass
import math
import numpy as np
from coordinates import mirror_centres


@dataclass
class Sequence:
    frames: np.ndarray                 # (frames, height, width), uint8
    manifest: dict


def axis_for_angle(angle):
    if not np.isfinite(angle):
        raise ValueError("angle_deg must be finite")
    axis = np.array([math.cos(math.radians(angle % 360)),
                     math.sin(math.radians(angle % 360))])
    axis[abs(axis) < 1e-12] = 0.
    return axis


def generate(width, height, groups, *, coordinate_domain="diamond_dmd", half_brightness=127.5):
    """Generate global black/white followed by each group's 4+N+1 frames.

    groups: [{angle_deg, period_px, pattern_design, projection_origin?}].
    pattern_design is standard_sine, diamond_nominal_sine or diamond_native_sine. Each group's
    automatically selected origin and bit count are recorded in the manifest.
    """
    if isinstance(width, bool) or isinstance(height, bool) or int(width) != width or int(height) != height or min(width, height) < 1:
        raise ValueError("width/height must be positive integers")
    if coordinate_domain not in ("diamond_dmd", "rect_dmd"):
        raise ValueError("coordinate_domain must be diamond_dmd or rect_dmd")
    if not np.isfinite(half_brightness) or not 0 < half_brightness <= 127.5:
        raise ValueError("half_brightness must be in (0,127.5]")
    if not 1 <= len(groups) <= 2:
        raise ValueError("Use one or two phase groups")
    width, height = int(width), int(height)
    y, x = np.indices((height, width))
    frames = [np.zeros((height, width), np.uint8), np.full((height, width), 255, np.uint8)]
    references, order = [], [{"kind": "black"}, {"kind": "white"}]
    for index, supplied in enumerate(groups):
        allowed = {"angle_deg", "period_px", "pattern_design", "projection_origin"}
        if set(supplied) - allowed:
            raise ValueError(f"Unknown phase-group settings: {set(supplied) - allowed}")
        design = supplied.get("pattern_design", "diamond_native_sine")
        if design not in ("standard_sine", "diamond_nominal_sine", "diamond_native_sine"):
            raise ValueError("Unsupported pattern_design")
        if design.startswith("diamond_") and coordinate_domain != "diamond_dmd":
            raise ValueError("Diamond pattern designs require diamond_dmd coordinates")
        axis = axis_for_angle(float(supplied["angle_deg"]))
        period = float(supplied["period_px"])
        if not np.isfinite(period) or period <= 0:
            raise ValueError("period_px must be positive and finite")
        u = 2*x+y % 2 if design == "diamond_native_sine" else (2*x+.5 if design == "diamond_nominal_sine" else x)
        projection = u * axis[0] + y * axis[1]
        minimum, maximum = float(projection.min()), float(projection.max())
        origin = supplied.get("projection_origin")
        origin = minimum if origin is None else float(origin)
        if not np.isfinite(origin) or origin > minimum + 1e-9:
            raise ValueError("projection_origin must not exceed the minimum design projection")
        relative = np.maximum(projection - origin, 0.)
        regions = math.ceil((maximum - origin + 1.) / period)
        nbits = max(1, math.ceil(math.log2(regions)))
        if nbits > 30:
            raise ValueError("Gray bit count exceeds the SDK's 30-bit contract")
        start = len(frames)
        # Use the same arithmetic order as the SDK at 8-bit quantization edges.
        phase = 2. * np.pi * relative / period
        for step in range(4):
            values = half_brightness * np.sin(phase + 2. * np.pi * step / 4) + half_brightness
            frames.append(np.clip(values, 0, 255).astype(np.uint8))
            order.append({"kind": "phase", "group": index, "step": step})
        coarse = np.minimum(relative / period, 2**nbits - 1).astype(np.int64)
        gray = coarse ^ (coarse >> 1)
        for bit in range(nbits):
            frames.append((((gray >> (nbits - bit - 1)) & 1) * 255).astype(np.uint8))
            order.append({"kind": "gray_bit", "group": index, "bit": bit})
        half_order = np.minimum(relative / (period / 2), 2**(nbits + 1) - 1).astype(np.int64)
        frames.append((((half_order ^ (half_order >> 1)) & 1) * 255).astype(np.uint8))
        order.append({"kind": "gray_complement", "group": index})
        references.append(dict(angle_deg=float(supplied["angle_deg"]), axis=axis.tolist(),
            period_px=period, pattern_design=design, projection_origin=origin,
            max_projection=maximum, gray_bits=nbits, start=start, count=4 + nbits + 1))
    manifest = dict(schema="diamond-dmd.complementary-gray.v1", width=width, height=height,
        coordinate_domain=coordinate_domain, phase_shift_steps=4, half_brightness=half_brightness,
        black_index=0, white_index=1, groups=references, frames=order)
    return Sequence(np.stack(frames), manifest)


def generate_matched(width, height, groups, *, coordinate_domain="diamond_dmd", half_brightness=127.5):
    """Nominal/actual assignment pair at identical native direction/period/origin.

    groups use native projector units and omit pattern_design. A shared origin
    not exceeding either layout's minimum is chosen and recorded for each group.
    Acquisition is performed separately for the two returned sequences.
    """
    if coordinate_domain != "diamond_dmd":
        raise ValueError("Matched assignment pairs require diamond_dmd coordinates")
    actual = mirror_centres(height, width)
    nominal = mirror_centres(height, width, mode="nominal")
    matched = {"nominal": [], "actual": []}
    for supplied in groups:
        if set(supplied)-{"angle_deg", "period_px", "projection_origin"}:
            raise ValueError("Matched groups accept angle_deg, period_px and projection_origin")
        axis = axis_for_angle(float(supplied["angle_deg"]))
        minimum = min(float((actual @ axis).min()), float((nominal @ axis).min()))
        origin = float(supplied.get("projection_origin", minimum))
        for name, design in (("nominal", "diamond_nominal_sine"), ("actual", "diamond_native_sine")):
            matched[name].append(dict(supplied, projection_origin=origin, pattern_design=design))
    return {name: generate(width, height, settings, coordinate_domain=coordinate_domain,
                            half_brightness=half_brightness) for name, settings in matched.items()}


def linear_phase_model(manifest):
    """Return phase = gradient @ UV + offset, for direct FPP only.

    Traditional patterns on Diamond use nominal U=2*x+0.5,V=y. This is the
    conventional baseline's coordinate interpretation; no row-parity correction
    is applied. Actual-centre patterns use native U,V directly.
    """
    gradient, offsets = [], []
    for group in manifest["groups"]:
        axis = np.asarray(group["axis"], float).copy()
        origin = group["projection_origin"]
        if group["pattern_design"] == "standard_sine" and manifest["coordinate_domain"] == "diamond_dmd":
            origin += axis[0] * .25
            axis[0] /= 2.
        scale = 2 * np.pi / group["period_px"]
        gradient.append(axis * scale)
        offsets.append(-origin * scale)
    return np.asarray(gradient), np.asarray(offsets)

