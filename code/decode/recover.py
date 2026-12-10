"""Select and compose coordinate-recovery steps using explicit recipes."""
import numpy as np
from coordinates import nominal_to_actual
from patterns import linear_phase_model
from .fpp import decode_fpp
from .lut import LookupDecoder
from .nearest import NearestCentreDecoder
from .proposed import FourNeighbourDecoder
from .reference import PhaseReference
from .result import query_mask, coordinate_result


DEFAULTS = {
    "fpp": dict(transform="none"),
    "four_neighbour": dict(neighbourhood="diamond", positions="actual", search="production",
                           radius=3, seed="reference_mean", interpolation="edge_contours", transform="none"),
    "lut": dict(positions="actual", rule="midpoint", clamp=False, transform="none"),
    "nearest": dict(positions="actual", transform="none"),
}


def normalise_recipe(recipe):
    if not isinstance(recipe, dict):
        raise ValueError("Decoder recipe must be an object")
    method = recipe.get("method", "fpp")
    method = "four_neighbour" if method == "proposed" else method
    if method not in DEFAULTS:
        raise ValueError("method must be fpp, four_neighbour, lut or nearest")
    extra = set(recipe)-set(DEFAULTS[method]) - {"method"}
    if extra:
        raise ValueError(f"Settings not used by {method}: {sorted(extra)}")
    config = dict(method=method, **DEFAULTS[method])
    config.update({k: v for k, v in recipe.items() if k != "method"})
    options = dict(positions=("nominal", "actual"), neighbourhood=("logical", "diamond"),
                   search=("production", "expanded", "fixed"), seed=("reference_mean", "fpp"),
                   interpolation=("edge_contours", "joint_triangles_lr"),
                   rule=("midpoint", "mean"), transform=("none", "nominal_to_actual"))
    for name, allowed in options.items():
        if name in config and config[name] not in allowed:
            raise ValueError(f"{name} must be one of {allowed}")
    if "radius" in config:
        radius = config["radius"]
        if isinstance(radius, bool) or not isinstance(radius, int) or radius < 0:
            raise ValueError("radius must be a nonnegative integer")
    if "clamp" in config and not isinstance(config["clamp"], bool):
        raise ValueError("clamp must be boolean")
    if config.get("search") == "production" and config["radius"] != 3:
        raise ValueError("Production search uses its fixed 0->1 fallback; radius is configurable in fixed/expanded search")
    if config["transform"] != "none" and config.get("positions") == "actual":
        raise ValueError("Actual position labels must not receive a second stagger conversion")
    return config


def recover_coordinates(phases, manifest, *, recipe=None, reference=None, mask=None):
    """(...,2) absolute phases -> CoordinateResult; no camera/truth inputs.

    The pattern manifest owns the affine FPP model. Reference-based methods use
    the same PhaseReference; only the explicitly selected steps change.
    """
    config = normalise_recipe({} if recipe is None else recipe)
    q, valid = query_mask(phases, mask)
    if len(manifest["groups"]) != 2:
        raise ValueError("Coordinate recovery requires two phase groups")
    method = config["method"]
    if method == "fpp":
        result = coordinate_result(decode_fpp(q, *linear_phase_model(manifest)), mask=valid)
        if config["transform"] != "none" and any(g["pattern_design"] == "diamond_native_sine" for g in manifest["groups"]):
            raise ValueError("Actual-centre FPP is already in actual coordinates")
    else:
        if manifest["coordinate_domain"] != "diamond_dmd" or not isinstance(reference, PhaseReference):
            raise ValueError("Reference recovery requires Diamond coordinates and a PhaseReference")
        if method == "four_neighbour":
            decoder = FourNeighbourDecoder(reference, **{key: config[key] for key in
                ("neighbourhood", "positions", "search", "radius", "interpolation")})
            seed = decode_fpp(q, *linear_phase_model(manifest)) if config["seed"] == "fpp" else None
            result = decoder.decode(q, mask=valid, seed=seed)
        elif method == "lut":
            result = LookupDecoder(reference, **{key: config[key] for key in ("positions", "rule", "clamp")}).decode(q, mask=valid)
        else:
            result = NearestCentreDecoder(reference, positions=config["positions"]).decode(q, mask=valid)
    if config["transform"] == "nominal_to_actual":
        if manifest["coordinate_domain"] != "diamond_dmd":
            raise ValueError("Stagger conversion is defined only in Diamond native coordinates")
        result = coordinate_result(nominal_to_actual(result.uv), result.solution_count, result.valid)
    return result
