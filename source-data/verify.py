"""Check the published numerical references directly, without rendering or decoding."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
CHECKS = ROOT / "validation"


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def require(test, message):
    if not test:
        raise ValueError(message)


def check_files():
    lines = (ROOT / "SHA256SUMS").read_text().splitlines()
    for line in lines:
        expected, name = line.split("  ", 1)
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name)
    print(f"Verified {len(lines)} file checksums.")


def rms(values):
    return math.sqrt(math.fsum(x * x for x in values) / len(values))


def compare(actual, expected, context):
    require(math.isclose(actual, float(expected), rel_tol=1e-10, abs_tol=1e-10), context)


def check_depth():
    groups = defaultdict(list)
    for r in rows(ROOT / "Fig2_paired_camera_points.csv"):
        groups[r["condition"], r["mode"]].append(
            (float(r["eq1_bias_mm"]), float(r["blender_bias_mm"])))
    info = json.loads((CHECKS / "Fig2_paired_camera_validation.json").read_text())
    total = info["n_parameter_settings"] * len(info["camera_modes"])
    require(len(groups) == total, "Figure 2 group count")
    for r in rows(ROOT / "Fig2_paired_camera_rms.csv"):
        key = (r["condition"], r["camera"])
        pairs = groups.pop(key)
        require(len(pairs) == int(r["n_samples"]) == info["n_samples_per_case"], key)
        predicted, observed = zip(*pairs)
        model, blender = 1000 * rms(predicted), 1000 * rms(observed)
        compare(model, r["eq1_rms_um"], key)
        compare(blender, r["blender_rms_um"], key)
        compare(abs(model - blender), r["absolute_gap_between_rms_um"], key)
        compare(1000 * rms([p - o for p, o in pairs]),
                r["rms_pointwise_model_minus_blender_um"], key)
    require(not groups, "Unmatched Figure 2 points")
    baseline, = rows(CHECKS / "float_baseline_rms.csv")
    points = list(rows(ROOT / "float_baseline_points.csv"))
    require(len(points) == int(baseline["n"]), "Floating-point sample count")
    delta = [float(r["eq1_depth_mm"]) - float(r["blender_depth_mm"]) for r in points]
    compare(rms(delta), baseline["discrepancy_rms_mm"], "Floating-point baseline")
    print(f"Figure 2: {total} comparisons. Floating-point baseline: {1000*rms(delta):.6f} µm.")


def check_gauges():
    for r in rows(ROOT / "main_gauge_results.csv"):
        reduction = 100 * (1 - float(r["physical_proposed_mm"]) / float(r["physical_typical_mm"]))
        compare(reduction, r["physical_reduction_pct"], r["metric"])
    table = [r for r in rows(ROOT / "physical_gauge_comparison.csv") if r["target"] == "BallBar"]
    labels = np.asarray(Image.open(CHECKS / "physical_ballbar_roi_labels.png"))
    with np.load(CHECKS / "physical_ballbar_screening.npz", allow_pickle=False) as data:
        x, y = data["pixels_xy"].T
        require(np.array_equal(labels[y, x], data["component_labels"]), "Ball-bar labels")
        common = data["Typical_independent_retained"] & data["Proposed_independent_retained"]
        require(np.array_equal(common, data["common_retained"]), "Joint screening")
        require(len(table) == 2, "Ball-bar components")
        for r in table:
            part = data["component_labels"] == int(r["component"])
            require(part.sum() == int(r["original_count"]), "Ball-bar population")
            require((part & common).sum() == int(r["retained_count"]), "Ball-bar retained count")
    print(f"Table 1: checked gauge reductions and {common.sum()} retained ball-bar pixels.")


def check_angles():
    records = json.loads((CHECKS / "S3_angle_pixel_provenance.json").read_text())
    counts = list(rows(ROOT / "S3_angle_pixel_counts.csv"))
    require({float(r["theta_deg"]) for r in counts} == set(map(float, records)), "S3 angles")
    for r in counts:
        total = sum(int(r[k]) for k in ("four_neighbour_closer", "lookup_closer", "tied"))
        require(total == int(r["common_valid"]), r["theta_deg"])
    print(f"Figure S2: checked pixel totals at {len(counts)} orientations.")


if __name__ == "__main__":
    check_files()
    check_depth()
    check_gauges()
    check_angles()
