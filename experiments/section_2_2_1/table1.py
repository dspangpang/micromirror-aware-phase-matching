"""Recompute Table 1 from measured camera-indexed point clouds and ROI labels."""
import argparse
import csv
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, is_zipfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from evaluation.paired_gauge import evaluate_paired_gauge
from measured_cloud import reconstructed_cloud, selected_cloud

METHODS = ("Typical", "Proposed")
TARGETS = {"Plane": 1, "BallBar": 2, "StepGauge": 8}


@contextmanager
def measured_data(path, clouds_root=None):
    """Expose only the point clouds, masks and depth gate needed for the gauge fits."""
    missing_clouds = ("For raw captures run experiments/section_4_3_2/from_frames.py, "
                      "or use --clouds-root with its reconstructed clouds.")
    if path.is_dir():
        if clouds_root is None and not (path / "scenes/Plane/paper/conventional.ply").is_file():
            raise ValueError(missing_clouds)
        yield path
        return
    if not path.is_file() or not is_zipfile(path):
        raise ValueError(f"Expected physical-experiments.zip or the extracted directory: {path}")
    with ZipFile(path) as archive, TemporaryDirectory(prefix="diamond-dmd-gauges-") as tmp:
        prefix = "physical-experiments/"
        manifest = archive.read(prefix + "SHA256SUMS").decode().splitlines()
        digests = {}
        for line in manifest:
            checksum, member = line.split("  ", 1)
            digests[member] = checksum
        root = Path(tmp)
        members = ["paper/physical_roi_protocol.json"]
        for name in TARGETS:
            files = ["mask.png", "paper/labels.png"]
            if clouds_root is None:
                if f"scenes/{name}/paper/conventional.ply" not in digests:
                    raise ValueError(missing_clouds)
                files.extend(["paper/common.png", "paper/screening.npz"])
                for method in ("conventional", "proposed"):
                    files.extend([f"paper/{method}.ply", f"paper/{method}_xy_valid.png"])
            members.extend(f"scenes/{name}/{file}" for file in files)
        for relative in members:
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with archive.open(prefix + relative) as src, target.open("wb") as dst:
                for block in iter(lambda: src.read(1024 * 1024), b""):
                    digest.update(block)
                    dst.write(block)
            if digest.hexdigest() != digests[relative]:
                raise ValueError(f"Changed gauge input in archive: {relative}")
        yield root


def load_target(folder, clouds_root=None):
    paper = folder / "paper"
    roi = np.asarray(Image.open(folder / "mask.png")) != 0
    labels = np.asarray(Image.open(paper / "labels.png"))
    if labels.shape != roi.shape or np.any(roi & (labels == 255)):
        raise ValueError(f"Invalid component labels for {folder.name}")
    protocol = folder.parents[1] / "paper/physical_roi_protocol.json"
    gate = json.loads(protocol.read_text())["depth_gate_m"]
    if clouds_root is None:
        load, location = selected_cloud, paper
    else:
        load, location = reconstructed_cloud, clouds_root / folder.name
    conv_ids, conv = load(location, "conventional", roi, gate)
    prop_ids, prop = load(location, "proposed", roi, gate)
    ids, conv_index, prop_index = np.intersect1d(conv_ids, prop_ids, assume_unique=True, return_indices=True)
    # The published common mask is a check on the independently registered PLYs.
    common_mask = paper / "common.png" if clouds_root is None else location / "common.png"
    with Image.open(common_mask) as image:
        np.testing.assert_array_equal(ids, np.flatnonzero(np.asarray(image)))
    y, x = np.divmod(ids, roi.shape[1])
    groups = labels[y, x]
    np.testing.assert_array_equal(np.unique(groups), np.arange(TARGETS[folder.name]))
    points = {"Typical": conv[conv_index].astype(float) * 1000,
              "Proposed": prop[prop_index].astype(float) * 1000}
    return np.column_stack((x, y)), ids, groups, points


def write_table(path, columns, data):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(data)


def column(components):
    kept = np.array([r["retained_count"] for r in components])
    total = sum(r["original_count"] for r in components)
    rms, form, excluded = [], [], []
    for method in METHODS:
        metrics = [r["methods"][method] for r in components]
        rms.append(float(np.sqrt(np.average([m["rms_mm"]**2 for m in metrics], weights=kept))))
        if len(components) == 1:
            form.append(metrics[0]["form_mm"])
        rejected = total - sum(m["independent_retained_count"] for m in metrics)
        excluded.append(100 * rejected / total)
    def pair(values):
        return [f"{a:.3f}" for a in values] + [f"{100*(1-values[1]/values[0]):.1f}"]
    return pair(rms) + (pair(form) if form else ["", "", ""]) + [f"{a:.3f}" for a in excluded]


def compare_published(output):
    differences = []
    total = 0
    for name in ("table1.csv", "table1_terraces.csv"):
        with (output / name).open(newline="") as actual, (ROOT / "source-data" / name).open(newline="") as ref:
            rows, paper = csv.reader(actual), csv.reader(ref)
            headings = next(paper)
            if next(rows) != headings:
                raise ValueError(f"Unexpected columns in {name}")
            for row, base in zip(rows, paper, strict=True):
                if row[0] != base[0]:
                    raise ValueError(f"Unexpected metric in {name}")
                for label, value, expected in zip(headings[1:], row[1:], base[1:], strict=True):
                    if expected:
                        total += 1
                    if value != expected:
                        differences.append(dict(table=name, metric=row[0], column=label,
                                                calculated=value, published=expected))
    result = dict(printed_cells=total, differences=differences)
    (output / "paper_comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    return differences


def run(data_root, output, clouds_root=None):
    output.mkdir(parents=True, exist_ok=False)
    targets = {}
    spans = []
    for target, count in TARGETS.items():
        folder = data_root / "scenes" / target
        xy, ids, labels, points = load_target(folder, clouds_root)
        components = []
        masks = {name: np.zeros(len(ids), dtype=bool) for name in
                 ("common_retained", "Typical_independent_retained", "Proposed_independent_retained")}
        residuals = {method: np.full(len(ids), np.nan) for method in METHODS}
        for i in range(count):
            selected = labels == i
            metric, arrays = evaluate_paired_gauge(
                {m: p[selected] for m, p in points.items()}, ids[selected],
                "sphere" if target == "BallBar" else "plane")
            for name in masks:
                masks[name][selected] = arrays["retained" if name == "common_retained" else name]
            for method in METHODS:
                errors = arrays[method + "_final_residual_mm"]
                residuals[method][selected] = errors
                if target == "Plane":
                    span = float(np.ptp(errors[arrays["retained"]]))
                    spans.append((target, i + 1, method, "least_squares_normal", span))
                elif target == "BallBar" and i == 0:
                    shell = metric["methods"][method]["associated_form"]
                    span = shell["outer_radius_mm"] - shell["inner_radius_mm"]
                    spans.append((target, i + 1, method, "minimum_zone_shell", span))
            components.append(metric)
            print(f"{target} {i+1}: {metric['retained_count']} jointly retained", flush=True)
        # These archive masks verify the new fits; they do not select fit inputs.
        if clouds_root is None:
            with np.load(folder / "paper/screening.npz", allow_pickle=False) as reference:
                for name, values in {"pixels_xy": xy, "component_labels": labels, **masks}.items():
                    np.testing.assert_array_equal(values, reference[name], err_msg=f"{target}/{name}")
        np.savez_compressed(output / (target + "_masks.npz"), pixels_xy=xy, component_labels=labels, **masks)
        np.savez_compressed(output / (target + "_residuals.npz"),
                            pixels_xy=xy, component_labels=labels, **residuals)
        targets[target] = components
    columns = [column(targets["Plane"]), *[column([r]) for r in targets["BallBar"]], column(targets["StepGauge"])]
    metrics = ["RMS conventional (mm)", "RMS proposed (mm)", "RMS reduction (%)",
               "Form conventional (mm)", "Form proposed (mm)", "Form reduction (%)",
               "Exclusion conventional (%)", "Exclusion proposed (%)"]
    write_table(output / "table1.csv", ["Metric", "Plane", "Left sphere", "Right sphere", "Step gauge (pooled)"],
                zip(metrics, *columns, strict=True))
    terraces = targets["StepGauge"]
    write_table(output / "table1_terraces.csv", ["Terrace", *range(1, 9)], [
        ["Retained pixels", *[r["retained_count"] for r in terraces]],
        *[[label, *[f'{r["methods"][method]["rms_mm"]:.5f}' for r in terraces]]
          for label, method in zip(["Conventional RMS (mm)", "Proposed RMS (mm)"], METHODS)]])
    write_table(output / "gauge_spans.csv", ["Gauge", "Component", "Method", "Definition", "Span_mm"], spans)
    differences = compare_published(output)
    if clouds_root is None and differences:
        raise ValueError("SDK fits differ from the published table; see paper_comparison.json")
    (output / "metrics.json").write_text(json.dumps(targets, indent=2, allow_nan=False) + "\n")
    print("Table 1 reproduced from the archived SDK clouds." if clouds_root is None else
          "Both panels computed from the supplied Python reconstructions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path, help="physical-experiments.zip or its extracted directory")
    parser.add_argument("--output", required=True, type=Path, help="New result directory")
    parser.add_argument("--clouds-root", type=Path, help="Reconstruction directory containing one subdirectory per object")
    args = parser.parse_args()
    with measured_data(args.data_root, args.clouds_root) as data:
        run(data, args.output, args.clouds_root)
