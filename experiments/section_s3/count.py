"""Count paired localization outcomes on the same camera pixels at all angles."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "code"), str(HERE.parent / "section_2_1")]
from simulation import sha
from generate import read as load
def write_table(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def compute(folder, theta):
    from decode.lut import build_luts
    from decode.reference import PhaseReference
    from io_utils import load_frames, read_manifest

    receipt = load(folder/"receipt.json")
    for name in ("truth.npz", "ReferenceLUT.npz", "FourNeighbour.npz", "patterns/sequence.json"):
        if sha(folder/name) != receipt["products_sha256"][name]:
            raise ValueError(f"Changed input: {folder.name}/{name}")
    params = receipt["condition"]["parameters"]
    if params["angle_deg"] != theta or params["period_mm"] != 0.9072:
        raise ValueError("The recorded condition differs from the paper")
    with np.load(folder/"truth.npz") as tr, np.load(folder/"ReferenceLUT.npz") as lut, np.load(folder/"FourNeighbour.npz") as four:
        mask = tr["input_valid"] & lut["valid"] & four["valid"]
        xy = tr["camera_xy"][mask]
        truth = tr["projector_uv"][mask]
        delta = np.linalg.norm(lut["projector_uv"][mask] - truth, axis=1) - np.linalg.norm(four["projector_uv"][mask] - truth, axis=1)
    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite error in the shared mask")
    won = int(np.sum(delta > 1e-9))
    lost = int(np.sum(delta < -1e-9))
    manifest = read_manifest(folder/"patterns/sequence.json")
    angles = [group["angle_deg"] for group in manifest["groups"]]
    np.testing.assert_allclose(angles, [theta - 90, theta], atol=1e-12, rtol=0)
    row = dict(theta_deg=theta, gradient_1_deg=angles[0], gradient_2_deg=angles[1], common_valid=len(xy),
               four_neighbour_closer=won, lookup_closer=lost, tied=len(xy) - won - lost)
    ref = PhaseReference.from_frames(load_frames(folder/"patterns", manifest, verify_hashes=True), manifest)
    spans = []
    for angle, table in zip(angles, build_luts(ref, positions="actual")):
        lengths = table["high"] - table["low"]
        spans.append(dict(theta_deg=theta, gradient_deg=angle, entries=len(lengths), max_entry_span_native=float(np.max(lengths))))
    return row, spans, xy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True,
                        help="Fresh conditions/ directory or extracted simulation-reproduction archive")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    settings = load(HERE / "settings.json")["study"]
    archive_index = args.results / "angles/index.json"
    if archive_index.is_file():
        folders = {float(a): args.results / path for a, path in load(archive_index).items()}
    else:
        folders = {}
        for receipt in args.results.glob("*/receipt.json"):
            angle = load(receipt)["condition"]["parameters"]["angle_deg"]
            if angle in folders:
                raise ValueError(f"Duplicate angle {angle}")
            folders[angle] = receipt.parent
    if set(folders) != set(settings["angles_deg"]):
        raise ValueError("Expected one condition per published angle")
    args.output.mkdir(parents=True, exist_ok=False)
    records, spans, previous = [], [], None
    for angle in sorted(folders):
        row, lengths, xy = compute(folders[angle], int(angle) if int(angle) == angle else angle)
        if previous is not None:
            np.testing.assert_array_equal(xy, previous)
        previous = xy
        records.append(row)
        spans.extend(lengths)
    for name, values in (("S3_angle_pixel_counts.csv", records), ("S3_lookup_entry_spans.csv", spans)):
        path = args.output / name
        write_table(path, values)
        with path.open(newline="") as stream, (ROOT / "source-data" / name).open(newline="") as source:
            matches = list(csv.DictReader(stream)) == list(csv.DictReader(source))
        print(name, "matches the published table:", matches)
        if archive_index.is_file() and not matches:
            raise ValueError(f"{name} differs in archive replay")


if __name__ == "__main__":
    main()
