"""Reconstruct a measured object from its original two camera sequences."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
from decode import decode_sequence, PhaseReference, recover_coordinates
from decode.spatial_gray import recover_group, sample_domain
from io_utils import load_calibration, load_frames, read_manifest
from triangulation import triangulate


def camera_frame(folder, index):
    with Image.open(folder / f"gray_{index:05d}.bmp") as image:
        return np.asarray(image)


def measured_phases(folder, manifest, roi, settings):
    black = camera_frame(folder, manifest["black_index"])
    white = camera_frame(folder, manifest["white_index"])
    if settings is None:
        y, x = np.nonzero(roi)
    else:
        gray = settings["gray_code"]
        radius = gray["recovery_radius_px"] if gray["recover_low_confidence"] else 0
        y, x = sample_domain(black, white, roi, settings["reference_mask"], radius)
    raw = np.stack([camera_frame(folder, i)[y,x] for i in range(len(manifest["frames"]))])
    if settings is None:
        pair = decode_sequence(raw, manifest, min_modulation=5, min_gray_margin=2)
        valid = (white[y,x].astype(np.int16) - black[y,x] > 10) & pair[0].valid & pair[1].valid
        return np.column_stack((x,y)), np.stack([p.absolute for p in pair], axis=-1), valid
    target = roi[y,x]
    phases = []
    for group in manifest["groups"]:
        start, count = group["start"], group["count"]
        phases.append(recover_group(raw[start:start+count], black[y,x], white[y,x],
                                    y, x, target, roi.shape, gray))
    pair = np.stack(phases, axis=-1)
    return np.column_stack((x[target], y[target])), pair, np.isfinite(pair).all(axis=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", choices=["Plane", "BallBar", "StepGauge", "ComplexObject", "head", "sun"])
    p.add_argument("--data-root", type=Path, required=True, help="Extracted physical-experiments directory")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--phase-policy", choices=["threshold", "recorded"], default="threshold",
                   help="Filter weak phases, or apply the acquisition's recorded spatial recovery settings")
    args = p.parse_args()
    root = args.data_root.resolve()
    scene = root / "scenes" / args.scene
    with Image.open(scene / "mask.png") as image:
        roi = np.asarray(image) != 0
    gate = json.loads((root / "paper/physical_roi_protocol.json").read_text())["depth_gate_m"]
    args.output.mkdir(parents=True, exist_ok=False)
    common = roi.copy()
    counts = {}
    for arm, tag, model, method in [
        ("conventional", "a", "rect_from_common", "fpp"),
        ("proposed", "b", "common_lookup", "four_neighbour")
    ]:
        ref_dir = root / "projector" / ("decode-" + tag)
        manifest = read_manifest(ref_dir / "code-config.json")
        settings = None
        if args.phase_policy == "recorded":
            settings = json.loads((scene / "paper" / (arm + "_settings.json")).read_text())
            if settings["triangulation"]["projector_axes"] != "xy" or any(settings["filters"].values()):
                raise ValueError("Expected the paper's two-axis triangulation and disabled post-filters")
        xy, phases, accepted = measured_phases(scene / arm, manifest, roi, settings)
        reference = None
        if method == "four_neighbour":
            reference = PhaseReference.from_frames(load_frames(ref_dir, manifest), manifest)
        uv = recover_coordinates(phases, manifest, recipe={"method": method}, reference=reference, mask=accepted)
        cal = load_calibration(root / "geometry" / model / "res.json", length_unit="meter")
        xyz = triangulate(xy, cal.projector_pixels(uv.uv, manifest["coordinate_domain"]),
                          **cal.kwargs(), mask=uv.valid)
        # The archived SDK PLY stores camera XYZ as float32 metres before the depth gate.
        points = xyz.xyz.astype(np.float32) if settings is not None else xyz.xyz
        keep = xyz.valid & (points[:, 2] >= gate[0]) & (points[:, 2] <= gate[1])
        coords = xy[keep]
        np.savez_compressed(args.output / (arm + ".npz"), pixels_xy=coords, xyz_m=points[keep])
        mask = np.zeros(roi.shape, bool)
        mask[coords[:,1], coords[:,0]] = True
        common &= mask
        counts[arm] = len(coords)
        print(arm, len(coords), "points", flush=True)
    Image.fromarray(common.astype(np.uint8)*255).save(args.output / "common.png")
    counts["common"] = int(common.sum())
    (args.output / "reconstruction.json").write_text(json.dumps(
        dict(scene=args.scene, phase_policy=args.phase_policy, counts=counts), indent=2) + "\n")
    print(counts["common"], "shared camera pixels")


if __name__ == "__main__":
    main()
