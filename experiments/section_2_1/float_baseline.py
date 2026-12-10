"""Recreate the floating-point baseline in section 2.1, at 128 samples per pixel."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "code"))
from generate import read
from io_utils import load_calibration
from model_geometry import pattern_config
from patterns import generate_matched, linear_phase_model
from render_plane import render
from simulation import read_exr
from reduce import native, write
import optical_model as op
from float_model import predict


def generate_float(arm, sequence, mapping, output):
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    import cv2
    y, x = np.indices(sequence.frames.shape[1:])
    col = x-y//2-mapping["layout"]["u_min"]
    row = x+(y+1)//2-mapping["layout"]["v_min"]
    native_x = 2*x+y%2 if arm == "actual" else 2*x+.5
    manifest = sequence.manifest
    amplitude = manifest["half_brightness"]
    expected = read(HERE / "float_protocol" / arm / "record.json")["frames"]
    folder = output / arm / "textures"
    folder.mkdir(parents=True)
    carrier = np.zeros(mapping["carrier_texture_size_wh"][::-1], np.float32)

    def save(index, logical):
        carrier[row, col] = logical
        spec = expected[index]
        fd = folder / spec["texture"]
        rgb = np.repeat(carrier[..., None], 3, axis=-1)
        if not cv2.imwrite(str(fd), rgb, [cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_FLOAT]):
            raise OSError(fd)
        if hashlib.sha256(fd.read_bytes()).hexdigest() != spec["projector_sha256"]:
            raise ValueError(f"Float carrier input differs from the registered sequence: {fd}")

    index = 0
    for group in manifest["groups"]:
        shift = np.maximum(native_x*group["axis"][0] + y*group["axis"][1] - group["projection_origin"], 0.)
        phase = 2*np.pi*shift/group["period_px"]
        for step in range(4):
            save(index, (amplitude*np.sin(phase+2*np.pi*step/4)+amplitude)/255.)
            index += 1
    save(index, sequence.frames[manifest["white_index"]].astype(np.float32)/255.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--blender", default=os.environ.get("BLENDER_BIN", "blender"))
    args = parser.parse_args()
    blender = shutil.which(args.blender)
    if not blender:
        parser.error("Supply Blender 4.5.3 using --blender or BLENDER_BIN")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cfg = read(HERE / "sweep.json")
    cfg["targets"] = {"Plane": read(HERE / "float_protocol/nominal/inputs/request.json")["target"]}
    condition = {"id": "baseline", "parameters": cfg["baseline"]}
    base = HERE / "protocol/baseline"
    mapping = read(base / "projector_mapping.json")
    sequences = generate_matched(**pattern_config(cfg, cfg["baseline"]))
    renders = {}
    for arm, sequence in sequences.items():
        generate_float(arm, sequence, mapping, out)
        renders[arm] = render("baseline", arm, blender, out / arm, floating=True)
    geom = read(renders["actual"] / "calibration.json")
    if geom != read(base / "calibration.json") or geom != read(renders["nominal"] / "calibration.json"):
        raise ValueError("Unexpected baseline geometry")
    xy, prediction, *_ = predict(condition, cfg, base)
    grad, offset = linear_phase_model(sequences["nominal"].manifest)
    branch = native(op.projector_coordinates(xy, geom), mapping) @ grad.T + offset
    crop = read(HERE / "float_protocol/nominal/inputs/roi.json")["crop"]
    x, y = (xy - crop[:2]).T
    phases = []
    for arm in ("actual", "nominal"):
        images = np.stack([read_exr(renders[arm] / f"proj_{i:05d}/camera_000_float.exr")[y,x].astype(float)
                           for i in range(8)])
        phases.append(op.phase_on_branch(images.reshape(2,4,-1), branch))
    cal = load_calibration(renders["actual"] / "calibration.json", projector_mapping=base / "projector_mapping.json")
    observed = op.one_setting(cal, xy, grad, offset, *phases, linearize=False)
    write(out / "points.csv", [dict(sample=i, camera_x=cx, camera_y=cy, eq1_bias_mm=m, blender_bias_mm=b)
                               for i, ((cx, cy), m, b) in enumerate(zip(xy, prediction, observed))])
    result = {key: float(np.sqrt(np.mean(arr**2))) for key, arr in
              (("eq1_rms_mm", prediction), ("blender_rms_mm", observed), ("pointwise_gap_rms_mm", prediction-observed))}
    with (HERE.parents[1] / "source-data/float_baseline_points.csv").open(newline="") as stream:
        reference = list(csv.DictReader(stream))
    np.testing.assert_array_equal(xy, [[int(r["camera_x"]), int(r["camera_y"])] for r in reference])
    for key, values in (("eq1", prediction), ("blender", observed)):
        original = [float(r[key + "_depth_mm"]) for r in reference]
        result[key + "_max_point_difference_from_paper_mm"] = float(np.max(abs(values - original)))
    (out / "rms.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
