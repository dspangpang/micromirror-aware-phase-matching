"""Generate the eight linear phase images and a white field for each assignment."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = {"nominal": "nominal", "actual": "centre"}


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol(name, arm):
    return HERE / "protocol" / name / ARMS[arm]


def write_texture(tex, record, carrier, row, col, j, values):
    import cv2

    carrier[row, col] = values
    path = tex / f"proj_{j:05d}.exr"
    rgb = np.repeat(carrier[..., None], 3, axis=2)
    if not cv2.imwrite(
        str(path), rgb, [cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_FLOAT]
    ):
        raise OSError(path)
    if sha(path) != record["textures"][path.name]["sha256"]:
        raise ValueError(f"Unexpected linear EXR digest: {path}")


def generate(case, sweep, folder):
    # Apply the carrier map to the analytical sine, before any integer rounding.
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    from patterns import generate_matched

    from model_geometry import pattern_config

    name = case["id"]
    mapping = read(HERE / "protocol" / name / "projector_mapping.json")
    for arm, design in generate_matched(
        **pattern_config(sweep, case["parameters"])
    ).items():
        source = protocol(name, arm)
        record = read(source / "record.json")
        dest = folder / arm / "inputs"
        tex = dest / "float-projection"
        tex.mkdir(parents=True, exist_ok=False)
        for key in ("roi.json", "sampling.json", "scene.json"):
            save(dest / key, read(source / "inputs" / key))
        request = read(source / "inputs/request.json")
        if (
            request["render"]["samples"] != sweep["scene"]["render"]["samples"]
            or request["render"]["samples"] != 2048
        ):
            raise ValueError(f"Unexpected render settings for {name}")
        request["target"]["asset"] = str(HERE / "models/Plane.obj")
        request["output_dir"] = str(folder / arm / "render")
        save(dest / "request.json", request)
        save(dest / "expected-sampling.json", record["sampling"])
        save(dest / "float-textures.json", record["textures"])
        manifest = design.manifest
        amp = manifest["half_brightness"]
        y, x = np.indices((manifest["height"], manifest["width"]))
        row = x + (y + 1) // 2 - mapping["layout"]["v_min"]
        col = x - y // 2 - mapping["layout"]["u_min"]
        carrier = np.zeros(mapping["carrier_texture_size_wh"][::-1], dtype=np.float32)
        horizontal = 2 * x + y % 2 if arm == "actual" else 2 * x + 0.5

        for i, group in enumerate(manifest["groups"]):
            shift = np.maximum(
                horizontal * group["axis"][0]
                + y * group["axis"][1]
                - group["projection_origin"],
                0.0,
            )
            phase = 2.0 * np.pi * shift / group["period_px"]
            for k in range(4):
                write_texture(
                    tex,
                    record,
                    carrier,
                    row,
                    col,
                    4 * i + k,
                    (amp * np.sin(phase + 2.0 * np.pi * k / 4) + amp) / 255.0,
                )
        write_texture(
            tex,
            record,
            carrier,
            row,
            col,
            8,
            design.frames[manifest["white_index"]].astype(np.float32) / 255.0,
        )
