"""Generate the 8-bit carrier BMPs from the two analytical mirror assignments."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from model_geometry import pattern_config
from patterns import generate_matched

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def generate(case, sweep, output):
    protocol = HERE / "protocol" / case["id"]
    mapping = read(protocol / "projector_mapping.json")
    design = generate_matched(**pattern_config(sweep, case["parameters"]))
    nominal, centre = design["nominal"], design["actual"]
    y, x = np.indices(nominal.frames.shape[1:])
    col = x - y // 2 - mapping["layout"]["u_min"]
    row = x + (y + 1) // 2 - mapping["layout"]["v_min"]
    carrier = np.zeros(mapping["carrier_texture_size_wh"][::-1], np.uint8)
    selection = read(protocol / "indices.json")
    slots = {"nominal": dict(enumerate(nominal.frames)), "centre": {}}
    indices = [group["start"] + step for group in centre.manifest["groups"] for step in range(4)]
    for index, slot in zip(indices, selection["frames"], strict=True):
        slots[slot["arm"]][slot["index"]] = centre.frames[index]
    if selection["white_check"] is not None:
        slots["centre"][selection["white_check"]] = centre.frames[centre.manifest["white_index"]]
    for arm, frames in slots.items():
        records = read(protocol / arm / "record.json")["frames"]
        if set(frames) != set(range(len(records))):
            raise ValueError(f"Incomplete frame sequence for {case['id']}/{arm}")
        folder = output / arm / "textures"
        folder.mkdir(parents=True, exist_ok=True)
        for i, item in enumerate(records):
            carrier[row, col] = frames[i]
            path = folder / item["texture"]
            Image.fromarray(carrier).save(path)
            if hashlib.sha256(path.read_bytes()).hexdigest() != item["projector_sha256"]:
                raise ValueError(f"Generated projector texture differs from the paper: {path}")
