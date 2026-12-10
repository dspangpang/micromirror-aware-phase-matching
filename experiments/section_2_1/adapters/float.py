"""Extend the registered Blender runner to accept and check linear float textures."""
import json
from pathlib import Path
import sys

import bpy
import numpy as np

arguments = sys.argv[sys.argv.index("--") + 1:]
simulator = Path(arguments[arguments.index("--simulator") + 1])
request = Path(arguments[arguments.index("--request") + 1])
sys.path[:0] = [str(simulator / "blender"), str(simulator.parent / "code")]

import stereo_with_projector_parented as entry
import blender_capture

expected = json.loads((request.parent / "float-textures.json").read_text())
original_size = entry._read_projector_image_size


def float_images(folder):
    return [str(path) for path in sorted(Path(folder).glob("proj_*.exr"))]


def checked_size(path):
    size = original_size(path)
    image = bpy.data.images.load(filepath=path, check_existing=True)
    image.colorspace_settings.name = "Non-Color"
    if not image.is_float:
        raise ValueError(f"Blender did not load a float texture: {path}")
    width, height = size
    pixels = np.empty(width * height * 4, np.float32)
    image.pixels.foreach_get(pixels)
    coordinates, levels = expected[Path(path).name]["test_pixels"], expected[Path(path).name]["test_values"]
    x, y = np.asarray(coordinates).T
    actual = pixels.reshape(height, width, 4)[height - 1 - y, x, :3]
    if not np.allclose(actual, np.asarray(levels)[:, None], rtol=0, atol=2e-7):
        raise ValueError(f"Blender changed the linear EXR values: {path}")
    if not expected[Path(path).name].get("white") and not np.any(np.abs(actual * 255 - np.rint(actual * 255)) > 1e-3):
        raise ValueError(f"Blender texture does not retain fractional grey levels: {path}")
    print(f"verified float source {Path(path).name}", flush=True)
    return size


original_setup = entry.setup_render


def setup_roi(cfg):
    original_setup(cfg)
    roi = json.loads((request.parent / "roi.json").read_text())
    width, height = roi["resolution"]
    render = bpy.context.scene.render
    if [render.resolution_x, render.resolution_y] != [width, height]:
        raise ValueError("Crop must preserve the registered projection and resolution")
    x0, y0, x1, y1 = roi["crop"]
    render.use_border = True
    render.use_crop_to_border = True
    # Blender floors normalized border edges in the full, bottom-up raster.
    render.border_min_x = (x0 + .125) / width
    render.border_max_x = (x1 + .125) / width
    render.border_min_y = (height - y1 + .125) / height
    render.border_max_y = (height - y0 + .125) / height


entry.setup_render = setup_roi
entry._collect_projector_images = float_images
entry._read_projector_image_size = checked_size
blender_capture.main()
