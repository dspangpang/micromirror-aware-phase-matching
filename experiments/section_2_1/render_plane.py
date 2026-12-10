"""Render one phase assignment with the paper's Blender settings."""
import json
import shutil
import subprocess
from pathlib import Path

from generate import HERE, read
from capture_checks import verified_capture

REPOSITORY = HERE.parents[1]


def render(name, arm, blender, folder, *, floating=False):
    source = (HERE / "float_protocol" if floating else HERE / "protocol" / name) / arm
    inputs = source / "inputs"
    record = read(source / "record.json")
    request = read(inputs / "request.json")
    request["projector_images"] = str(folder / "textures")
    request["target"]["asset"] = str(HERE / "models/Plane.obj")
    request["scene_config"] = str(inputs / "scene.json")
    request["output_dir"] = str(folder / "render")
    request_file = folder / "request.json"
    request_file.write_text(json.dumps(request, indent=2))
    shutil.copyfile(inputs / "roi.json", folder / "roi.json")
    if floating:
        shutil.copyfile(inputs / "float-textures.json", folder / "float-textures.json")
    adapter = HERE / "adapters" / (record["adapter"] + ".py")
    cmd = [blender, "--background", "--factory-startup", "--python-exit-code", "1",
           "--python", str(adapter), "--",
           "--simulator", str(REPOSITORY / "blender-sim"), "--request", str(request_file),
           "--sampling", str(inputs / "sampling.json"), "--sampling-output", str(folder / "effective.json")]
    with (folder / "blender.log").open("w") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    return verified_capture(folder, record)
