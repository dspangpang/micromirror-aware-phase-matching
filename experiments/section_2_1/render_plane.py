"""Run the pinned Blender driver using the linear EXR adapter."""

import os
import subprocess

from capture_checks import verified_capture
from generate import HERE, save, sha


def render(blender, folder):
    src = folder / "inputs"
    cmd = [
        blender,
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(HERE / "adapters/float.py"),
        "--",
        "--simulator",
        str(HERE.parents[1] / "blender-sim"),
        "--request",
        str(src / "request.json"),
        "--sampling",
        str(src / "sampling.json"),
        "--sampling-output",
        str(folder / "effective-sampling.json"),
    ]
    with (folder / "render.log").open("w") as log:
        subprocess.run(
            cmd,
            cwd=folder,
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1"),
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    manifest = verified_capture(folder, new=True)
    save(
        folder / "completed.json",
        dict(manifest=str(manifest.relative_to(folder)), sha256=sha(manifest)),
    )
