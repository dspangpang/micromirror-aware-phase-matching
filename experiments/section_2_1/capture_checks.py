"""Validate an optical capture before evaluating its scientific results."""
import hashlib
from generate import read


def verified_capture(folder, record):
    """Check the effective settings, projected patterns and freshly rendered EXRs."""
    (manifest,) = (folder / "render").glob("*/render_manifest.json")
    result = read(manifest)
    if (result["status"] != "COMPLETE" or result["actual_cycles_device"]["backend"] != "OPTIX"
            or read(folder / "effective.json") != record["sampling"]):
        raise ValueError(f"Unexpected Blender device, version or sampling; see {folder}")
    projected = [item["sha256"] for item in result["request"]["projector_images"]]
    if projected != [item["projector_sha256"] for item in record["frames"]]:
        raise ValueError(f"Blender used a different projection sequence: {folder}")
    auxiliary = {item["path"]: item["sha256"] for item in result["artifacts"]["auxiliary_captures"]}
    for i, frame in enumerate(record["frames"]):
        texture = folder / "textures" / frame["texture"]
        if hashlib.sha256(texture.read_bytes()).hexdigest() != frame["projector_sha256"]:
            raise ValueError(f"Changed generated projector input: {texture}")
        name = f"proj_{i:05d}/camera_000_float.exr"
        camera = manifest.parent / name
        if hashlib.sha256(camera.read_bytes()).hexdigest() != auxiliary[name]:
            raise ValueError(f"Changed linear camera frame: {camera}")
    return manifest.parent
