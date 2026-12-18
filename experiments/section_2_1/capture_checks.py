"""Validate both new and relocated 2048-spp captures against the release protocol."""

from pathlib import Path

from generate import protocol, read, sha


def verified_capture(folder, *, new=False):
    name, arm = folder.parent.name, folder.name
    inputs = folder / "inputs"
    source = protocol(name, arm)
    record = read(source / "record.json")
    (manifest,) = (folder / "render").glob("*/render_manifest.json")
    if not new and sha(manifest) != read(folder / "completed.json")["sha256"]:
        raise ValueError(f"Changed capture manifest: {manifest}")
    meta = read(manifest)
    if (
        meta["status"] != "COMPLETE"
        or meta["actual_cycles_device"]["backend"] != "OPTIX"
    ):
        raise ValueError(f"Incomplete or unexpected render device: {folder}")
    for key in ("roi.json", "scene.json", "sampling.json"):
        if read(inputs / key) != read(source / "inputs" / key):
            raise ValueError(f"Unexpected {key}: {folder}")
    if read(manifest.parent / "calibration.json") != read(
        source.parent / "calibration.json"
    ):
        raise ValueError(f"Geometry changed: {folder}")
    sampling = read(folder / "effective-sampling.json")
    if (
        sampling != record["sampling"]
        or sampling["samples"] != 2048
        or sampling["seed"] != 0
        or sampling["adaptive_sampling"]
        or sampling["denoising"]
    ):
        raise ValueError(f"Sampling mismatch: {folder}")
    if (
        read(inputs / "request.json")["render"]
        != read(source / "inputs/request.json")["render"]
    ):
        raise ValueError(f"Render settings differ: {folder}")
    spec = record["textures"]
    images = meta["request"]["projector_images"]
    if len(images) != 9 or read(inputs / "float-textures.json") != spec:
        raise ValueError(f"Unexpected texture sequence: {folder}")
    files = {e["path"]: e["sha256"] for e in meta["artifacts"]["auxiliary_captures"]}
    log = (folder / "render.log").read_text()
    for j, img in enumerate(images):
        key = f"proj_{j:05d}.exr"
        if (
            Path(img["path"]).name != key
            or "verified float source " + key not in log
            or not sha(inputs / "float-projection" / key)
            == img["sha256"]
            == spec[key]["sha256"]
        ):
            raise ValueError(f"Texture check failed: {folder}/{key}")
        path = f"proj_{j:05d}/camera_000_float.exr"
        if sha(manifest.parent / path) != files[path]:
            raise ValueError(f"Changed camera frame: {path}")
    return manifest
