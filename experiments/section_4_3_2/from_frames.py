"""Reconstruct six measured objects and compute the paper’s numerical gauge and relief results."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

SECTIONS = Path(__file__).resolve().parents[1]
SCENES = ("Plane", "BallBar", "StepGauge", "ComplexObject", "head", "sun")


def raw_members():
    # No fitted populations, depth maps or archived point clouds enter this path.
    yield "paper/physical_roi_protocol.json"
    for model in ("rect_from_common", "common_lookup"):
        yield f"geometry/{model}/res.json"
    for tag in ("a", "b"):
        yield f"projector/decode-{tag}/code-config.json"
    for i in range(24):
        yield f"projector/decode-b/proj_{i:05d}.bmp"
    for scene in SCENES:
        yield f"scenes/{scene}/mask.png"
        if scene in ("Plane", "BallBar", "StepGauge"):
            yield f"scenes/{scene}/paper/labels.png"
        for arm in ("conventional", "proposed"):
            yield f"scenes/{scene}/paper/{arm}_settings.json"
            for i in range(24):
                yield f"scenes/{scene}/{arm}/gray_{i:05d}.bmp"


@contextmanager
def input_files(path):
    if path.is_dir():
        yield path.resolve()
        return
    with ZipFile(path) as archive, TemporaryDirectory(prefix="diamond-measurements-") as tmp:
        root = Path(tmp)
        prefix = "physical-experiments/"
        sums = {name: digest for digest, name in (line.split("  ", 1) for line in
                archive.read(prefix + "SHA256SUMS").decode().splitlines())}
        for name in raw_members():
            data = archive.read(prefix + name)
            if hashlib.sha256(data).hexdigest() != sums[name]:
                raise ValueError(f"Changed archive member: {name}")
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        yield root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path, help="Measured ZIP or extracted directory")
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    clouds = output / "clouds"
    with input_files(args.data_root) as data:
        def run(entry, *options):
            subprocess.run([sys.executable, str(SECTIONS / entry), "--data-root", str(data),
                            *map(str, options)], check=True)
        for scene in SCENES:
            run("section_4_3_2/reconstruct.py", scene, "--phase-policy", "recorded", "--output", clouds / scene)
        run("section_2_2_1/table1.py", "--clouds-root", clouds, "--output", output / "table1")
        subprocess.run([sys.executable, str(SECTIONS / "section_2_2_2/regions.py"),
                        "--clouds", str(clouds), "--output", str(output / "relief-regions.csv")],
                       check=True)
    results = {scene: json.loads((clouds / scene / "reconstruction.json").read_text()) for scene in SCENES}
    (output / "physical-results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
