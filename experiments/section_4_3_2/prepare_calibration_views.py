"""Prepare the two SDK input views from the extracted raw calibration captures."""
import argparse
import json
import os
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path, help="Extracted physical-calibration directory")
    parser.add_argument("--output", type=Path, help="New directory (default: DATA_ROOT/views)")
    args = parser.parse_args()
    spec = json.loads((args.data_root / "views.json").read_text())
    output = args.output or args.data_root / "views"
    transfers = []
    for method, indices in spec["capture_indices"].items():
        if method not in ("linear", "lookup"):
            raise ValueError(f"Unknown calibration view: {method}")
        for pose in spec["views"]:
            if not pose or pose in (".", "..") or Path(pose).name != pose:
                raise ValueError(f"Invalid pose directory: {pose}")
            for index, raw_index in enumerate(indices):
                source = (args.data_root / "raw" / pose / f"gray_{raw_index:05d}.bmp").resolve(strict=True)
                transfers.append((source, Path(method) / pose / f"gray_{index:05d}.bmp"))
    output.mkdir(parents=True, exist_ok=False)
    for source, relative in transfers:
        dest = output / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, dest)
        except OSError:
            shutil.copyfile(source, dest)
    print(f"Prepared {len(transfers)} images for {len(spec['views'])} poses.")


if __name__ == "__main__":
    main()
