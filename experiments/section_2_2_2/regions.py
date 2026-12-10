"""Count jointly reconstructed camera pixels in the three relief detail regions."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clouds", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    regions = json.loads(Path(__file__).with_name("detail_regions.json").read_text())
    rows = []
    for scene, (x0, y0, x1, y1) in regions.items():
        with Image.open(args.clouds / scene / "common.png") as mask:
            width, height = mask.size
            if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
                raise ValueError(f"Detail region outside camera mask for {scene}")
            count = np.count_nonzero(mask.crop((x0, y0, x1, y1)))
        rows.append((scene, x0, y0, x1, y1, count))
    with args.output.open("x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(("scene", "x0", "y0", "x1_exclusive", "y1_exclusive", "common_pixels"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
