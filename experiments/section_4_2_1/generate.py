"""Regenerate the five-angle, four-step digital samples used for the fringe-design figure."""
import argparse
import csv
from pathlib import Path

import fringe_values as model


def write_samples(path):
    columns = ("direction_deg", "x", "y", "U", "V", "nominal_U", "nominal_frame_0",
               "centre_frame_0", "reference_phase_1", "reference_phase_2")
    with path.open("w", newline="") as out:
        table = csv.writer(out, lineterminator="\n")
        table.writerow(columns)
        for angle in (0., 22.5, 45., 67.5, 90.):
            _, actual, _, nominal, reference = model.samples(angle)
            for i, ((x, y), (u, v)) in enumerate(zip(model.xy, model.physical)):
                table.writerow((angle, x, y, u, v, model.nominal[i, 0],
                                nominal[i, 0, 0], actual[i, 0, 0], *reference[i]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    write_samples(parser.parse_args().output)

