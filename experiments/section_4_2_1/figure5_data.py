"""Compute the address maps and physical-mirror profiles of Figure 5."""
import csv
from pathlib import Path

import numpy as np

from fringe_values import directions_for_angle, mirror_coordinates, period, sequence
from generate import write_samples

ANGLES = (0, 22.5, 45, 67.5, 90)
MAP_WIDTH, MAP_HEIGHT = 17, 15
PROFILE_WIDTH, PROFILE_HEIGHT = 5, 7


def compute_maps():
    addresses = np.array([(x, y) for y in range(MAP_HEIGHT) for x in range(MAP_WIDTH)])
    centres, input_positions = mirror_coordinates(addresses)
    patch = (addresses[:, 0] < PROFILE_WIDTH) & (addresses[:, 1] < PROFILE_HEIGHT)
    maps = {}
    for angle in ANGLES:
        directions = directions_for_angle(angle)
        _, centre_frames = sequence(centres, directions)
        _, input_frames = sequence(input_positions, directions)
        position = centres @ directions[0] / period
        maps[angle] = {
            "position": position,
            "target": 127.5 + 110 * np.sin(2 * np.pi * position),
            "nominal": input_frames[:, 0, 0],
            "centre": centre_frames[:, 0, 0],
        }
    return addresses, centres, patch, maps


def write_figure_data(output):
    samples_path = output / "samples.csv"
    write_samples(samples_path)
    reference = Path(__file__).resolve().parents[2] / "source-data/figure5_samples.csv"
    if samples_path.read_bytes() != reference.read_bytes():
        raise ValueError("Digital samples differ from the registered values")

    addresses, centres, patch, maps = compute_maps()
    with samples_path.open(newline="") as stream:
        registered = {(float(row["direction_deg"]), int(row["x"]), int(row["y"])): row
                      for row in csv.DictReader(stream)}
    with (output / "first_frame.csv").open("w", newline="") as field_stream, \
         (output / "profiles.csv").open("w", newline="") as profile_stream:
        field = csv.writer(field_stream, lineterminator="\n")
        profiles = csv.writer(profile_stream, lineterminator="\n")
        common = ("direction_deg", "x", "y", "U", "V")
        greys = ("input_pixel_grey", "micromirror_centre_grey")
        field.writerow((*common, *greys))
        profiles.writerow((*common, "s_over_T", "target_grey", *greys))
        for angle, data in maps.items():
            for i, ((x, y), (u, v)) in enumerate(zip(addresses, centres)):
                row = (angle, x, y, u, v)
                grey = (data["nominal"][i], data["centre"][i])
                field.writerow((*row, *grey))
                if patch[i]:
                    ref = registered[angle, x, y]
                    if (u, v, *grey) != tuple(int(ref[key]) for key in
                            ("U", "V", "nominal_frame_0", "centre_frame_0")):
                        raise ValueError(f"Profile disagrees with the digital reference at {row}")
                    profiles.writerow((*row, data["position"][i], data["target"][i], *grey))
    return addresses, centres, patch, maps
