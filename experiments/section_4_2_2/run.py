"""Check the published camera pixel in the 22.5-degree run of supplementary S3."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pixel as sample

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--condition", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo/"code"))
    from simulation import sha
    def load(path):
        return json.loads(path.read_text())
    folder = args.condition.resolve()
    expected = load(repo/"source-data/figure6_pixel.json")
    if load(folder / "receipt.json")["condition"]["parameters"]["angle_deg"] != 22.5:
        raise ValueError("Figure 6 uses the 22.5-degree condition")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    # Median-gain ranking is sensitive to small changes in the camera images.
    # Report the selection separately from results at the fixed published pixel.
    selection_matches = True
    try:
        selected = sample.extract(repo, folder)
    except ValueError as exc:
        if str(exc) not in ("The initial query does not identify the recorded cell.",
                            "Selected query differs from the approved figure."):
            raise
        selection_matches = False
    else:
        (out/"imaged_pixel.json").write_text(json.dumps(selected, indent=2) + "\n")
    receipt = load(folder/"receipt.json")
    for name in ("truth.npz", "ReferenceLUT.npz", "FourNeighbour.npz"):
        if sha(folder/name) != receipt["products_sha256"][name]:
            raise ValueError(f"Changed regenerated product: {name}")
    with np.load(folder/"truth.npz") as truth, np.load(folder/"ReferenceLUT.npz") as lut, np.load(folder/"FourNeighbour.npz") as four:
        xy = truth["camera_xy"]
        i, = np.flatnonzero(np.all(xy == expected["camera_xy"], axis=1))
        if not (truth["input_valid"][i] and lut["valid"][i] and four["valid"][i]):
            raise ValueError("The published pixel is outside the regenerated common mask")
        positions = {key: data["projector_uv"][i].tolist() for key, data in
                     (("Truth", truth), ("ReferenceLUT", lut), ("FourNeighbour", four))}
        report = dict(camera_xy=expected["camera_xy"], selection_matches=selection_matches,
                      query_rad=truth["phases"][i].tolist(), positions_native=positions,
                      max_query_difference_rad=float(np.max(np.abs(truth["phases"][i] - expected["query"]))),
                      position_differences_native={key: float(np.linalg.norm(np.subtract(val, expected["positions"][key])))
                                                   for key, val in positions.items()})
    (out/"published_pixel_comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
