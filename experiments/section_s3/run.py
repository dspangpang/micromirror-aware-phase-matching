"""Generate the eleven plane conditions of Fig. S2 and count both estimates' wins."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import numpy as np
from count import HERE, ROOT, compute, write_table
from model_geometry import pattern_config, tag
from imaging import imaging, platform_labels
from patterns import generate_matched
from io_utils import save_sequence
from decode import PhaseReference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--angle", type=float, help="One published angle; default: all eleven")
    parser.add_argument("--blender", default=os.environ.get("BLENDER_BIN", "blender"))
    parser.add_argument("--plan", action="store_true", help="Print the conditions without rendering")
    args = parser.parse_args()
    config_file = HERE / "settings.json"
    settings = json.loads(config_file.read_text())
    base, study = settings["base"], settings["study"]
    base["_models"] = HERE.parent / "section_2_1/models"
    base["_simulator"] = ROOT / "blender-sim"
    angles = study["angles_deg"]
    if args.angle is not None:
        if args.angle not in angles:
            parser.error("Choose one of the published angles: " + str(angles))
        angles = [args.angle]
    if args.plan:
        print(json.dumps({"angles_deg": angles, "periods_mm": study["periods_mm"], "samples": base["scene"]["render"]["samples"]}))
        return
    blender = shutil.which(args.blender)
    if not blender:
        parser.error("Provide Blender 4.5.3 with --blender or BLENDER_BIN")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    reference_xy = None
    records, spans = [], []
    for angle in angles:
        period, = study["periods_mm"]
        name = f"angle_{tag(angle)}_period_{tag(period)}"
        folder = out / "conditions" / name
        folder.mkdir(parents=True)
        parameters = dict(base["baseline"], angle_deg=angle, period_mm=period)
        patterns = generate_matched(**pattern_config(base, parameters))["actual"]
        sequence_path = save_sequence(patterns, folder / "patterns")
        manifest = json.loads(sequence_path.read_text())
        ref = PhaseReference.from_frames(patterns.frames, manifest)
        del patterns
        cells, _, _ = platform_labels(ref, study["phase_epsilon"], study["directional_position_epsilon"])
        receipt = imaging(dict(id=name, parameters=parameters), base, study, manifest, ref, cells, folder,
                          hashlib.sha256(config_file.read_bytes()).hexdigest(), blender, out)
        if receipt["device"] != "GPU":
            raise RuntimeError("Expected the registered GPU sampling configuration")
        row, lengths, xy = compute(folder, angle)
        if reference_xy is not None:
            np.testing.assert_array_equal(reference_xy, xy)
        reference_xy = xy
        records.append(row)
        spans.extend(lengths)
        print(name, row, flush=True)
    write_table(out / "S3_angle_pixel_counts.csv", records)
    write_table(out / "S3_lookup_entry_spans.csv", spans)


if __name__ == "__main__":
    main()
