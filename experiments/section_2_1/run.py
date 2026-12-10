"""Generate the paper's digital patterns, render the plane, and reduce Figure 2."""
import argparse
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "code"))
from generate import generate, read
from model_geometry import conditions
from render_plane import render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--blender", default=os.environ.get("BLENDER_BIN", "blender"))
    parser.add_argument("--case", help="One optical setting, e.g. baseline; default: all 24")
    parser.add_argument("--reduce-only", action="store_true",
                        help="Recompute the numerical tables from completed renders already under --output")
    args = parser.parse_args()
    blender = shutil.which(args.blender)
    if not args.reduce_only and not blender:
        parser.error("Provide the Blender 4.5.3 executable with --blender or BLENDER_BIN")
    sweep = read(HERE / "sweep.json")
    cases = conditions(sweep)
    optical = [c for c in cases if c["id"] == c["raw_source"] and
               (args.case is None or c["id"] == args.case)]
    if not optical:
        parser.error("Unknown optical setting")
    output = args.output.resolve()
    if args.reduce_only:
        from reduce import summarize
        summarize(output, cases, [case["id"] for case in optical], sweep)
        return
    output.mkdir(parents=True, exist_ok=False)
    for case in optical:
        name = case["id"]
        print(f"{name}: generating projector textures", flush=True)
        folder = output / "captures" / name
        generate(case, sweep, folder)
        for arm in ("nominal", "centre"):
            print(f"{name}: rendering {arm}", flush=True)
            render(name, arm, blender, folder / arm)
    from reduce import summarize
    summarize(output, cases, [case["id"] for case in optical], sweep)


if __name__ == "__main__":
    main()
