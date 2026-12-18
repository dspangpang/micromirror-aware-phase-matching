"""Reproduce Figure 2 from linear Blender renders or replay a capture directory."""

import argparse
import os
import shutil
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blender", default=os.environ.get("BLENDER_BIN", "blender"))
    parser.add_argument(
        "--case",
        help="Render one optical setting, e.g. baseline (includes the camera-blur series)",
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="Parallel CPU jobs for analysis"
    )
    parser.add_argument(
        "--reduce-only",
        action="store_true",
        help="Reanalyse captures under OUTPUT/captures",
    )
    parser.add_argument(
        "--captures",
        type=Path,
        help="Read-only replay of existing floating-point captures in another directory",
    )
    parser.add_argument(
        "--pairs-only", action="store_true", help="Omit the model-only samples and plot"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Do not use Python -O: numerical verification requires assertions")
    if args.workers < 1:
        parser.error("Use at least one worker")
    if args.captures and args.reduce_only:
        parser.error("Specify --captures or --reduce-only")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    from generate import ARMS, HERE, generate, read
    from render_plane import render

    sys.path.insert(0, str(HERE.parents[1] / "code"))
    from model_geometry import conditions

    sweep = read(HERE / "sweep.json")
    cases = conditions(sweep)
    optical = [
        c
        for c in cases
        if c["id"] == c["raw_source"] and (args.case is None or c["id"] == args.case)
    ]
    if not optical:
        parser.error("Unknown optical setting")
    out = args.output.resolve()
    raw = args.captures.resolve() if args.captures else out / "captures"
    if args.reduce_only or args.captures:
        if not raw.is_dir():
            parser.error(f"Capture folder not found: {raw}")
    else:
        blender = shutil.which(args.blender)
        if not blender:
            parser.error("Provide Blender 4.5.3 with --blender or BLENDER_BIN")
        blender = str(Path(blender).resolve())
    out.mkdir(parents=True, exist_ok=args.reduce_only)
    if not args.reduce_only and not args.captures:
        for case in optical:
            folder = raw / case["id"]
            print("Preparing", case["id"], flush=True)
            generate(case, sweep, folder)
            for arm in ARMS:
                print("Rendering", case["id"], arm, flush=True)
                render(blender, folder / arm)
    from reduce import summarize

    summarize(out, raw, args.case, args.workers, args.pairs_only)


if __name__ == "__main__":
    main()
