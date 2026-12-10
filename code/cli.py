"""Independent pattern generation, composable coordinate recovery and triangulation."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import io_utils
from patterns import generate, generate_matched
from decode import decode_sequence, PhaseReference, normalise_recipe, recover_coordinates
from triangulation import triangulate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generation = commands.add_parser("generate", help="Generate complementary-Gray digital patterns")
    generation.add_argument("--config", required=True, type=Path)
    generation.add_argument("--paired", action="store_true", help="Matched nominal/actual assignment at the same native direction/period/origin")
    generation.add_argument("--output", required=True, type=Path)
    decoding = commands.add_parser("decode", help="Camera frames -> phases and projector UV")
    decoding.add_argument("--manifest", required=True, type=Path)
    decoding.add_argument("--images", required=True, type=Path)
    decoding.add_argument("--files", type=Path, help="JSON capture filenames in projection order")
    decoding.add_argument("--method", choices=["fpp", "proposed", "four_neighbour", "lut", "nearest"])
    decoding.add_argument("--recipe", type=Path, help="JSON decoder recipe; explicit flags override its fields")
    decoding.add_argument("--neighbourhood", choices=["diamond", "logical"])
    decoding.add_argument("--positions", choices=["actual", "nominal"])
    decoding.add_argument("--search", choices=["production", "expanded", "fixed"])
    decoding.add_argument("--radius", type=int)
    decoding.add_argument("--seed", choices=["reference_mean", "fpp"])
    decoding.add_argument("--interpolation", choices=["edge_contours", "joint_triangles_lr"])
    decoding.add_argument("--rule", choices=["midpoint", "mean"])
    decoding.add_argument("--clamp", action="store_true", default=None)
    decoding.add_argument("--transform", choices=["none", "nominal_to_actual"])
    decoding.add_argument("--reference-images", type=Path, help="Digital projected BMPs; default manifest directory")
    decoding.add_argument("--min-modulation", type=float, default=0.)
    decoding.add_argument("--min-gray-margin", type=float, default=0.)
    decoding.add_argument("--pixel-origin", type=float, nargs=2, default=[0., 0.], metavar=("X", "Y"))
    decoding.add_argument("--output", required=True, type=Path)
    geometry = commands.add_parser("triangulate", help="Camera/projector correspondences + calibration -> XYZ")
    geometry.add_argument("--coordinates", required=True, type=Path)
    geometry.add_argument("--calibration", required=True, type=Path)
    geometry.add_argument("--length-unit", choices=["meter", "millimeter"])
    geometry.add_argument("--camera")
    geometry.add_argument("--projector")
    geometry.add_argument("--projector-mapping", type=Path, help="Public Diamond inputs/dmd_mapping.json: native UV to calibrated Blender raster")
    geometry.add_argument("--output", required=True, type=Path)
    comparison = commands.add_parser("compare", help="Run configured combinations on shared saved inputs")
    comparison.add_argument("--config", required=True, type=Path)
    comparison.add_argument("--output", required=True, type=Path)
    evaluation = commands.add_parser("evaluate", help="Python plane/sphere/step evaluation on explicit fixed ROIs")
    evaluation.add_argument("--config", required=True, type=Path)
    evaluation.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "evaluate":
        from evaluate import run
        result = run(args.config, args.output)
        print(json.dumps(dict(output=str(args.output), status=result["status"])))
        if result["status"] != "COMPLETE":
            raise SystemExit(1)
        return
    if args.command == "compare":
        from compare import run_comparison
        result = run_comparison(args.config, args.output)
        print(json.dumps(dict(output=str(args.output), cases=len(result["cases"]), common=result["all_common"])))
        return
    if args.output.exists():
        parser.error("Output already exists; choose a new output path")
    if args.command == "generate":
        config = json.loads(args.config.read_text())
        if args.paired:
            for name, sequence in generate_matched(**config).items():
                print(io_utils.save_sequence(sequence, args.output/name))
        else:
            print(io_utils.save_sequence(generate(**config), args.output))
    elif args.command == "decode":
        if args.method is None and args.recipe is None:
            parser.error("Specify --method or --recipe")
        supplied = json.loads(args.recipe.read_text()) if args.recipe else {}
        for key in ("method", "neighbourhood", "positions", "search", "radius", "seed", "interpolation", "rule", "clamp", "transform"):
            value = getattr(args, key)
            if value is not None:
                supplied[key] = value
        try:
            recipe = normalise_recipe(supplied)
        except ValueError as error:
            parser.error(str(error))
        manifest = io_utils.read_manifest(args.manifest)
        filenames = json.loads(args.files.read_text()) if args.files else None
        frames = io_utils.load_frames(args.images, manifest, filenames=filenames)
        decoded = decode_sequence(frames, manifest, min_modulation=args.min_modulation, min_gray_margin=args.min_gray_margin)
        if len(decoded) != 2:
            parser.error("The coordinate CLI requires two phase groups; scalar-phase API supports one")
        phase = np.stack([result.absolute for result in decoded], axis=-1)
        valid = np.logical_and.reduce([result.valid for result in decoded])
        reference = None
        if recipe["method"] != "fpp":
            digital = io_utils.load_frames(args.reference_images or args.manifest.parent, manifest, verify_hashes=True)
            reference = PhaseReference.from_frames(digital, manifest)
        result = recover_coordinates(phase, manifest, recipe=recipe, reference=reference, mask=valid)
        y, x = np.indices(frames.shape[1:])
        camera_xy = np.stack((x+args.pixel_origin[0], y+args.pixel_origin[1]), axis=-1)
        io_utils.save_arrays(args.output, camera_xy=camera_xy, projector_uv=result.uv, phases=phase, valid=result.valid,
            solution_count=result.solution_count, modulation=np.stack([r.modulation for r in decoded], axis=-1),
            gray_margin=np.stack([r.gray_margin for r in decoded], axis=-1), method=np.asarray(recipe["method"]),
            recipe_json=np.asarray(json.dumps(recipe, sort_keys=True)), coordinate_domain=np.asarray(manifest["coordinate_domain"]),
            source_manifest=np.asarray(json.dumps(manifest, sort_keys=True)),
            source_manifest_sha256=np.asarray(hashlib.sha256(args.manifest.read_bytes()).hexdigest()))
        print(json.dumps(dict(output=str(args.output), valid=int(result.valid.sum()), total=result.valid.size)))
    else:
        calibration = io_utils.load_calibration(args.calibration, length_unit=args.length_unit, camera=args.camera,
            projector=args.projector, projector_mapping=args.projector_mapping)
        with np.load(args.coordinates, allow_pickle=False) as data:
            domain = str(data["coordinate_domain"].item()) if "coordinate_domain" in data else None
            pixels = calibration.projector_pixels(data["projector_uv"], domain)
            result = triangulate(data["camera_xy"], pixels, **calibration.kwargs(), mask=data["valid"])
            camera_xy, projector_uv = data["camera_xy"], data["projector_uv"]
        io_utils.save_arrays(args.output, xyz=result.xyz, valid=result.valid, equation_residual=result.equation_residual,
            camera_xy=camera_xy, projector_uv=projector_uv,
            length_unit=np.asarray(calibration.length_unit), coordinate_frame=np.asarray("camera"),
            calibration_sha256=np.asarray(hashlib.sha256(args.calibration.read_bytes()).hexdigest()),
            projector_mapping_sha256=np.asarray(hashlib.sha256(args.projector_mapping.read_bytes()).hexdigest() if args.projector_mapping else ""),
            coordinates_sha256=np.asarray(hashlib.sha256(args.coordinates.read_bytes()).hexdigest()))
        print(json.dumps(dict(output=str(args.output), valid=int(result.valid.sum()), length_unit=calibration.length_unit)))


if __name__ == "__main__":
    main()
