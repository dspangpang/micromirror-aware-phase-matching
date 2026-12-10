"""Run explicit decoder combinations on saved captures and compare like pixels."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import re
import sys
import numpy as np
import io_utils
from patterns import linear_phase_model
from decode import decode_sequence, PhaseReference, normalise_recipe, recover_coordinates
from triangulation import triangulate
from evaluation.statistics import metric_statistics as _stats


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


def _path(base, value):
    path = Path(value)
    return path if path.is_absolute() else base/path


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _errors(data, truth, mask, length_unit):
    result = {}
    if truth is None:
        return result
    if "projector_uv" in truth:
        result["projector_error"] = _stats(np.linalg.norm(data["projector_uv"]-truth["projector_uv"], axis=-1), mask, "native_pixel")
    if "xyz" in truth and "xyz" in data:
        result["point_error"] = _stats(np.linalg.norm(data["xyz"]-truth["xyz"], axis=-1), mask, length_unit)
        result["depth_error"] = _stats(data["xyz"][..., 2]-truth["xyz"][..., 2], mask, length_unit, signed=True)
    return result


def _load_truth(value, base, camera_xy, calibration):
    if value is None:
        return None, np.ones(camera_xy.shape[:-1], bool), None
    settings = dict(path=value) if isinstance(value, str) else dict(value)
    if set(settings)-{"path", "length_unit"}:
        raise ValueError("Truth settings accept path and optional length_unit")
    path = _path(base, settings["path"])
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    if "camera_xy" not in data or data["camera_xy"].shape != camera_xy.shape or not np.array_equal(data["camera_xy"], camera_xy):
        raise ValueError("Truth must identify exactly the evaluated camera pixels")
    if not {"projector_uv", "xyz"}.intersection(data):
        raise ValueError("Truth requires projector_uv and/or xyz")
    if "coordinate_domain" not in data or str(data["coordinate_domain"].item()) != "diamond_dmd":
        raise ValueError("Truth must declare coordinate_domain=diamond_dmd")
    for name, channels in (("projector_uv", 2), ("xyz", 3)):
        if name in data and data[name].shape != camera_xy.shape[:-1]+(channels,):
            raise ValueError(f"Truth {name} has the wrong shape")
    if "xyz" in data:
        if calibration is None:
            raise ValueError("XYZ truth requires a common calibration")
        if "coordinate_frame" not in data or str(data["coordinate_frame"].item()) != "camera":
            raise ValueError("XYZ truth must use the camera coordinate frame")
        unit = str(data["length_unit"].item()) if "length_unit" in data else settings.get("length_unit")
        if "length_unit" in settings and unit != settings["length_unit"]:
            raise ValueError("Explicit truth length unit disagrees with its metadata")
        if unit != calibration.length_unit:
            raise ValueError("Truth and calibration length units must match")
    mask = np.asarray(data.get("valid", np.ones(camera_xy.shape[:-1], bool)), bool)
    if mask.shape != camera_xy.shape[:-1]:
        raise ValueError("Truth mask must match the camera pixels")
    # A single finite truth population is shared by every method and metric.
    for name in ("projector_uv", "xyz"):
        if name in data:
            mask &= np.isfinite(data[name]).all(axis=-1)
    return data, mask, dict(path=str(path.resolve()), sha256=_sha(path))


def run_comparison(config_path, output):
    """Configuration-driven comparison; data collection remains a separate step.

    Paths are relative to the configuration. Inputs are decoded once per
    dataset, then every recipe receives identical phases, masks and camera XY.
    Without truth, outputs report agreement/coverage rather than accuracy.
    """
    config_path, output = Path(config_path).resolve(), Path(output).resolve()
    config = json.loads(config_path.read_text())
    allowed = {"schema", "datasets", "cases", "pairs", "quality", "pixel_origin", "calibration", "truth"}
    if set(config)-allowed or config.get("schema") != "diamond-dmd.comparison.v1":
        raise ValueError("Expected diamond-dmd.comparison.v1 with documented settings")
    if not isinstance(config.get("datasets"), dict) or not config["datasets"] or not config.get("cases"):
        raise ValueError("At least one dataset and case required")
    cases, names = [], []
    for case in config["cases"]:
        if set(case) != {"name", "dataset", "decoder"}:
            raise ValueError("Each case requires name, dataset and decoder")
        name = case["name"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) or name in names:
            raise ValueError("Case names must be unique simple filenames")
        if case["dataset"] not in config["datasets"]:
            raise ValueError(f"Unknown dataset: {case['dataset']}")
        cases.append(dict(case, decoder=normalise_recipe(case["decoder"])))
        names.append(name)
    pairs = config.get("pairs", list(itertools.combinations(names, 2)))
    if any(not isinstance(pair, (list, tuple)) or len(pair) != 2 or pair[0] == pair[1] or any(name not in names for name in pair) for pair in pairs):
        raise ValueError("Pairs must name two distinct configured cases")
    quality = config.get("quality", {})
    if set(quality)-{"min_modulation", "min_gray_margin"}:
        raise ValueError("Unsupported phase quality setting")
    origin = np.asarray(config.get("pixel_origin", [0., 0.]), float)
    if origin.shape != (2,) or not np.isfinite(origin).all():
        raise ValueError("pixel_origin requires two finite coordinates")
    base = config_path.parent
    calibration, calibration_record = None, None
    if config.get("calibration") is not None:
        settings = config["calibration"]
        settings = dict(path=settings) if isinstance(settings, str) else dict(settings)
        if set(settings)-{"path", "length_unit", "camera", "projector", "projector_mapping"}:
            raise ValueError("Unsupported calibration setting")
        calibration_path = _path(base, settings.pop("path"))
        if settings.get("projector_mapping") is not None:
            settings["projector_mapping"] = _path(base, settings["projector_mapping"])
        calibration = io_utils.load_calibration(calibration_path, **settings)
        calibration_record = dict(path=str(calibration_path.resolve()), sha256=_sha(calibration_path),
                                  length_unit=calibration.length_unit)
        if settings.get("projector_mapping") is not None:
            calibration_record["projector_mapping"] = dict(path=str(settings["projector_mapping"]),
                sha256=_sha(settings["projector_mapping"]))
    if output.exists():
        raise FileExistsError(f"Use a new comparison directory: {output}")
    output.mkdir(parents=True)
    source = Path(__file__).resolve().parent
    receipt = dict(schema="diamond-dmd.comparison-result.v1", status="running", config=config,
                   config_sha256=_sha(config_path), calibration=calibration_record,
                   python=sys.version, numpy=np.__version__,
                   source_sha256={str(p.relative_to(source)): _sha(p) for p in io_utils.source_files()},
                   datasets={}, cases=cases)
    _write_json(output/"run.json", receipt)
    try:
        common_xy, common_model, evaluation_mask, truth, truth_record = None, None, None, None, None
        all_common, case_paths, input_valid_counts = None, {}, {}
        for dataset_name in dict.fromkeys(case["dataset"] for case in cases):
            settings = config["datasets"][dataset_name]
            if set(settings)-{"manifest", "images", "files", "reference_images"}:
                raise ValueError(f"Unsupported dataset settings: {dataset_name}")
            manifest_path = _path(base, settings["manifest"])
            manifest = io_utils.read_manifest(manifest_path)
            if manifest["coordinate_domain"] != "diamond_dmd":
                raise ValueError("Combination comparisons require native Diamond coordinates")
            model = linear_phase_model(manifest)
            if common_model is None:
                common_model = model
            elif any(not np.allclose(a, b, rtol=1e-10, atol=1e-10) for a, b in zip(common_model, model)):
                raise ValueError("Datasets differ in native phase directions, periods or origins; generate matched patterns")
            filenames = json.loads(_path(base, settings["files"]).read_text()) if settings.get("files") else None
            frames = io_utils.load_frames(_path(base, settings["images"]), manifest, filenames=filenames)
            frame_hash = hashlib.sha256(memoryview(frames)).hexdigest()
            decoded = decode_sequence(frames, manifest, **quality)
            if len(decoded) != 2:
                raise ValueError("Two phase groups required")
            phase = np.stack([r.absolute for r in decoded], axis=-1)
            input_valid = np.logical_and.reduce([r.valid for r in decoded])
            y, x = np.indices(frames.shape[1:])
            camera_xy = np.stack((x+origin[0], y+origin[1]), axis=-1)
            del frames, decoded
            if common_xy is None:
                common_xy = camera_xy
                truth, evaluation_mask, truth_record = _load_truth(config.get("truth"), base, common_xy, calibration)
                all_common = evaluation_mask.copy()
            elif not np.array_equal(common_xy, camera_xy):
                raise ValueError("Every dataset must use the same camera pixels and image dimensions")
            dataset_record = dict(manifest=str(manifest_path.resolve()), manifest_sha256=_sha(manifest_path),
                                  ordered_capture_array_sha256=frame_hash, input_valid=int(input_valid.sum()),
                                  image_shape=list(input_valid.shape), phase_model=[part.tolist() for part in model])
            receipt["datasets"][dataset_name] = dataset_record
            reference = None
            for case in (c for c in cases if c["dataset"] == dataset_name):
                recipe = case["decoder"]
                if recipe["method"] != "fpp" and reference is None:
                    directory = _path(base, settings["reference_images"]) if settings.get("reference_images") else manifest_path.parent
                    digital = io_utils.load_frames(directory, manifest, verify_hashes=True)
                    dataset_record["ordered_reference_array_sha256"] = hashlib.sha256(memoryview(digital)).hexdigest()
                    reference = PhaseReference.from_frames(digital, manifest)
                    del digital
                recovered = recover_coordinates(phase, manifest, recipe=recipe, reference=reference, mask=input_valid)
                product = dict(camera_xy=camera_xy, projector_uv=recovered.uv, phases=phase,
                               coordinate_valid=recovered.valid, valid=recovered.valid,
                               solution_count=recovered.solution_count,
                               recipe_json=np.asarray(json.dumps(recipe, sort_keys=True)),
                               coordinate_domain=np.asarray("diamond_dmd"))
                if calibration is not None:
                    pixels = calibration.projector_pixels(recovered.uv, manifest["coordinate_domain"])
                    geometry = triangulate(camera_xy, pixels, **calibration.kwargs(), mask=recovered.valid)
                    product.update(xyz=geometry.xyz, valid=geometry.valid, equation_residual=geometry.equation_residual,
                                   length_unit=np.asarray(calibration.length_unit), coordinate_frame=np.asarray("camera"))
                all_common &= product["valid"]
                path = output/(case["name"]+".npz")
                io_utils.save_arrays(path, **product)
                case_paths[case["name"]] = path
                input_valid_counts[case["name"]] = int(np.count_nonzero(input_valid & evaluation_mask))
                del product, recovered
                if calibration is not None:
                    del geometry
            del reference, phase, input_valid
        length_unit = calibration.length_unit if calibration is not None else None
        population = int(evaluation_mask.sum())
        rows, reports = [], []
        for case in cases:
            with np.load(case_paths[case["name"]], allow_pickle=False) as data:
                own = data["valid"] & evaluation_mask
                counts = data["solution_count"][evaluation_mask]
                report = dict(name=case["name"], dataset=case["dataset"], decoder=case["decoder"],
                    evaluated=population, input_valid=input_valid_counts[case["name"]],
                    coordinate_valid=int(np.count_nonzero(data["coordinate_valid"] & evaluation_mask)),
                    valid=int(own.sum()), coverage=float(own.sum()/population) if population else None,
                    solutions=dict(none=int((counts == 0).sum()), multiple=int((counts > 1).sum()), overlap=int((counts < 0).sum())),
                    own_errors=_errors(data, truth, own, length_unit), common_errors=_errors(data, truth, all_common, length_unit))
                reports.append(report)
                for population_name, mask in (("own", own), ("all_common", all_common)):
                    metrics = _errors(data, truth, mask, length_unit)
                    coverage = float(mask.sum()/population) if population else None
                    if not metrics:
                        rows.append(dict(case=case["name"], population=population_name, metric="coverage", n=int(mask.sum()), unit="fraction",
                                         mae=None, rmse=None, p95=None, bias=None, coverage=coverage))
                    for name, stats in metrics.items():
                        rows.append(dict(case=case["name"], population=population_name, metric=name,
                                         coverage=coverage, **{key: stats.get(key) for key in ("n", "unit", "mae", "rmse", "p95", "bias")}))
        pair_reports = []
        for left, right in pairs:
            with np.load(case_paths[left], allow_pickle=False) as a, np.load(case_paths[right], allow_pickle=False) as b:
                common = evaluation_mask & a["valid"] & b["valid"]
                ae, be = _errors(a, truth, common, length_unit), _errors(b, truth, common, length_unit)
                changes = {}
                for metric in ae.keys() & be.keys():
                    if ae[metric]["n"]:
                        before, after = ae[metric]["mae"], be[metric]["mae"]
                        changes[metric] = dict(unit=ae[metric]["unit"], mae_decrease=before-after,
                                              percent_decrease=100*(before-after)/before if before else None)
                pair_reports.append(dict(left=left, right=right, common=int(common.sum()), left_errors=ae, right_errors=be,
                    change_on_same_pixels=changes,
                    coordinate_disagreement=_stats(np.linalg.norm(a["projector_uv"]-b["projector_uv"], axis=-1), common, "native_pixel")))
        io_utils.save_arrays(output/"evaluation_masks.npz", camera_xy=common_xy, evaluation=evaluation_mask, all_common=all_common)
        summary = dict(schema="diamond-dmd.comparison-summary.v1", truth=truth_record,
                       error_interpretation="truth_error" if truth is not None else "agreement_and_coverage_only",
                       evaluated=population, all_common=int(all_common.sum()), length_unit=length_unit,
                       cases=reports, pairs=pair_reports)
        _write_json(output/"summary.json", summary)
        with (output/"metrics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["case", "population", "metric", "n", "unit", "mae", "rmse", "p95", "bias", "coverage"])
            writer.writeheader(); writer.writerows(rows)
        receipt.update(status="complete", truth=truth_record, products_sha256={p.name: _sha(p) for p in sorted(output.iterdir()) if p.name != "run.json"})
        _write_json(output/"run.json", receipt)
        return summary
    except Exception as error:
        receipt.update(status="failed", error=str(error))
        _write_json(output/"run.json", receipt)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    result = run_comparison(args.config, args.output)
    print(json.dumps(dict(output=str(args.output), cases=len(result["cases"]), common=result["all_common"],
                          interpretation=result["error_interpretation"])))


if __name__ == "__main__":
    main()
