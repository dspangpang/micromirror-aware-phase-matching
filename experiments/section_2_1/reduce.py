"""Compare paired bias maps, run independent numerical checks and export Figure 2."""

import csv
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def native(points, mapping):
    v = (
        np.c_[points, np.ones(len(points))]
        @ np.asarray(mapping["carrier_to_native_homography"]).T
    )
    return v[:, :2] / v[:, 2:]


def summarize(out, raw, selection, workers, pairs_only):
    # Each CLI invocation owns its output tree. Workers inherit paths, not cwd.
    os.environ.update(FIG2_OUTPUT=str(out), FIG2_CAPTURES=str(raw))
    import area_cameras as cameras
    import dense as d
    import matched as m
    import reference
    import spot_check
    from generate import HERE

    for name in ("obs", "pred", "roi"):
        (out / "qa" / name).mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for case in d.anchors:
        if selection is None or case["raw_source"] == selection:
            groups[case["raw_source"]].append(case)
    expected = 4 * sum(map(len, groups.values()))
    reg, extra = m.jobs(m.COUNTS)
    reg = [job for job in reg if job[2]["raw_source"] in groups]
    if selection:
        # The six sweeps share one baseline. A single-case run needs it only once.
        unique = {}
        for job in reg:
            unique.setdefault(job[2]["id"], job)
        reg = list(unique.values())
    full = not selection and not pairs_only
    with ProcessPoolExecutor(max_workers=workers) as pool:
        batches = pool.map(
            cameras.measure, [(k, v, "float") for k, v in groups.items()]
        )
        observations = [row for batch in batches for row in batch]
        print(f"Reconstructed {len(observations)} image pairs", flush=True)
        controls = [row for batch in pool.map(m.evaluate, reg) for row in batch]
        ref = [
            row for batch in pool.map(reference.check, groups.items()) for row in batch
        ]
        write(out / "reference.csv", ref)
        spot = []
        allrows = controls.copy()
        if full:
            spot = list(pool.map(spot_check.verify, spot_check.PAIRS))
            assert max(r["max_normalized_intensity_delta"] for r in spot) < 1e-9
            assert not any(r["quantizer_differences"] for r in spot)
            write(out / "numerical_checks.csv", spot)
            for i, rows in enumerate(pool.map(m.evaluate, extra), 1):
                allrows.extend(rows)
                if i % 200 == 0:
                    print("Dense sweep", i, "/", len(extra), flush=True)

    def key(r):
        return r["condition"], r["camera"]

    obs = {key(r): r for r in observations}
    new = {key(r): r for r in controls}
    assert len(obs) == len(new) == len(ref) == expected
    assert new.keys() == obs.keys() == {key(r) for r in ref}
    assert all(abs(r["area_um"] - new[key(r)]["area_um"]) < 1e-9 for r in controls)
    assert max(r["check_abs_max_um"] for r in observations) < 1e-6
    replay = max(
        abs(r["blender_um"] - obs[k]["area_blender_um"]) for k, r in new.items()
    )
    ref_err = {
        s: max(r[s] for r in ref)
        for s in ("max_model_delta_um", "max_blender_delta_um")
    }
    assert replay < 1e-8 and max(ref_err.values()) < 1e-6
    if "baseline" in groups:
        with np.load(out / "qa/roi/baseline.npz") as roi:
            shape = roi["weight"].shape
            np.savez_compressed(
                out / "baseline_float.npz",
                **dict(roi),
                model_um=np.load(out / "qa/pred/baseline_float.npy").reshape(shape),
                blender_um=np.load(out / "qa/obs/baseline_float.npy").reshape(shape),
            )
    params = {r["id"]: r["parameters"] for r in d.anchors}
    pairs = []
    for (cond, cam), r in new.items():
        pairs.append(
            dict(
                condition=cond,
                projector="float",
                camera=cam,
                **params[cond],
                pixels=r["pixels"],
                model_rms_um=r["area_um"],
                blender_rms_um=r["blender_um"],
                absolute_gap_between_rms_um=r["gap_um"],
                pixel_residual_rms_um=r["pixel_residual_rms_um"],
            )
        )
    write(out / ("paired_112.csv" if not selection else "paired_subset.csv"), pairs)
    with (HERE.parents[1] / "source-data/figure2/paired_112.csv").open() as stream:
        targets = {key(r): r for r in csv.DictReader(stream)}
    metrics = ("blender_rms_um", "model_rms_um", "pixel_residual_rms_um")
    deltas = {
        field: max(abs(r[field] - float(targets[key(r)][field])) for r in pairs)
        for field in metrics
    }
    (out / "comparison.json").write_text(
        json.dumps(
            {"pairs": len(pairs), "max_absolute_difference_um": deltas}, indent=2
        )
        + "\n"
    )
    tables = {}
    for mode in ["8bit", "10bit", "12bit", "float", "all"]:
        group = [r for k, r in new.items() if k[1] == mode or mode == "all"]
        g = np.array([r["gap_um"] for r in group])
        b = np.array([r["pixel_residual_rms_um"] for r in group])
        tables[mode] = dict(
            pairs=len(g),
            mean_abs_gap_um=g.mean(),
            max_abs_gap_um=g.max(),
            max_at=group[np.argmax(g)]["condition"],
            mean_pixel_residual_rms_um=b.mean(),
            max_pixel_residual_rms_um=b.max(),
        )
    summary = dict(
        full_area=tables,
        independent_checks=sum(r["n"] for r in ref),
        **ref_err,
        spp=2048,
        reduced_rms_recheck_um=replay,
        spot_tests=len(spot),
    )
    if full:
        assert len(allrows) == 4 * (len(reg) + len(extra))
        summary["max_normalized_intensity_delta"] = max(
            r["max_normalized_intensity_delta"] for r in spot
        )
        summary["distinct_model_settings"] = len(extra) + 28
        summary["scan"] = {}
        for col in d.fields:
            subset = [r for r in allrows if r["parameter"] == col]
            values = np.array([r["area_um"] for r in subset])
            assert np.isfinite(values).all() and min(values) > 0
            grid = {x for i, x, h in reg + extra if d.fields[i] == col}
            assert all(
                {r["x"] for r in subset if r["camera"] == n} == grid for _, n in d.modes
            )
            summary["scan"][col] = dict(
                n_per_camera=len(subset) // 4, min_um=values.min(), max_um=values.max()
            )
        allrows.sort(
            key=lambda r: (d.fields.index(r["parameter"]), r["x"], r["camera"])
        )
        write(out / "curves.csv", allrows)
    (out / "verification.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Full-area comparison", tables["all"], flush=True)
    if full:
        from plot import plot

        plot(out, out)
