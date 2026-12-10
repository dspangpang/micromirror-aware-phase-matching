"""Reduce the fresh Blender linear camera images to the Figure 2 source tables."""
import csv
import json
from collections import defaultdict
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from generate import HERE, read


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def native(points, mapping):
    v = np.c_[points, np.ones(len(points))] @ np.asarray(mapping["carrier_to_native_homography"]).T
    return v[:, :2] / v[:, 2:]

def reduce_case(output, name, cases, cfg):
    import optical_model as op
    from patterns import linear_phase_model
    from io_utils import load_calibration
    from simulation import read_exr
    from model_geometry import points_for
    from capture_checks import verified_capture

    folder = HERE / "protocol" / name
    captures = output / "captures" / name
    renders = {}
    for arm in ("nominal", "centre"):
        renders[arm] = verified_capture(captures / arm, read(folder / arm / "record.json"))
    geometry = renders["nominal"] / "calibration.json"
    geom = read(geometry)
    if geom != read(renders["centre"] / "calibration.json") or geom != read(folder / "calibration.json"):
        raise ValueError(f"Optical geometry changed: {name}")
    mapping = read(folder/"projector_mapping.json")
    cal = load_calibration(geometry, projector_mapping=folder/"projector_mapping.json")
    xy, _, jac = points_for(cfg["scene"], geom)
    seq = read(folder/"nominal/inputs/sequence.json")
    grad, offset = linear_phase_model(seq)
    branch = native(op.projector_coordinates(xy, geom), mapping) @ grad.T + offset
    crop = np.asarray(read(folder/"nominal/inputs/roi.json")["crop"])
    modes = [(8,"8bit"), (10,"10bit"), (12,"12bit"), (None,"float")]

    def camera(arm, index):
        return read_exr(renders[arm] / f"proj_{index:05d}/camera_000_float.exr").astype(float)
    ids = [g["start"]+j for g in seq["groups"] for j in range(4)]
    indices = read(folder/"indices.json")["frames"]
    cameras = np.stack([camera("nominal",i) for i in ids] +
                       [camera(v["arm"],v["index"]) for v in indices])
    def texture(arm, i):
        filename = read(folder/arm/"record.json")["frames"][i]["texture"]
        with Image.open(captures / arm / "textures" / filename) as im:
            return np.array(im)
    tex = np.stack([texture("nominal",i) for i in ids] + [texture(v["arm"],v["index"]) for v in indices])
    support, inverse = op.sensor_points(xy,max(c["parameters"]["sigma_c"] for c in cases))
    pp = op.projector_coordinates(support,geom)
    sigma_p = cases[0]["parameters"]["sigma_p"]
    if sigma_p:
        response = op.gaussian_aperture(tex, pp, sigma_p, jac)
    else:
        y,x = np.indices((seq["height"],seq["width"]))
        u = x-y//2-mapping["layout"]["u_min"]
        v = x+(y+1)//2-mapping["layout"]["v_min"]
        width = (np.array(mapping["carrier_to_native_homography"])[:2,:2]@jac)[0,0]
        response = op.exact_zero_aperture(tex[:,v,u],native(pp,mapping),width)
    sx,sy = (support-crop[:2]).T
    response *= camera("nominal",seq["white_index"])[sy,sx]
    x,y = (xy-crop[:2]).T
    data = []
    def z(phase):
        uv = op.decode_fpp(phase, grad, offset)
        tri = op.triangulate(xy,cal.projector_pixels(uv,"diamond_dmd"),**cal.kwargs())
        if not tri.valid.all(): raise ValueError("Invalid triangulation in the registered sample")
        return tri.xyz[:,2]*1000
    for case in cases:
        s = case["parameters"]["sigma_c"]
        measured = np.stack([(gaussian_filter(im,s,mode="reflect",truncate=4.) if s else im)[y,x] for im in cameras])
        signals = op.convolved_samples(response,inverse,s)/255.
        for bits,mode in modes:
            def demod(vals):
                if bits is not None: vals = np.rint(np.clip(vals,0.,1.)*(2**bits-1))
                return [op.phase_on_branch(a.reshape(2,4,-1),branch) for a in np.split(vals,2)]
            mi, mc = demod(signals)
            bi, bc = demod(measured)
            model = op.one_setting(cal,xy,grad,offset,mc,mi,linearize=True)
            observed = z(bi)-z(bc)
            data.extend(dict(condition=case["id"],mode=mode,sample=i,camera_x=cx,camera_y=cy,eq1_bias_mm=m,blender_bias_mm=b)
                        for i, ((cx,cy),m,b) in enumerate(zip(xy, model, observed)))
    return data

def summarize(output, cases, names, sweep):
    sets = {case["id"]: case["parameters"] for case in cases}
    points, summary = [], []
    for name in names:
        subset = [c for c in cases if c["raw_source"] == name]
        rows = reduce_case(output, name, subset, sweep)
        points.extend(rows)
        groups = defaultdict(list)
        for r in rows:
            groups[r["condition"], r["mode"]].append((r["eq1_bias_mm"], r["blender_bias_mm"]))
        for (condition, camera), samples in groups.items():
            values = np.asarray(samples, dtype=float) * 1000
            if values.shape != (256, 2) or not np.isfinite(values).all():
                raise ValueError(f"Incomplete depth sample at {condition}, {camera}")
            model, measured = np.sqrt(np.mean(values**2, axis=0))
            summary.append(dict(condition=condition, **sets[condition], projector_bits=8, camera=camera,
                                n_samples=len(samples), eq1_rms_um=model, blender_rms_um=measured,
                                absolute_gap_between_rms_um=abs(model - measured),
                                rms_pointwise_model_minus_blender_um=np.sqrt(np.mean(np.diff(values, axis=1)**2))))
        print(f"{name}: reduced", flush=True)
    write(output / "points.csv", points)
    write(output / "rms.csv", summary)
    with (HERE.parents[1] / "source-data/Fig2_paired_camera_rms.csv").open(newline="") as stream:
        reference = {(r["condition"], r["camera"]): r for r in csv.DictReader(stream)}
    actual = {(r["condition"], r["camera"]): r for r in summary}
    required = {(case["id"], mode) for case in cases if case["raw_source"] in names
                for mode in ("8bit", "10bit", "12bit", "float")}
    if set(actual) != required or not required <= reference.keys():
        raise ValueError("Missing RMS comparison")
    if len(names) == 24 and actual.keys() != reference.keys():
        raise ValueError("The complete run must cover the published 112 comparisons")
    report = {"optical_settings": len(names), "comparisons": len(summary), "point_records": len(points)}
    # References are read only after independent reconstruction and reduction.
    with (HERE.parents[1] / "source-data/Fig2_paired_camera_points.csv").open(newline="") as file:
        baseline_points = {(r["condition"], r["mode"], int(r["sample"])): r for r in csv.DictReader(file)}
    for key in ("eq1_bias_mm", "blender_bias_mm"):
        differences = []
        for r in points:
            published = baseline_points[r["condition"], r["mode"], r["sample"]]
            if (r["camera_x"], r["camera_y"]) != (int(published["camera_x"]), int(published["camera_y"])):
                raise ValueError("Registered camera pixel differs from the paper")
            differences.append(abs(r[key] - float(published[key])))
        report["max_point_difference_from_paper_" + key] = max(differences)
    for key in ("eq1_rms_um", "blender_rms_um"):
        deltas = [abs(row[key] - float(reference[pair][key])) for pair, row in actual.items()]
        report["max_difference_from_paper_" + key] = max(deltas)
    gaps = [row["absolute_gap_between_rms_um"] for row in summary]
    report.update(mean_model_blender_gap_um=float(np.mean(gaps)), max_model_blender_gap_um=max(gaps))
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
