"""Analytic model for the separate floating-point baseline."""
import json
import numpy as np

def require(condition, message):
    if not condition:
        raise ValueError(message)


def maxabs(values):
    return float(np.max(np.abs(values)))


def predict(row, config, folder):
    from model_geometry import points_for, spectral, zero_blur_response
    from io_utils import load_calibration, matrix
    from model_geometry import pattern_config
    from triangulation import triangulate

    scene = config["scene"]
    params = row["parameters"]
    directory = folder
    cal_path = directory / "calibration.json"
    map_path = directory / "projector_mapping.json"
    record = json.loads(cal_path.read_text())
    mapping = json.loads(map_path.read_text())
    cal = load_calibration(cal_path, projector_mapping=map_path)
    plane = config["targets"]["Plane"]
    require(cal.length_unit == "meter" and plane["rotation_deg"] == [-90, 0, 0]
            and np.isclose(plane["center_world_m"][2], 0)
            and all(np.allclose(matrix(record["devices"][name]["world_to_device"])[2],
                                [0, 0, 1, .25]) for name in ("camera_000", "Projector")),
            "Expected the frontoparallel plane at 250 mm in the parallel rig")
    pixels, carrier, camera_to_carrier = points_for(scene, record)
    require(pixels.shape == (256, 2), "Expected the 256 preselected plane locations")
    homography = np.asarray(mapping["carrier_to_native_homography"])
    homogeneous = np.c_[carrier, np.ones(len(carrier))] @ homography.T
    native = homogeneous[:, :2] / homogeneous[:, 2:]
    pitch = scene["projector"]["pixel_pitch_um"] / np.sqrt(2)
    width = params["fp_mm"] / params["fc_mm"] * scene["camera"]["pixel_pitch_um"] / pitch
    require(np.allclose(homography[:2, :2] @ camera_to_carrier,
                        np.eye(2) * width, rtol=0, atol=1e-12),
            "Expected a square pixel footprint in native units")
    sigma = np.hypot(np.sqrt(2) * params["sigma_p"], width * params["sigma_c"])
    spectral_change = 0.
    partition_error = 0.
    gradients, centre_residuals, nominal_residuals, mismatches = [], [], [], []
    for group in pattern_config(config, params)["groups"]:
        angle = np.deg2rad(group["angle_deg"])
        gradient = (2 * np.pi / group["period_px"]) * np.array([np.cos(angle), np.sin(angle)])
        gradients.append(gradient)
        responses = []
        for frequency in (gradient, gradient + [0., np.pi]):
            if sigma > 0:
                response = spectral(frequency, native, sigma, width, 0., 18)
                low_order = spectral(frequency, native, sigma, width, 0., 12)
                spectral_change = max(spectral_change, maxabs(response - low_order))
            else:
                response, error = zero_blur_response(frequency, native, width)
                partition_error = max(partition_error, error)
            responses.append(response)
        centre, alternating = responses
        shift = gradient[0] / 2
        nominal = np.cos(shift) * centre + 1j * np.sin(shift) * alternating
        require(min(np.min(abs(centre)), np.min(abs(nominal))) >= 1e-8,
                "Vanishing modulation in a paired prediction")
        ideal_conjugate = np.exp(-1j * (native @ gradient))
        centre_residuals.append(np.angle(centre * ideal_conjugate))
        nominal_residuals.append(np.angle(nominal * ideal_conjugate))
        mismatches.append(np.angle(nominal * np.conj(centre)))

    gradients = np.asarray(gradients)
    require(spectral_change <= 1e-10 and partition_error <= 1e-10,
            "Optical integration failed the convergence or partition check")
    require(np.isclose(np.linalg.cond(gradients), 1.) and
            np.allclose(np.subtract(nominal_residuals, centre_residuals), mismatches,
                        rtol=0, atol=1e-12), "Invalid gradient pair or phase branch")
    centre_uv = native + np.linalg.solve(gradients, centre_residuals).T
    nominal_uv = native + np.linalg.solve(gradients, nominal_residuals).T
    delta_uv = np.linalg.solve(gradients, mismatches).T
    require(maxabs(nominal_uv - centre_uv - delta_uv) <= 1e-12,
            "Coordinate difference does not reproduce the phase difference")

    def depth_mm(uv):
        raster = cal.projector_pixels(uv, "diamond_dmd")
        result = triangulate(pixels, raster, **cal.kwargs())
        require(result.valid.all(), "Degenerate triangulation at a selected pixel")
        return (result.xyz[:, 2] - .25) * 1000

    def linear_prediction(step):
        derivatives = [(depth_mm(centre_uv + step * direction)
                        - depth_mm(centre_uv - step * direction)) / (2 * step)
                       for direction in np.eye(2)]
        return np.sum(np.column_stack(derivatives) * delta_uv, axis=1)

    first_order = linear_prediction(.001)
    step_change = maxabs(first_order - linear_prediction(.01))
    require(step_change <= 1e-8, "First-order prediction depends on differentiation step")
    exact = depth_mm(nominal_uv) - depth_mm(centre_uv)
    return (pixels, first_order, exact, (cal_path, map_path),
            dict(spectral_change=spectral_change, partition_error=partition_error,
                 step_change_mm=step_change))


