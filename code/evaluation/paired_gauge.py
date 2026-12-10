"""FoSSL MAD screening followed by geometry evaluation on common retained pixels."""
from dataclasses import asdict, replace
import numpy as np
from .gauge import GaugeOptions, GaugeConvergenceError, robust_association
from .gwcam_geometry import evaluate_gauge_geometry


def evaluate_paired_gauge(points_mm, pixel_indices, kind, *, roi_count=None, options=GaugeOptions()):
    """Inputs are aligned, finite XYZ on the same original camera-pixel population.

    Screen each method once with the unchanged FoSSL rule. Intersect the masks,
    then freely refit all methods on that fixed intersection without rescreening.
    All-point metrics remain separately available. No coordinates are changed.
    """
    ids = np.asarray(pixel_indices)
    points = {name: np.asarray(value, dtype=float) for name, value in points_mm.items()}
    if len(points) < 2 or ids.ndim != 1 or ids.dtype.kind not in 'iu' or np.any(ids < 0) or len(np.unique(ids)) != len(ids):
        raise ValueError('At least two methods and unique nonnegative camera pixel IDs are required')
    if any(p.shape != (len(ids), 3) or not np.isfinite(p).all() for p in points.values()):
        raise ValueError('Methods must contain finite XYZ aligned to the same camera pixels')
    count = len(ids); roi_count = count if roi_count is None else roi_count
    if not isinstance(roi_count, (int, np.integer)) or isinstance(roi_count, bool) or roi_count < count:
        raise ValueError('ROI count must include all original common points')
    selected, screening = {}, {}
    for method, p in points.items():
        try:
            _, selected[method], screening[method] = robust_association(p, kind, options)
        except GaugeConvergenceError as error:
            # Same convergence criterion and screening rule; only extend the iteration budget.
            retry = replace(options, irls_max_iterations=max(400, options.irls_max_iterations))
            if retry == options:
                raise
            _, selected[method], screening[method] = robust_association(p, kind, retry)
            screening[method]['initial_nonconvergence'] = error.diagnostics
    common = np.logical_and.reduce(list(selected.values()))
    if common.sum() < (4 if kind == 'sphere' else 3):
        raise ValueError('Insufficient common MAD-retained support')
    results = {}; arrays = {'pixel_indices': ids.copy(), 'retained': common}
    for method, p in points.items():
        all_metrics, all_arrays = evaluate_gauge_geometry(p, kind, roi_count=roi_count, population='All')
        kept_metrics, kept_arrays = evaluate_gauge_geometry(p[common], kind, roi_count=roi_count, population='All')
        kept_metrics.update(metric_population='common MAD-retained pixels',
            native_count=count, missing_count=int(roi_count-count), rejected_count=int((~common).sum()),
            native_coverage_pct=100*count/roi_count, retained_fraction_of_native_pct=100*common.sum()/count,
            all_point_metrics=all_metrics, screening=screening[method],
            independent_retained_count=int(selected[method].sum()),
            independent_rejected_count=int((~selected[method]).sum()),
            comparison_population='intersection of independently MAD-retained common-valid camera pixels',
            selection_passes=1, selection_frozen_before_final_ls=True, coordinates_changed=False)
        results[method] = kept_metrics
        arrays[method+'_independent_retained'] = selected[method]
        arrays[method+'_all_residual_mm'] = all_arrays['final_ls_residual_mm']
        r = np.full(count, np.nan); r[common] = kept_arrays['final_ls_residual_mm']
        arrays[method+'_final_residual_mm'] = r
    return dict(kind=kind, original_count=count, retained_count=int(common.sum()),
        retained_pct=100*common.sum()/count, options=asdict(options), methods=results), arrays
