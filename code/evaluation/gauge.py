"""纯 NumPy/SciPy 量具评价：鲁棒关联、MAD 筛选及几何指标。

所有长度输入/输出均为 mm。只用于评价，不向重建或训练反馈标准几何。
最小区域搜索直接优化包络宽度；数值收敛不代表解析全局最优证明。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.spatial import ConvexHull


class GaugeConvergenceError(RuntimeError):
    """筛点依据尚未收敛；保留完整诊断，不发布未经确认的保留点集。"""
    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics


@dataclass(frozen=True)
class GaugeOptions:
    seed: int = 0
    hypotheses: int = 256
    modified_z_limit: float = 3.5
    irls_tukey_constant: float = 4.685
    irls_max_iterations: int = 40

    def __post_init__(self):
        for key, minimum in (("seed", 0), ("hypotheses", 1), ("irls_max_iterations", 1)):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError(f"{key} must be an integer >= {minimum}")
        for key in ("modified_z_limit", "irls_tukey_constant"):
            value = getattr(self, key)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be finite and positive")


def _points(points, kind):
    p = np.asarray(points, dtype=np.float64)
    if kind not in ('plane', 'sphere'):
        raise ValueError('kind must be plane or sphere')
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < (3 if kind == 'plane' else 4):
        raise ValueError('insufficient N x 3 points')
    if not np.isfinite(p).all():
        raise ValueError('input must contain finite native points; report missing points separately')
    if np.linalg.matrix_rank(p-p.mean(0)) < (2 if kind == 'plane' else 3):
        raise ValueError('degenerate point geometry')
    return p


def residuals(points, model, kind):
    if kind == 'plane':
        return (points-model['point']) @ model['normal']
    return np.linalg.norm(points-model['center'], axis=1)-model['radius']


def _plane_ls(p, weights=None):
    w = np.ones(len(p)) if weights is None else weights
    center = np.average(p, axis=0, weights=w)
    q = p-center
    values, vectors = np.linalg.eigh((q*w[:, None]).T @ q / w.sum())
    if values[1] <= np.finfo(float).eps*max(values[2], np.finfo(float).tiny):
        raise ValueError('collinear plane support')
    n = vectors[:, 0]
    if n[np.argmax(abs(n))] < 0:
        n = -n
    return {'point': center, 'normal': n}


def _sphere_seed(p):
    origin = p.mean(0)
    q = p-origin
    a = np.column_stack((2*q, np.ones(len(p))))
    if np.linalg.matrix_rank(a) < 4:
        raise ValueError('coplanar sphere hypothesis')
    c = np.linalg.lstsq(a, np.einsum('ij,ij->i', q, q), rcond=None)[0]
    radius2 = c[3]+c[:3] @ c[:3]
    if radius2 <= 0:
        raise ValueError('invalid sphere hypothesis')
    return {'center': c[:3]+origin, 'radius': float(np.sqrt(radius2))}


def _sphere_ls(p, initial=None, weights=None):
    initial = _sphere_seed(p) if initial is None else initial
    w = np.ones(len(p)) if weights is None else np.sqrt(weights)
    x0 = np.r_[initial['center'], initial['radius']]

    def fun(x):
        return (np.linalg.norm(p-x[:3], axis=1)-x[3])*w

    def jac(x):
        delta = x[:3]-p
        dist = np.linalg.norm(delta, axis=1)
        return np.column_stack((delta/np.maximum(dist[:, None], 1e-30),
                                -np.ones(len(p))))*w[:, None]

    fit = least_squares(fun, x0, jac=jac, method='lm', max_nfev=200,
                        ftol=1e-12, xtol=1e-12, gtol=1e-12)
    if not fit.success or fit.x[3] <= 0:
        raise RuntimeError('free LS sphere did not converge')
    return {'center': fit.x[:3], 'radius': float(fit.x[3])}


def _mad(r):
    median = float(np.median(r))
    mad = float(np.median(abs(r-median)))
    return median, mad


def robust_association(points, kind, options=GaugeOptions()):
    """有限随机 LMedS 假设，以全部点评分，再做自适应 Tukey IRLS。"""
    p = _points(points, kind)
    if options.hypotheses < 1 or options.modified_z_limit <= 0:
        raise ValueError('invalid robust options')
    origin = np.median(p, axis=0)
    scale = float(np.median(np.linalg.norm(p-origin, axis=1)))
    if scale <= 0:
        raise ValueError('zero geometric scale')
    q = (p-origin)/scale
    seed_fit = _plane_ls if kind == 'plane' else _sphere_seed
    rng = np.random.default_rng(options.seed)
    best, best_score = None, np.inf
    accepted = 0
    # 一个全部点的确定性候选，以及固定随机种子的最小点集候选。
    for i in range(options.hypotheses+1):
        sample = q if i == 0 else q[rng.choice(len(q), 3 if kind == 'plane' else 4, replace=False)]
        try:
            candidate = seed_fit(sample)
        except (ValueError, np.linalg.LinAlgError):
            continue
        r = residuals(q, candidate, kind)
        score = float(np.median(r*r))
        accepted += 1
        if score < best_score:
            best, best_score = candidate, score
    if best is None:
        raise RuntimeError('no valid LMedS hypothesis')
    numerical_floor = 128*np.finfo(float).eps
    history = []
    converged = False
    for iteration in range(options.irls_max_iterations):
        r = residuals(q, best, kind)
        median, mad = _mad(r)
        sigma = max(mad/.6745, numerical_floor)
        u = (r-median)/(options.irls_tukey_constant*sigma)
        weights = np.maximum(1-u*u, 0)**2
        weights[abs(u) >= 1] = 0
        if np.count_nonzero(weights) < (3 if kind == 'plane' else 4):
            raise RuntimeError('insufficient robust support')
        new = _plane_ls(q, weights) if kind == 'plane' else _sphere_ls(q, best, weights)
        change = float(np.max(abs(residuals(q, new, kind)-r)))
        history.append({'iteration': iteration+1, 'mad_mm': mad*scale,
                        'maximum_residual_change_mm': change*scale,
                        'positive_weight_count': int(np.count_nonzero(weights)),
                        'zero_weight_count': int(np.count_nonzero(weights == 0))})
        best = new
        if change <= 1e-9:
            converged = True
            break
    if not converged:
        raise GaugeConvergenceError(
            'robust IRLS did not converge; do not silently publish its selection',
            dict(stage='robust_association_before_final_MAD', options=asdict(options),
                 scale_mm=scale, convergence_threshold_mm=1e-9*scale,
                 final_selection_available=False, history=history))
    if kind == 'plane':
        model = {'point': best['point']*scale+origin, 'normal': best['normal']}
    else:
        model = {'center': best['center']*scale+origin, 'radius': best['radius']*scale}
    r = residuals(p, model, kind)
    median, mad = _mad(r)
    # 零 MAD 时只使用浮点数运算精度容差，不引入物理毫米阈值。
    floor_mm = max(scale, float(np.max(abs(p))))*128*np.finfo(float).eps
    limit_mm = options.modified_z_limit*mad/.6745 if mad > floor_mm else floor_mm
    selected = abs(r-median) <= limit_mm
    return model, selected, {
        'protocol': 'full_population_lmeds_tukey_irls_single_mad_selection_v1',
        'options': asdict(options), 'valid_hypotheses': accepted,
        'hypothesis_scoring_points': len(p), 'lmeds_median_squared_mm': best_score*scale**2,
        'converged': converged, 'history': history, 'median_residual_mm': median,
        'mad_mm': mad, 'adaptive_half_width_mm': float(limit_mm),
        'zero_mad_numerical_floor_used': bool(mad <= floor_mm),
        'selection_passes': 1, 'selection_frozen_before_final_ls': True,
    }


def minimum_zone_plane(points, ls_model):
    """在凸包上优化单位法向及两个偏置，最后用全部输入点验证包络。"""
    p = np.asarray(points, float)
    origin = p.mean(0)
    scale = float(np.max(np.linalg.norm(p-origin, axis=1)))
    q = (p-origin)/scale
    n0 = ls_model['normal']
    if np.ptp(q @ n0) < 1e-12:
        normal = n0
        status = {'converged': True, 'message': 'numerically coplanar population', 'starts': 0}
    else:
        hull = ConvexHull(q)
        h = q[hull.vertices]
        candidates = np.vstack((n0, hull.equations[:, :3]))
        widths = np.array([np.ptp(h @ n) for n in candidates])
        starts = candidates[np.argsort(widths, kind='stable')[:8]]
        jac = np.zeros((2*len(h), 5))
        jac[:len(h), :3] = h
        jac[:len(h), 3] = -1
        jac[len(h):, :3] = -h
        jac[len(h):, 4] = 1

        def inequalities(x):
            projection = h @ x[:3]
            return np.r_[projection-x[3], x[4]-projection]

        constraints = [
            {'type': 'ineq', 'fun': inequalities, 'jac': lambda x: jac},
            {'type': 'eq', 'fun': lambda x: x[:3] @ x[:3]-1,
             'jac': lambda x: np.r_[2*x[:3], 0., 0.]},
        ]
        results = []
        for n in starts:
            v = h @ n
            fit = minimize(lambda x: x[4]-x[3], np.r_[n, v.min(), v.max()],
                           jac=lambda x: np.array([0., 0., 0., -1., 1.]),
                           method='SLSQP', constraints=constraints,
                           options={'ftol': 1e-12, 'maxiter': 300})
            if fit.success and abs(np.linalg.norm(fit.x[:3])-1) < 1e-7:
                nn = fit.x[:3]/np.linalg.norm(fit.x[:3])
                results.append((float(np.ptp(h @ nn)), nn, fit.nit))
        if not results:
            raise RuntimeError('minimum-zone plane search did not converge')
        _, normal, nit = min(results, key=lambda row: row[0])
        status = {'converged': True, 'starts': len(starts), 'successful_starts': len(results),
                  'iterations': int(nit), 'hull_vertices': len(h),
                  'message': 'multistart constrained minimum-width optimization'}
    if normal @ n0 < 0:
        normal = -normal
    projection = p @ normal
    lo, hi = float(projection.min()), float(projection.max())
    return {'normal': normal.tolist(), 'lower_offset_mm': lo, 'upper_offset_mm': hi,
            'width_mm': hi-lo, 'status': status, 'validated_points': len(p)}


def minimum_zone_sphere(points, ls_model):
    """球壳宽度的多初值约束优化；逐步加入约束，全部点始终参与最终包络。"""
    p = np.asarray(points, float)
    origin = ls_model['center']
    scale = float(ls_model['radius'])
    q = (p-origin)/scale
    starts = np.vstack((np.zeros(3), .03*np.eye(3), -.03*np.eye(3)))
    results = []
    tolerance = 1e-9
    for center in starts:
        distance = np.linalg.norm(q-center, axis=1)
        k = min(12, len(q)//2)
        active = np.unique(np.r_[np.argpartition(distance, k-1)[:k],
                                 np.argpartition(distance, len(q)-k)[-k:]])
        x = np.r_[center, distance.min(), distance.max()]
        success = False
        for iteration in range(30):
            a = q[active]

            def inequalities(t):
                r = np.linalg.norm(a-t[:3], axis=1)
                return np.r_[r-t[3], t[4]-r]

            def jac(t):
                delta = t[:3]-a
                r = np.linalg.norm(delta, axis=1)
                unit = delta/np.maximum(r[:, None], 1e-30)
                j = np.zeros((2*len(a), 5))
                j[:len(a), :3], j[:len(a), 3] = unit, -1
                j[len(a):, :3], j[len(a):, 4] = -unit, 1
                return j

            fit = minimize(lambda t: t[4]-t[3], x,
                           jac=lambda t: np.array([0., 0., 0., -1., 1.]),
                           constraints=[{'type': 'ineq', 'fun': inequalities, 'jac': jac}],
                           bounds=[(None, None)]*3+[(0, None), (0, None)], method='SLSQP',
                           options={'ftol': 1e-12, 'maxiter': 300})
            distance = np.linalg.norm(q-fit.x[:3], axis=1)
            violation = max(fit.x[3]-distance.min(), distance.max()-fit.x[4])
            if fit.success and violation <= tolerance:
                success = True
                break
            added = np.r_[np.argpartition(distance, k-1)[:k],
                          np.argpartition(distance, len(q)-k)[-k:]]
            enlarged = np.union1d(active, added)
            if len(enlarged) == len(active):
                break
            active = enlarged
            x = np.r_[fit.x[:3], distance.min(), distance.max()]
        if success:
            results.append((float(np.ptp(distance)), fit.x[:3], len(active), iteration+1))
    if not results:
        raise RuntimeError('minimum-zone sphere search did not converge')
    _, center, constraints, iterations = min(results, key=lambda r: r[0])
    center = center*scale+origin
    radius = np.linalg.norm(p-center, axis=1)
    lo, hi = float(radius.min()), float(radius.max())
    return {'center_mm': center.tolist(), 'inner_radius_mm': lo, 'outer_radius_mm': hi,
            'width_mm': hi-lo, 'validated_points': len(p),
            'status': {'converged': True, 'starts': len(starts), 'successful_starts': len(results),
                       'active_constraints': constraints, 'constraint_rounds': iterations,
                       'message': 'multistart constrained shell width; all-point envelope verified'}}


def evaluate_gauge(points_mm, kind, *, roi_count=None, nominal_diameter_mm=None,
                   options=GaugeOptions()):
    """返回 JSON 兼容指标和逐点诊断数组；筛选只发生一次。"""
    p = _points(points_mm, kind)
    roi_count = len(p) if roi_count is None else int(roi_count)
    if roi_count < len(p):
        raise ValueError('ROI count must include missing native points')
    model, selected, screening = robust_association(p, kind, options)
    kept = _points(p[selected], kind)
    origin = kept.mean(0)
    scale = float(np.median(np.linalg.norm(kept-origin, axis=1)))
    q = (kept-origin)/scale
    if kind == 'plane':
        ls = _plane_ls(q)
        ls['point'] = ls['point']*scale+origin
        form = minimum_zone_plane(kept, ls)
        associated = {'point_mm': ls['point'].tolist(), 'normal': ls['normal'].tolist()}
    else:
        seed = {'center': (model['center']-origin)/scale, 'radius': model['radius']/scale}
        ls = _sphere_ls(q, seed)
        ls = {'center': ls['center']*scale+origin, 'radius': ls['radius']*scale}
        form = minimum_zone_sphere(kept, ls)
        associated = {'center_mm': ls['center'].tolist(), 'radius_mm': ls['radius'],
                      'diameter_mm': 2*ls['radius']}
    raw_r = residuals(p, ls, kind)
    r = raw_r[selected]
    metrics = {
        'schema': 'fossl.python_gauge_mad.v1', 'kind': kind, 'length_unit': 'mm',
        'roi_count': roi_count, 'native_count': len(p), 'missing_count': roi_count-len(p),
        'retained_count': len(kept), 'rejected_count': int((~selected).sum()),
        'native_coverage_pct': 100*len(p)/roi_count,
        'effective_coverage_pct': 100*len(kept)/roi_count,
        'retained_fraction_of_native_pct': 100*len(kept)/len(p),
        'rms_mm': float(np.sqrt(np.mean(r*r))), 'max_abs_residual_mm': float(abs(r).max()),
        'form_mm': form['width_mm'], 'associated_ls': associated, 'associated_form': form,
        'screening': screening, 'geometry_used_for_training': False,
        'all_native_about_retained_ls_rms_mm': float(np.sqrt(np.mean(raw_r*raw_r))),
        'definition': 'statistical inlier population; coverage is not accuracy-qualified completeness',
    }
    if kind == 'plane':
        metrics['flatness_mm'] = form['width_mm']
    else:
        metrics['sphere_form_mm'] = form['width_mm']
        if nominal_diameter_mm is not None:
            if nominal_diameter_mm <= 0:
                raise ValueError('nominal diameter must be positive')
            metrics['diameter_error_mm'] = associated['diameter_mm']-nominal_diameter_mm
    robust_model = {k: v.tolist() if isinstance(v, np.ndarray) else float(v) for k, v in model.items()}
    metrics['screening']['associated_model_mm'] = robust_model
    arrays = {'retained': selected, 'robust_residual_mm': residuals(p, model, kind),
              'final_ls_residual_mm': raw_r}
    return metrics, arrays
