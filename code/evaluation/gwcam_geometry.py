"""gwCamSDK 量具几何核心的独立 Python 移植。

核心接口沿用 SDK 的米制点坐标、默认参数与搜索规则；不加载 SDK、不启动外部程序。
evaluate_gauge_geometry 是 FoSSL 毫米制适配层。All 不筛点；D95 仅在显式请求时使用。
来源及与原有 MAD 评价的边界见本目录 README.md。
"""
from dataclasses import dataclass
from itertools import product
import math

import numpy as np
from scipy.spatial import ConvexHull, QhullError


@dataclass(frozen=True)
class PlaneOptions:
    coarse_direction_count: int = 384
    refine_start_count: int = 8
    max_iterations_per_start: int = 256
    initial_angular_step_rad: float = .15
    angular_tolerance_rad: float = 1e-10
    objective_tolerance: float = 1e-12


@dataclass(frozen=True)
class SphereLSOptions:
    max_iterations: int = 200
    parameter_tolerance: float = 1e-12
    objective_tolerance: float = 1e-18
    initial_damping: float = 1e-3


@dataclass(frozen=True)
class SphereOptions:
    max_iterations_per_start: int = 600
    refine_start_count: int = 7
    initial_step_relative: float = .05
    position_tolerance_relative: float = 1e-11
    objective_tolerance: float = 1e-12


def _validate_options(options):
    for key, value in vars(options).items():
        if not np.isfinite(value) or value < 0 or (key != 'objective_tolerance' and value == 0):
            raise ValueError(f'invalid {key}')
        if ('count' in key or 'iterations' in key) and (isinstance(value, bool) or int(value) != value):
            raise ValueError(f'{key} must be a positive integer')
    if isinstance(options, PlaneOptions) and options.coarse_direction_count < 8:
        raise ValueError('coarse_direction_count must be at least 8')


def _points(points, minimum):
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < minimum or not np.isfinite(p).all():
        raise ValueError(f'expected at least {minimum} finite N x 3 points; no silent filtering')
    return p


def _status(converged=False, **kw):
    return dict(converged=bool(converged), iterations=0, objective_evaluations=0,
                initial_objective=0., final_objective=0., final_parameter_step=0., message='', **kw)


def _require(result, operation):
    if not result['status']['converged']:
        raise RuntimeError(f"{operation} did not converge: {result['status']['message']}")
    return result


def fit_least_squares_plane(points_m):
    p = _points(points_m, 3)
    mean = p.mean(axis=0)
    q = p - mean
    values, vectors = np.linalg.eigh(q.T @ q)
    if values[1] <= 1e-15*max(1., values[-1]):
        raise ValueError('plane points are coincident or effectively collinear')
    normal = vectors[:, 0]
    # 法向正负等价；统一符号便于跨平台记录及比较。
    if normal[np.argmax(abs(normal))] < 0:
        normal = -normal
    status = _status(True)
    status.update(iterations=1, objective_evaluations=1, message='analytic covariance eigensolution')
    return dict(point=mean.tolist(), normal=normal.tolist(), status=status)


def fit_least_squares_sphere(points_m, options=SphereLSOptions()):
    _validate_options(options)
    p = _points(points_m, 4)
    mean = p.mean(axis=0)
    q = p-mean
    design = np.column_stack((2*q, np.ones(len(p))))
    initial, _, rank, _ = np.linalg.lstsq(design, np.einsum('ij,ij->i', q, q), rcond=1e-12)
    if rank < 4:
        raise ValueError('sphere points do not constrain a unique algebraic initialization')
    radius_squared = initial[:3] @ initial[:3]+initial[3]
    if not np.isfinite(radius_squared) or radius_squared <= 0:
        raise ValueError('invalid algebraic sphere radius')
    centre, radius = mean+initial[:3], float(np.sqrt(radius_squared))
    def objective(c, r):
        residual = np.linalg.norm(p-c, axis=1)-r
        return float(residual @ residual)
    value = objective(centre, radius)
    status = _status()
    status.update(initial_objective=value, objective_evaluations=1)
    damping, scale = options.initial_damping, max(1., radius)
    if value <= options.objective_tolerance:
        status.update(converged=True, message='algebraic initialization satisfies geometric objective tolerance')
    else:
        for iteration in range(options.max_iterations):
            status['iterations'] = iteration+1
            delta = centre-p
            distance = np.linalg.norm(delta, axis=1)
            if np.any(distance <= np.finfo(float).eps):
                status['message'] = 'sphere center coincided with a measured point'
                break
            jac = np.column_stack((delta/distance[:, None], -np.ones(len(p))))
            matrix, gradient = jac.T @ jac, jac.T @ (distance-radius)
            damped = matrix+np.diag(damping*np.maximum(1., np.diag(matrix)))
            step = np.linalg.solve(damped, -gradient)
            status['final_parameter_step'] = float(np.linalg.norm(step))
            if not np.isfinite(step).all():
                status['message'] = 'least-squares sphere linear solve failed'
                break
            if np.linalg.norm(step) <= options.parameter_tolerance*scale:
                status.update(converged=True, message='parameter-step tolerance reached')
                break
            new_radius = radius+step[3]
            if not np.isfinite(new_radius) or new_radius <= 0:
                damping *= 10
                continue
            candidate = objective(centre+step[:3], new_radius)
            status['objective_evaluations'] += 1
            if candidate < value:
                improvement = value-candidate
                centre, radius, value = centre+step[:3], float(new_radius), candidate
                damping = max(1e-15, damping/3)
                if improvement <= options.objective_tolerance*max(1., value):
                    status.update(converged=True, message='objective-improvement tolerance reached')
                    break
            else:
                damping *= 10
    status['final_objective'] = value
    if not status['converged'] and not status['message']:
        status['message'] = 'least-squares sphere reached its iteration limit'
    return dict(center=centre.tolist(), radius=radius, status=status)


def retained_range(values, retained_count=None, collect_indices=False):
    """D95 联合目标的最窄连续顺序统计区间；不是按 LS 残差裁掉 5%。"""
    v = np.asarray(values)
    k = len(v) if retained_count is None else retained_count
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= len(v):
        raise ValueError('invalid retained count')
    if k == len(v):
        lo, hi = float(v.min()), float(v.max())
        indices = np.arange(len(v))
    else:
        order = np.argsort(v, kind='stable')
        sorted_values = v[order]
        first = int(np.argmin(sorted_values[k-1:]-sorted_values[:len(v)-k+1]))
        lo, hi = float(sorted_values[first]), float(sorted_values[first+k-1])
        indices = np.sort(order[first:first+k])
    return (lo, hi, indices) if collect_indices else (lo, hi)


def _unit_orthogonal(n):
    # Eigen::Vector3d::unitOrthogonal 的 3D 分支。
    if abs(n[0]) > abs(n[2])*1e-12 or abs(n[1]) > abs(n[2])*1e-12:
        tangent = np.array([-n[1], n[0], 0.])
    else:
        tangent = np.array([0., -n[2], n[1]])
    return tangent/np.linalg.norm(tangent)


def _pattern(start, initial_step, tolerance, max_iterations, objective_tolerance, candidates, widths):
    position, value = start[0].copy(), float(start[1])
    step, evaluations, iteration = initial_step, 0, 0
    for iteration in range(1, max_iterations+1):
        if step <= tolerance:
            break
        points = candidates(position, step)
        values = widths(points)
        evaluations += len(points)
        best, best_value = position, value
        for candidate, candidate_value in zip(points, values):
            if candidate_value+objective_tolerance < best_value:
                best, best_value = candidate, float(candidate_value)
        if best_value+objective_tolerance < value:
            position, value = best.copy(), best_value
        else:
            step *= .5
    return dict(position=position, objective=value, converged=step <= tolerance,
                iterations=iteration, evaluations=evaluations, step=step)


def fit_minimum_zone_plane(points_m, options=PlaneOptions(), *, d95=False):
    _validate_options(options)
    p = _points(points_m, 3)
    ls = fit_least_squares_plane(p)
    n = np.asarray(ls['normal'])
    scale = max(1., float(np.linalg.norm(p-p.mean(0), axis=1).max()))
    tolerance = max(options.objective_tolerance, 32*np.finfo(float).eps*scale)
    count = len(p)-len(p)//20 if d95 else None
    support = p
    if not d95 and len(p) > 64:
        # 线性投影的极值必在凸包顶点；不改变 All 人口或目标，最终仍验证完整输入。
        try:
            support = p[ConvexHull(p).vertices]
        except QhullError:
            pass
    def widths(normals):
        answer = []
        for batch in np.array_split(np.asarray(normals), max(1, math.ceil(len(normals)/64))):
            values = support @ batch.T
            if not d95:
                answer.extend(np.ptp(values, axis=0))
            else:
                answer.extend(hi-lo for lo, hi in (retained_range(v, count) for v in values.T))
        return np.asarray(answer)
    i = np.arange(options.coarse_direction_count)
    z = 1-2*(i+.5)/len(i)
    radial, phi = np.sqrt(np.maximum(0., 1-z*z)), np.pi*(3-np.sqrt(5))*i
    directions = np.vstack((n, np.column_stack((radial*np.cos(phi), radial*np.sin(phi), z))))
    values = widths(directions)
    starts = [(n, values[0])]
    for index in np.argsort(values, kind='stable'):
        if len(starts) >= options.refine_start_count:
            break
        candidate = directions[index]
        if not any(abs(candidate @ previous[0]) > 1-1e-12 for previous in starts):
            starts.append((candidate, values[index]))
    angles = np.arange(16)*2*np.pi/16
    def candidates(current, step):
        t1 = _unit_orthogonal(current)
        t2 = np.cross(current, t1); t2 /= np.linalg.norm(t2)
        return np.cos(step)*current+np.sin(step)*(np.cos(angles)[:, None]*t1+np.sin(angles)[:, None]*t2)
    runs = [_pattern(s, options.initial_angular_step_rad, options.angular_tolerance_rad,
                     options.max_iterations_per_start, tolerance, candidates, widths) for s in starts]
    best = min(runs, key=lambda r:r['objective'])
    normal = best['position']/np.linalg.norm(best['position'])
    lo, hi, selected = retained_range(p @ normal, count, True)
    status = _status(best['converged'])
    status.update(iterations=sum(r['iterations'] for r in runs),
        objective_evaluations=len(directions)+sum(r['evaluations'] for r in runs),
        initial_objective=float(values[0]), final_objective=hi-lo, final_parameter_step=best['step'],
        message='global direction sampling plus spherical pattern search' if best['converged'] else 'spherical pattern search reached its iteration limit')
    result = dict(normal=normal.tolist(), lower_plane_offset=lo, upper_plane_offset=hi, width=hi-lo, status=status)
    if d95:
        result['selection'] = dict(all_point_count=len(p), retained_point_count=count, retained_indices=selected.tolist())
    return result


def fit_minimum_zone_sphere(points_m, options=SphereOptions(), *, d95=False):
    _validate_options(options)
    p = _points(points_m, 4)
    ls = _require(fit_least_squares_sphere(p), 'minimum-zone sphere initialization')
    centre = np.asarray(ls['center'])
    count = len(p)-len(p)//20 if d95 else None
    scale = max(abs(ls['radius']), np.finfo(float).eps)
    bases = [centre]
    if d95:
        # SDK 的 nth_element 取上中位数，偶数点时不取两个中间值的平均。
        middle = len(p)//2
        robust = np.partition(p, middle, axis=0)[middle]
        scale = max(float(np.partition(np.linalg.norm(p-robust, axis=1), middle)[middle]), np.finfo(float).eps)
        bases.extend([robust, p.mean(0)])
    step, stop = options.initial_step_relative*scale, options.position_tolerance_relative*scale
    directions = np.array([v for v in product((-1., 0., 1.), repeat=3) if any(v)])
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    axes = np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]])
    starts = np.concatenate([np.vstack((base, base+step*axes)) for base in bases])
    origin = p.mean(0)
    q = p-origin
    squared_norm = np.einsum('ij,ij->i', q, q)[:, None]
    def widths(centres):
        # 矢量化计算距离；以点云均值为共同原点，避免绝对坐标的平方相消。
        c = np.asarray(centres)-origin
        values = np.sqrt(np.maximum(0., squared_norm
                                   +np.einsum('ij,ij->i', c, c)-2*q @ c.T))
        if not d95:
            return np.ptp(values, axis=0)
        return np.array([hi-lo for lo, hi in (retained_range(v, count) for v in values.T)])
    values = widths(starts)
    order = np.argsort(values, kind='stable')[:options.refine_start_count]
    runs = [_pattern((starts[i], values[i]), step, stop, options.max_iterations_per_start,
                     options.objective_tolerance, lambda c,s:c+s*directions, widths) for i in order]
    best = min(runs, key=lambda r:r['objective'])
    lo, hi, selected = retained_range(np.linalg.norm(p-best['position'], axis=1), count, True)
    status = _status(best['converged'])
    status.update(iterations=sum(r['iterations'] for r in runs),
        objective_evaluations=len(starts)+(0 if d95 else 1)+sum(r['evaluations'] for r in runs),
        initial_objective=float(values[0]), final_objective=hi-lo, final_parameter_step=best['step'],
        message='multi-start Cartesian pattern search' if best['converged'] else 'minimum-zone sphere search reached its iteration limit')
    result = dict(center=best['position'].tolist(), inner_radius=lo, outer_radius=hi,
                  associated_radius=(lo+hi)/2, width=hi-lo, status=status)
    if d95:
        result['selection'] = dict(all_point_count=len(p), retained_point_count=count, retained_indices=selected.tolist())
    return result


def evaluate_plane_all(points_m, options=PlaneOptions()):
    ls = fit_least_squares_plane(points_m)
    form = _require(fit_minimum_zone_plane(points_m, options), 'minimum-zone parallel-plane optimization')
    return dict(d_form_pla_all=form['width'], initialization=ls, associated_parallel_planes=form)


def evaluate_sphere_all(points_m, calibrated_diameter_m, ls_options=SphereLSOptions(), zone_options=SphereOptions()):
    if not np.isfinite(calibrated_diameter_m) or calibrated_diameter_m <= 0:
        raise ValueError('calibrated sphere diameter must be finite and positive')
    ls = _require(fit_least_squares_sphere(points_m, ls_options), 'least-squares sphere')
    form = _require(fit_minimum_zone_sphere(points_m, zone_options), 'minimum-zone spherical-shell optimization')
    return dict(p_form_sph_all=form['width'], p_size_sph_all=2*ls['radius']-calibrated_diameter_m,
                measured_diameter=2*ls['radius'], size_associated_sphere=ls, form_associated_shell=form)


def evaluate_step_height(terraces_m, depth_direction, offsets_m, options=PlaneOptions()):
    direction, offsets = np.asarray(depth_direction, float), np.asarray(offsets_m, float)
    if direction.shape != (3,) or not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-12:
        raise ValueError('step depth direction must be finite and nonzero')
    if offsets.ndim != 1 or len(offsets) != len(terraces_m) or len(offsets) < 2 or not np.isfinite(offsets).all() or np.any(np.diff(offsets) <= 0):
        raise ValueError('step reference offsets must be finite and strictly increasing')
    direction = direction/np.linalg.norm(direction)
    terraces = []
    for points in terraces_m:
        p = _points(points, 3)
        projection = p @ direction
        offset = float(projection.mean())
        terraces.append(dict(point_count=len(p), parallel_plane_offset=offset,
            fixed_direction_rms=float(np.sqrt(np.mean((projection-offset)**2))), plane_form=evaluate_plane_all(p, options)))
    pairs = [dict(first=i, second=j, reference_distance=float(offsets[j]-offsets[i]),
                  measured_distance=terraces[j]['parallel_plane_offset']-terraces[i]['parallel_plane_offset'],
                  signed_error=terraces[j]['parallel_plane_offset']-terraces[i]['parallel_plane_offset']-float(offsets[j]-offsets[i]))
             for i in range(len(terraces)) for j in range(i+1,len(terraces))]
    return dict(depth_direction=direction.tolist(), terraces=terraces, pairs=pairs)


def evaluate_gauge_geometry(points_mm, kind, *, roi_count=None, nominal_diameter_mm=None, population='All'):
    """FoSSL 通用接口：毫米输入输出；All 或显式 D95，不包含 MAD/IRLS。"""
    if kind not in ('plane', 'sphere') or population not in ('All', 'D95'):
        raise ValueError('expected plane/sphere and All/D95')
    p = _points(points_mm, 3 if kind == 'plane' else 4)/1000
    if roi_count is not None and (not isinstance(roi_count, (int, np.integer)) or isinstance(roi_count, bool)):
        raise ValueError('ROI count must be an integer')
    roi_count = len(p) if roi_count is None else int(roi_count)
    if roi_count < len(p):
        raise ValueError('ROI count must include missing points')
    if nominal_diameter_mm is not None and (not np.isfinite(nominal_diameter_mm) or nominal_diameter_mm <= 0):
        raise ValueError('nominal diameter must be finite and positive')
    d95 = population == 'D95'
    if kind == 'plane':
        zone = _require(fit_minimum_zone_plane(p, d95=d95), 'minimum-zone plane')
    else:
        zone = _require(fit_minimum_zone_sphere(p, d95=d95), 'minimum-zone sphere')
    selected = np.ones(len(p), dtype=bool)
    if d95:
        selected[:] = False
        selected[zone['selection']['retained_indices']] = True
    if kind == 'plane':
        ls = fit_least_squares_plane(p[selected])
        raw_residual = (p-ls['point']) @ np.array(ls['normal'])*1000
        associated = dict(point_mm=(np.array(ls['point'])*1000).tolist(), normal=ls['normal'], status=ls['status'])
        form = dict(normal=zone['normal'], lower_offset_mm=zone['lower_plane_offset']*1000,
                    upper_offset_mm=zone['upper_plane_offset']*1000)
    else:
        ls = _require(fit_least_squares_sphere(p[selected]), 'least-squares sphere')
        raw_residual = (np.linalg.norm(p-ls['center'], axis=1)-ls['radius'])*1000
        associated = dict(center_mm=(np.array(ls['center'])*1000).tolist(), radius_mm=ls['radius']*1000,
                          diameter_mm=ls['radius']*2000, status=ls['status'])
        form = dict(center_mm=(np.array(zone['center'])*1000).tolist(), inner_radius_mm=zone['inner_radius']*1000,
                    outer_radius_mm=zone['outer_radius']*1000)
    count = int(selected.sum())
    form.update(width_mm=zone['width']*1000, status=zone['status'], validated_points=count)
    r = raw_residual[selected]
    metrics = dict(schema='fossl.gwcam_geometry.v1', backend='FoSSL Python port', kind=kind, length_unit='mm',
        optimization_internal_length_unit='m',
        metric_population=population, roi_count=roi_count, native_count=len(p), retained_count=count,
        rejected_count=len(p)-count, missing_count=roi_count-len(p), native_coverage_pct=100*len(p)/roi_count,
        effective_coverage_pct=100*count/roi_count, retained_fraction_of_native_pct=100*count/len(p),
        rms_mm=float(np.sqrt(np.mean(r*r))), max_abs_residual_mm=float(abs(r).max()), form_mm=form['width_mm'],
        associated_ls=associated, associated_form=form, geometry_used_for_training=False,
        screening=dict(protocol='none' if not d95 else 'joint minimum-zone D95 population search'),
        definition='given native population; no automatic reconstruction outlier removal')
    metrics['flatness_mm' if kind == 'plane' else 'sphere_form_mm'] = form['width_mm']
    if kind == 'sphere' and nominal_diameter_mm is not None:
        metrics['diameter_error_mm'] = associated['diameter_mm']-nominal_diameter_mm
    return metrics, dict(retained=selected, final_ls_residual_mm=raw_residual)
