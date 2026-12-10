"""离线量具评价入口：读取明确指定的人口，不调用 SDK 或训练模型。"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
from evaluation.gauge import GaugeOptions
from evaluation.paired_gauge import evaluate_paired_gauge
from evaluation.gwcam_geometry import evaluate_gauge_geometry
from evaluation.inputs import load_reconstruction_population as load_population
from evaluation.gwcam_geometry import evaluate_step_height
from evaluation.aggregate import pooled_orthogonal_rms


def require_empty_output(path):
    if Path(path).exists():
        raise FileExistsError(f'Use a new evaluation output directory: {path}')



def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def paired_cases(config_path, cases, sources, *, mad_options=None):
    """Pair native camera pixels before fitting; hold only one component group in memory."""
    groups = dict.fromkeys((case['target'], case['component']) for case in cases)
    for group in groups:
        loaded = []
        expected = None
        common = None
        for case in cases:
            if (case['target'], case['component']) != group:
                continue
            paths = {}
            for key in ('source_npz', 'roi_npz', 'coordinates'):
                if case.get(key) is None:
                    continue
                path = Path(case[key])
                path = path if path.is_absolute() else config_path.parent/path
                paths[key] = path
                digest = sha(path)
                if key == 'source_npz' and case.get('source_sha256', digest) != digest:
                    raise ValueError(f"input fingerprint mismatch: {case['id']}")
                sources[str(path)] = digest
            data = load_population(paths['source_npz'], roi_npz=paths.get('roi_npz'),
                                   coordinates=paths.get('coordinates'), image_shape=case.get('image_shape'))
            identity = (tuple(data['image_shape']), case['kind'], np.sort(data['roi_pixel_indices']))
            if expected is not None and (identity[:2] != expected[:2] or not np.array_equal(identity[2], expected[2])):
                raise ValueError('methods must use the same fixed ROI for each target/component')
            expected = identity
            pixels = data['pixel_indices']
            common = pixels.copy() if common is None else np.intersect1d(common, pixels)
            loaded.append((case, data))
        if common is None or not len(common):
            raise ValueError(f'No paired-valid points for {group}')
        prepared=[]
        for case, data in loaded:
            count = len(data['pixel_indices'])
            keep = np.isin(data['pixel_indices'], common)
            paired = dict(data)
            for key in ('points_mm', 'pixel_indices', 'gt_depth_error_mm'):
                if key in data:
                    paired[key] = data[key][keep]
            coverage = dict(input_valid_count=count,
                            input_valid_coverage_pct=100*count/int(data['roi_count']),
                            paired_valid_count=len(common),
                            comparison_population='common valid camera pixels per target/component')
            order=np.argsort(paired['pixel_indices'])
            for key in ('points_mm','pixel_indices','gt_depth_error_mm'):
                if key in paired:paired[key]=paired[key][order]
            prepared.append((case,paired,coverage))
        if mad_options is not None:
            result,arrays=evaluate_paired_gauge({case['id']:data['points_mm'] for case,data,_ in prepared},common,expected[1],roi_count=int(prepared[0][1]['roi_count']),options=mad_options)
            for case,data,coverage in prepared:
                coverage['comparison_population']='common MAD-retained camera pixels per target/component'
                data['mad_metrics']=result['methods'][case['id']]
                data['mad_arrays']=dict(retained=arrays['retained'],final_ls_residual_mm=arrays[case['id']+'_final_residual_mm'],all_ls_residual_mm=arrays[case['id']+'_all_residual_mm'],independent_retained=arrays[case['id']+'_independent_retained'])
        yield from prepared


def _run(config_path, output):
    config_path, output = Path(config_path).resolve(), Path(output).resolve()
    config = json.loads(config_path.read_text())
    backend = config.get('backend', 'gwcam_all')
    if backend not in ('mad', 'gwcam_all', 'gwcam_d95'):
        raise ValueError('backend must be mad, gwcam_all or gwcam_d95')
    if backend != 'mad' and config.get('options'):
        raise ValueError('MAD options do not apply to the gwcam geometry backend')
    require_empty_output(output)
    output.mkdir(parents=True, exist_ok=True)
    options = GaugeOptions(**config.get('options', {}))
    manifest = {'schema': 'diamond-dmd.python_gauge_batch.v1', 'status': 'RUNNING', 'config_sha256': sha(config_path),
                'backend': backend, 'sources': {}, 'results': [],
                'comparison_population': 'common valid camera pixels per target/component',
                'code_sha256': {str(p): sha(p) for p in [Path(__file__),
                    Path(__file__).parent/'evaluation/aggregate.py', Path(__file__).parent/'evaluation/paired_gauge.py',
                    Path(__file__).parent/'evaluation/gauge.py', Path(__file__).parent/'evaluation/gauge_inputs.py',
                    Path(__file__).parent/'evaluation/gwcam_geometry.py',
                    Path(__file__).parent/'evaluation/inputs.py', Path(__file__).parent/'evaluation/source.json']}}
    ids = [case['id'] for case in config['cases']]
    if not ids or len(ids) != len(set(ids)) or any(not isinstance(i, str) or i in ('', '.', '..') or Path(i).name != i for i in ids):
        raise ValueError('case IDs must be unique single path components')
    step_ids = {identity for group in config.get('step_groups', []) for identity in group['ids']}
    step_points = {}
    for group in config.get('step_groups', []):
        selected = group['ids']
        offsets = np.asarray(group['offsets_mm'], float)
        direction = np.asarray(group['depth_direction'], float)
        if (len(selected) < 2 or len(set(selected)) != len(selected) or any(i not in ids for i in selected)
                or offsets.shape != (len(selected),) or not np.isfinite(offsets).all() or np.any(np.diff(offsets) <= 0)
                or direction.shape != (3,) or not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-12):
            raise ValueError('step groups require distinct terrace IDs, increasing offsets_mm and a nonzero depth_direction')
        records = [next(case for case in config['cases'] if case['id'] == i) for i in selected]
        if any(case['kind'] != 'plane' or case['method'] != records[0]['method'] or case['target'] != records[0]['target'] for case in records):
            raise ValueError('step terraces must belong to the same target/method and use kind=plane')
    for case in config['cases']:
        diameter = case.get('nominal_diameter_mm')
        if diameter is not None and (not isinstance(diameter,(int,float)) or isinstance(diameter,bool)
                                     or not math.isfinite(diameter) or diameter <= 0):
            raise ValueError('nominal_diameter_mm must be finite and positive')
    for pair in config.get('sphere_pairs', []):
        distance = pair['nominal_distance_mm']
        if (len(pair['ids']) != 2 or not all(i in ids for i in pair['ids'])
                or not isinstance(distance,(int,float)) or isinstance(distance,bool)
                or not math.isfinite(distance) or distance <= 0):
            raise ValueError('sphere pairs require two case IDs and a finite positive nominal distance')
    for case, data, coverage in paired_cases(config_path, config['cases'], manifest['sources'], mad_options=options if backend=='mad' else None):
        start = time.monotonic()
        p, pixels, roi_pixels = data['points_mm'], data['pixel_indices'], data['roi_pixel_indices']
        roi_count, shape = int(data['roi_count']), data['image_shape']
        gt_error = data.get('gt_depth_error_mm')
        print('START', case['id'], len(p), flush=True)
        try:
            if backend == 'mad':
                stats, arrays = data['mad_metrics'], data['mad_arrays']
                if case.get('nominal_diameter_mm') is not None:
                    stats['diameter_error_mm']=stats['associated_ls']['diameter_mm']-case['nominal_diameter_mm']
            else:
                stats, arrays = evaluate_gauge_geometry(p, case['kind'], roi_count=roi_count,
                    nominal_diameter_mm=case.get('nominal_diameter_mm'),
                    population='All' if backend == 'gwcam_all' else 'D95')
        except (RuntimeError, ValueError) as error:
            failure = {k:case[k] for k in ['id','target','method','component','kind']}
            failure.update(status='FAILED', reason=str(error), native_count=len(p), roi_count=roi_count,
                           elapsed_seconds=time.monotonic()-start)
            failure.update(coverage)
            if hasattr(error, 'diagnostics'):
                failure['diagnostics'] = error.diagnostics
            directory=output/case['id']; directory.mkdir()
            write(directory/'metrics.json', failure)
            manifest['results'].append(failure)
            write(output/'results.json', manifest)
            print('FAILED',case['id'],str(error),flush=True)
            continue
        if case['id'] in step_ids:
            step_points[case['id']] = p[arrays['retained']].copy()
        stats.update(coverage)
        stats['status'] = 'CONVERGED'
        stats.update({k: case[k] for k in ['id', 'target', 'method', 'component']})
        stats['elapsed_seconds'] = time.monotonic()-start
        if gt_error is not None:
            finite_gt = np.isfinite(gt_error)
            stats['gt_validation'] = {}
            for name, mask in [('native', finite_gt), ('retained', finite_gt & arrays['retained']),
                               ('rejected', finite_gt & ~arrays['retained'])]:
                r = gt_error[mask]
                stats['gt_validation'][name] = {'count': len(r),
                    'mae_mm': float(abs(r).mean()) if len(r) else None,
                    'rms_mm': float(np.sqrt(np.mean(r*r))) if len(r) else None}
        directory = output/case['id']
        directory.mkdir()
        np.savez_compressed(directory/'point_diagnostics.npz', **arrays, pixel_indices=pixels,
                            roi_pixel_indices=roi_pixels, image_shape=shape)
        write(directory/'metrics.json', stats)
        manifest['results'].append(stats)
        write(output/'results.json', manifest)
        print('DONE', case['id'], 'RMS_um', stats['rms_mm']*1000,
              'form_mm', stats['form_mm'], 'coverage', stats['effective_coverage_pct'], flush=True)
    distances = []
    for pair in config.get('sphere_pairs', []):
        first, second = [next(r for r in manifest['results'] if r['id'] == identity) for identity in pair['ids']]
        if first.get('status') == 'FAILED' or second.get('status') == 'FAILED':
            distances.append({'status':'FAILED','ids':pair['ids'],'reason':'sphere evaluation incomplete'})
            continue
        if (first['kind'] != 'sphere' or second['kind'] != 'sphere' or first['method'] != second['method']
                or first['target'] != second['target'] or first['id'] == second['id']):
            raise ValueError('sphere pairs require two distinct spheres of the same method and target')
        c = [np.array(r['associated_ls']['center_mm']) for r in [first, second]]
        distance = float(np.linalg.norm(c[1]-c[0]))
        distances.append({'method': first['method'], 'target': first['target'],
                          'center_distance_mm': distance,
                          'center_distance_error_mm': distance-pair['nominal_distance_mm']})
    manifest['sphere_pairs'] = distances
    step_results = []
    for group in config.get('step_groups', []):
        selected = group['ids']
        if any(i not in step_points for i in selected):
            step_results.append(dict(ids=selected, status='FAILED', reason='terrace evaluation incomplete'))
            continue
        try:
            geometry = evaluate_step_height([step_points[i]/1000 for i in selected], group['depth_direction'],
                                             np.asarray(group['offsets_mm'], float)/1000)
            metrics=[next(x for x in manifest['results'] if x['id']==i) for i in selected]
            step_results.append(dict(ids=selected, status='CONVERGED', length_unit='meter',
                                     population_backend=backend, geometry=geometry,
                                     pooled_orthogonal_rms_mm=pooled_orthogonal_rms(metrics),
                                     evaluated_point_count=sum(x['retained_count'] for x in metrics)))
        except (RuntimeError, ValueError) as error:
            step_results.append(dict(ids=selected, status='FAILED', reason=str(error)))
    manifest['step_groups'] = step_results
    write(output/'step_heights.json', step_results)
    manifest['all_sources_unchanged'] = all(sha(p) == h for p, h in manifest['sources'].items())
    assert manifest['all_sources_unchanged']
    fields = ['target', 'method', 'component', 'status', 'roi_count', 'native_count', 'retained_count',
              'rejected_count', 'missing_count', 'native_coverage_pct', 'effective_coverage_pct',
              'input_valid_count', 'input_valid_coverage_pct', 'paired_valid_count',
              'rms_mm', 'form_mm', 'max_abs_residual_mm', 'diameter_error_mm']
    with (output/'metrics.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(manifest['results'])
    manifest['status'] = 'INCOMPLETE' if any(r.get('status')=='FAILED' for r in [*manifest['results'], *distances, *step_results]) else 'COMPLETE'
    write(output/'results.json', manifest)
    return manifest


def run(config_path, output):
    """Evaluate explicit populations, preserving failure diagnostics and inputs."""
    output = Path(output).resolve()
    require_empty_output(output)
    try:
        return _run(config_path, output)
    except Exception as error:
        path = output/'results.json'
        if output.is_dir():
            state = json.loads(path.read_text()) if path.is_file() else {'schema':'diamond-dmd.python_gauge_batch.v1'}
            state.update(status='FAILED', reason=str(error))
            write(path, state)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    result = run(args.config, args.output)
    return 0 if result['status'] == 'COMPLETE' else 1


if __name__ == '__main__':
    raise SystemExit(main())
