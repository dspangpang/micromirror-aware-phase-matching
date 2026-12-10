"""Shared error statistics, copied from FoSSL depth evaluation.

The _statistics function retains the original formulas. metric_statistics
adapts its field names to Diamond-DMD's existing comparison output.
"""
import numpy as np


def _statistics(error, unit):
    values = np.asarray(error, np.float64)
    if not np.isfinite(values).all():
        raise ValueError('metric population contains nonfinite errors')
    result = {'count':int(len(values))}
    measures = {'mae':lambda x:np.mean(np.abs(x)), 'rmse':lambda x:np.sqrt(np.mean(x*x)),
                'median':lambda x:np.median(np.abs(x)), 'p95':lambda x:np.quantile(np.abs(x), .95),
                'max':lambda x:np.max(np.abs(x))}
    result.update({f'{key}_{unit}':float(fn(values)) if len(values) else None for key, fn in measures.items()})
    return result


def metric_statistics(error, mask, unit, *, signed=False):
    values = np.asarray(error, float)
    mask = np.asarray(mask, bool)
    if values.shape != mask.shape:
        raise ValueError("Metric mask must match errors")
    selected = values[mask & np.isfinite(values)]
    result = _statistics(selected, unit)
    if not len(selected):
        return dict(n=0, unit=unit)
    return dict(n=int(result['count']), unit=unit,
                **{name:result[f'{name}_{unit}'] for name in ('mae','rmse','p95')},
                bias=float(selected.mean()) if signed else None)
