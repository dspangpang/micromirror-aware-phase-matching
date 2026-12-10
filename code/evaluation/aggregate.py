"""Shared aggregation of fitted-surface metrics in declared millimetres."""
import numpy as np


def pooled_orthogonal_rms(terraces):
    """Pool per-plane LS orthogonal RMS by the actual evaluated point count."""
    if not terraces:
        raise ValueError('At least one fitted terrace is required')
    counts, rms = [], []
    for terrace in terraces:
        count, value = terrace['retained_count'], terrace['rms_mm']
        if (terrace['kind'] != 'plane' or terrace['length_unit'] != 'mm'
                or not isinstance(count, (int, np.integer)) or isinstance(count, bool) or count <= 0
                or not np.isfinite(value) or value < 0):
            raise ValueError('Expected plane metrics in mm with positive point counts and finite nonnegative RMS')
        counts.append(count)
        rms.append(value)
    weights = np.asarray(counts, float)
    return float(np.sqrt(np.dot(weights, np.square(rms))/weights.sum()))
