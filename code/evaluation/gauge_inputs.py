"""原始相机点云到量具人口的唯一适配；ROI 先于误差筛选确定。"""
from pathlib import Path
import numpy as np


def validate_population(population):
    """逐点身份、ROI 分母和图像坐标必须相互一致。"""
    points = np.asarray(population['points_mm'])
    pixels = np.asarray(population['pixel_indices'])
    roi = np.asarray(population['roi_pixel_indices'])
    shape = np.asarray(population['image_shape'])
    count = np.asarray(population['roi_count'])
    if shape.shape != (2,) or not np.issubdtype(shape.dtype, np.integer) or np.any(shape <= 0):
        raise ValueError('image_shape must contain two positive integers')
    if count.ndim or not np.issubdtype(count.dtype, np.integer) or count <= 0:
        raise ValueError('roi_count must be a positive integer scalar')
    if points.shape != (len(pixels), 3) or not np.isfinite(points).all():
        raise ValueError('native points require finite N x 3 coordinates in mm')
    for name, ids in (('pixel_indices', pixels), ('roi_pixel_indices', roi)):
        if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer)
                or len(np.unique(ids)) != len(ids)
                or np.any(ids < 0) or np.any(ids >= int(np.prod(shape)))):
            raise ValueError(f'{name} must be unique integer IDs inside image_shape')
    if len(roi) != count or not np.isin(pixels, roi).all():
        raise ValueError('native points must belong to the declared unique ROI population')
    if 'gt_depth_error_mm' in population:
        error = np.asarray(population['gt_depth_error_mm'])
        if error.shape != (len(points),) or np.isinf(error).any():
            raise ValueError('GT errors must match native point identity; missing GT uses NaN')
    return population


def load_population(source, *, roi_npz=None):
    """读取标准 camera_maps/point_fields 或已有的、经过身份验证的量具输入。"""
    with np.load(source, allow_pickle=False) as data:
        if 'points_mm' in data:
            if roi_npz is not None:
                raise ValueError('prepared gauge inputs already declare their ROI')
            return validate_population(dict(data))
        shape = np.asarray(data['camera_image_size_hw'])
        if shape.shape != (2,) or not np.issubdtype(shape.dtype, np.integer) or np.any(shape <= 0):
            raise ValueError('camera_image_size_hw must contain two positive integers')
        h, w = map(int, shape)
        if 'pixels_uv' in data:
            if 'measurement_pixels_uv' not in data:
                raise ValueError('point_fields lacks measurement pixels; use camera_maps to preserve missing-point coverage')
            uv = np.asarray(data['pixels_uv'])
            measured = np.asarray(data['measurement_pixels_uv'])
            points = np.asarray(data['points_camera_m'], np.float64)
            gt_error = None
        elif 'predicted_valid' in data:
            x, y, cw, ch = map(int, data['crop_xywh'])
            valid = np.asarray(data['predicted_valid'])
            mask = np.asarray(data['measurement_mask'])
            xyz = np.asarray(data['predicted_points_camera_m'])
            if (valid.dtype != bool or mask.dtype != bool or valid.shape != (ch, cw)
                    or mask.shape != valid.shape or xyz.shape != (ch, cw, 3)
                    or x < 0 or y < 0 or x+cw > w or y+ch > h or np.any(valid & ~mask)):
                raise ValueError('camera maps require a bounded crop and valid measurement support')
            uv = np.argwhere(valid)[:, ::-1]+[x, y]
            measured = np.argwhere(mask)[:, ::-1]+[x, y]
            points = xyz[valid].astype(np.float64)
            gt_error = None
            if 'depth_signed_error_mm' in data:
                gt_error = np.asarray(data['depth_signed_error_mm'])[valid]
        else:
            raise ValueError('source must be prepared gauge inputs, point_fields or camera_maps')
    for name, values in (('pixels_uv', uv), ('measurement_pixels_uv', measured)):
        if (values.ndim != 2 or values.shape[1] != 2 or not np.issubdtype(values.dtype, np.integer)
                or np.any(values < 0) or np.any(values[:, 0] >= w) or np.any(values[:, 1] >= h)):
            raise ValueError(f'{name} requires bounded integer camera [u,v] coordinates')
    if points.shape != (len(uv), 3) or not np.isfinite(points).all() or np.any(points[:, 2] <= 0):
        raise ValueError('native camera points must be finite and forward facing')
    ids = uv[:, 1].astype(np.int64)*w+uv[:, 0]
    roi = measured[:, 1].astype(np.int64)*w+measured[:, 0]
    if len(np.unique(roi)) != len(roi) or not np.isin(ids, roi).all():
        raise ValueError('native camera point identity disagrees with the measurement population')
    if roi_npz is not None:
        with np.load(Path(roi_npz), allow_pickle=False) as data:
            mask = np.asarray(data['roi_mask'])
        if mask.dtype != bool or mask.shape != (h, w):
            raise ValueError('roi_mask must be a boolean mask in the full camera raster')
        selected_roi = np.flatnonzero(mask)
        if not np.isin(selected_roi, roi).all():
            raise ValueError('component ROI must be a subset of the measurement mask')
        roi = selected_roi
    keep = np.isin(ids, roi)
    result = dict(points_mm=points[keep]*1000., pixel_indices=ids[keep],
                  roi_pixel_indices=roi, roi_count=np.asarray(len(roi)), image_shape=shape)
    if gt_error is not None:
        result['gt_depth_error_mm'] = gt_error[keep]
    return validate_population(result)
