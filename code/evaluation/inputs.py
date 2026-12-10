"""Adapt Diamond-DMD XYZ products to FoSSL's explicit point/ROI contract."""
from pathlib import Path
import hashlib
import numpy as np
from .gauge_inputs import load_population, validate_population


def _arrays(path):
    with np.load(Path(path), allow_pickle=False) as data:
        return {name:data[name] for name in data.files}


def load_reconstruction_population(source, *, roi_npz=None, coordinates=None, image_shape=None):
    """Read XYZ in declared units, preserving camera identity and missing points.

    Dense full-frame coordinates can declare their raster shape implicitly.
    Cropped/sampled products need an explicit full-camera image_shape. The
    default ROI is every supplied camera ray, including invalid predictions.
    """
    data = _arrays(source)
    if "xyz" not in data:
        if coordinates is not None or image_shape is not None:
            raise ValueError("FoSSL/prepared populations already declare their pixel identity")
        return load_population(source, roi_npz=roi_npz)
    if "coordinate_frame" not in data or str(data["coordinate_frame"].item()) != "camera":
        raise ValueError("XYZ product must declare coordinate_frame=camera")
    unit = str(data["length_unit"].item()) if "length_unit" in data else None
    if unit not in ("meter", "millimeter"):
        raise ValueError("XYZ product must declare meter or millimeter")
    xyz = np.asarray(data["xyz"], float)
    valid = np.asarray(data["valid"])
    if xyz.ndim < 2 or xyz.shape[-1] != 3 or valid.shape != xyz.shape[:-1] or valid.dtype != bool:
        raise ValueError("XYZ and boolean validity must describe the same pixels")
    xy = data.get("camera_xy")
    if xy is None and 'pixel_origin' in data and valid.ndim == 2:
        origin = np.asarray(data['pixel_origin'],float)
        if origin.shape != (2,) or not np.isfinite(origin).all():
            raise ValueError('pixel_origin requires two finite coordinates')
        y,x = np.indices(valid.shape)
        xy = np.stack((x+origin[0],y+origin[1]),axis=-1)
    if coordinates is not None:
        if "coordinates_sha256" in data and hashlib.sha256(Path(coordinates).read_bytes()).hexdigest() != str(data["coordinates_sha256"].item()):
            raise ValueError("Coordinate product does not match the XYZ input fingerprint")
        identity = _arrays(coordinates)
        supplied = identity["camera_xy"]
        if xy is not None and not np.array_equal(xy, supplied):
            raise ValueError("Coordinate product disagrees with XYZ camera identity")
        if "projector_uv" in data and "projector_uv" in identity and not np.array_equal(data["projector_uv"], identity["projector_uv"], equal_nan=True):
            raise ValueError("Coordinate product disagrees with XYZ correspondences")
        if "valid" in identity and (identity["valid"].shape != valid.shape or np.any(valid & ~identity["valid"])):
            raise ValueError("XYZ valid points must belong to the supplied coordinate population")
        xy = supplied
    if xy is None:
        raise ValueError("Camera identity required: use a product with camera_xy or provide coordinates")
    xy = np.asarray(xy)
    if xy.shape != valid.shape+(2,) or not np.isfinite(xy).all() or np.any(xy != np.floor(xy)) or np.any(xy < 0):
        raise ValueError("camera_xy must contain bounded integer pixel centres")
    if image_shape is None:
        image_shape = data.get("camera_image_size_hw")
    if image_shape is None and valid.ndim == 2:
        y, x = np.indices(valid.shape)
        if np.array_equal(xy, np.stack((x, y), axis=-1)):
            image_shape = np.asarray(valid.shape)
    if image_shape is None:
        raise ValueError("Declare image_shape=[height,width] for cropped or sampled camera products")
    shape = np.asarray(image_shape)
    if shape.shape != (2,) or not np.issubdtype(shape.dtype, np.integer) or np.any(shape <= 0):
        raise ValueError("image_shape requires two positive integers")
    h, w = map(int, shape)
    pixels = xy.reshape(-1, 2).astype(np.int64)
    if np.any(pixels[:, 0] >= w) or np.any(pixels[:, 1] >= h):
        raise ValueError("Camera pixel outside image_shape")
    ids = pixels[:, 1]*w+pixels[:, 0]
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Multiple XYZ records for one camera pixel")
    if np.any(valid & ~np.isfinite(xyz).all(-1)):
        raise ValueError("A valid prediction cannot contain nonfinite XYZ")
    roi = ids.copy()
    if roi_npz is not None:
        mask = np.asarray(_arrays(roi_npz)["roi_mask"])
        if mask.shape != (h, w) or mask.dtype != bool:
            raise ValueError("roi_mask must be boolean in the full camera raster")
        roi = np.flatnonzero(mask)
        if not np.isin(roi, ids).all():
            raise ValueError("ROI must be a subset of the supplied camera rays")
    keep = valid.ravel() & np.isin(ids, roi)
    result = dict(points_mm=xyz.reshape(-1, 3)[keep]*(1000. if unit == "meter" else 1.),
                  pixel_indices=ids[keep], roi_pixel_indices=roi,
                  roi_count=np.asarray(len(roi)), image_shape=shape)
    if "depth_signed_error_mm" in data:
        error = np.asarray(data["depth_signed_error_mm"])
        if error.shape != valid.shape:
            raise ValueError("GT error array must match the XYZ pixels")
        result["gt_depth_error_mm"] = error.ravel()[keep]
    return validate_population(result)
