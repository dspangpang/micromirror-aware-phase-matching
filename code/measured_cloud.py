"""Load measured XYZ from recorded SDK clouds or a fresh Python reconstruction."""
import numpy as np
from PIL import Image

VERTEX_TYPE = np.dtype([("xyz", "<f4", 3), ("normal", "<f4", 3), ("rgb", "u1", 3)])
PROPERTIES = [*(b"property float " + key for key in (b"x", b"y", b"z", b"nx", b"ny", b"nz")),
              *(b"property uchar " + key for key in (b"red", b"green", b"blue"))]


def selected_cloud(paper, method, mask, depth_gate):
    """Return sorted native camera pixel IDs and XYZ in metres inside the working ROI."""
    with Image.open(paper / (method + "_xy_valid.png")) as image:
        valid = np.asarray(image) != 0
    if valid.shape != mask.shape:
        raise ValueError(f"{method} validity mask and ROI have different shapes")
    ids = np.flatnonzero(valid)
    path = paper / (method + ".ply")
    with path.open("rb") as stream:
        lines = []
        for line in stream:
            if line.strip() == b"end_header":
                break
            lines.append(line.strip())
        else:
            raise ValueError(f"Missing PLY header terminator in {path}")
        if (lines[:2] != [b"ply", b"format binary_little_endian 1.0"]
                or f"element vertex {len(ids)}".encode() not in lines
                or [s for s in lines if s.startswith(b"property ")] != PROPERTIES):
            raise ValueError(f"PLY layout or vertex count disagrees with the camera mask: {path}")
        vertices = np.fromfile(stream, dtype=VERTEX_TYPE)
    if len(vertices) != len(ids):
        raise ValueError(f"Unexpected number of PLY vertices in {path}")
    xyz = vertices["xyz"]
    selected = mask.ravel()[ids] & np.all(np.isfinite(xyz), axis=1)
    selected &= (xyz[:, 2] >= depth_gate[0]) & (xyz[:, 2] <= depth_gate[1])
    return ids[selected], xyz[selected]


def reconstructed_cloud(folder, method, mask, depth_gate):
    """Read the sparse camera coordinates and metre-valued XYZ produced by reconstruct.py."""
    path = folder / (method + ".npz")
    with np.load(path, allow_pickle=False) as cloud:
        xy = cloud["pixels_xy"]
        xyz = cloud["xyz_m"]
    if xy.ndim != 2 or xy.shape[1] != 2 or xyz.shape != (len(xy), 3) or xy.dtype.kind not in "iu":
        raise ValueError(f"Invalid sparse cloud layout in {path}")
    x, y = xy.T
    if np.any((x < 0) | (x >= mask.shape[1]) | (y < 0) | (y >= mask.shape[0])):
        raise ValueError(f"Pixel outside the camera image in {path}")
    ids = np.ravel_multi_index((y, x), mask.shape)
    if np.any(np.diff(ids) <= 0):
        raise ValueError(f"Expected unique row-major camera coordinates in {path}")
    inside = mask.ravel()[ids] & np.isfinite(xyz).all(axis=1)
    inside &= (xyz[:, 2] >= depth_gate[0]) & (xyz[:, 2] <= depth_gate[1])
    return ids[inside], xyz[inside]
