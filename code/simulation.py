"""Public simulation I/O: linear EXR, camera-only PSF, and calibrated truth.

These adapters do not render, decode phases, fit surfaces or invoke SDK tools.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
import io_utils


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def read_exr(path):
    """Public BW EXR contract: top-left rows, scalar Z/V/Y or identical RGB."""
    import OpenEXR
    with OpenEXR.File(str(path), separate_channels=True) as image:
        if len(image.parts) != 1:
            raise ValueError('Expected a single-part scalar EXR')
        channels = image.channels()
        name = next((key for key in ('Z','V','Y','R') if key in channels), None)
        if name is None:
            raise ValueError(f'No scalar channel in {path}')
        pixels = np.asarray(channels[name].pixels, dtype=np.float32)
        if pixels.ndim != 2 or not pixels.size:
            raise ValueError(f'Expected a nonempty scalar EXR: {path}')
        if name == 'R' and all(key in channels for key in ('G','B')):
            if not all(np.array_equal(pixels, channels[key].pixels) for key in ('G','B')):
                raise ValueError('RGB radiance is not an explicit scalar camera image')
        return pixels.copy()


def capture_info(directory):
    """Read a completed capture and verify its manifest and ordered frames."""
    directory = Path(directory)
    receipt = json.loads((directory/'capture.json').read_text())
    if receipt['status'] != 'COMPLETE' or sha(directory/'files.json') != receipt['files_sha256']:
        raise ValueError(f'Capture is incomplete or its frame list changed: {directory}')
    manifest = directory/receipt['render_manifest']
    if sha(manifest) != receipt['render_manifest_sha256']:
        raise ValueError('Render manifest changed after capture')
    record = json.loads(manifest.read_text())
    if record['status'] != 'COMPLETE':
        raise ValueError('Render is not complete')
    names = json.loads((directory/'files.json').read_text())
    if len(names) != receipt['frame_count'] or not names:
        raise ValueError('Capture frame count differs from its sequence')
    records = {}
    for group in record['artifacts'].values():
        if isinstance(group, list):
            records.update({item['path']:item for item in group
                if isinstance(item,dict) and 'path' in item and 'sha256' in item})
    return receipt, manifest.parent, [directory/name for name in names], records


def camera_images(raw, output, *, sigma_px, boundary='reflect', truncate=4., gain=255., noise=False):
    """Linear EXR -> camera PSF -> one fixed Mono8 quantization, frame by frame."""
    from scipy.ndimage import gaussian_filter
    raw, output = Path(raw), Path(output)
    if output.exists():
        raise FileExistsError(f'Choose a new camera-image directory: {output}')
    if (not np.isfinite(sigma_px) or sigma_px < 0 or boundary not in ('reflect','mirror','constant')
            or not np.isfinite(truncate) or truncate <= 0 or gain != 255. or noise is not False):
        raise ValueError('Use a finite camera sigma, explicit boundary, gain=255 and noise=false')
    receipt, render, names, records = capture_info(raw)
    output.mkdir(parents=True)
    state = dict(schema='diamond-dmd.camera-images.v1', status='RUNNING', sigma_px=sigma_px,
        boundary=boundary, truncate=truncate, gain=gain, noise=False,
        raw_receipt_sha256=sha(raw/'capture.json'), code_sha256=sha(__file__), sources={}, frames=[])
    try:
        shape = None
        for index, png in enumerate(names):
            source = png.with_name('camera_000_float.exr')
            digest = sha(source)
            expected = records.get(source.relative_to(render).as_posix())
            if expected is None or digest != expected['sha256']:
                raise ValueError(f'Missing or altered float-radiance artifact: {source}')
            radiance = read_exr(source).astype(np.float64)
            if not np.isfinite(radiance).all() or (shape is not None and radiance.shape != shape):
                raise ValueError('Nonfinite radiance or inconsistent camera image dimensions')
            shape = radiance.shape
            if sigma_px > 0:
                radiance = gaussian_filter(radiance, sigma_px, mode=boundary, truncate=truncate)
            frame = f'proj_{index:05d}.png'
            Image.fromarray(np.rint(np.clip(radiance,0,1)*gain).astype(np.uint8)).save(output/frame)
            state['sources'][str(source.resolve())] = digest
            state['frames'].append(dict(file=frame, sha256=sha(output/frame),
                clipped_low=int((radiance<0).sum()), clipped_high=int((radiance>1).sum())))
        write(output/'files.json', [item['file'] for item in state['frames']])
        state.update(status='COMPLETE', image_shape=list(shape), files_sha256=sha(output/'files.json'))
    except Exception as error:
        state.update(status='FAILED', reason=str(error))
        raise
    finally:
        write(output/'sensor.json', state)
    return state


def depth_geometry(depth, calibration_path, mapping_path):
    """Unchanged public Blender axial Z pass -> camera XYZ and native projector UV."""
    calibration = io_utils.load_calibration(calibration_path, projector_mapping=mapping_path)
    if np.any(calibration.camera_distortion) or np.any(calibration.projector_distortion):
        raise ValueError('Blender truth adapter requires the public pinhole calibration')
    depth = np.asarray(depth, float)
    if depth.ndim != 2:
        raise ValueError('Depth must be a full-frame axial Z image')
    raw = json.loads(Path(calibration_path).read_text())
    camera = raw['devices'][raw['reference_camera']]
    if camera['image_size'] != [depth.shape[1],depth.shape[0]]:
        raise ValueError('Depth dimensions disagree with camera calibration')
    y,x = np.indices(depth.shape)
    xy = np.stack((x,y),axis=-1)
    rays = np.stack((x,y,np.ones(depth.shape)),axis=-1) @ np.linalg.inv(calibration.camera_matrix).T
    xyz = rays*depth[...,None]
    transform = calibration.T_cam_to_projector
    p = xyz @ transform[:3,:3].T+transform[:3,3]
    projected = p @ calibration.projector_matrix.T
    with np.errstate(divide='ignore',invalid='ignore'):
        carrier = projected[...,:2]/projected[...,2:3]
    native = np.concatenate((carrier,np.ones(depth.shape+(1,))),axis=-1) @ np.linalg.inv(calibration.native_to_projector).T
    native = native[...,:2]/native[...,2:3]
    rt = io_utils.matrix(camera['world_to_device'])
    world = (xyz-rt[:,3]) @ rt[:,:3]
    valid = np.isfinite(xyz).all(-1)&(depth>0)&(depth<1e8)&np.isfinite(native).all(-1)&(p[...,2]>0)
    return calibration, dict(camera_xy=xy, xyz=xyz, projector_uv=native, valid=valid,
        coordinate_domain=np.asarray('diamond_dmd'), coordinate_frame=np.asarray('camera'), length_unit=np.asarray('meter')), world
