"""Image/manifest adapters. Algorithms accept arrays and do not use this module."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
from PIL import Image
from patterns import Sequence


def source_files():
    """Package-owned sources, including when installed into site-packages."""
    root = Path(__file__).resolve().parent
    modules = ('patterns', 'coordinates', 'triangulation', 'io_utils', 'cli',
               'compare', 'evaluate', 'capture', 'verify', 'simulation', 'blender_capture', 'theory_checks', 'result_storage')
    files = [root/(name+'.py') for name in modules if (root/(name+'.py')).is_file()]
    for name in ('decode', 'evaluation'):
        files.extend((root/name).rglob('*.py'))
    return sorted(files)


def save_sequence(sequence, directory):
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Use a new empty pattern directory: {directory}")
    directory.mkdir(parents=True,exist_ok=True)
    manifest=json.loads(json.dumps(sequence.manifest))
    for index,(frame,item) in enumerate(zip(sequence.frames,manifest['frames'])):
        path=directory/f'proj_{index:05d}.bmp'
        Image.fromarray(frame).save(path)
        item.update(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    path=directory/'sequence.json'
    path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    return path


def read_manifest(path):
    """Read this package's sequence.json or an SDK complementary-Gray code-config.json."""
    value=json.loads(Path(path).read_text())
    if value.get('schema')=='diamond-dmd.complementary-gray.v1':
        return value
    if value.get('encoding_mode')!='gray_code_assisted_phase_shift' or value.get('phase_shift_steps')!=4:
        raise ValueError("Expected four-step complementary-Gray sequence metadata")
    groups=[]
    for ref in value['phase_references']:
        groups.append(dict(angle_deg=ref['phase_gradient_deg'],axis=[ref['axis_x'],ref['axis_y']],
            period_px=ref['phase_period_px'],projection_origin=ref['min_projection'],
            max_projection=ref['max_projection'],pattern_design=ref.get('generation_layout',ref['pattern_design']),
            gray_bits=ref['gray_code_bit'],start=ref['image_start_index'],count=ref['image_count']))
    sequence=value['pattern_sequence']
    indices=[item['image_index'] for item in sequence]
    if indices!=list(range(len(sequence))):
        raise ValueError("SDK frame indices must be consecutive and ordered")
    domain=value.get('projector_coord_domain',value.get('projector',{}).get('coord_domain'))
    if domain not in ('diamond_dmd','rect_dmd'):
        raise ValueError("SDK manifest must declare its projector coordinate domain")
    return dict(schema='diamond-dmd.complementary-gray.v1',phase_shift_steps=4,
        coordinate_domain=domain,groups=groups,
        black_index=value['black_reference_image_index'],white_index=value['white_reference_image_index'],
        frames=[dict(file=item.get('image_path',f'proj_{index:05d}.bmp'),kind=item['kind']) for index,item in enumerate(sequence)])


def load_frames(directory, manifest, *, filenames=None, verify_hashes=False):
    """Use explicit order; filenames maps projector frame indices to capture files.

    Camera image dimensions may differ from projector image dimensions.
    Hash verification is intended for the original digital reference patterns.
    """
    directory=Path(directory)
    names=filenames if filenames is not None else [item.get('file',f'proj_{i:05d}.bmp') for i,item in enumerate(manifest['frames'])]
    if len(names)!=len(manifest['frames']):
        raise ValueError("Capture file list must have exactly the manifest's frame count")
    arrays=[]
    for name,item in zip(names,manifest['frames']):
        path=directory/name
        if verify_hashes and 'sha256' in item and hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError(f"Pattern SHA-256 mismatch: {path}")
        with Image.open(path) as image:
            array=np.array(image)
        if array.ndim!=2 or array.dtype!=np.uint8:
            raise ValueError(f"Expected an 8-bit grayscale frame: {path}")
        if arrays and array.shape!=arrays[0].shape:
            raise ValueError("All camera frames must have the same image size")
        arrays.append(array)
    return np.stack(arrays)


def matrix(value):
    if isinstance(value,dict):
        return np.asarray(value['data'],float).reshape(value['rows'],value['cols'])
    return np.asarray(value,float)


@dataclass
class Calibration:
    camera_matrix: np.ndarray
    projector_matrix: np.ndarray
    T_cam_to_projector: np.ndarray
    camera_distortion: np.ndarray
    projector_distortion: np.ndarray
    length_unit: str
    projector_coordinate_domain: str | None = None
    native_to_projector: np.ndarray | None = None

    def kwargs(self):
        return {name:getattr(self,name) for name in ('camera_matrix','projector_matrix',
            'T_cam_to_projector','camera_distortion','projector_distortion')}

    def projector_pixels(self, uv, coordinate_domain):
        """Explicitly bridge decoded coordinates to this calibration's raster."""
        uv = np.asarray(uv, float)
        if uv.shape[-1:] != (2,):
            raise ValueError('Projector coordinates must have shape (...,2)')
        if self.projector_coordinate_domain == 'blender_projector_raster':
            if coordinate_domain == 'blender_projector_raster':
                return uv
            if coordinate_domain != 'diamond_dmd' or self.native_to_projector is None:
                raise ValueError('Diamond UV requires --projector-mapping (inputs/dmd_mapping.json) with public Blender calibration')
            xy1 = np.concatenate((uv, np.ones(uv.shape[:-1]+(1,))), axis=-1)
            mapped = xy1 @ self.native_to_projector.T
            return mapped[..., :2] / mapped[..., 2:3]
        if self.projector_coordinate_domain and coordinate_domain != self.projector_coordinate_domain:
            raise ValueError('Projector coordinate domain disagrees with calibration')
        return uv


def load_calibration(path, *, length_unit=None, camera=None, projector=None, projector_mapping=None):
    """Canonical JSON, SDK res.json, or public dmd-sim.calibration.v1.

    Unitless SDK matrices require an explicit length_unit; output XYZ is never
    silently scaled. Public simulator device poses use metres.
    """
    value=json.loads(Path(path).read_text())
    unit=value.get('length_unit',value.get('translation_unit'))
    if value.get('schema')=='dmd-sim.calibration.v1':
        if value.get('translation_unit')!='meter' or value.get('pixel_coordinate_contract')!='opencv_integer_centers_v1':
            raise ValueError("Unsupported simulator calibration units/pixel convention")
        devices=value['devices']
        camera=camera or value['reference_camera']
        if projector is None:
            projector=value.get('camera_projectors',{}).get(camera)
        if projector is None:
            candidates=[name for name,device in devices.items() if device['kind']=='projector']
            if len(candidates)!=1: raise ValueError("Select a projector explicitly")
            projector=candidates[0]
        c,p=devices[camera],devices[projector]
        if c['kind']!='camera' or p['kind']!='projector': raise ValueError("Incorrect device kinds")
        tc,tp=np.eye(4),np.eye(4)
        tc[:3]=matrix(c['world_to_device']); tp[:3]=matrix(p['world_to_device'])
        result=Calibration(matrix(c['K']),matrix(p['K']),tp @ np.linalg.inv(tc),
            matrix(c.get('distortion',[])),matrix(p.get('distortion',[])),unit,
            value.get('projector_coordinate_domain'))
        if result.projector_coordinate_domain != 'blender_projector_raster':
            raise ValueError('Public calibration must declare blender_projector_raster')
        if projector_mapping is not None:
            mapping = json.loads(Path(projector_mapping).read_text())
            if mapping.get('schema') != 'dmd-sim.diamond-carrier.v1':
                raise ValueError('Expected dmd-sim.diamond-carrier.v1 mapping')
            h = np.asarray(mapping['native_to_carrier_homography'], float)
            inverse = np.asarray(mapping['carrier_to_native_homography'], float)
            if (h.shape != (3,3) or inverse.shape != (3,3) or not np.isfinite(h).all()
                    or not np.isfinite(inverse).all() or not np.allclose(h[2], [0,0,1])
                    or not np.allclose(h @ inverse, np.eye(3), rtol=1e-10, atol=1e-10)):
                raise ValueError('Invalid native/carrier coordinate transforms')
            if mapping.get('carrier_texture_size_wh') != p['image_size']:
                raise ValueError('Mapping raster size disagrees with projector calibration')
            result.native_to_projector = h
    elif 'camera_intrinsic_matrix' in value:
        result=Calibration(matrix(value['camera_intrinsic_matrix']),matrix(value['dlp_intrinsic_matrix']),
            matrix(value['T_cam_2_proj']),matrix(value.get('camera_distortion',[])),
            matrix(value.get('dlp_distortion',[])),unit)
    else:
        result=Calibration(matrix(value['camera_matrix']),matrix(value['projector_matrix']),
            matrix(value['T_cam_to_projector']),matrix(value.get('camera_distortion',[])),
            matrix(value.get('projector_distortion',[])),unit)
    if value.get('schema') != 'dmd-sim.calibration.v1':
        if projector_mapping is not None:
            raise ValueError('projector_mapping applies only to public Blender calibration')
        result.projector_coordinate_domain = value.get('projector_coordinate_domain')
    if length_unit is not None:
        if unit is not None and unit!=length_unit: raise ValueError("Explicit unit disagrees with calibration metadata")
        result.length_unit=length_unit
    if result.length_unit not in ('meter','millimeter'):
        raise ValueError("Specify length_unit='meter' or 'millimeter' for unitless calibration")
    return result


def save_arrays(path, **arrays):
    """Refuse overwrites of previous experiment products."""
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as stream:
        np.savez_compressed(stream,**arrays)
