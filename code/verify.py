"""Numerical reproduction check, without Blender rendering or paper collection.

The independent oracles are known mirror centres, projected 3-D points and an
exact plane. --simulator additionally prepares the public render inputs only.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import numpy as np
import io_utils
from patterns import generate_matched
from coordinates import mirror_centres
from decode import decode_sequence, PhaseReference, recover_coordinates
from triangulation import triangulate


def verify(output, *, simulator=None):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Choose a new verification directory: {output}')
    output.mkdir(parents=True)
    groups = [dict(angle_deg=15, period_px=16), dict(angle_deg=105, period_px=16)]
    sequences = generate_matched(48, 32, groups)
    checks = {}
    for name, sequence in sequences.items():
        manifest_path = io_utils.save_sequence(sequence, output/'patterns'/name)
        manifest = io_utils.read_manifest(manifest_path)
        frames = io_utils.load_frames(manifest_path.parent, manifest, verify_hashes=True)
        decoded = decode_sequence(frames, manifest)
        phase = np.stack([r.absolute for r in decoded], axis=-1)
        mask = np.logical_and.reduce([r.valid for r in decoded])
        reference = PhaseReference.from_frames(frames, manifest)
        result = recover_coordinates(phase, manifest,
            recipe=dict(method='fpp' if name == 'nominal' else 'four_neighbour'), reference=reference, mask=mask)
        truth = mirror_centres(32, 48, mode='nominal' if name == 'nominal' else 'actual')
        interior = np.zeros((32,48), bool); interior[2:-2, 2:-2] = True
        valid = result.valid & interior
        if valid.sum() != interior.sum():
            raise AssertionError(f'{name}: missing ideal interior pixels')
        error = float(np.linalg.norm(result.uv[valid]-truth[valid], axis=-1).max())
        if error > .05:
            raise AssertionError(f'{name}: ideal coordinate error exceeds 0.05 native pixel')
        checks[name] = dict(frames=len(frames), pixels=int(valid.sum()), max_uv_error_px=error, tolerance_px=.05)
    # Independent projection oracle: Xp=R*Xc+t, followed by pinhole K and a known carrier affine.
    k = np.array([[200.,0,7.5],[0,200.,5.5],[0,0,1.]])
    kp = np.array([[180.,0,47.5],[0,180.,31.5],[0,0,1.]])
    angle = .3
    rotation = np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1.]])
    transform = np.eye(4); transform[:3,:3] = rotation; transform[:3,3] = [-.03,0,0]
    y,x = np.indices((12,16)); xy = np.stack((x,y), axis=-1).astype(float)
    rays = np.concatenate((xy,np.ones((12,16,1))), axis=-1) @ np.linalg.inv(k).T
    xyz = rays * .6
    projected = (xyz @ rotation.T+transform[:3,3]) @ kp.T
    carrier = projected[...,:2]/projected[...,2:3]
    h = np.array([[.5,-.5,20],[.5,.5,0],[0,0,1.]])
    native = np.concatenate((carrier,np.ones((12,16,1))), axis=-1) @ np.linalg.inv(h).T
    calibration_path, mapping_path = output/'calibration.json', output/'projector_mapping.json'
    calibration_path.write_text(json.dumps(dict(schema='dmd-sim.calibration.v1', translation_unit='meter',
        pixel_coordinate_contract='opencv_integer_centers_v1', projector_coordinate_domain='blender_projector_raster',
        reference_camera='camera_000', devices={
            'camera_000':dict(kind='camera',K=k.tolist(),world_to_device=np.eye(4)[:3].tolist(),image_size=[16,12]),
            'Projector':dict(kind='projector',K=kp.tolist(),world_to_device=transform[:3].tolist(),image_size=[96,64])})))
    mapping_path.write_text(json.dumps(dict(schema='dmd-sim.diamond-carrier.v1', carrier_texture_size_wh=[96,64],
        native_to_carrier_homography=h.tolist(), carrier_to_native_homography=np.linalg.inv(h).tolist())))
    calibration = io_utils.load_calibration(calibration_path, projector_mapping=mapping_path)
    geometry = triangulate(xy, calibration.projector_pixels(native[...,:2], 'diamond_dmd'), **calibration.kwargs())
    error = float(np.max(np.linalg.norm(geometry.xyz-xyz,axis=-1)))
    if not geometry.valid.all() or error > 1e-10:
        raise AssertionError('Native/carrier/calibration triangulation failed its known-geometry oracle')
    try:
        io_utils.load_calibration(calibration_path).projector_pixels(native[...,:2], 'diamond_dmd')
    except ValueError:
        pass
    else:
        raise AssertionError('Missing native/carrier mapping must be rejected')
    checks['triangulation'] = dict(pixels=int(geometry.valid.sum()), max_xyz_error_m=error, tolerance_m=1e-10,
                                   missing_mapping_rejected=True)
    io_utils.save_arrays(output/'known_correspondences.npz', camera_xy=xy,
        projector_uv=native[...,:2], valid=np.ones((12,16),bool), coordinate_domain=np.asarray('diamond_dmd'))
    io_utils.save_arrays(output/'known_xyz.npz', xyz=xyz, valid=np.ones((12,16),bool),
        camera_xy=xy, coordinate_frame=np.asarray('camera'), length_unit=np.asarray('meter'))
    from evaluation.gwcam_geometry import evaluate_gauge_geometry
    py,px = np.meshgrid(np.arange(6.),np.arange(8.))
    points = np.column_stack((px.ravel(),py.ravel(),600+px.ravel()*.1+py.ravel()*.2))
    metrics,_ = evaluate_gauge_geometry(points, 'plane', roi_count=len(points), population='All')
    if metrics['retained_count'] != len(points) or metrics['rms_mm'] > 1e-8:
        raise AssertionError('All-population exact-plane evaluation failed')
    checks['plane_evaluation'] = dict(points=len(points), rms_mm=metrics['rms_mm'], tolerance_mm=1e-8)
    if simulator:
        from capture import collect
        scene = dict(schema='dmd-sim.scene.v1',
            camera=dict(resolution=[64,48],pixel_pitch_um=40.,focal_length_mm=10.,position_m=[.1,0,.65],look_at_m=[0,0,0]),
            projector=dict(type='diamond',resolution=[48,32],pixel_pitch_um=40.,focal_length_mm=6.,position_m=[-.1,0,.65],look_at_m=[0,0,0]),
            patterns=dict(kind='sinusoidal',period_px=16.,phase_steps=4,axis='x'),
            target=dict(primitive=dict(shape='plane',size_m=[.2,.2,.002]),center_world_m=[0,0,0]),
            render=dict(samples=1,use_gpu=False,projector_texture_interpolation='Closest',projector_psf=dict(
                model='gaussian',sigma_px=1.,subsamples_per_pixel=32,boundary='constant',sigma_unit='carrier_pixel')))
        scene_path=output/'scene.json';scene_path.write_text(json.dumps(scene))
        for name in sequences:
            receipt = collect(scene_path, output/'patterns'/name/'sequence.json', output/'prepared'/name,
                              simulator=simulator, prepare_only=True)
            if receipt['status'] != 'PREPARED':
                raise AssertionError('Public scene preparation did not finish')
        checks['public_simulator'] = dict(status='PREPARED', rendering_started=False)
    report = dict(status='PASS', scope='Numerical and optional preparation check; not paper-data reacquisition',
        python=sys.version, versions={name:importlib.metadata.version(name) for name in ('numpy','Pillow','scipy')},
        checks=checks, source_sha256={str(p.relative_to(Path(__file__).parent)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in io_utils.source_files()})
    (output/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--simulator', type=Path, help='Also prepare render inputs; does not start Blender')
    args = parser.parse_args()
    print(json.dumps(verify(args.output, simulator=args.simulator),indent=2))


if __name__ == '__main__':
    main()
