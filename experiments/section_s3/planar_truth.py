"""Construct the calibrated plane truth and the common field of view."""
from pathlib import Path
import json
import numpy as np
import io_utils
from simulation import read_exr, capture_info, depth_geometry, sha

def rotation(angles):
    x,y,z = np.deg2rad(angles)
    rx=np.array([[1,0,0],[0,np.cos(x),-np.sin(x)],[0,np.sin(x),np.cos(x)]])
    ry=np.array([[np.cos(y),0,np.sin(y)],[0,1,0],[-np.sin(y),0,np.cos(y)]])
    rz=np.array([[np.cos(z),-np.sin(z),0],[np.sin(z),np.cos(z),0],[0,0,1]])
    return rz@ry@rx

def component_labels(target, world, spec, reference, options):
    local=(world-np.asarray(spec['center_world_m'])) @ rotation(spec['rotation_deg'])/spec['scale']
    labels=np.full(world.shape[:-1],-1,np.int8)
    tolerance=options['surface_tolerance_m']/spec['scale']
    if target != "Plane":
        raise ValueError("The angle experiment uses the registered plane")
    labels[np.abs(local[...,1]) <= tolerance] = 0
    return labels

def prepare_truth(raws, calibration_dir, output, *, target, spec, reference, parameters, config):
    """Create fixed truth masks from one input or an identical-depth capture pair."""
    output=Path(output); calibration_dir=Path(calibration_dir)
    if output.exists():
        raise FileExistsError(f'Choose a new truth path: {output}')
    depths=[]; inputs={}
    for raw in raws:
        _,render,names,records=capture_info(raw)
        source=names[0].with_name('camera_000_depth.exr')
        digest=sha(source); recorded=records.get(source.relative_to(render).as_posix())
        if recorded is None or recorded['sha256']!=digest:
            raise ValueError('Depth truth does not match its render manifest')
        depths.append(read_exr(source));inputs[str(source)]=digest
    if len(depths) not in (1,2) or (len(depths)==2 and not np.array_equal(depths[0],depths[1],equal_nan=True)):
        raise ValueError('Use one shared input or two schemes with identical camera depth truth')
    calibration_path=calibration_dir/'calibration.json'; mapping_path=calibration_dir/'projector_mapping.json'
    with np.errstate(invalid='ignore',divide='ignore'):
        cal,arrays,world=depth_geometry(depths[0],calibration_path,mapping_path)
        xy=arrays['camera_xy']; xyz=arrays['xyz']; h,w=depths[0].shape
        fc_max=max([config['baseline']['fc_mm'],*config['sweeps']['fc_mm']])
        fp_max=max([config['baseline']['fp_mm'],*config['sweeps']['fp_mm']])
        c=cal.camera_matrix[:2,2]
        camera_max=(xy-c)*(fc_max/parameters['fc_mm'])+c
        kp=cal.projector_matrix.copy();kp[:2,:2]*=fp_max/parameters['fp_mm']
        t=cal.T_cam_to_projector; p=(xyz@t[:3,:3].T+t[:3,3])@kp.T
        carrier=p[...,:2]/p[...,2:3]
        native=np.concatenate((carrier,np.ones(depths[0].shape+(1,))),axis=-1)@np.linalg.inv(cal.native_to_projector).T
        native=native[...,:2]/native[...,2:3]
        b=config['evaluation']['camera_border_px'];g=config['evaluation']['projector_border_native_px']
        pw,ph=config['scene']['projector']['resolution']
        roi=arrays['valid']&(camera_max[...,0]>=b)&(camera_max[...,0]<w-b)
        roi&=(camera_max[...,1]>=b)&(camera_max[...,1]<h-b)
        roi&=(native[...,0]>=g)&(native[...,0]<2*pw-g)&(native[...,1]>=g)&(native[...,1]<ph-g)
        labels=component_labels(target,world,spec,reference,config['evaluation'])
    roi&=labels>=0
    count = 1
    counts=[int(np.count_nonzero(roi&(labels==i))) for i in range(count)]
    if min(counts)<config['evaluation']['minimum_component_points']:
        raise ValueError(f'Predetermined S2 region has insufficient visible points: {target}: {counts}')
    arrays.update(valid=roi,component_labels=np.where(roi,labels,-1),
        xyz=np.where(roi[...,None],arrays['xyz'],np.nan),
        projector_uv=np.where(roi[...,None],arrays['projector_uv'],np.nan),
        source_depth_sha256=np.asarray(json.dumps(inputs,sort_keys=True)),
        calibration_sha256=np.asarray(sha(calibration_path)),projector_mapping_sha256=np.asarray(sha(mapping_path)))
    io_utils.save_arrays(output,**arrays)
    return counts
