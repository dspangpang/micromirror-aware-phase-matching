"""Generate the shared phase measurements and the three coordinate solutions."""
from __future__ import annotations
from copy import deepcopy
import gc
import hashlib
import json
from pathlib import Path
import shutil
import time
import numpy as np
from PIL import Image
import io_utils
from capture import collect
from coordinates import mirror_positions
from decode import decode_sequence, recover_coordinates, normalise_recipe
from decode.neighbours import cell_indices
from evaluation.gwcam_geometry import fit_least_squares_plane
from planar_truth import prepare_truth
from simulation import camera_images, capture_info, sha
from triangulation import triangulate


def read(p): return json.loads(Path(p).read_text())

def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    temp.replace(p)

def immutable(p,value):
    if p.exists():
        if read(p)!=value: raise ValueError(f'Input changed: {p}')
    else: write(p,value)

def platform_labels(ref,phase_epsilon=1e-9,position_epsilon=1e-9):
    """All full diamond cells; natural iso-phase edges are explicitly excluded."""
    h,w=ref.shape
    cell=np.zeros((h,2*w),bool);centres=np.zeros((h,w),bool)
    edges=0;natural=0
    # Row blocks avoid allocating all million four-vertex cells simultaneously.
    for y0 in range(1,h-1,32):
        yy,xx=np.indices((min(32,h-1-y0),2*w));yy+=y0
        j,ids=cell_indices(xx.ravel(),yy.ravel(),ref.shape)
        uv=mirror_positions(ids,'actual');pp=ref.cell_phases(ids).transpose(0,2,1)
        delta=np.roll(uv,-1,axis=1)-uv
        flat=abs(pp-np.roll(pp,-1,axis=1))<=phase_epsilon
        isophase=abs(delta@ref.axes.T)<=position_epsilon
        meaningful=flat&~isophase
        finite=np.isfinite(pp).all((1,2))
        meaningful&=finite[:,None,None]
        edges+=int(meaningful.sum());natural+=int((flat&isophase&finite[:,None,None]).sum())
        marked=meaningful.any((1,2))
        cell[yy.ravel()[j],xx.ravel()[j]]=marked
        edge=meaningful.any(2)
        endpoints=edge|np.roll(edge,1,axis=1)
        selected=ids[endpoints];centres[selected[:,1],selected[:,0]]=True
    return cell,centres,dict(platform_edge_direction_records=edges,natural_isophase_records=natural,
        note='Shared edges are counted once for each adjacent cell; point and cell masks are deduplicated.')

def camera_platform(uv,cell):
    # Diamond cells become unit squares in a=(u+v)/2, b=(u-v)/2.
    a=np.floor((uv[:,0]+uv[:,1])/2).astype(int)
    b=np.floor((uv[:,0]-uv[:,1])/2).astype(int)
    x,y=a+b+1,a-b
    inside=(x>=0)&(x<cell.shape[1])&(y>=0)&(y<cell.shape[0])
    out=np.zeros(len(uv),bool);out[inside]=cell[y[inside],x[inside]]
    return out,inside

def error_stats(error,mask):
    v=np.asarray(error)[mask]
    if not len(v):return dict(n=0,rms=None,p95=None,maximum=None,bias=None)
    return dict(n=len(v),rms=float(np.sqrt(np.mean(v*v))),p95=float(np.quantile(abs(v),.95)),
                maximum=float(np.max(abs(v))),bias=float(np.mean(v)))

def summarize(predictions,truth_uv,platform,input_valid,cfg,truth_xyz=None):
    n=len(truth_uv); common=np.logical_and.reduce([v['valid'] for v in predictions.values()])
    report={}
    for label,region in dict(all=np.ones(n,bool),platform=platform,nonplatform=~platform).items():
        count=int(region.sum()); cm=region&common
        record=dict(pixels=count,input_invalid=int((region&~input_valid).sum()),common_valid=int(cm.sum()),methods={})
        for name,p in predictions.items():
            own=region&p['valid'];eligible=region&input_valid
            error=np.linalg.norm(p['projector_uv']-truth_uv,axis=-1)
            sc=p['solution_count']
            stats=dict(valid=int(own.sum()),coverage=float(own.sum()/count) if count else None,
                solver_none=int((eligible&(sc==0)).sum()),solver_multiple=int((eligible&(sc>1)).sum()),
                solver_overlap=int((eligible&(sc<0)).sum()),
                coordinate_error_native=dict(own=error_stats(error,own),common=error_stats(error,cm)),
                localized_fraction_of_population={str(t):float((own&(error<=t)).sum()/count) if count else None
                    for t in cfg['coordinate_tolerances_native']},
                accepted_above_tolerance={str(t):int((own&(error>t)).sum()) for t in cfg['coordinate_tolerances_native']})
            if truth_xyz is not None:
                dz=(p['xyz'][:,2]-truth_xyz[:,2])*1000
                stats['depth_error_mm']=dict(own=error_stats(dz,own),common=error_stats(dz,cm))
                if cm.sum()>=16:
                    points=p['xyz'][cm];fit=fit_least_squares_plane(points)
                    residual=(points-np.asarray(fit['point']))@np.asarray(fit['normal'])*1000
                    stats['plane_fit_rms_mm']=float(np.sqrt(np.mean(residual**2)))
                else:stats['plane_fit_rms_mm']=None
            record['methods'][name]=stats
        # Paired pointwise effects keep regressions visible.
        pairs={}
        for baseline in ('AnalyticFPP','ReferenceLUT'):
            ea=np.linalg.norm(predictions[baseline]['projector_uv']-truth_uv,axis=-1)
            eb=np.linalg.norm(predictions['FourNeighbour']['projector_uv']-truth_uv,axis=-1)
            delta=ea[cm]-eb[cm]
            pairs[baseline]=dict(improved=int((delta>1e-9).sum()),worse=int((delta < -1e-9).sum()),
                                equal=int((abs(delta)<=1e-9).sum()))
        record['four_neighbour_vs']=pairs;report[label]=record
    return report

def verify(folder,lock):
    receipt=read(folder/'receipt.json')
    if receipt['status']!='COMPLETE' or receipt['lock_sha256']!=lock:raise ValueError('Completed condition no longer matches inputs')
    for name,digest in receipt['products_sha256'].items():
        if sha(folder/name)!=digest:raise ValueError(f'Changed retained product {folder/name}')
    return receipt

def imaging(row,base,cfg,manifest,ref,cell,folder,lock,blender,output):
    if (folder/'receipt.json').exists():return verify(folder,lock)
    started=time.time();condition=row['id'];captures=output/'captures'/folder.parent.name/condition
    geometry=output/'calibration'/folder.parent.name/condition
    raw=captures/'raw';images=captures/'images'
    spec=base['targets']['Plane'];scene=deepcopy(base['scene'])
    scene['target']={k:spec[k] for k in ('center_world_m','scale','rotation_deg','material')}
    scene['target']['asset']=str(base['_models']/spec['asset'])
    scene['patterns']=dict(kind='files',files=[str(folder/'patterns'/f['file']) for f in manifest['frames']])
    immutable(folder/'scene.json',scene)
    if raw.exists():
        state,_,_,_=capture_info(raw)
        if state['source_scene_sha256']!=sha(folder/'scene.json') or state['sequence_sha256']!=sha(folder/'patterns/sequence.json'):
            raise ValueError('Existing capture has different inputs')
    else:
        print('CAPTURE',condition,len(manifest['frames']),flush=True)
        collect(folder/'scene.json',folder/'patterns/sequence.json',raw,simulator=base['_simulator'],
            blender_bin=blender,calibration_dir=geometry,sampling=base['sampling'])
    state,_,_,_=capture_info(raw)
    immutable(folder/'capture.json',state)
    # Single captured input shared by all three solvers. Same predeclared S2 frusta.
    full_truth=captures/'truth_full.npz'
    if not full_truth.exists():
        prepare_truth([raw],geometry,full_truth,target='Plane',spec=spec,reference={},parameters=row['parameters'],config=base)
    with np.load(full_truth,allow_pickle=False) as d:
        keep=d['valid'];truth={k:d[k][keep] for k in ('xyz','projector_uv','camera_xy')}
    del keep;gc.collect()
    plat,inside=camera_platform(truth['projector_uv'],cell)
    if not inside.all():raise ValueError('Truth ROI leaves the classified reference domain')
    # A deterministic per-pixel sensor pipeline; no additional noise or filtering.
    if images.exists():
        sensor=read(images/'sensor.json')
        if sensor['raw_receipt_sha256']!=sha(raw/'capture.json'):raise ValueError('Camera source changed')
        for frame in sensor['frames']:
            if sha(images/frame['file'])!=frame['sha256']:raise ValueError('Camera image changed')
    else:camera_images(raw,images,sigma_px=row['parameters']['sigma_c'],**base['sensor'])
    xy=truth['camera_xy'].astype(int);frames=[]
    for name in read(images/'files.json'):
        with Image.open(images/name) as im:frames.append(np.asarray(im)[xy[:,1],xy[:,0]])
    frames=np.stack(frames);phase_records=decode_sequence(frames,manifest,**base['quality'])
    phases=np.stack([p.absolute for p in phase_records],axis=-1)
    input_valid=np.logical_and.reduce([p.valid for p in phase_records])
    input_hash=hashlib.sha256(memoryview(frames)).hexdigest();del frames,phase_records
    cal=io_utils.load_calibration(geometry/'calibration.json',projector_mapping=geometry/'projector_mapping.json')
    pred={}
    for name,recipe in cfg['methods'].items():
        print('RECOVER',condition,name,len(phases),flush=True)
        r=recover_coordinates(phases,manifest,recipe=recipe,reference=ref,mask=input_valid)
        g=triangulate(truth['camera_xy'],cal.projector_pixels(r.uv,'diamond_dmd'),**cal.kwargs(),mask=r.valid)
        pred[name]=dict(projector_uv=r.uv,solution_count=r.solution_count,valid=g.valid,xyz=g.xyz)
        io_utils.save_arrays(folder/(name+'.npz'),**pred[name],length_unit=np.asarray('meter'),
            coordinate_domain=np.asarray('diamond_dmd'),coordinate_frame=np.asarray('camera'),
            recipe_json=np.asarray(json.dumps(normalise_recipe(recipe),sort_keys=True)))
    report=summarize(pred,truth['projector_uv'],plat,input_valid,cfg,truth['xyz'])
    write(folder/'imaging.json',report)
    # Compact selected-pixel truth and labels let all saved errors be recomputed.
    io_utils.save_arrays(folder/'truth.npz',**truth,platform=plat,input_valid=input_valid,
        phases=phases,length_unit=np.asarray('meter'),coordinate_domain=np.asarray('diamond_dmd'),coordinate_frame=np.asarray('camera'))
    for name in ('calibration.json','projector_mapping.json'):shutil.copyfile(geometry/name,folder/name)
    immutable(folder/'sensor.json',read(images/'sensor.json'))
    products=[p for p in folder.iterdir() if p.is_file() and p.name not in ('receipt.json',)]
    products+=sorted((folder/'patterns').iterdir())
    receipt=dict(status='COMPLETE',condition=row,lock_sha256=lock,seconds=time.time()-started,
        frame_count=len(manifest['frames']),device=state['effective_sampling']['device'],
        same_input_array_sha256=input_hash,replicates=1,
        products_sha256={str(p.relative_to(folder)):sha(p) for p in products})
    write(folder/'receipt.json',receipt);verify(folder,lock)
    # Only this study's verified intermediate captures are removed.
    # Keep the generated camera frames with the result.
    return receipt
