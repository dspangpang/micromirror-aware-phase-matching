"""Sampling and geometry of the published plane experiment."""
import math
from copy import deepcopy
import numpy as np
from io_utils import matrix

PARAMETER_TAGS = {'period_mm': 'period', 'angle_deg': 'angle', 'sigma_p': 'sigma_p', 'sigma_c': 'sigma_c', 'fc_mm': 'fc', 'fp_mm': 'fp'}

def tag(value):return format(float(value),'.12g').replace('-','m').replace('.','p')

def conditions(c):
    baseline=deepcopy(c['baseline']);rows=[dict(id='baseline',parameters=baseline)]
    for key,values in c['sweeps'].items():
        rows.extend(dict(id=PARAMETER_TAGS[key]+'_'+tag(value),parameters={**baseline,key:value}) for value in values if value!=baseline[key])
    for row in rows:
        row['raw_source']='baseline' if row['id'].startswith('sigma_c_') else row['id']
        p=row['parameters'];row['pattern_key']='T'+tag(p['period_mm'])+'_A'+tag(p['angle_deg'])
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('Condition IDs collide')
    return rows

def pattern_config(c,p):
    # One native coordinate step is sqrt(1/2) carrier pixel for the public +45 mapping.
    native_pitch_um=c['scene']['projector']['pixel_pitch_um']/math.sqrt(2)
    period=p['period_mm']*1000/native_pitch_um
    return dict(width=c['scene']['projector']['resolution'][0],height=c['scene']['projector']['resolution'][1],
        coordinate_domain='diamond_dmd',groups=[dict(angle_deg=a,period_px=period) for a in (p['angle_deg']-90,p['angle_deg'])])

def points_for(scene,cal):
    kc=matrix(cal['devices']['camera_000']['K']);rc=matrix(cal['devices']['camera_000']['world_to_device']);kp=matrix(cal['devices']['Projector']['K']);rp=matrix(cal['devices']['Projector']['world_to_device'])
    rng=np.random.default_rng(4107)
    world=np.c_[rng.uniform(.055,.085,256),rng.uniform(-.015,.015,256),np.zeros(256)]
    c=(world@rc[:,:3].T+rc[:,3])@kc.T;xy=np.rint(c[:,:2]/c[:,2:]).astype(int)
    rays=np.c_[xy,np.ones(len(xy))]@np.linalg.inv(kc).T
    world=(rays*.25-rc[:,3])@rc[:,:3]
    p=(world@rp[:,:3].T+rp[:,3])@kp.T;uv=p[:,:2]/p[:,2:]
    linear=kp[:2,:2]@rp[:2,:3]@rc[:,:3].T[:,:2]@np.linalg.inv(kc[:2,:2])
    return xy,uv,linear

def clipped_area(vertices, half):
    """Area of a diamond clipped by a camera pixel, in pixel-centred coordinates."""
    polygon = list(vertices)
    for axis, sign in ((0, 1), (0, -1), (1, 1), (1, -1)):
        clipped = []
        for a, b in zip(polygon, polygon[1:] + polygon[:1]):
            da, db = half - sign*a[axis], half - sign*b[axis]
            if da >= 0:
                clipped.append(a)
            if (da >= 0) != (db >= 0):
                clipped.append(a + da/(da-db)*(b-a))
        polygon = clipped
        if len(polygon) < 3:
            return 0.
    v = np.asarray(polygon)
    return float(abs(np.sum(v[:, 0]*np.roll(v[:, 1], -1) -
                            v[:, 1]*np.roll(v[:, 0], -1)))/2)

def zero_blur_response(k, points, h):
    """Exact diamond/box intersections avoid a truncated zero-blur Fourier series."""
    vertices = np.array([[1., 0], [0, 1], [-1, 0], [0, -1]])
    out, partition_error = [], 0.
    for point in points:
        reach = 1 + h/2
        low, high = np.ceil(point-reach).astype(int), np.floor(point+reach).astype(int)
        total, area_sum = 0j, 0.
        for x in range(low[0], high[0]+1):
            for y in range(low[1], high[1]+1):
                if (x-y) % 2:
                    continue
                center = np.array([x, y])
                area = clipped_area(vertices + center-point, h/2)
                total += area*np.exp(1j*(k@center))
                area_sum += area
        partition_error = max(partition_error, abs(area_sum/h**2-1))
        out.append(total/h**2)
    if partition_error > 1e-10:
        raise AssertionError('Diamond support does not partition the camera pixel')
    return np.asarray(out), partition_error

def spectral(k, points, sigma, h, rotation, order):
    import itertools
    uv=np.array(list(itertools.product(range(-order,order+1),repeat=2)),float)
    reciprocal=np.pi*np.column_stack((uv[:,0]+uv[:,1],uv[:,0]-uv[:,1]))
    omega=k+reciprocal
    support=np.sinc((omega[:,0]+omega[:,1])/(2*np.pi))*np.sinc((omega[:,0]-omega[:,1])/(2*np.pi))
    theta=np.deg2rad(rotation);pixel_axes=np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])
    aperture=np.prod(np.sinc((omega@pixel_axes.T)*h/(2*np.pi)),axis=1)
    coeff=support*aperture*np.exp(-.5*sigma*sigma*np.sum(omega*omega,axis=1))
    return np.exp(1j*(points@omega.T))@coeff
