"""Reusable camera/projector triangulation. No phase decoder is imported.

T maps camera XYZ to projector XYZ; outputs are in the camera frame and use
the same length unit as T's translation. The SDK Euclidean least-squares
equations are solved by SVD (not homogeneous OpenCV triangulatePoints).
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class TriangulationResult:
    xyz: np.ndarray
    valid: np.ndarray
    equation_residual: np.ndarray


def _intrinsic(value):
    k = np.asarray(value,float)
    if k.shape != (3,3) or not np.isfinite(k).all() or k[0,0] <= 0 or k[1,1] <= 0 or not np.allclose(k[2],[0,0,1]):
        raise ValueError("Expected a finite invertible pinhole intrinsic matrix")
    if abs(np.linalg.det(k)) < 1e-15:
        raise ValueError("Singular intrinsic matrix")
    return k


def undistort(pixels, intrinsic, distortion=None):
    """OpenCV Brown/rational convention: k1,k2,p1,p2[,k3[,k4,k5,k6]].

    Five inverse iterations match OpenCV undistortPoints' default. For other
    distortion models supply normalized coordinates to triangulate_normalized.
    """
    xy, k = np.asarray(pixels,float), _intrinsic(intrinsic)
    homogeneous = np.concatenate((xy,np.ones(xy.shape[:-1]+(1,))),axis=-1)
    rays = np.linalg.solve(k,homogeneous.reshape(-1,3).T).T
    original = (rays[:,:2]/rays[:,2:3]).reshape(xy.shape)
    d = np.asarray([] if distortion is None else distortion,float).ravel()
    if len(d) not in (0,4,5,8) or not np.isfinite(d).all():
        raise ValueError("Supported distortion coefficient counts: 0,4,5,8")
    if not np.any(d):
        return original
    d = np.pad(d,(0,8-len(d)))
    x, y = original[...,0].copy(), original[...,1].copy()
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        for _ in range(5):
            r2=x*x+y*y
            inverse=(1+d[5]*r2+d[6]*r2**2+d[7]*r2**3)/(1+d[0]*r2+d[1]*r2**2+d[4]*r2**3)
            dx=2*d[2]*x*y+d[3]*(r2+2*x*x)
            dy=d[2]*(r2+2*y*y)+2*d[3]*x*y
            x,y=(original[...,0]-dx)*inverse,(original[...,1]-dy)*inverse
    return np.stack((x,y),axis=-1)


def triangulate_normalized(camera_xy, projector_uv, T_cam_to_projector, *, axes="xy", mask=None, chunk_size=65536):
    """Independent normalized-coordinate entry point; (...,2) -> (...,3).

    axes='x'/'y' supports single-projector-axis reconstruction. No positivity,
    depth, smoothing or surface filtering is applied; masks and degeneracy are
    reported explicitly. Missing projector axes may contain NaN.
    """
    c,p=np.asarray(camera_xy,float),np.asarray(projector_uv,float)
    t=np.asarray(T_cam_to_projector,float)
    if c.shape != p.shape or c.shape[-1:] != (2,) or t.shape != (4,4):
        raise ValueError("Expected matched (...,2) pixels and a 4x4 transform")
    if axes not in ('xy','x','y') or chunk_size <= 0:
        raise ValueError("axes must be xy,x,y; chunk_size must be positive")
    if not np.isfinite(t).all() or not np.allclose(t[3],[0,0,0,1]) or not np.allclose(t[:3,:3] @ t[:3,:3].T,np.eye(3),atol=1e-7) or np.linalg.det(t[:3,:3]) < 0:
        raise ValueError("T must be a finite rigid camera-to-projector transform")
    shape=c.shape[:-1]
    c,p=c.reshape(-1,2),p.reshape(-1,2)
    use=[0,1] if axes=='xy' else [0 if axes=='x' else 1]
    valid=np.isfinite(c).all(1)&np.isfinite(p[:,use]).all(1)
    if mask is not None:
        if np.shape(mask)!=shape: raise ValueError("mask shape mismatch")
        valid &= np.asarray(mask,bool).ravel()
    xyz,residual=np.full((len(c),3),np.nan),np.full(len(c),np.nan)
    ids=np.flatnonzero(valid)
    for start in range(0,len(ids),chunk_size):
        j=ids[start:start+chunk_size]
        a=np.zeros((len(j),2+len(use),3)); b=np.zeros((len(j),2+len(use)))
        a[:,0,0]=1; a[:,0,2]=-c[j,0]
        a[:,1,1]=1; a[:,1,2]=-c[j,1]
        for row,g in enumerate(use,2):
            a[:,row]=t[g,:3]-p[j,g,None]*t[2,:3]
            b[:,row]=p[j,g]*t[2,3]-t[g,3]
        u,s,vh=np.linalg.svd(a,full_matrices=False)
        good=s[:,-1]>s[:,0]*1e-12
        jj=j[good]
        xyz[jj]=np.einsum('nij,nj->ni',vh[good].transpose(0,2,1),
            np.einsum('nki,nk->ni',u[good],b[good])/s[good])
        residual[jj]=np.linalg.norm(np.einsum('nij,nj->ni',a[good],xyz[jj])-b[good],axis=1)
        valid[j[~good]]=False
    return TriangulationResult(xyz.reshape(*shape,3),valid.reshape(shape),residual.reshape(shape))


def triangulate(camera_xy, projector_uv, camera_matrix, projector_matrix, T_cam_to_projector,
                *, camera_distortion=None, projector_distortion=None, axes="xy", mask=None, chunk_size=65536):
    """Pixel-coordinate entry point, using independently supplied calibration."""
    p=np.asarray(projector_uv,float)
    if axes != 'xy':
        if axes not in ('x','y'): raise ValueError("axes must be xy,x,y")
        if projector_distortion is not None and np.any(projector_distortion):
            raise ValueError("A single projector axis requires zero projector distortion")
        kp=_intrinsic(projector_matrix)
        if kp[0,1] != 0 or kp[1,0] != 0:
            raise ValueError("Single-axis triangulation requires zero projector skew")
        normalized=np.full_like(p,np.nan)
        g=0 if axes=='x' else 1
        normalized[...,g]=(p[...,g]-kp[g,2])/kp[g,g]
    else:
        normalized=undistort(p,projector_matrix,projector_distortion)
    return triangulate_normalized(undistort(camera_xy,camera_matrix,camera_distortion),normalized,
        T_cam_to_projector,axes=axes,mask=mask,chunk_size=chunk_size)
