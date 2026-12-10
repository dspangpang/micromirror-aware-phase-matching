"""Optical integration and phase propagation from the paper analysis."""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import ndtr
from model_geometry import clipped_area
from decode.fpp import decode_fpp
from triangulation import triangulate
CAMERA_TRUNCATE = 4.0

def projector_coordinates(xy, cal_record):
    """Project the calibrated camera ray endpoints on the frontoparallel plane."""
    from io_utils import matrix
    camera = cal_record["devices"]["camera_000"]
    projector = cal_record["devices"]["Projector"]
    kc = matrix(camera["K"])
    rc = matrix(camera["world_to_device"])
    kp = matrix(projector["K"])
    rp = matrix(projector["world_to_device"])
    rays = np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(kc).T
    world = (rays * .25 - rc[:, 3]) @ rc[:, :3]
    projected = (world @ rp[:, :3].T + rp[:, 3]) @ kp.T
    return projected[:, :2] / projected[:, 2:]


def gaussian_aperture(frames, centres, sigma, jacobian, order=8):
    """Integrate exact Gaussian pixel-cell weights over the calibrated camera pixel."""
    abscissae, quadrature = leggauss(order)
    offsets = np.array([(a, b) for a in abscissae for b in abscissae]) @ jacobian.T / 2
    quadrature = np.outer(quadrature, quadrature).ravel() / 4
    radius = int(np.ceil(9*sigma + np.max(np.abs(offsets)) + 1))
    neighbours = np.arange(-radius, radius + 1)
    result = np.empty((len(frames), len(centres)))
    for start in range(0, len(centres), 1024):
        stop = start + 1024
        points = centres[start:stop]
        reference = np.floor(points + .5).astype(int)
        ix = reference[:, 0, None] + neighbours
        iy = reference[:, 1, None] + neighbours
        if ix.min() < 0 or iy.min() < 0 or ix.max() >= frames.shape[2] or iy.max() >= frames.shape[1]:
            raise ValueError("Camera aperture intersects the outer carrier texture boundary")
        displaced = points[None, :, :] + offsets[:, None, :]
        dx = (ix[None, :, :] - displaced[:, :, 0, None]) / sigma
        dy = (iy[None, :, :] - displaced[:, :, 1, None]) / sigma
        wx = ndtr(dx + .5/sigma) - ndtr(dx - .5/sigma)
        wy = ndtr(dy + .5/sigma) - ndtr(dy - .5/sigma)
        weights = np.einsum("q,qni,qnj->nij", quadrature, wy, wx, optimize=True)
        window = frames[:, iy[:, :, None], ix[:, None, :]]
        result[:, start:stop] = np.einsum("knij,nij->kn", window, weights, optimize=True)
    return result


def exact_zero_aperture(frames, centres_native, width_native):
    """Use the same exact polygon intersections as the registered ideal zero-blur calculation."""
    vertices = np.array([[1., 0], [0, 1], [-1, 0], [0, -1]])
    reach = 1 + width_native / 2
    predictions = []
    for point in centres_native:
        low, high = np.ceil(point-reach).astype(int), np.floor(point+reach).astype(int)
        value, fraction = np.zeros(len(frames)), 0.
        for u in range(low[0], high[0]+1):
            for v in range(low[1], high[1]+1):
                if (u-v) % 2:
                    continue
                if not (0 <= v < frames.shape[1] and 0 <= (u-v%2)//2 < frames.shape[2]):
                    raise ValueError("Projection point outside the logical mirror array.")
                area = clipped_area(vertices + np.array([u, v]) - point, width_native/2)
                weight = area / width_native**2
                fraction += weight
                value += weight * frames[:, v, (u-v%2)//2]
        if abs(fraction-1) > 1e-10:
            raise ValueError("The diamond cells did not partition the camera pixel")
        predictions.append(value)
    return np.stack(predictions, axis=1)


def phase_on_branch(images, branch):
    z = images[:, 1] - images[:, 3] + 1j*(images[:, 0] - images[:, 2])
    displacement = np.angle(z.T * np.exp(-1j * branch))
    if np.min(abs(z)) <= 1e-6 or np.max(abs(displacement)) > np.pi / 2:
        raise ValueError("Insufficient modulation or ambiguous phase order")
    return branch + displacement


def one_setting(cal, camera_xy, gradients, offsets, cl, nominal, *, linearize):
    def depth(coord):
        result = triangulate(camera_xy, cal.projector_pixels(coord, "diamond_dmd"), **cal.kwargs())
        if not result.valid.all():
            raise ValueError("Degenerate calibrated ray pair")
        return result.xyz[:, 2] * 1000
    centre = decode_fpp(cl, gradients, offsets)
    delta = np.linalg.solve(gradients, (nominal-cl).T).T
    if not linearize:
        return depth(centre+delta) - depth(centre)

    def at(step):
        derivatives = [(depth(centre+step*e)-depth(centre-step*e))/(2*step) for e in np.eye(2)]
        return np.einsum("ij,ij->i", np.column_stack(derivatives), delta)

    output = at(.001)
    if np.max(abs(output-at(.01))) > 1e-8:
        raise ValueError("Jacobian is unstable")
    return output


def sensor_points(camera_xy, maximum_sigma):
    radius = int(CAMERA_TRUNCATE * maximum_sigma + .5)
    axis = np.arange(-radius, radius+1)
    dx, dy = np.meshgrid(axis, axis)
    offsets = np.stack((dx, dy), axis=-1)
    full = camera_xy[:, None, None, :] + offsets
    support, inverse = np.unique(full.reshape(-1, 2), axis=0, return_inverse=True)
    return support, inverse.reshape(full.shape[:-1])


def convolved_samples(values, indices, sigma):
    radius = int(CAMERA_TRUNCATE*sigma+.5)
    midpoint = indices.shape[1] // 2
    region = indices[:, midpoint-radius:midpoint+radius+1, midpoint-radius:midpoint+radius+1]
    if not sigma:
        return values[:, region[:, 0, 0]]
    coordinate = np.arange(-radius, radius+1)
    kernel = np.exp(-.5 * (coordinate/sigma)**2)
    kernel /= kernel.sum()
    return np.einsum("kpij,i,j->kp", values[:, region], kernel, kernel, optimize=True)


