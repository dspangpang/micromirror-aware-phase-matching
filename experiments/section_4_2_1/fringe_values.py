import numpy as np

xy = np.array([(x, y) for y in range(7) for x in range(5)], dtype=int)
def mirror_coordinates(addresses):
    x, y = addresses.T
    return np.column_stack((2*x + y % 2, y)), np.column_stack((2*x + .5, y))


physical, nominal = mirror_coordinates(xy)
design_angles = [0., 22.5, 45.]
period = 6.4  # native grid units; T/a in physical-length notation
origin = np.array([0., 0.])
phase_shifts = np.arange(4)*np.pi/2

def sequence(points, directions):
    phase = 2*np.pi/period*(points @ directions.T-origin)
    intensity = np.rint(127.5+110*np.sin(phase[:, :, None]+phase_shifts)).astype(int)
    return phase, intensity

def directions_for_angle(angle):
    theta = np.deg2rad([angle, angle+90.])
    directions = np.column_stack((np.cos(theta), np.sin(theta)))
    directions[np.abs(directions)<1e-14] = 0.
    return directions


def samples(angle):
    directions = directions_for_angle(angle)
    phase, frames = sequence(physical, directions)
    nominal_phase, nominal_frames = sequence(nominal, directions)
    # Sine four-step demodulation; known branches are used only for this schematic.
    wrapped = np.arctan2(frames[:, :, 0]-frames[:, :, 2],
                         frames[:, :, 1]-frames[:, :, 3])
    reference = wrapped+2*np.pi*np.rint((phase-wrapped)/(2*np.pi))
    assert np.max(np.abs(reference-phase)) < .01
    return phase, frames, nominal_phase, nominal_frames, reference

