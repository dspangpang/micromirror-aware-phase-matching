"""Regression cases for the recorded spatial Gray recovery protocol."""
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from decode.phase import PhaseResult, group_measurements
from decode.spatial_gray import recover_group


class MeasuredPhaseTests(unittest.TestCase):
    def test_ordered_cancellation(self):
        # A Face-relief pixel has cancelling four-step measurements.
        steps = [31, 32, 31, 32]
        frames = np.tile(steps + [200, 0], (8, 1)).T
        result = group_measurements(frames, np.zeros(8), np.full(8, 200), ordered_steps=True)
        angles = [step * math.pi / 2 for step in range(4)]
        cosine = sum(value * math.cos(angle) for value, angle in zip(steps, angles))
        sine = sum(value * math.sin(angle) for value, angle in zip(steps, angles))
        np.testing.assert_allclose(result.wrapped, math.atan2(cosine, sine) % (2 * math.pi), atol=1e-14, rtol=0)

    def test_two_external_anchors_use_upper_median(self):
        phase = np.array([0., 0., 2 * np.pi, 0.])
        measured = PhaseResult(phase, phase, np.full(4, 10.), np.array([3., 0., 3., 0.]), np.ones(4, bool))
        settings = dict(min_bit_decision_margin=2, min_modulation=5, min_sinusoidal_fit=0,
                        recover_low_confidence=True, recovery_radius_px=1, recovery_max_period_offset=1,
                        recovery_max_residual_rad=1.)
        with patch("decode.spatial_gray.group_measurements", return_value=measured):
            result = recover_group(None, None, None, np.zeros(4, int), np.arange(4),
                                   np.array([False, True, False, True]), (1, 4), settings)
        # Two external anchors recover the first target; the second has just one anchor.
        np.testing.assert_array_equal(result, [2 * np.pi, np.nan])

    def test_recovered_pixels_never_become_anchors(self):
        phase = np.ones(4)
        measured = PhaseResult(phase, phase, np.full(4, 10.), np.array([3., 3., 0., 0.]), np.ones(4, bool))
        settings = dict(min_bit_decision_margin=2, min_modulation=5, min_sinusoidal_fit=0,
                        recover_low_confidence=True, recovery_radius_px=2, recovery_max_period_offset=1,
                        recovery_max_residual_rad=1.)
        with patch("decode.spatial_gray.group_measurements", return_value=measured):
            result = recover_group(None, None, None, np.zeros(4, int), np.arange(4),
                                   np.array([False, False, True, True]), (1, 4), settings)
        np.testing.assert_array_equal(result, [1., np.nan])


if __name__ == "__main__":
    unittest.main()
