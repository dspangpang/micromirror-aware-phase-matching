"""Immutable digital phase reference, independent of recovery and calibration."""
from dataclasses import dataclass
import numpy as np
from coordinates import mirror_centres
from .phase import decode_sequence


@dataclass(frozen=True)
class PhaseReference:
    phases: np.ndarray  # (logical_height, logical_width, 2)
    axes: np.ndarray    # native projector projection directions (2,2)

    def __post_init__(self):
        phases, axes = np.asarray(self.phases, float), np.asarray(self.axes, float)
        if phases.ndim != 3 or phases.shape[-1] != 2 or min(phases.shape[:2]) < 1:
            raise ValueError("Reference phases must have shape (height,width,2)")
        if axes.shape != (2, 2) or not np.isfinite(axes).all() or np.linalg.cond(axes) > 1e12:
            raise ValueError("Two finite nonparallel projection directions required")
        for name, value in (("phases", phases), ("axes", axes)):
            value = value.copy()
            value.flags.writeable = False
            object.__setattr__(self, name, value)

    @property
    def shape(self):
        return self.phases.shape[:2]

    def positions(self, mode="actual"):
        return mirror_centres(*self.shape, mode=mode)

    def cell_phases(self, logical_ids):
        ids = np.asarray(logical_ids, np.int64)
        return self.phases[ids[..., 1], ids[..., 0]].transpose(0, 2, 1)

    @classmethod
    def from_frames(cls, frames, manifest):
        # Native gradients are needed when standard_sine was generated in the
        # compact logical image coordinate system.
        from patterns import linear_phase_model
        decoded = decode_sequence(frames, manifest)
        if len(decoded) != 2:
            raise ValueError("Coordinate recovery requires two phase groups")
        gradient, _ = linear_phase_model(manifest)
        axes = gradient / np.linalg.norm(gradient, axis=1, keepdims=True)
        return cls(np.stack([r.absolute for r in decoded], axis=-1), axes)
