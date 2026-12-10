"""Ordered vertex-phase groups and phase-first member lookup (NumPy only)."""
import numpy as np
from .neighbours import cell_indices

PHASE_EPS = 1e-9


class PhaseCellGroups:
    """One fringe set: phase bins -> matching groups -> local member cells.

    Integer keys match the SDK's 1e-9 rad, half-away-from-zero rounding.
    Keys define membership only; ranges and interpolation use original phases.
    """
    def __init__(self, reference, phase_axis, topology="diamond"):
        h, w = reference.shape
        self.width = 2*w if topology == "diamond" else w
        self.area = self.width*h
        # Cell anchors are ordered by row; each group's members retain this order.
        y, x = np.indices((h, self.width))
        j, ids = cell_indices(x.ravel(), y.ravel(), reference.shape, topology)
        phases = reference.cell_phases(ids)[:, phase_axis]
        valid = np.isfinite(phases).all(1)
        valid &= np.all(abs(phases-np.roll(phases, -1, axis=1)) < np.pi, axis=1)
        cells, phases = j[valid], phases[valid]
        scaled = phases/PHASE_EPS
        if np.any(~np.isfinite(scaled) | (abs(scaled) >= float(np.iinfo(np.int64).max))):
            raise ValueError("Reference phases exceed the supported phase-group key range")
        integer = np.floor(abs(scaled))
        keys = np.copysign(integer+(abs(scaled)-integer >= .5),scaled).astype(np.int64)
        _, group = np.unique(keys, axis=0, return_inverse=True)
        count = int(group.max())+1 if len(group) else 0
        if count and count*self.area > np.iinfo(np.int64).max:
            raise ValueError("Reference exceeds the supported cell-group index range")
        self.low, self.high = np.full(count, np.inf), np.full(count, -np.inf)
        np.minimum.at(self.low, group, phases.min(1))
        np.maximum.at(self.high, group, phases.max(1))
        self.xmin, self.ymin = np.full(count, self.width), np.full(count, h)
        self.xmax, self.ymax = np.full(count, -1), np.full(count, -1)
        for target, values, operation in ((self.xmin,cells % self.width,np.minimum),
                (self.xmax,cells % self.width,np.maximum),
                (self.ymin,cells//self.width,np.minimum), (self.ymax,cells//self.width,np.maximum)):
            operation.at(target, group, values)
        # Sorted group/member keys support batched row-range binary searches.
        self.members = np.sort(group.astype(np.int64)*self.area+cells)
        self.minimum = float(self.low.min()) if count else 0.
        self.maximum = float(self.high.max()) if count else 0.
        span = self.maximum-self.minimum
        bins = min(4096, max(16, 2*count)) if span > 1e-12 else 1
        self.scale = (bins-1)/span if bins > 1 else 0.
        first = np.clip(np.floor((self.low-PHASE_EPS-self.minimum)*self.scale),0,bins-1).astype(int)
        last = np.clip(np.floor((self.high+PHASE_EPS-self.minimum)*self.scale),0,bins-1).astype(int)
        self.phase_bins = tuple(np.flatnonzero((first <= b) & (last >= b)) for b in range(bins))

    def query(self, phase, bounds):
        """Return unique (query id, cell anchor id), selecting groups first."""
        phase = np.asarray(phase, float)
        x0, x1, y0, y1 = bounds
        valid = np.isfinite(phase) & (phase >= self.minimum-PHASE_EPS) & (phase <= self.maximum+PHASE_EPS)
        valid &= (x0 <= x1) & (y0 <= y1)
        queries, cells = [], []
        j = np.flatnonzero(valid)
        b = np.clip(np.floor((phase[j]-self.minimum)*self.scale),0,len(self.phase_bins)-1).astype(int)
        order = np.argsort(b, kind="stable")
        j, b = j[order], b[order]
        starts = np.r_[0, np.flatnonzero(np.diff(b))+1, len(b)]
        for start, stop in zip(starts[:-1], starts[1:]):
            groups = self.phase_bins[b[start]] if stop > start else np.empty(0, int)
            if not len(groups):
                continue
            # Bound temporary query-by-group arrays, including oblique references.
            step = max(1, 262144//len(groups))
            for a in range(start, stop, step):
                jj = j[a:min(a+step, stop)]
                match = (phase[jj,None] >= self.low[groups]-PHASE_EPS) & (phase[jj,None] <= self.high[groups]+PHASE_EPS)
                match &= (self.xmax[groups] >= x0[jj,None]) & (self.xmin[groups] <= x1[jj,None])
                match &= (self.ymax[groups] >= y0[jj,None]) & (self.ymin[groups] <= y1[jj,None])
                row, col = np.nonzero(match)
                qi, gi = jj[row], groups[col]
                lo = gi*self.area + np.maximum(y0[qi],0)*self.width
                hi = gi*self.area + np.minimum(y1[qi]+1,self.area//self.width)*self.width
                left, right = np.searchsorted(self.members,lo), np.searchsorted(self.members,hi)
                sizes = np.maximum(0,right-left)
                total = int(sizes.sum())
                if not total:
                    continue
                which = np.repeat(np.arange(len(qi)),sizes)
                offset = np.arange(total)-np.repeat(np.cumsum(sizes)-sizes,sizes)
                member = self.members[left[which]+offset] % self.area
                qid = qi[which]
                keep = (member % self.width >= x0[qid]) & (member % self.width <= x1[qid])
                queries.append(qid[keep]); cells.append(member[keep])
        if not queries:
            return np.empty(0,np.int64), np.empty(0,np.int64)
        return np.concatenate(queries), np.concatenate(cells)
