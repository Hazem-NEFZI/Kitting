"""Robust short-window corner aggregation for the stationary-only preview.

No target/reference information is used, and pose errors are never clipped.
This filter is not a motion-control estimator.
"""
from collections import deque
import numpy as np


class StationaryCorners:
    def __init__(self, count=9):
        self.count=count
        self.samples=deque(maxlen=count)

    def clear(self):
        self.samples.clear()

    def update(self, stamp_ns, corners):
        points=np.asarray(corners,dtype=float)
        if points.shape!=(4,2) or not np.isfinite(points).all():
            self.clear()
            raise ValueError('Invalid corners for stationary filter')
        if self.samples and stamp_ns<=self.samples[-1][0]:
            return None
        if self.samples and stamp_ns-self.samples[-1][0]>200_000_000:
            self.clear()
        self.samples.append((stamp_ns,points.copy()))
        while self.samples and stamp_ns-self.samples[0][0]>800_000_000:
            self.samples.popleft()
        if len(self.samples)<self.count:
            return None
        values=np.stack([p for _,p in self.samples])
        centre=np.median(values,axis=0)
        deviations=np.sqrt(np.mean(np.sum((values-centre)**2,axis=2),axis=1))
        # Reject transient corner shifts in a stationary scene, without looking at
        # the desired view. A persistent displacement becomes a new measurement.
        threshold=max(.35,4*float(np.median(deviations)))
        keep=deviations<=threshold
        if sum(keep)<6:
            return None
        return dict(corners_px=np.median(values[keep],axis=0).tolist(),
                    sample_count=len(values),inlier_count=int(sum(keep)),
                    window_s=(stamp_ns-self.samples[0][0])/1e9,
                    rejected_corner_frames=int(sum(~keep)))
