"""Geometry and bounded common-frame estimation for camera-derived PBVS feedback."""
from collections import deque
import cv2
import numpy as np
from .tracking import checked_transform


def rotation_vector(r):
    return cv2.Rodrigues(r)[0].reshape(3)


def pose_error(goal,current):
    return goal[:3,3]-current[:3,3],rotation_vector(goal[:3,:3]@current[:3,:3].T)


def tool_target(board_base,desired_marker_camera,camera_tool):
    return (checked_transform(board_base) @ np.linalg.inv(checked_transform(desired_marker_camera)) @
            np.linalg.inv(checked_transform(camera_tool)))


def guard_error(linear,angular):
    if (not np.isfinite(linear).all() or not np.isfinite(angular).all() or
        np.linalg.norm(linear)>.030 or np.linalg.norm(angular)>np.radians(10)):
        raise RuntimeError('Visual correction exceeds the first-test limit of 30 mm / 10 degrees')


class BoardEstimator:
    """Aggregate a fixed board in base_link, compensating measured camera motion.

    Raw camera-frame corners must NOT be averaged while the camera is moving.
    Each observation is first transformed using joint FK at its image stamp.
    """
    def __init__(self):
        self.samples=deque(maxlen=15)
        self.last_stamp=None
        self.status={"samples":0,"inliers":0,"gap_resets":0}

    def update(self,t,base_tool,tool_camera,camera_board):
        if self.last_stamp is not None and t<=self.last_stamp:return None
        if self.last_stamp is not None and t-self.last_stamp>150_000_000:
            self.samples.clear();self.status["gap_resets"]+=1
        self.last_stamp=t
        b=checked_transform(base_tool)@checked_transform(tool_camera)@checked_transform(camera_board)
        self.samples.append((t,b))
        # Only expand a weak nine-frame window using recent observations in
        # base_link. Never average raw corners from a moving camera.
        while self.samples and t-self.samples[0][0]>500_000_000:
            self.samples.popleft()
        self.status["samples"]=len(self.samples)
        self.status["inliers"]=0
        self.status["latest_inlier"]=False
        for size in (9,12,15):
            if len(self.samples)<size:continue
            bb=[b for _,b in list(self.samples)[-size:]]
            positions=np.array([b[:3,3] for b in bb]);centre=np.median(positions,axis=0)
            costs=[sum(np.linalg.norm(rotation_vector(a[:3,:3].T@b[:3,:3])) for b in bb) for a in bb]
            medoid=bb[int(np.argmin(costs))]
            distances=np.linalg.norm(positions-centre,axis=1)
            angles=np.array([np.linalg.norm(rotation_vector(medoid[:3,:3].T@b[:3,:3])) for b in bb])
            keep=(distances<=max(.001,4*float(np.median(distances)))) & (angles<=max(np.radians(.3),4*float(np.median(angles))))
            self.status.update(inliers=int(sum(keep)),window_size=size,latest_inlier=bool(keep[-1]))
            # Same two-thirds consensus as six of nine; a rejected current
            # observation must not refresh a historical estimate's timestamp.
            if sum(keep)<size*2//3 or not keep[-1]:continue
            b=np.eye(4);b[:3,3]=np.median(positions[keep],axis=0)
            deltas=[rotation_vector(medoid[:3,:3].T@a[:3,:3]) for a,yes in zip(bb,keep) if yes]
            b[:3,:3]=medoid[:3,:3]@cv2.Rodrigues(np.median(deltas,axis=0))[0]
            return b
        return None



def synchronized_joints(history,stamp,names):
    """Interpolate only across <=10 ms; return None for an unusable image.

    In particular, never bridge the callback gap while a terminal prompt blocks.
    The caller must await new frames; motion's separate 120 ms watchdog remains.
    """
    h=sorted(history,key=lambda x:x[0])
    if not h:return None,'Waiting for measured joints'
    times=np.asarray([t for t,_ in h],dtype=np.int64)
    j=int(np.searchsorted(times,stamp))
    if j<len(h) and times[j]==stamp:
        values={n:h[j][1][n] for n in names}
    else:
        if j==0 or j>=len(h):return None,'Waiting for joints bracketing the image'
        gap=int(times[j])-int(times[j-1])
        if gap>10_000_000:
            return None,f'Skipped image across a {gap/1e6:.1f} ms joint gap; waiting for fresh coverage'
        alpha=(stamp-int(times[j-1]))/gap
        values={n:(1-alpha)*h[j-1][1][n]+alpha*h[j][1][n] for n in names}
    if not all(np.isfinite(v) for v in values.values()):raise RuntimeError('Nonfinite synchronized joints')
    return values,''
