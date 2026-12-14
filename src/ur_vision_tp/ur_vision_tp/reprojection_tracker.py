"""Motion-compensated fixed-board fit to fresh image corners."""
from collections import deque
import cv2
import numpy as np
from scipy.optimize import least_squares
from .markers import square_points
from .pbvs_control import BoardEstimator, rotation_vector


class ReprojectionTracker:
    def __init__(self):
        self.bootstrap=BoardEstimator();self.observations=deque(maxlen=9)
        self.board=None;self.last_stamp=None;self.status={};self.has_accepted_fit=False

    def update(self,t,a,x,corners,cal,side,poses):
        if self.last_stamp is not None and t<=self.last_stamp:return None
        if self.last_stamp is not None and t-self.last_stamp>150_000_000:
            self.board=None;self.observations.clear();self.bootstrap=BoardEstimator();self.has_accepted_fit=False
        self.last_stamp=t
        camera_base=np.linalg.inv(a@x)
        self.observations.append((t,camera_base,np.asarray(corners,dtype=float).reshape(4,2)))
        while self.observations and t-self.observations[0][0]>350_000_000:self.observations.popleft()
        if self.board is None:
            if (not poses or poses[0]['reprojection_point_rms_px']>2.5 or
                len(poses)>1 and poses[1]['reprojection_point_rms_px']-poses[0]['reprojection_point_rms_px']<.5):
                self.status={'reason':'Ambiguous bootstrap pose'};return None
            self.board=self.bootstrap.update(t,a,x,poses[0]['T_camera_marker'])
            if self.board is None:self.status=dict(self.bootstrap.status);return None
        points=square_points(side)
        def transform(v):
            b=np.eye(4);b[:3,:3]=cv2.Rodrigues(v[:3])[0];b[:3,3]=v[3:];return b
        def errors(v):
            b=transform(v);out=[]
            for _,c,observed in self.observations:
                cb=c@b
                if np.any(((cb[:3,:3]@points.T).T+cb[:3,3])[:,2]<=0):return np.full(len(self.observations)*8,1e4)
                projected=cv2.projectPoints(points,rotation_vector(cb[:3,:3]),cb[:3,3],cal.k,cal.d)[0].reshape(4,2)
                out.extend((projected-observed).ravel())
            return np.array(out)
        initial=np.r_[rotation_vector(self.board[:3,:3]),self.board[:3,3]]
        fit=least_squares(errors,initial,loss='soft_l1',f_scale=.5,max_nfev=15)
        residual=errors(fit.x).reshape(-1,4,2)
        rms=np.sqrt(np.mean(np.sum(residual**2,axis=2),axis=1))
        proposed=transform(fit.x)
        shift=np.linalg.norm(proposed[:3,3]-self.board[:3,3])
        turn=np.linalg.norm(rotation_vector(proposed[:3,:3]@self.board[:3,:3].T))
        self.status=dict(frames=len(rms),latest_rms_px=float(rms[-1]),median_rms_px=float(np.median(rms)),evaluations=fit.nfev)
        # Fresh image must support the fit. No timestamp refresh on rejection.
        self.status.update(converged=bool(fit.success),shift_mm=float(shift*1000),turn_deg=float(np.degrees(turn)))
        rejected=[]
        if not fit.success:rejected.append('optimizer did not converge')
        if not np.isfinite(fit.x).all():rejected.append('nonfinite solution')
        if rms[-1]>2.5 or np.median(rms)>2.5:rejected.append('pixel residual exceeds 2.5 px')
        if shift>.005:rejected.append('board shift exceeds 5 mm')
        if turn>np.radians(2):rejected.append('board rotation exceeds 2 degrees')
        self.status['rejection_reasons']=rejected
        if rejected:
            # A rejected startup seed must not trap every later optimization.
            # Reacquire a full bootstrap; accepted tracking never resets on an outlier.
            if not self.has_accepted_fit:
                self.board=None;self.bootstrap=BoardEstimator()
            return None
        self.has_accepted_fit=True
        self.board=proposed
        return proposed.copy()


def refine_reference(corners,cal,side,initial):
    """Use the same pixel objective for the desired view and live observations."""
    tracker=ReprojectionTracker()
    tracker.board=np.asarray(initial,dtype=float).copy()
    result=None
    for i in range(9):
        result=tracker.update(1_000_000_000+i*33_000_000,np.eye(4),np.eye(4),corners,cal,side,[])
        if result is None:raise ValueError('Desired-view pose cannot be refined consistently')
    return result
