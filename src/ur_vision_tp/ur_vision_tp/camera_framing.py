"""Predict RGB coverage at a planned hover; no robot commands."""
import cv2
import numpy as np
from .tracking import checked_transform
from .calibration import Calibration
from .wrist_constraint import constrained_route


def hover_coverage(solution, scene, candidate, margin_px=12, require_marker=True):
    """Conservative horizontal disks enclose cap and marker black square."""
    cal=Calibration.from_dict(candidate['camera_calibration'])
    a=np.eye(4);a[:3,:3]=solution['rotation'];a[:3,3]=solution['tool_position']
    camera_base=np.linalg.inv(a@checked_transform(candidate['T_tool0_camera']))
    theta=np.linspace(0,2*np.pi,48,endpoint=False)
    result={};fits=True
    for name,centre,radius in [('cap',scene['cap_base_m'],.013),
                               ('marker',scene['marker_base_m'],.079/np.sqrt(2)+.01)]:
        world=np.asarray(centre)+np.c_[radius*np.cos(theta),radius*np.sin(theta),np.zeros(len(theta))]
        optical=world@camera_base[:3,:3].T+camera_base[:3,3]
        if np.any(optical[:,2]<=.05):
            return dict(fits=False,reason=name+' behind/too close to camera')
        uv,_=cv2.projectPoints(optical,np.zeros(3),np.zeros(3),cal.k,cal.d);uv=uv.reshape(-1,2)
        lo=uv.min(0);hi=uv.max(0)
        visible=bool(np.all(lo>=margin_px) and hi[0]<=cal.width-1-margin_px and hi[1]<=cal.height-1-margin_px)
        if name == 'cap' or require_marker:
            fits &= visible
        result[name]=dict(bounds_px=[*lo.tolist(),*hi.tolist()],fully_visible=visible)
    return dict(fits=bool(fits),margin_px=margin_px,marker_required=require_marker,targets=result)


def framed_route(model, seed, points, rotation, tcp, scene, candidate, require_marker=True):
    """Search bounded height/yaw alternatives; freeze taught contact positions."""
    failures=[]
    yaw_options=(0.,-30.,30.,-60.,60.) if 'wrist_3_joint' in seed else (0.,)
    for extra in np.arange(0.,.1201,.02):
        route=[(name,np.asarray(point).copy()) for name,point in points]
        for name,point in route:
            if name in ('above_pick','lift','above_place','retreat'):
                point[2]+=extra
        for yaw_deg in yaw_options:
            view_seed=dict(seed)
            if 'wrist_3_joint' in seed:
                view_seed['wrist_3_joint']+=np.radians(yaw_deg)
                lo,hi,_=model.limits['wrist_3_joint']
                if not lo<=view_seed['wrist_3_joint']<=hi:
                    continue
            try:
                hover=constrained_route(model,view_seed,[route[0]],rotation,tcp)
                coverage=hover_coverage(hover['above_pick'],scene,candidate,require_marker=require_marker)
                if not coverage['fits']:
                    failures.append(str(coverage));continue
                solved=constrained_route(model,view_seed,route,rotation,tcp)
                # Do not let alternate seed bounds authorize a larger first turn.
                if any(abs(solved['above_pick']['joints'][n]-seed[n])>np.pi/2+1e-8
                       for n in seed if n!='wrist_2_joint'):
                    failures.append('View requires over 90 degrees of initial joint change');continue
            except RuntimeError as error:
                failures.append(str(error));continue
            coverage.update(extra_hover_mm=float(round(extra*1000)),view_seed_yaw_change_deg=yaw_deg)
            return route,solved,coverage
    raise RuntimeError('No reachable pickup view within +120 mm height and +/-60 degree yaw; last checks: '+str(failures[-2:]))
