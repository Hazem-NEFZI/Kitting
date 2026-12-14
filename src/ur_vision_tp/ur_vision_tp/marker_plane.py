"""Reprojection fit for a marker known to rest horizontally on the table."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from .tracking import checked_transform
from .markers import square_points


def cached_horizontal_plane(reference, base_camera):
    """Reexpress an explicitly fixed preflight table plane in the current camera."""
    if not reference.get('horizontal_plane_preview', False):
        raise ValueError('Reference did not use the horizontal table model')
    centre=np.asarray(reference['marker_base_m'],dtype=float)
    if centre.shape!=(3,) or not np.isfinite(centre).all():
        raise ValueError('Invalid stored marker plane')
    b=np.eye(4);b[:3,3]=centre
    return b,np.linalg.inv(checked_transform(base_camera))@b


def horizontal_marker(corners, cal, base_camera, initial_camera_marker, side_m=.079, max_error_px=1.5, *, known_z=None):
    """Fit translation/yaw; normal is physical base +Z, not estimated per image."""
    if not np.isfinite(max_error_px) or not 1.5 <= max_error_px <= 2.5:
        raise ValueError('Marker fit limit must be 1.5..2.5 pixels')
    if known_z is not None and not np.isfinite(known_z):
        raise ValueError('Known marker height must be finite')
    a = checked_transform(base_camera)
    initial = a@checked_transform(initial_camera_marker)
    observed = np.asarray(corners, dtype=float).reshape(4,2)
    if not np.isfinite(observed).all():raise ValueError('Nonfinite marker corners')
    points=square_points(side_m); camera_base=np.linalg.inv(a)
    def transforms(v):
        b=np.eye(4);c,s=np.cos(v[-1]),np.sin(v[-1])
        b[:3,:3]=[[c,-s,0],[s,c,0],[0,0,1]]
        b[:3,3]=v[:3] if known_z is None else [v[0],v[1],known_z]
        return b,camera_base@b
    def residual(v):
        _,t=transforms(v)
        rv=cv2.Rodrigues(t[:3,:3])[0]
        uv,_=cv2.projectPoints(points,rv,t[:3,3],cal.k,cal.d)
        return (uv.reshape(4,2)-observed).ravel()
    v0=np.r_[initial[:3,3],np.arctan2(initial[1,0],initial[0,0])]
    if known_z is not None:v0=v0[[0,1,3]]
    fit=least_squares(residual,v0,loss='soft_l1',f_scale=.8,max_nfev=100)
    b,t=transforms(fit.x);rms=float(np.sqrt(np.mean(np.sum(residual(fit.x).reshape(4,2)**2,axis=1))))
    depths=(t[:3,:3]@points.T).T[:,2]+t[2,3]
    if not fit.success or not np.isfinite(fit.x).all() or np.any(depths<=0) or rms>max_error_px:
        raise ValueError(f'Horizontal marker reprojection error exceeds {max_error_px:g} px: {rms:.2f}')
    if np.linalg.norm(b[:3,3]-initial[:3,3])>.02:
        raise ValueError('Horizontal marker fit changed centre by over 20 mm')
    return dict(T_base_marker=b,T_camera_marker=t,reprojection_rms_px=rms,
                assumption='marker lies flat, face up on a table horizontal in base_link')


def resolve_horizontal_marker(marker, cal, base_camera, max_error_px=1.5, *, known_z=None, side_m=.079):
    """Resolve planar PnP alternatives using the actual flat-table constraint."""
    fits=[]; failures=[]
    for pose in marker['pose_candidates']:
        try:
            fits.append(horizontal_marker(marker['corners_px'],cal,base_camera,pose['T_camera_marker'],
                                          side_m=side_m,max_error_px=max_error_px,known_z=known_z))
        except ValueError as error:
            failures.append(str(error))
            continue
    if not fits:raise ValueError('No valid horizontal marker fit: '+str(failures))
    fits.sort(key=lambda fit:fit['reprojection_rms_px'])
    best=fits[0]
    for other in fits[1:]:
        if (other['reprojection_rms_px']-best['reprojection_rms_px']<.5 and
            np.linalg.norm(other['T_base_marker'][:3,3]-best['T_base_marker'][:3,3])>.003):
            raise ValueError('Horizontal marker position remains ambiguous')
    return best
