"""Read-only PBVS pose error and proposed joint velocity, using measured RGB poses.
No ROS publishers/services; this module does not execute motion.
"""
import cv2
import numpy as np
from .tracking import checked_transform


def preview_velocity(a, x, current_marker, desired_marker, jacobian, corners, desired_corners):
    """All transforms T_parent_child map child coordinates into parent.

    Camera correction: T_current_camera_desired_camera =
    T_current_camera_marker @ inverse(T_desired_camera_marker).
    Recover the tool target through the full camera mounting transform, including
    its translation. The geometric Jacobian expects base-frame tool-point velocity.
    """
    from ur_velocity_tp.kinematics import feedback_velocity
    a,x,current_marker,desired_marker=map(checked_transform,(a,x,current_marker,desired_marker))
    j=np.asarray(jacobian,dtype=float)
    if j.shape!=(6,6) or not np.isfinite(j).all():raise ValueError('Need a finite 6x6 tool geometric Jacobian')
    desired_tool=a@x@current_marker@np.linalg.inv(desired_marker)@np.linalg.inv(x)
    position_error=desired_tool[:3,3]-a[:3,3]
    rotation_error=cv2.Rodrigues(desired_tool[:3,:3]@a[:3,:3].T)[0].reshape(3)
    mm=float(np.linalg.norm(position_error)*1000);degrees=float(np.linalg.norm(rotation_error)*180/np.pi)
    pix=np.asarray(corners,dtype=float).reshape(4,2)-np.asarray(desired_corners,dtype=float).reshape(4,2)
    if not np.isfinite(pix).all():raise ValueError('Nonfinite marker corners')
    within=mm<=1.5 and degrees<=.5
    bounded=mm<=30 and degrees<=10
    velocity=np.zeros(6) if within or not bounded else feedback_velocity(j,position_error,rotation_error,.02)
    return dict(position_error_mm=mm,orientation_error_deg=degrees,position_error_base_m=position_error.tolist(),
                corner_point_rms_px=float(np.sqrt(np.mean(np.sum(pix**2,axis=1)))),
                proposed_joint_velocity_rad_s=velocity.tolist(),velocity_norm_limit_rad_s=.02,
                inside_preview_envelope=bounded,within_tolerance=within,
                interpretation='Preview only; unsmoothed proposed velocity, never sent to the robot',
                blocked_reason=None if bounded else 'Pose error exceeds the first-test envelope of 30 mm / 10 degrees')
