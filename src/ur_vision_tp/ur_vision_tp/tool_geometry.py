"""Pure grasp TCP transforms and geometric Jacobian shifts. No robot commands."""
import json
from pathlib import Path
import cv2
import numpy as np
from .tracking import checked_transform


def load_tcp(path):
    data=json.loads(Path(path).read_text())
    if data.get('schema')!=1 or data.get('parent_frame')!='tool0' or data.get('child_frame')!='grasp_tcp':
        raise ValueError('Expected tool0 -> grasp_tcp configuration')
    xyz=np.asarray(data['translation_m'],dtype=float)
    rv=np.asarray(data['rotation_vector_rad'],dtype=float)
    if xyz.shape!=(3,) or rv.shape!=(3,) or not np.isfinite(xyz).all() or not np.isfinite(rv).all():raise ValueError('Invalid TCP values')
    if np.linalg.norm(xyz)>.5:raise ValueError('TCP offset exceeds configuration envelope')
    t=np.eye(4);t[:3,3]=xyz;t[:3,:3]=cv2.Rodrigues(rv)[0]
    return data,checked_transform(t)


def grasp_pose(base_tool,tool_grasp):
    return checked_transform(base_tool)@checked_transform(tool_grasp)


def tool_target_for_grasp(base_grasp,tool_grasp):
    return checked_transform(base_grasp)@np.linalg.inv(checked_transform(tool_grasp))


def grasp_jacobian(base_tool,tool_grasp,tool_jacobian):
    a=checked_transform(base_tool);g=checked_transform(tool_grasp)
    j=np.asarray(tool_jacobian,dtype=float)
    if j.shape!=(6,6) or not np.isfinite(j).all():raise ValueError('Expected finite 6x6 Jacobian')
    r=a[:3,:3]@g[:3,3]
    result=j.copy()
    # v_grasp = v_tool + omega cross r; both expressed in base.
    result[:3,:]=j[:3,:]+np.cross(j[3:,:].T,r).T
    return result
