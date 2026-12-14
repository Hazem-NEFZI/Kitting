"""Bounded capward grasp correction proposals; never robot commands.

A shoulder collision must be resolved by moving the proposed TCP, not by
shrinking the bottle or allowing the collision. Keep the bottle fixed in world
coordinates and express its geometry relative to the shifted tool frame.
"""
import copy
import hashlib
import json
import math
import numpy as np
from scipy.spatial.transform import Rotation

from .bottle_profile import components
from .lying_recipe import pose_matrix,pose_data
from .tracking import checked_transform


def propose(geometry, measurements, gripper, *, clearance_m=.001, max_shift_m=.010):
    """Find a capward separating plane for the two complete padded fingers.

    The unmeasured shoulder stays full body diameter. The final pose must still
    pass full FCL checks; this scalar separation is not a collision certificate.
    """
    if (not math.isfinite(clearance_m) or not .001<=clearance_m<=.003
            or not math.isfinite(max_shift_m) or not .001<=max_shift_m<=.010):
        raise ValueError('Cap clearance correction must stay within reviewed study bounds')
    if gripper.get('kind')!='reported_dimensions_2fg7_finger_candidate':
        raise ValueError('Expected the reported-dimension finger model')
    body,cap=components(geometry,measurements)
    axis=Rotation.from_quat(geometry['quaternion_tool_xyzw']).apply([0,0,1.])
    body_pose=np.asarray(body['T_tool0_shape'])
    boundary=float(body_pose[:3,3]@axis+body['dimensions_m'][0]/2)
    assembly=next(a for a in gripper['attached'] if a['id']=='tool_search_assembly')
    fingers=[c for c in assembly['components'] if c['name'] in ('right_measured_finger','left_measured_finger')]
    if len(fingers)!=2 or {f['name'] for f in fingers}!={'right_measured_finger','left_measured_finger'}:
        raise ValueError('Need both measured fingers')
    padding=float(gripper['gripper_candidate']['padding_m'])
    if not math.isfinite(padding) or not .001<=padding<=.005:raise ValueError('Invalid finger margin')
    intervals=[];nominal_intervals=[]
    for finger in fingers:
        if finger['primitive']!='box':raise ValueError('Expected complete finger boxes')
        t=checked_transform(finger['T_tool0_shape']);d=np.asarray(finger['dimensions_m'],float)
        if t.shape!=(4,4) or d.shape!=(3,) or not np.isfinite(np.r_[t.ravel(),d]).all() or np.any(d<=0):
            raise ValueError('Malformed finger geometry')
        radius=float(np.abs(t[:3,:3].T@axis)@(d/2))
        middle=float(t[:3,3]@axis);intervals.append((middle-radius,middle+radius))
        nominal=d-2*padding
        if np.any(nominal<=0):raise ValueError('Invalid nominal finger dimensions')
        nominal_radius=float(np.abs(t[:3,:3].T@axis)@(nominal/2))
        nominal_intervals.append((middle-nominal_radius,middle+nominal_radius))
    needed=max(0.,max(boundary+clearance_m-low for low,high in intervals))
    # Round outward to whole millimetres. This is an actual TCP displacement,
    # not a model displacement applied to an unchanged robot target.
    shift=math.ceil(max(0.,needed-1e-12)*1000)/1000
    if shift>max_shift_m+1e-12:
        raise ValueError('Capward correction exceeds 10 mm study bound; reteach required')
    cap_pose=np.asarray(cap['T_tool0_shape'])
    cap_middle=float(cap_pose[:3,3]@axis)
    # Evaluate nominal cap extents, excluding the 2 mm construction allowance.
    cap_half=float(measurements['cap_length_mm'])/2000
    overlaps=[min(high+shift,cap_middle+cap_half)-max(low+shift,cap_middle-cap_half)
              for low,high in nominal_intervals]
    if min(overlaps)<.010:
        raise ValueError('Correction leaves under 10 mm nominal cap overlap')
    delta=axis*shift
    adjusted=copy.deepcopy(geometry)
    adjusted['centre_tool_m']=(np.asarray(geometry['centre_tool_m'])-delta).tolist()
    if 'calibration_tool_pose' in adjusted:
        adjusted['calibration_tool_pose']=shift_pose(adjusted['calibration_tool_pose'],delta)
    return dict(schema=1,kind='capward_grasp_correction_proposal',
        shift_m=shift,delta_tool_m=delta.tolist(),clearance_m=clearance_m,
        minimum_nominal_cap_overlap_m=float(min(overlaps)),
        carry_geometry=adjusted,robot_motion=False,sequence_execution_enabled=False,
        original_teaching_unchanged=True,collision_validation_required=True,
        physical_review_required=True)


def shift_pose(pose,delta_tool):
    """Move a TCP along the tool-local correction, retaining its orientation."""
    delta=np.asarray(delta_tool,float)
    if delta.shape!=(3,) or not np.isfinite(delta).all() or np.linalg.norm(delta)>.010+1e-12:
        raise ValueError('Invalid bounded tool-frame correction')
    t=pose_matrix(pose);t[:3,3]+=t[:3,:3]@delta
    return pose_data(t)


def corrected_targets(targets,correction):
    """Return a new proposal; Home keeps its pose and revolution counts."""
    result=copy.deepcopy(targets)
    for stage in ('hover','pregrasp','grasp','lift','preplace','place','retreat'):
        if stage in result:result[stage]=shift_pose(result[stage],correction['delta_tool_m'])
    return result


def correct_trial(trial,recipe,measurements,model,tcp):
    """Apply the same bounded correction to an explicitly non-executable trial.

    Bind the precise proposed tool geometry for later scene review. The live
    installed geometry must match and every motion must be planned afresh.
    """
    from .gripper_candidate import build_measured
    if trial.get('sequence_execution_enabled') is not False or trial.get('robot_motion') is not False:
        raise ValueError('Clearance correction accepts non-executable proposals only')
    if 'clearance_correction' in trial:
        raise ValueError('Trial already has a clearance correction; regenerate from original recipe')
    gripper=build_measured(model,tcp)
    correction=propose(recipe['carry_geometry'],measurements,gripper)
    correction['proposed_tool_model_sha256']=hashlib.sha256(
        json.dumps(gripper,sort_keys=True,allow_nan=False).encode()).hexdigest()
    result=copy.deepcopy(trial)
    result['uncorrected_targets']=copy.deepcopy(trial['targets'])
    result['targets']=corrected_targets(trial['targets'],correction)
    result['clearance_correction']=correction
    result['pending']=list(result.get('pending',[]))+[
        'Physically inspect the bounded capward correction recorded in this trial',
        'Install and review the exact proposed finger/cap geometry before live planning']
    return result
