"""Object-relative taught targets. Geometry proposals, never motion authorization.

Pickup targets follow the observed cap and directed bottle axis. Placement
targets follow the marker's decoded yaw. Home remains a robot joint posture.
"""
import copy
import hashlib
import json
import math
import numpy as np
from scipy.spatial.transform import Rotation
from .tracking import checked_transform

PICKUP=('hover','grasp','lift')
PLACEMENT=('preplace','place','retreat')


def pose_matrix(pose):
    p=np.asarray(pose['translation_m'],float);q=np.asarray(pose['quaternion_xyzw'],float)
    if p.shape!=(3,) or q.shape!=(4,) or not np.isfinite(np.r_[p,q]).all() or abs(np.linalg.norm(q)-1)>1e-6:
        raise ValueError('Invalid taught pose')
    matrix=np.eye(4);matrix[:3,:3]=Rotation.from_quat(q).as_matrix();matrix[:3,3]=p
    return matrix


def pose_data(matrix):
    matrix=checked_transform(matrix)
    return dict(translation_m=matrix[:3,3].tolist(),quaternion_xyzw=Rotation.from_matrix(matrix[:3,:3]).as_quat().tolist())


def bottle_frame(scene,table_z):
    axis=np.asarray(scene['bottom_to_cap_axis_base'],float)
    cap=np.asarray(scene['cap_face_centre_base_m'],float)
    if (axis.shape!=(3,) or cap.shape!=(3,) or not np.isfinite(np.r_[axis,cap,table_z]).all()
            or abs(np.linalg.norm(axis)-1)>1e-6 or abs(axis[2])>.002):
        raise ValueError('Need a finite horizontal directed bottle axis')
    if abs(float(scene['measured_length_mm'])-128)>1e-6 or abs(float(scene['measured_body_diameter_mm'])-40)>1e-6:
        raise ValueError('Recipe is for the same measured 128 x 40 mm bottle')
    if abs(cap[2]-(table_z+.020))>.010:
        raise ValueError('Bottle is not on the reviewed support plane')
    axis=axis.copy();axis[2]=0.;axis/=np.linalg.norm(axis)
    result=np.eye(4);result[:3,0]=axis;result[:3,1]=np.cross([0,0,1.],axis)
    result[:3,3]=[cap[0],cap[1],table_z+.020]
    return checked_transform(result)


def marker_frame(report,candidate,table_z):
    """Use all 20 decoded corner sets, fixed measured height, and strict fit."""
    from .calibration import Calibration
    from .markers import pose_candidates
    from .marker_plane import resolve_horizontal_marker
    rows=report['entries']['marker']['samples']
    stamps=[r['image_stamp_ns'] for r in rows]
    if len(rows)!=20 or len(set(stamps))!=20 or stamps!=sorted(stamps):
        raise ValueError('Marker frame needs 20 distinct ordered observations')
    if report['camera_calibration']!=candidate['camera_calibration']:
        raise ValueError('Marker intrinsics changed')
    cal=Calibration.from_dict(candidate['camera_calibration'])
    mount=checked_transform(candidate['T_tool0_camera']);side=float(candidate['marker_side_m'])
    poses=[];errors=[]
    for row in rows:
        e=row['evidence'];corners=e['corners_px']
        marker=dict(corners_px=corners,pose_candidates=pose_candidates(corners,cal,side))
        fit=resolve_horizontal_marker(marker,cal,checked_transform(e['T_base_tool0'])@mount,
                                      known_z=table_z+.006,side_m=side,max_error_px=1.5)
        transform=fit['T_base_marker']
        if np.linalg.norm(transform[:2,3]-np.asarray(row['position_base_m'])[:2])>.003:
            raise ValueError('Known-height marker fit moves XY by over 3 mm')
        poses.append(transform);errors.append(fit['reprojection_rms_px'])
    positions=np.array([p[:3,3] for p in poses]);axes=np.array([p[:3,0] for p in poses])
    if np.ptp(positions,axis=0).max()>.003 or np.min(axes@axes[-1])<math.cos(math.radians(2)):
        raise ValueError('Marker position or yaw is unstable')
    result=poses[-1].copy();result[:3,3]=np.median(positions,axis=0)
    return result,dict(observations=20,max_reprojection_rms_px=max(errors))


def freeze(teaching,scene,marker,candidate_hash,config_hash,*,model_description_hash=None):
    points=teaching['points'];geometry=teaching.get('carry_geometry',{})
    if geometry.get('source')!='observed_axis_and_recorded_supported_grasp':
        raise ValueError('A calibrated supported grasp is required')
    required=(*PICKUP,*PLACEMENT,'home')
    if any(s not in points for s in required):raise ValueError('Teaching is incomplete')
    models={points[s]['model_hash'] for s in required}
    if len(models)!=1:raise ValueError('Mixed teaching robot models')
    table=float(geometry['support_z_base_m']);bottle=bottle_frame(scene,table)
    marker=checked_transform(marker)
    if abs(marker[2,3]-(table+.006))>1e-6:raise ValueError('Marker support height changed')
    calibration=pose_matrix(geometry['calibration_tool_pose']);grasp=pose_matrix(points['grasp']['tool_pose'])
    if np.linalg.norm(calibration[:3,3]-grasp[:3,3])>.002 or Rotation.from_matrix(calibration[:3,:3].T@grasp[:3,:3]).magnitude()>math.radians(2):
        raise ValueError('Carry calibration differs from the taught grasp')
    relative={}
    for stage in (*PICKUP,*PLACEMENT):
        anchor=bottle if stage in PICKUP else marker
        relative[stage]=(np.linalg.inv(anchor)@pose_matrix(points[stage]['tool_pose'])).tolist()
    if points['lift']['tool_pose']['translation_m'][2]-points['grasp']['tool_pose']['translation_m'][2]<.030:
        raise ValueError('Lift must clear the supported grasp by at least 30 mm')
    planner_model=models.pop()
    result=dict(schema=1,kind='object_relative_lying_recipe',candidate_sha256=candidate_hash,
                config_sha256=config_hash,model_sha256=model_description_hash or planner_model,
                planner_model_sha256=planner_model,teaching_fingerprint=teaching['fingerprint'],
                table_z_base_m=table,relative_tool_poses=relative,home=copy.deepcopy(points['home']),
                carry_geometry=copy.deepcopy(geometry),sequence_execution_enabled=False,
                physical_grip_feedback_available=False,
                pending=['Validate adapted grasp and finger clearance',
                         'Validate collision-checked supported release and retreat',
                         'Define supervised command-only grip/release failure policy'])
    result['id']=hashlib.sha256(json.dumps(result,sort_keys=True,allow_nan=False).encode()).hexdigest()
    return result


def adapt(recipe,scene,marker,candidate_hash,config_hash,model_hash):
    body={k:v for k,v in recipe.items() if k!='id'}
    if hashlib.sha256(json.dumps(body,sort_keys=True,allow_nan=False).encode()).hexdigest()!=recipe.get('id'):
        raise ValueError('Recipe integrity changed')
    if (recipe.get('schema')!=1 or recipe.get('kind')!='object_relative_lying_recipe'
            or recipe['candidate_sha256']!=candidate_hash or recipe['config_sha256']!=config_hash
            or recipe['model_sha256']!=model_hash):raise ValueError('Recipe calibration, configuration or robot model changed')
    marker=checked_transform(marker);table=recipe['table_z_base_m'];bottle=bottle_frame(scene,table)
    if abs(marker[2,3]-(table+.006))>1e-6 or np.linalg.norm(marker[:2,2])>1e-6 or marker[2,2]<.999999:
        raise ValueError('Destination must be horizontal on the same support')
    targets={}
    for stage,local in recipe['relative_tool_poses'].items():
        anchor=bottle if stage in PICKUP else marker
        target=anchor@checked_transform(local)
        if np.linalg.norm(target[:2,3])>.65 or not 0<target[2,3]<1.:
            raise ValueError('Adapted target outside the recipe study bounds')
        targets[stage]=pose_data(target)
    # A missing taught pregrasp is a proposal, never silently certified.
    pregrasp=copy.deepcopy(targets['grasp']);pregrasp['translation_m'][2]+=.030
    if pregrasp['translation_m'][2]>targets['hover']['translation_m'][2]:
        raise ValueError('Hover does not clear the proposed pregrasp')
    targets['pregrasp']=pregrasp;targets['home']=copy.deepcopy(recipe['home']['tool_pose'])
    return dict(schema=1,recipe_id=recipe['id'],planner_model_sha256=recipe['planner_model_sha256'],
                targets=targets,home_joints_rad=copy.deepcopy(recipe['home']['joints_rad']),
                stage_order=['hover','pregrasp','grasp','close','lift','preplace','place','open','retreat','home'],
                robot_motion=False,sequence_execution_enabled=False,collision_validation='required for every live transition',
                pending=copy.deepcopy(recipe['pending']))
