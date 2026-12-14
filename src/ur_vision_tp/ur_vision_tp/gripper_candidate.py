"""Offline-only stock 2FG7 silicone/inward finger collision candidate.

Source: OnRobot/onrobot-ros2, onrobot_2fg7/urdf/onrobot_2fg7_macro.xacro.
Numeric collision dimensions follow the manufacturer's simplified model.
Mount yaw and TCP-aligned Z are APPLICATION ASSUMPTIONS requiring review.
This function never applies a scene and never approves its own geometry.
"""
import copy
import math
import numpy as np
from scipy.spatial.transform import Rotation

SOURCE='https://github.com/OnRobot/onrobot-ros2/blob/main/onrobot_2fg7/urdf/onrobot_2fg7_macro.xacro'


def build(model,tcp,opening_mm=37.,padding_m=.002):
    opening=float(opening_mm)/1000
    offset=np.asarray(tcp['translation_m'],float)
    if (offset.shape!=(3,) or not np.isfinite(offset).all() or not np.allclose(offset[:2],0)
            or not np.allclose(tcp['rotation_vector_rad'],0)
            or not math.isfinite(opening) or not .001<=opening<=.037
            or not math.isfinite(padding_m) or not .001<=padding_m<=.005):
        raise ValueError('Invalid stock inward 2FG7 candidate inputs')
    result=copy.deepcopy(model)
    assembly=next(o for o in result['attached'] if o['id']=='tool_search_assembly')
    others=[c for c in assembly['components'] if c['name']!='gripper_all_yaw_envelope']
    if len(others)!=len(assembly['components'])-1:raise ValueError('Expected one original gripper envelope')
    # Stock silicone inward tips yield gap = 2*stroke - 1 mm.
    stroke=(opening+.001)/2
    mount=np.eye(4);mount[:3,:3]=Rotation.from_euler('z',90,degrees=True).as_matrix()
    mount[2,3]=float(offset[2])-(.11299+.046)
    def component(name,size,position,rotation=None,parent=mount):
        t=np.eye(4);t[:3,3]=position
        if rotation is not None:t[:3,:3]=rotation
        return dict(name=name,primitive='box',dimensions_m=(np.asarray(size)+2*padding_m).tolist(),T_tool0_shape=(parent@t).tolist())
    parts=[component('2fg7_body_candidate',[.090,.071,.11449],[0,0,.0561])]
    for sign,label,rpy in ((1,'right',[math.pi,-math.pi/2,0]),(-1,'left',[0,-math.pi/2,0])):
        joint=np.eye(4);joint[:3,:3]=Rotation.from_euler('xyz',rpy).as_matrix()
        joint[:3,3]=[sign*.0115,0,.11299]
        joint[:3,3]+=joint[:3,:3]@np.array([0,0,stroke])
        # 35 mm transverse breadth conservatively includes the supplied custom
        # value and the manufacturer's 34 mm silicone top pad.
        parts.append(component(label+'_silicone_tip_candidate',[.038,.035,.007],[.027,0,-.0085],parent=mount@joint))
        parts.append(component(label+'_finger_stem_candidate',[.007,.0274,.0192],[.0035,0,-.00144],parent=mount@joint))
    assembly['components']=parts+others
    result.update(environment_verified=False,robot_motion=False,applied_to_moveit=False,
                  candidate_only=True,kind='unverified_2fg7_finger_candidate',
                  gripper_candidate=dict(source=SOURCE,opening_mm=opening_mm,padding_m=padding_m,
                    T_tool0_model_base=mount.tolist(),
                    assumptions=['Stock silicone inward fingertips match the installed hardware',
                                 'Closing axis is tool0 Y; bottle axis is tool0 X',
                                 'Manufacturer tip end aligned to existing grasp TCP; mount alignment unverified',
                                 'Commanded opening is not measured opening'],
                    physical_review_required=True))
    return result


def build_measured(model,tcp,opening_mm=37.,padding_m=.002):
    """Separate body/fingers using already reported mounted-tool dimensions.

    Use the larger reported bounds where the pendant and earlier measurements
    differ (45 vs 39 mm length, 11 vs 7 mm closing thickness). A 35 mm breadth
    is retained. These envelopes never claim a measurement of current opening.
    Existing stock candidate is kept available for diagnostic comparisons.
    """
    result=build(model,tcp,opening_mm,padding_m)  # common validation/camera retention
    reported=model['reported_dimensions_m']
    length=float(reported['finger_length'])
    total=float(reported['gripper_height'])
    width=float(reported['gripper_width'])
    depth=max(float(reported['gripper_depth']),.071)
    if not np.isfinite([length,total,width,depth]).all() or not np.allclose(
            [length,total,width],[.045,.150,.090],rtol=0,atol=1e-9):
        raise ValueError('Expected previously supplied mounted gripper measurements')
    opening=float(opening_mm)/1000
    tip=float(tcp['translation_m'][2])
    body_height=total-length
    def box(name,dimensions,centre):
        pose=np.eye(4);pose[:3,3]=centre
        return dict(name=name,primitive='box',
            dimensions_m=(np.asarray(dimensions)+2*padding_m).tolist(),T_tool0_shape=pose.tolist())
    # Align the measured finger end with the saved grasp TCP, retaining the
    # unverified tool0-Y closing-axis convention used in the taught hover.
    parts=[box('measured_2fg7_body',[width,depth,body_height],
               [0,0,tip-length-body_height/2])]
    for sign,label in ((1,'right'),(-1,'left')):
        parts.append(box(label+'_measured_finger',[.035,.011,length],
                         [0,sign*(opening/2+.011/2),tip-length/2]))
    assembly=next(a for a in result['attached'] if a['id']=='tool_search_assembly')
    original=next(a for a in model['attached'] if a['id']=='tool_search_assembly')
    assembly['components']=parts+[c for c in original['components']
                                 if c['name']!='gripper_all_yaw_envelope']
    result['kind']='reported_dimensions_2fg7_finger_candidate'
    result['gripper_candidate']=dict(source='Previously supplied mounted-tool measurements and pendant settings',
        opening_mm=opening_mm,padding_m=padding_m,
        nominal_body_dimensions_m=[width,depth,body_height],
        nominal_finger_dimensions_m=[.035,.011,length],
        assumptions=['Closing axis tool0 Y; transverse breadth tool0 X',
                     'Finger ends aligned to existing grasp TCP',
                     'Reported 45/39 mm lengths and 11/7 mm thicknesses enclosed by larger bounds',
                     'Commanded opening is not measured opening'],physical_review_required=True)
    return result
