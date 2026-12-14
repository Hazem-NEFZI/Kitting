"""Initial support contact is bounded; it never becomes a general collision waiver."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pytest
from ur_vision_tp.support_contact import SupportContact
from ur_vision_tp import lying_teach as teach


def normalized_attachment():
    from rosidl_runtime_py.convert import message_to_ordereddict
    _,g=fixture();expected=message_to_ordereddict(teach.geometry_attachment(g,None,None))
    actual=copy.deepcopy(expected);actual['touch_links']=sorted(actual['touch_links'])
    actual['object']['pose']=actual['object']['primitive_poses'][0]
    actual['object']['primitive_poses']=[copy.deepcopy(expected['object']['pose'])]
    actual['object']['pose']['position']['z']+=1e-16
    return actual,expected


def test_attachment_roundtrip_accepts_equivalent_composed_pose_and_touch_order():
    from ur_vision_tp.support_contact import validate_attachment
    actual,expected=normalized_attachment()
    validate_attachment(actual,expected)
    for key in 'xyzw':actual['object']['pose']['orientation'][key]*=-1
    validate_attachment(actual,expected)


@pytest.mark.parametrize('fault',['touch','frame','link','id','size','extra_shape','translation','rotation','nonfinite','duplicate'])
def test_attachment_comparison_still_rejects_physical_changes(fault):
    from ur_vision_tp.support_contact import validate_attachment
    actual,expected=normalized_attachment()
    if fault=='touch':actual['touch_links'].append('elbow_link')
    elif fault=='frame':actual['object']['header']['frame_id']='base_link'
    elif fault=='link':actual['link_name']='flange'
    elif fault=='id':actual['object']['id']='other_bottle'
    elif fault=='size':actual['object']['primitives'][0]['dimensions'][1]+=.000001
    elif fault=='extra_shape':actual['object']['meshes']=[{}]
    elif fault=='translation':actual['object']['pose']['position']['z']+=.000001
    elif fault=='rotation':actual['object']['pose']['orientation']=dict(x=0.,y=0.,z=0.,w=1.)
    elif fault=='nonfinite':actual['object']['pose']['position']['x']=float('nan')
    elif fault=='duplicate':actual['touch_links'].append(actual['touch_links'][0])
    with pytest.raises(RuntimeError):validate_attachment(actual,expected)


def fixture():
    f=json.loads((Path(__file__).parent/'fixtures/measured_support_20261214.json').read_text())
    s=teach.measured_support_scene(f['scene'],f['report'],f['candidate'],0.)
    g=teach.supported_geometry(s,f['grasp_pose'],np.array([0,0,.15272]),'y',0.)
    return f['grasp_pose'],g


def response(depth=.000025,other=False):
    c=NS(contact_body_1='table_search_envelope',contact_body_2='teaching_held_bottle',
         depth=depth,header=NS(frame_id='base_link'),position=NS(z=-depth/2),normal=NS(z=1.))
    if other:c.contact_body_1='tool_search_assembly'
    return NS(valid=False,contacts=[c],constraint_result=[])


def test_supported_contact_accepts_only_shallow_table_contact_and_clear_states():
    p,g=fixture();policy=SupportContact(p,.01,g)
    policy.check_result(response())
    assert policy.accepted_contacts==1
    policy.check_result(NS(valid=True,contacts=[],constraint_result=[]))
    with pytest.raises(RuntimeError):policy.check_result(response(other=True))


@pytest.mark.parametrize('fault',['deep','nan','empty','constraint','side','under','frame','inconsistent'])
def test_supported_contact_rejects_other_invalid_states(fault):
    p,g=fixture();policy=SupportContact(p,.01,g);r=response()
    if fault=='deep':r.contacts[0].depth=.000101
    elif fault=='nan':r.contacts[0].depth=float('nan')
    elif fault=='empty':r.contacts=[]
    elif fault=='constraint':r.constraint_result=[NS(result=False)]
    elif fault=='side':r.contacts[0].normal.z=0
    elif fault=='under':r.contacts[0].position.z=-.05
    elif fault=='frame':r.contacts[0].header.frame_id='world'
    elif fault=='inconsistent':r.valid=True
    with pytest.raises(RuntimeError):policy.check_result(r)


def test_both_contact_pairs_are_checked():
    p,g=fixture();policy=SupportContact(p,.01,g)
    r=response();r.contacts+=response(other=True).contacts
    with pytest.raises(RuntimeError):policy.check_result(r)


@pytest.mark.parametrize('offset',[[.001,0,0],[0,.001,0],[0,0,-.00011],[0,0,.011]])
def test_support_corridor_rejects_sideways_downward_and_overshoot(offset):
    p,g=fixture();policy=SupportContact(p,.01,g)
    with pytest.raises(RuntimeError):policy.check_pose(np.array(p['translation_m'])+offset,p['quaternion_xyzw'])


def test_support_corridor_accepts_vertical_lift_but_rejects_rotation_and_edge():
    from scipy.spatial.transform import Rotation
    p,g=fixture();policy=SupportContact(p,.01,g)
    policy.check_pose(np.array(p['translation_m'])+[0,0,.01],p['quaternion_xyzw'])
    rotated=(Rotation.from_quat(p['quaternion_xyzw'])*Rotation.from_euler('z',1,degrees=True)).as_quat()
    with pytest.raises(RuntimeError):policy.check_pose(p['translation_m'],rotated)
    p['translation_m'][0]=.71;policy=SupportContact(p,.01,g)
    with pytest.raises(RuntimeError):policy.check_pose(p['translation_m'],p['quaternion_xyzw'])


def test_support_check_cannot_hide_joint_limit_violation():
    p,g=fixture();policy=SupportContact(p,.01,g)
    names=['j'+str(i) for i in range(6)]
    robot=NS(names=names,limits={n:(-1.,1.,1.,1.) for n in names})
    state=NS(joint_state=NS(name=names,position=[0,0,0,0,0,2.]))
    with pytest.raises(ValueError):policy.check_state(robot,state,response())


@pytest.mark.parametrize('joint_type,xyz,rpy,accepted',[
    ('fixed','0 0 0','0 0 0',True),
    ('fixed','0 0 .01','0 0 0',False),
    ('fixed','0 0 0','0 0 3.14',False),
    ('revolute','0 0 0','0 0 0',False)])
def test_contact_frame_alias_requires_model_proof(joint_type,xyz,rpy,accepted):
    p,g=fixture();policy=SupportContact(p,.01,g);names=['j'+str(i) for i in range(6)]
    state=NS(joint_state=NS(name=names,position=[0.]*6))
    robot=NS(names=names,limits={n:(-1.,1.,1.,1.) for n in names},
        description=f'<robot><joint type="{joint_type}"><parent link="world"/><child link="base_link"/><origin xyz="{xyz}" rpy="{rpy}"/></joint></robot>',
        fk=lambda s:NS(to_pose=lambda:(p['translation_m'],p['quaternion_xyzw'])))
    r=response();r.contacts[0].header.frame_id='world'
    if accepted:policy.check_state(robot,state,r)
    else:
        with pytest.raises(RuntimeError):policy.check_state(robot,state,r)


def test_enable_only_changes_this_robot_and_still_requires_full_collision_validation(monkeypatch):
    from ur_vision_tp.support_contact import enable_supported_lift
    from moveit_msgs.srv import GetCartesianPath
    from ur_cartesian_tp import validation
    p,g=fixture();policy=SupportContact(p,.01,g);calls=[]
    class Robot:
        args=NS(mode='cartesian',frame='base_link',tool='tool0',group='ur_manipulator',validation_samples=100)
        def call(self,kind,name,req,timeout):calls.append(req);return 'result'
        def readiness(self):pass
    r=Robot();other=Robot();enable_supported_lift(r,policy)
    req=GetCartesianPath.Request();req.avoid_collisions=True
    assert r.call(GetCartesianPath,'/compute_cartesian_path',req,5)=='result'
    assert calls[-1].avoid_collisions is False and req.avoid_collisions is True
    assert other.call.__func__ is Robot.call
    # Planning output is not allowed to evade continuous joint validation.
    monkeypatch.setattr(validation,'validate_trajectory',lambda *a:None)
    # validate_path captured the original validator, so malformed trajectories
    # must reject before any requests or execution can occur.
    r.names=[];r.limits={}
    with pytest.raises((ValueError,AttributeError)):r.validate_path(NS(),None)
