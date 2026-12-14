"""Saved destination transport centres the body at clearance height, never descends."""
import copy
import json
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from ur_vision_tp import lying_teach as teach


def inputs():
    f=json.loads((Path(__file__).parent/'fixtures/measured_support_20261214.json').read_text())
    scene=teach.measured_support_scene(f['scene'],f['report'],f['candidate'],0.)
    geometry=teach.supported_geometry(scene,f['grasp_pose'],np.array([0,0,.15272]),'y',0.)
    geometry['calibration_tool_pose']=f['grasp_pose']
    pose=copy.deepcopy(f['grasp_pose']);pose['translation_m'][2]+=.11
    return pose,geometry


def test_destination_centres_physical_midpoint_without_changing_height_or_orientation():
    pose,g=inputs();marker=[-.031,.295,.006];before=copy.deepcopy(g)
    p,q=teach.destination_pose(pose['translation_m'],pose['quaternion_xyzw'],g,marker,.046,pose)
    origin=g['calibration_tool_pose'];local=Rotation.from_quat(origin['quaternion_xyzw']).inv().apply(
        np.array(g['nominal_centre_base_m'])-np.array(origin['translation_m']))
    assert np.allclose((p+Rotation.from_quat(q).apply(local))[:2],marker[:2],atol=1e-12)
    assert p[2]==pose['translation_m'][2]
    assert (Rotation.from_quat(q).inv()*Rotation.from_quat(pose['quaternion_xyzw'])).magnitude()<1e-12
    assert g==before


@pytest.mark.parametrize('fault',['low','below_lift','tilted','far','nonfinite','uncalibrated'])
def test_destination_rejects_missing_clearance_and_invalid_geometry(fault):
    pose,g=inputs();lift=copy.deepcopy(pose);marker=[-.031,.295,.006]
    if fault=='low':pose['translation_m'][2]-=.08;lift=copy.deepcopy(pose)
    elif fault=='below_lift':pose['translation_m'][2]-=.005
    elif fault=='tilted':pose['quaternion_xyzw']=(Rotation.from_quat(pose['quaternion_xyzw'])*Rotation.from_euler('y',10,degrees=True)).as_quat()
    elif fault=='far':marker[0]=-1.
    elif fault=='nonfinite':marker[0]=float('nan')
    elif fault=='uncalibrated':g['source']='generic'
    with pytest.raises(ValueError):
        teach.destination_pose(pose['translation_m'],pose['quaternion_xyzw'],g,marker,.046,lift)


def test_destination_requests_require_explicit_unchanged_scene_and_motion_authorization():
    for execute in (False,True):
        request=dict(action='destination',execute=execute,authorize_motion=execute)
        with pytest.raises(ValueError):teach.checked_request(request)
        assert teach.checked_request(dict(request,destination_confirmed=True))['action']=='destination'
    with pytest.raises(ValueError):
        teach.checked_request(dict(action='destination',execute=True,destination_confirmed=True))


def test_destination_uses_existing_fixed_dashboard_command():
    from ur_vision_tp.dashboard import Workflow
    workflow=Workflow();calls=[];workflow._launch=lambda *args:calls.append(args)
    workflow.start_teaching(dict(action='destination',execute=False,destination_confirmed=True))
    command,execute,profile=calls[-1]
    assert command[:4]==['ros2','run','ur_vision_tp','lying-teach']
    assert not execute and profile=='careful'
    assert json.loads(command[-1])['destination_confirmed'] is True


@pytest.mark.parametrize('execute',[False,True])
def test_destination_runner_previews_without_dispatch_and_rechecks_scene(monkeypatch,tmp_path,execute):
    import sys
    from types import SimpleNamespace as NS
    from rosidl_runtime_py.convert import message_to_ordereddict
    from ur_cartesian_tp import cli
    from ur_vision_tp import search_execution,search_memory,tool_geometry
    pose,g=inputs();current=cli.DualQuaternion.from_pose(pose['translation_m'],pose['quaternion_xyzw'])
    config=tmp_path/'src/ur_vision_tp/config';config.mkdir(parents=True)
    (config/'lying_bottle_task.json').write_text(json.dumps(dict(hover_jaw_axis='y',placement_surface='rigid_flat_cover',placement_support_height_mm=46)))
    (config/'grasp_tcp.json').write_text('{}')
    search=tmp_path/'tp_data/vision/search';search.mkdir(parents=True)
    (search/'scene_contract.json').write_text('{}');(search/'memory.json').write_text('{}')
    candidate=tmp_path/'candidate.json';candidate.write_text('{}')
    attachment=message_to_ordereddict(teach.geometry_attachment(g,None,None))
    scene=dict(robot_state=dict(attached_collision_objects=[attachment]))
    calls=[]
    class Robot:
        model_hash='model'
        def __init__(self,args):self.args=args
        def spin_for(self,*a):pass
        def discover_model(self):pass
        def require_calibration(self):pass
        def readiness(self):pass
        def stationary(self):return NS(),current,{}
        def scene_snapshot(self):return scene
        def destroy_node(self):pass
    memory=dict(points=dict(lift=dict(tool_pose=pose,model_hash='model')),carry_geometry=g,gripper='close_commanded_unverified')
    monkeypatch.setattr(teach,'ROOT',tmp_path);monkeypatch.setattr(teach,'snapshot',lambda:memory)
    monkeypatch.setattr(teach,'active_candidate',lambda *a:candidate);monkeypatch.setattr(cli,'Robot',Robot)
    monkeypatch.setattr(search_execution,'validate_scene_contract',lambda *a:None)
    def reference(*args,**kwargs):
        assert kwargs==dict(historical=True)
        return dict(marker_base_m=[-.031,.295,.006])
    monkeypatch.setattr(search_memory,'reference_from_memory',reference)
    tcp=np.eye(4);tcp[2,3]=.15272;monkeypatch.setattr(tool_geometry,'load_tcp',lambda *a:({},tcp))
    def plan(robot,target,**kwargs):
        calls.append('plan');assert target.to_pose()[0][2]==pytest.approx(pose['translation_m'][2])
    def dispatch(robot,**kwargs):
        calls.append('execute');assert kwargs['confirmation'](dict(scene_hash=cli.digest(scene)))
    monkeypatch.setattr(cli,'plan',plan);monkeypatch.setattr(cli,'execute',dispatch)
    monkeypatch.setitem(sys.modules,'rclpy',NS(init=lambda **k:None,ok=lambda:False))
    monkeypatch.setattr(sys.stdin,'isatty',lambda:True);monkeypatch.setattr('builtins.input',lambda *a:'TEACH')
    request=dict(action='destination',execute=execute,authorize_motion=execute,destination_confirmed=True)
    assert teach.run(teach.checked_request(request))==0
    assert calls==(['plan','execute'] if execute else ['plan'])
