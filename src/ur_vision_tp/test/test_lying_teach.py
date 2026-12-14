"""Teaching math, input gates and persistent state. No hardware commands."""
import json
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from ur_vision_tp import lying_teach as teach


@pytest.mark.parametrize('gripper',['unknown','empty_confirmed','possibly_holding','close_commanded_unverified','open_commanded_unverified'])
def test_phase_speeds_preserve_contact_speed_and_limit_loaded_travel(gripper):
    memory={'gripper':gripper}
    for stage in ('pregrasp','grasp','place'):
        assert teach.motion_scaling(dict(action='goto',stage=stage),memory)==.01
    for axis,step in [('x',5),('z',-5),('rz',2),('z',5)]:
        assert teach.motion_scaling(dict(action='jog',axis=axis,step=step),memory)==.01
    for step in (10,20):
        assert teach.motion_scaling(dict(action='jog',axis='z',step=step),memory)==.02
    assert teach.motion_scaling(dict(action='goto',stage='home'),memory)==(.08 if gripper=='empty_confirmed' else .04)


def test_jog_is_bounded_and_authorization_is_mandatory():
    good=dict(action='jog',axis='x',step=1,execute=True,authorize_motion=True)
    assert teach.checked_request(good)['step']==1
    for changes in (dict(step=100),dict(step=float('nan')),dict(step=True),dict(axis='tool'),
                    dict(authorize_motion=False),dict(command='shell'),dict(execute='true')):
        with pytest.raises(ValueError):teach.checked_request(dict(good,**changes))
    assert teach.checked_request(dict(action='jog',axis='rz',step=-2,execute=False))['execute'] is False
    with pytest.raises(ValueError):teach.checked_request(dict(action='jog',axis='rz',step=5))


def test_gripper_requires_authorization_and_explicit_physical_confirmation():
    for action,confirmation in (('close','alignment_confirmed'),('clear','empty_confirmed')):
        request=dict(action=action,execute=True,authorize_motion=True)
        with pytest.raises(ValueError):teach.checked_request(request)
        assert teach.checked_request(dict(request,**{confirmation:True}))['action']==action
    with pytest.raises(ValueError):teach.checked_request(dict(action='open',execute=False))
    with pytest.raises(ValueError):teach.checked_request(dict(action='goto',stage='../../bad'))


def test_base_translation_and_rotation_are_about_grasp_tcp():
    position=np.array([.1,.2,.3]);rotation=Rotation.from_euler('xyz',[.1,.2,.3]).as_matrix();tcp=np.array([0,0,.15272])
    p,r=teach.offset_pose(position,rotation,tcp,'x',5)
    assert np.allclose(p-position,[.005,0,0]) and np.allclose(r,rotation)
    for axis in ('rx','ry','rz'):
        p,r=teach.offset_pose(position,rotation,tcp,axis,2)
        assert np.allclose(p+r@tcp,position+rotation@tcp)
        assert np.isclose(Rotation.from_matrix(r@rotation.T).magnitude(),np.radians(2))


def test_teaching_points_survive_restart_and_failed_write_never_replaces_memory(tmp_path):
    path=tmp_path/'teaching.json'
    data=teach.snapshot(path);data['points']['hover']={'grasp_base_m':[.1,.2,.3]}
    data['gripper']='possibly_holding';teach.save(data,path)
    assert teach.snapshot(path)==data
    with pytest.raises(ValueError):teach.save(dict(data,bad=float('nan')),path)
    assert teach.snapshot(path)==data


def test_carried_bottle_axis_and_centre_follow_jaw_convention():
    tcp=np.array([0,0,.15272])
    for name,direction in [('y',[-1,0,0]),('y_reversed',[1,0,0]),('x',[0,1,0]),('x_reversed',[0,-1,0])]:
        centre,q=teach.carry_geometry(tcp,name)
        assert np.allclose(Rotation.from_quat(q).apply([0,0,1]),direction)
        assert np.allclose(centre,tcp-np.array(direction)*.0515)


def test_teaching_action_uses_fixed_subprocess_arguments_and_prompt(monkeypatch):
    from ur_vision_tp.dashboard import Workflow
    workflow=Workflow();calls=[];writes=[]
    workflow._launch=lambda *args:calls.append(args)
    workflow.start_teaching(dict(action='jog',axis='z',step=-1,execute=True,authorize_motion=True))
    command,execute,profile=calls[-1]
    assert command[:4]==['ros2','run','ur_vision_tp','lying-teach']
    assert execute is True and profile=='careful'
    assert json.loads(command[-1])['step']==-1
    workflow.authorized=True;workflow.tail=''
    monkeypatch.setattr('os.write',lambda _,data:writes.append(data))
    workflow._consume('Type TEACH:',1);workflow._consume('Type TEACH:',1)
    assert writes==[b'TEACH\n']


@pytest.mark.parametrize('action,execute',[('jog',False),('jog',True),('record',False),('close',True),('clear',True)])
def test_robot_runner_previews_without_motion_and_records_without_planning(monkeypatch,tmp_path,action,execute):
    import copy,sys
    from ur_cartesian_tp import cli
    from ur_vision_tp import search_execution,tool_geometry
    from ur_cartesian_tp.dual_quaternion import DualQuaternion
    root=tmp_path;config=root/'src/ur_vision_tp/config';config.mkdir(parents=True)
    (config/'lying_bottle_task.json').write_text('{"hover_jaw_axis":"y"}')
    (config/'grasp_tcp.json').write_text('{}')
    candidate=root/'tp_data/vision/handeye/calibration_20261020T142658/candidate.json';candidate.parent.mkdir(parents=True);candidate.write_text('{}')
    contract=root/'tp_data/vision/search/scene_contract.json';contract.parent.mkdir(parents=True);contract.write_text('{}')
    pose=DualQuaternion.from_pose([.1,.2,.3],[0,0,0,1]);scene={'robot_state':{'attached_collision_objects':[]}}
    calls=[];saved=[]
    class Robot:
        model_hash='model'
        def __init__(self,args):self.args=args
        def spin_for(self,*a):pass
        def discover_model(self):pass
        def require_calibration(self):pass
        def readiness(self):pass
        def check_signals(self):pass
        def call(self,*args):
            calls.append('io_failed');return SimpleNamespace(success=False)
        def stationary(self):return None,pose,{'joint':0}
        def scene_snapshot(self):return copy.deepcopy(scene)
        def destroy_node(self):calls.append('destroy')
    monkeypatch.setattr(teach,'ROOT',root)
    monkeypatch.setattr(teach,'snapshot',lambda:dict(schema=1,points={},gripper='empty_confirmed'))
    monkeypatch.setattr(teach,'save',lambda data:saved.append(copy.deepcopy(data)))
    monkeypatch.setattr(cli,'Robot',Robot)
    monkeypatch.setattr(teach,'attach_bottle',lambda *a,**k:calls.append('attach'))
    def plan(robot,target,**kwargs):
        assert kwargs['unwrap_continuous'] is True
        calls.append(('plan',target.to_pose()))
    monkeypatch.setattr(cli,'plan',plan)
    def execution(robot,**kwargs):
        assert kwargs['confirmation']({'scene_hash':cli.digest(scene)})
        calls.append('execute')
    monkeypatch.setattr(cli,'execute',execution)
    monkeypatch.setattr(search_execution,'validate_scene_contract',lambda *a:None)
    tcp=np.eye(4);tcp[2,3]=.15272
    monkeypatch.setattr(tool_geometry,'load_tcp',lambda *a:({},tcp))
    monkeypatch.setitem(sys.modules,'rclpy',SimpleNamespace(init=lambda **k:None,ok=lambda:False))
    monkeypatch.setattr(sys.stdin,'isatty',lambda:True)
    monkeypatch.setattr('builtins.input',lambda *a:'TEACH')
    request=teach.checked_request(dict(action=action,axis='x',step=1,stage='hover',execute=execute,authorize_motion=True,alignment_confirmed=True,empty_confirmed=True))
    if action=='close':
        with pytest.raises(RuntimeError,match='Gripper I/O failed'):teach.run(request)
        assert calls.index('attach')<calls.index('io_failed')
        assert saved[-1]['gripper']=='possibly_holding'
        assert 'execute' not in calls
        return
    assert teach.run(request)==0
    assert ('execute' in calls)==(execute and action=='jog')
    if action=='record':
        assert not any(isinstance(c,tuple) and c[0]=='plan' for c in calls)
        assert np.allclose(saved[-1]['points']['hover']['grasp_base_m'],[.1,.2,.45272])
    elif action=='clear':
        assert saved[-1]['gripper']=='empty_confirmed'
        assert 'attach' in calls and 'execute' not in calls
    else:
        target=next(c[1] for c in calls if isinstance(c,tuple) and c[0]=='plan')
        assert np.allclose(target[0],[.101,.2,.3])


def test_attached_bottle_is_added_and_removed_without_arm_commands():
    calls=[]
    def call(kind,name,request,timeout):
        calls.append((name,request));return SimpleNamespace(success=True)
    robot=SimpleNamespace(call=call,scene_snapshot=lambda:{'world':{'collision_objects':[]}})
    teach.attach_bottle(robot,np.array([0,0,.15272]),'y')
    name,request=calls[-1]
    assert name=='/apply_planning_scene'
    assert request.scene.is_diff and request.scene.robot_state.is_diff
    assert not request.scene.world.collision_objects
    item=request.scene.robot_state.attached_collision_objects[0]
    assert item.object.id==teach.OBJECT and item.link_name=='tool0'
    assert list(item.object.primitives[0].dimensions)==[.132,.022]
    assert item.touch_links==['tool0','flange','wrist_3_link']
    teach.attach_bottle(robot,np.array([0,0,.15272]),'y',remove=True)
    item=calls[-1][1].scene.robot_state.attached_collision_objects[0]
    assert item.object.operation==item.object.REMOVE
    assert not item.object.primitives


def test_release_transfers_bottle_to_world_at_measured_tool_pose():
    calls=[]
    robot=SimpleNamespace(call=lambda kind,name,req,timeout:(calls.append(req) or SimpleNamespace(success=True)))
    tcp=np.array([0,0,.15272]);tool_position=np.array([.1,.2,.3]);tool_q=Rotation.from_euler('z',90,degrees=True).as_quat()
    teach.attach_bottle(robot,tcp,'y',remove=True,release_pose=(tool_position,tool_q))
    req=calls[-1];attached=req.scene.robot_state.attached_collision_objects[0]
    world=req.scene.world.collision_objects[0]
    assert attached.object.operation==attached.object.REMOVE
    assert world.operation==world.ADD and world.id==teach.OBJECT
    assert world.header.frame_id=='base_link'
    pose=world.primitive_poses[0]
    assert np.allclose([pose.position.x,pose.position.y,pose.position.z],[.1,.2515,.45272])


def test_reattachment_removes_world_object_only_when_it_exists():
    calls=[]
    robot=SimpleNamespace(call=lambda kind,name,req,timeout:(calls.append(req) or SimpleNamespace(success=True)),
        scene_snapshot=lambda:{'world':{'collision_objects':[{'id':teach.WORLD_OBJECT}]}})
    teach.attach_bottle(robot,np.array([0,0,.15272]),'y')
    world=calls[-1].scene.world.collision_objects
    assert len(world)==1 and world[0].id==teach.WORLD_OBJECT
    assert world[0].operation==world[0].REMOVE


def test_large_lift_increments_are_upward_only_and_require_authorization():
    for value in (10,20):
        request=dict(action='jog',axis='z',step=value,execute=True,authorize_motion=True)
        assert teach.checked_request(request)['step']==value
        for changes in (dict(axis='x'),dict(axis='y'),dict(step=-value),dict(authorize_motion=False)):
            with pytest.raises(ValueError):teach.checked_request(dict(request,**changes))
    with pytest.raises(ValueError):
        teach.checked_request(dict(action='jog',axis='z',step=50,execute=True,authorize_motion=True))


def test_supported_envelope_contains_entire_measured_cylinder_and_is_tangent_to_table():
    from pathlib import Path
    fixture=json.loads((Path(__file__).parent/'fixtures/supported_grasp_20261209.json').read_text())
    scene,pose=fixture['scene'],fixture['grasp_pose']
    geometry=teach.supported_geometry(scene,pose,np.array([0,0,.15272]),'y',0.)
    local,q,height,radius=teach.geometry_parameters(geometry,None,None)
    tool_rotation=Rotation.from_quat(pose['quaternion_xyzw'])
    centre=np.array(pose['translation_m'])+tool_rotation.apply(local)
    shape_rotation=tool_rotation*Rotation.from_quat(q)
    assert np.isclose(centre[2]-radius,0.,atol=1e-12)
    assert np.isclose(radius,.022) and np.isclose(height,.132)
    axis=np.array(scene['bottom_to_cap_axis_base']);axis[2]=0;axis/=np.linalg.norm(axis)
    side=np.cross(axis,[0,0,1.]);nominal=np.array(geometry['nominal_centre_base_m'])
    for axial in (-.064,0,.064):
        for angle in np.linspace(0,2*np.pi,73):
            point=nominal+axial*axis+.020*(np.cos(angle)*side+np.sin(angle)*np.array([0,0,1.]))
            relative=shape_rotation.inv().apply(point-centre)
            assert np.linalg.norm(relative[:2])<=radius+1e-10
            assert abs(relative[2])<=height/2+1e-10
    moved=dict(pose,translation_m=(np.array(pose['translation_m'])+[.02,0,0]).tolist())
    with pytest.raises(ValueError,match='does not match'):teach.supported_geometry(scene,moved,np.array([0,0,.15272]),'y',0.)
    with pytest.raises(ValueError,match='table differ'):teach.supported_geometry(scene,pose,np.array([0,0,.15272]),'y',.02)


def test_supported_calibration_requires_explicit_support_confirmation():
    request=dict(action='calibrate',execute=True,authorize_motion=True)
    with pytest.raises(ValueError):teach.checked_request(request)
    assert teach.checked_request(dict(request,supported_confirmed=True))['action']=='calibrate'


def measured_support_fixture():
    from pathlib import Path
    return json.loads((Path(__file__).parent/'fixtures/measured_support_20261214.json').read_text())


def test_measured_support_replays_real_images_without_changing_saved_scene():
    import copy
    f=measured_support_fixture();before=copy.deepcopy(f)
    scene=teach.measured_support_scene(f['scene'],f['report'],f['candidate'],0.)
    assert f==before
    proof=scene['evidence']['measured_support_plane']
    assert proof['observations']==20
    assert proof['original_marker_z_base_m']>.010
    assert proof['marker_z_base_m']==.006
    assert proof['max_reprojection_rms_px']<1.5
    assert scene['cap_face_centre_base_m']==f['scene']['cap_face_centre_base_m']
    geometry=teach.supported_geometry(scene,f['grasp_pose'],np.array([0,0,.15272]),'y',0.)
    assert geometry['radius_m']==.022
    p=np.asarray(f['grasp_pose']['translation_m'])
    centre=p+Rotation.from_quat(f['grasp_pose']['quaternion_xyzw']).apply(geometry['centre_tool_m'])
    assert np.isclose(centre[2]-geometry['radius_m'],0.)


@pytest.mark.parametrize('fault',['bad_corners','wrong_height','duplicate','missing','calibration','xy_shift','large_bias'])
def test_measured_support_rejects_bad_evidence(fault):
    f=measured_support_fixture();table=0.
    rows=f['report']['entries']['marker']['samples']
    if fault=='bad_corners':rows[-1]['evidence']['corners_px'][0][0]+=15
    elif fault=='wrong_height':table=-.004
    elif fault=='duplicate':rows[-1]['image_stamp_ns']=rows[-2]['image_stamp_ns']
    elif fault=='missing':rows.pop()
    elif fault=='calibration':f['report']['camera_calibration']={}
    elif fault=='xy_shift':rows[-1]['position_base_m'][0]+=.01
    elif fault=='large_bias':f['scene']['evidence']['marker_base_m'][2]=.020
    with pytest.raises(ValueError):
        teach.measured_support_scene(f['scene'],f['report'],f['candidate'],table)


def test_supported_calibration_updates_model_without_arm_or_gripper_commands(monkeypatch,tmp_path):
    import copy,sys
    from pathlib import Path
    from ur_cartesian_tp import cli
    from ur_cartesian_tp.dual_quaternion import DualQuaternion
    from ur_vision_tp import lying_auto,tool_geometry,search_execution
    from ur_vision_tp import support_contact
    fixture=json.loads((Path(__file__).parent/'fixtures/supported_grasp_20261209.json').read_text())
    config=tmp_path/'src/ur_vision_tp/config';config.mkdir(parents=True)
    (config/'lying_bottle_task.json').write_text('{"hover_jaw_axis":"y"}')
    (config/'grasp_tcp.json').write_text('{}')
    candidate=tmp_path/'tp_data/vision/handeye/calibration_20261020T142658/candidate.json';candidate.parent.mkdir(parents=True);candidate.write_text('{}')
    search=tmp_path/'tp_data/vision/search';search.mkdir(parents=True)
    (search/'scene_contract.json').write_text('{}');(search/'memory.json').write_text('{"created_at_unix_s":100}')
    table=dict(id='table_search_envelope',primitive='cylinder',dimensions_m=[.05,.72],T_frame_shape=np.eye(4).tolist());table['T_frame_shape'][2][3]=-.025
    (search/'generated_scene.json').write_text(json.dumps({'world':[table]}))
    pose=DualQuaternion.from_pose(fixture['grasp_pose']['translation_m'],fixture['grasp_pose']['quaternion_xyzw'])
    calls=[];saved=[]
    class Robot:
        model_hash='model'
        def __init__(self,args):self.args=args
        def spin_for(self,*a):pass
        def discover_model(self):pass
        def require_calibration(self):pass
        def readiness(self):pass
        def check_signals(self):pass
        def stationary(self):return SimpleNamespace(attached_collision_objects=[]),pose,{}
        def valid_state(self,state):calls.append('check')
        def scene_snapshot(self):return {}
        def destroy_node(self):pass
    memory=dict(schema=1,points={'grasp':dict(tool_pose=fixture['grasp_pose'],model_hash='model')},gripper='close_commanded_unverified')
    monkeypatch.setattr(teach,'ROOT',tmp_path);monkeypatch.setattr(teach,'snapshot',lambda:copy.deepcopy(memory));monkeypatch.setattr(teach,'save',lambda data:saved.append(data))
    monkeypatch.setattr(cli,'Robot',Robot)
    monkeypatch.setattr(search_execution,'validate_scene_contract',lambda *a:None)
    monkeypatch.setattr(lying_auto,'validated_scene',lambda *a,**k:fixture['scene'])
    tcp=np.eye(4);tcp[2,3]=.15272;monkeypatch.setattr(tool_geometry,'load_tcp',lambda *a:({},tcp))
    def attachment(robot,tcp,jaw,**kwargs):
        assert kwargs['geometry']['source']=='observed_axis_and_recorded_supported_grasp'
        calls.append('attach')
    monkeypatch.setattr(teach,'attach_bottle',attachment)
    monkeypatch.setattr(support_contact,'supported_valid_state',lambda robot,state,policy:robot.valid_state(state))
    monkeypatch.setitem(sys.modules,'rclpy',SimpleNamespace(init=lambda **k:None,ok=lambda:False))
    monkeypatch.setattr(sys.stdin,'isatty',lambda:True);monkeypatch.setattr('builtins.input',lambda *a:'TEACH')
    assert teach.run(teach.checked_request(dict(action='calibrate',execute=True,authorize_motion=True,supported_confirmed=True)))==0
    assert calls==['check','attach','check']
    assert saved[-1]['gripper']=='close_commanded_unverified'
    assert saved[-1]['carry_geometry']['radius_m']==.022
