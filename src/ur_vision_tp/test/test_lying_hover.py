"""Supervised hover must never descend or execute without explicit confirmation."""
import hashlib
import json
import sys
from types import SimpleNamespace
import numpy as np
import pytest
from ur_vision_tp import lying_hover,lying_plan,search_execution,search_memory,tool_geometry


@pytest.mark.parametrize('execute,answer,expected',[(False,'HOVER',0),(True,'no',0),(True,'HOVER',1)])
def test_hover_only_plans_above_cap_and_requires_its_confirmation(monkeypatch,tmp_path,execute,answer,expected):
    from ur_velocity_tp import model,kinematics
    (tmp_path/'tp_data').mkdir();(tmp_path/'src/ur_vision_tp/config').mkdir(parents=True)
    (tmp_path/'src/ur_vision_tp/config/lying_bottle_task.json').write_text(json.dumps(dict(
        placement_surface='rigid_flat_cover',placement_support_height_mm=46,cap_length_mm=25)))
    candidate=tmp_path/'candidate.json';candidate.write_text(json.dumps(dict(model_sha256=hashlib.sha256(b'model').hexdigest())))
    memory=tmp_path/'memory.json';memory.write_text(json.dumps(dict(created_at_unix_s=100)))
    names=['j'+str(i) for i in range(6)];seed={n:0 for n in names}
    scene=dict(workflow='lying_bottle_to_upright_geometry_v1',bottom_to_cap_axis_base=[0,-1,0],
        cap_face_centre_base_m=[.13,.24,.02],measured_length_mm=128,measured_body_diameter_mm=40,
        marker_support_mm=6,evidence=dict(marker_base_m=[0,0,.006],joints=seed))
    monkeypatch.setattr(lying_hover,'ROOT',tmp_path)
    monkeypatch.setattr(lying_hover,'validated_scene',lambda *a,**k:scene)
    monkeypatch.setattr(search_memory,'reference_from_memory',lambda *a,**k:{})
    monkeypatch.setattr(model,'description',lambda *a:'model')
    monkeypatch.setattr(kinematics,'Kinematics',lambda *a:SimpleNamespace(names=names))
    monkeypatch.setattr(tool_geometry,'load_tcp',lambda *a:({},np.eye(4)))
    monkeypatch.setattr(lying_hover,'reobserve',lambda *a:scene)
    monkeypatch.setattr(lying_hover,'install_destination_bound',lambda *a:None)
    goals=[]
    def solve(model,seed,grasp,*args,**kwargs):
        goals.append(grasp)
        return dict(valid=True,joints_rad={n:.1 for n in names})
    monkeypatch.setattr(lying_plan,'solve_pose',solve)
    sent=[];plans=[]
    class Motion:
        def __init__(self,*a):
            self.robot=object();self.cli=SimpleNamespace(plan=lambda *a,**k:plans.append(k),execute=lambda *a,**k:sent.append(k));self.active=False
        def validate(self,*a):return {}
        def consent(self,*a):return self.active
        def destroy(self):pass
    monkeypatch.setattr(search_execution,'PlannedRaster',Motion)
    monkeypatch.setitem(sys.modules,'rclpy',SimpleNamespace(init=lambda **k:None,ok=lambda:False))
    monkeypatch.setattr(sys.stdin,'isatty',lambda:True)
    monkeypatch.setattr('builtins.input',lambda prompt:answer)
    argv=['--memory',str(memory),'--candidate',str(candidate),'--calibration-file',str(tmp_path/'cal.yaml')]
    if execute:argv.append('--execute')
    assert lying_hover.main(argv)==0
    assert len(sent)==expected and len(plans)==1
    assert len(goals)==4 and all(p[2]>=.126-1e-9 for p in goals)
    assert all(p[2]>.02+.06 for p in goals)


def test_destination_bound_contains_cover_corners_and_top_with_padding():
    scene=dict(marker_support_mm=6,evidence=dict(marker_base_m=[.1,.2,.008]))
    config=dict(box_outside_mm=[113,113],placement_support_height_mm=46)
    bound=lying_hover.destination_bound(scene,config)
    assert bound['radius_m']>=np.hypot(.0565,.0565)+.005-1e-12
    assert bound['centre_m'][:2]==[.1,.2]
    assert bound['centre_m'][2]+bound['height_m']/2==pytest.approx(.002+.046+.003)
    assert bound['centre_m'][2]-bound['height_m']/2==pytest.approx(0.)
    with pytest.raises(ValueError):lying_hover.destination_bound(scene,dict(config,placement_support_height_mm=float('nan')))


@pytest.mark.parametrize('moved',[False,True])
def test_hover_requires_twenty_new_stationary_bottle_frames(monkeypatch,tmp_path,moved):
    import copy
    from ur_vision_tp import tracking,acquisition,lying_detection
    from types import SimpleNamespace
    nodes=[]
    class Reader:
        def __init__(self,*args):self.last_pair=None;self.index=0;self.destroyed=False;nodes.append(self)
        def get_clock(self):return SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=1000))
        def measured_at(self,stamp):return ({'j':0},None)
        def destroy_node(self):self.destroyed=True
    def spin(node,**kwargs):
        node.index+=1
        node.last_pair=(SimpleNamespace(header=node.index),None,SimpleNamespace(to_dict=lambda:{'fixture':True}))
    monkeypatch.setitem(sys.modules,'rclpy',SimpleNamespace(spin_once=spin))
    monkeypatch.setitem(sys.modules,'cv_bridge',SimpleNamespace(CvBridge=lambda:SimpleNamespace(imgmsg_to_cv2=lambda *a:None)))
    monkeypatch.setattr(tracking,'TrackingReader',Reader)
    monkeypatch.setattr(acquisition,'stamp_ns',lambda header:header)
    monkeypatch.setattr(acquisition,'validate_pair',lambda *a,**k:None)
    expected=dict(cap_face_centre_base_m=[.1,.2,.02],bottom_face_centre_base_m=[.1,.328,.02],
                  bottom_to_cap_axis_base=[0,-1,0])
    def reconstruct(*args):
        scene=copy.deepcopy(expected)
        if moved:scene['cap_face_centre_base_m'][0]+=.02
        return scene
    monkeypatch.setattr(lying_detection,'candidates',lambda *a:[{'fixture':True}])
    monkeypatch.setattr(lying_detection,'reconstruct',reconstruct)
    path=tmp_path/'candidate.json';path.write_text('fixture')
    args=SimpleNamespace(image_topic='image',info_topic='info',candidate=path)
    model=SimpleNamespace(names=['j'],fk_jacobian=lambda q:(np.zeros(3),np.diag([1.,-1.,-1.]),None))
    candidate=dict(T_tool0_camera=np.eye(4).tolist(),camera_calibration={'fixture':True})
    if moved:
        with pytest.raises(RuntimeError,match='moved'):lying_hover.reobserve(args,model,candidate,[0,0,.006],expected)
        assert nodes[0].index==1
    else:
        result=lying_hover.reobserve(args,model,candidate,[0,0,.006],expected)
        assert nodes[0].index==20 and result['evidence']['image_stamp_ns']==20
    assert nodes[0].destroyed


def test_destination_bound_reused_only_when_it_contains_physical_box():
    required=dict(height_m=.051,radius_m=.085,centre_m=[.1,.2,.03])
    existing=dict(header=dict(frame_id='base_link'),primitives=[dict(type=3,dimensions=[.051,.085])],
                  primitive_poses=[dict(position=dict(x=.1,y=.2,z=.03),orientation=dict(x=0,y=0,z=0,w=1))])
    assert lying_hover.bound_contains_destination(existing,required)
    assert lying_hover.bound_contains_destination(existing,dict(required,centre_m=[.102,.2,.03]))
    assert not lying_hover.bound_contains_destination(existing,dict(required,centre_m=[.11,.2,.03]))
    assert not lying_hover.bound_contains_destination(existing,dict(required,height_m=.08))
    existing['header']['frame_id']='camera'
    assert not lying_hover.bound_contains_destination(existing,required)


def test_moveit_normalized_object_pose_and_world_frame_are_composed():
    bound=dict(height_m=.051,radius_m=.085,centre_m=[.1,.2,.03])
    pose=lambda x,y,z:dict(position=dict(x=x,y=y,z=z),orientation=dict(x=0,y=0,z=0,w=1))
    obj=dict(header=dict(frame_id='world'),pose=pose(.3,.2,.03),
             primitives=[dict(type=3,dimensions=[.051,.085])],primitive_poses=[pose(0,0,0)])
    transform=np.eye(4);transform[0,3]=-.2
    assert lying_hover.bound_contains_destination(obj,bound,transform)
    assert not lying_hover.bound_contains_destination(obj,bound)
    assert not lying_hover.bound_contains_destination(obj,bound,np.eye(4))


def test_scene_read_retries_timed_out_read_and_cancels_old_request():
    now=[0.];calls=[]
    class Future:
        def __init__(self,ready):self.ready=ready;self.cancelled=False
        def done(self):return self.ready
        def cancel(self):self.cancelled=True
        def exception(self):return None
        def result(self):return 'scene'
    def request(_):
        future=Future(bool(calls));calls.append(future);return future
    result=lying_hover.read_destination_scene(SimpleNamespace(call_async=request),None,
        lambda **k:now.__setitem__(0,now[0]+.1),lambda:now[0])
    assert result=='scene' and len(calls)==2 and calls[0].cancelled


def test_scene_read_stops_after_two_timeouts_without_result():
    now=[0.];calls=[]
    def request(_):
        future=SimpleNamespace(done=lambda:False,cancel=lambda:calls.append('cancel'))
        return future
    with pytest.raises(RuntimeError,match='Saved poses retained'):
        lying_hover.read_destination_scene(SimpleNamespace(call_async=request),None,
            lambda **k:now.__setitem__(0,now[0]+.1),lambda:now[0])
    assert calls==['cancel','cancel']


def test_user_alignment_is_pinned_and_rotates_prior_hover_ninety_degrees():
    scene=dict(workflow='lying_bottle_to_upright_geometry_v1',bottom_to_cap_axis_base=[0,-1,0],
        cap_face_centre_base_m=[.13,.24,.02],measured_length_mm=128,measured_body_diameter_mm=40,
        marker_support_mm=6,evidence=dict(marker_base_m=[0,0,.006]))
    before=lying_plan.horizontal_route(scene,25,46,'x_reversed')['stages'][0]
    after=lying_plan.horizontal_route(scene,25,46,'y')['stages'][0]
    quarter_turn=np.array([[0,-1,0],[1,0,0],[0,0,1]])
    assert np.allclose(np.array(before['tool_rotation'])@quarter_turn,after['tool_rotation'])
    assert before['grasp_position_m']==after['grasp_position_m']
    assert lying_hover.hover_jaw_axes({'hover_jaw_axis':'y'})==('y',)
    with pytest.raises(ValueError):lying_hover.hover_jaw_axes({'hover_jaw_axis':'wrong'})


def test_quarter_turn_hover_can_search_beyond_local_ninety_degree_window():
    from pathlib import Path
    from ur_velocity_tp.kinematics import Kinematics
    from ur_velocity_tp.model import description
    root=Path(__file__).resolve().parents[3]
    scene=json.loads((Path(__file__).parent/'fixtures/lying_hover_quarter_turn_20261208.json').read_text())
    model=Kinematics(description(str(root/'tp_data/ur3e_calibration.yaml')))
    _,tcp=tool_geometry.load_tcp(root/'src/ur_vision_tp/config/grasp_tcp.json')
    stage=lying_plan.horizontal_route(scene,25,46,'y')['stages'][0]
    result=lying_plan.solve_pose(model,scene['evidence']['joints'],np.array(stage['grasp_position_m']),
        np.array(stage['tool_rotation']),tcp[:3,3],False,wrist_bounds=np.radians([-95,-85]),joint_window_rad=np.pi)
    assert result['valid']
    assert result['tcp_error_mm']<=.5 and result['orientation_error_deg']<=.5
    assert -95<=np.degrees(result['joints_rad']['wrist_2_joint'])<=-85
    for name,value in result['joints_rad'].items():
        assert model.limits[name][0]<=value<=model.limits[name][1]


def test_hover_trial_adds_five_mm_in_base_x_without_changing_scene():
    stage=dict(grasp_position_m=[.1,.2,.3],tool_rotation=np.eye(3).tolist())
    corrected=lying_hover.corrected_hover_position(stage,{'hover_offset_base_mm':[5,0,0]})
    assert np.allclose(corrected,[.105,.2,.3])
    assert stage['grasp_position_m']==[.1,.2,.3]
    assert np.allclose(lying_hover.corrected_hover_position(stage,{}),[.1,.2,.3])
    for value in ([float('nan'),0,0],[11,0,0],[5,0]):
        with pytest.raises(ValueError):
            lying_hover.corrected_hover_position(stage,{'hover_offset_base_mm':value})
