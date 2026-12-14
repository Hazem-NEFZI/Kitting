"""Joint-goal MoveIt requests are previews, never dispatches to robot action APIs."""
from types import SimpleNamespace
import math
import pytest
from moveit_msgs.msg import RobotState,RobotTrajectory
from moveit_msgs.srv import GetMotionPlan
from trajectory_msgs.msg import JointTrajectoryPoint
from ur_cartesian_tp import cli
from ur_cartesian_tp.dual_quaternion import DualQuaternion
from ur_cartesian_tp.storage import read


def fake_robot(tmp_path,endpoint):
    args=cli.parser().parse_args(['--data-dir',str(tmp_path),'plan-joints','90','-90','90','-90','-90','360'])
    args.mode='pose'
    start=RobotState();start.joint_state.name=['joint'];start.joint_state.position=[.1]
    def fk(state):
        angle=state.joint_state.position[0]
        return DualQuaternion.from_pose([.1*math.cos(angle),.1*math.sin(angle),.3],[0,0,0,1])
    captured=[];checked=[]
    def call(kind,service,request,*rest):
        assert kind is GetMotionPlan and service=='/plan_kinematic_path'
        captured.append(request)
        response=GetMotionPlan.Response();response.motion_plan_response.error_code.val=1
        trajectory=RobotTrajectory();trajectory.joint_trajectory.joint_names=['joint']
        for position,seconds in [(.1,0),(endpoint,10)]:
            point=JointTrajectoryPoint();point.positions=[position];point.velocities=[0.];point.accelerations=[0.];point.time_from_start.sec=seconds
            trajectory.joint_trajectory.points.append(point)
        response.motion_plan_response.trajectory=trajectory
        return response
    robot=SimpleNamespace(args=args,names=['joint'],limits={'joint':(-10.,10.,1.,1.)},
        model_hash='model',driver_geometry_hash='driver',discover_model=lambda:None,
        stationary=lambda:(start,fk(start),{'joint':.1}),fk=fk,
        valid_state=lambda state:checked.append(state),scene_hash=lambda:'scene',call=call,
        assert_start=lambda *args:None,validate_path=lambda *args:checked.append('path'),
        measured=lambda:(start,fk(start),{'joint':.1}),readiness=lambda:{},
        create_publisher=lambda *args:SimpleNamespace(publish=lambda message:None),
        destroy_publisher=lambda publisher:None,spin_for=lambda seconds:None)
    return robot,captured,checked


def test_joint_goal_constraints_and_non_executable_record(tmp_path,monkeypatch):
    robot,requests,checks=fake_robot(tmp_path,.5)
    monkeypatch.setattr(cli,'fit_trajectory_dynamics',lambda *args:1.)
    cli.plan(robot,None,joint_goal={'joint':.5})
    goal=requests[0].motion_plan_request.goal_constraints[0]
    assert not goal.position_constraints and not goal.orientation_constraints
    assert goal.joint_constraints[0].position==.5
    record=read(tmp_path/'plan.json')
    assert record['executable'] is False and record['requested_joints_rad']=={'joint':.5}
    assert 'path' in checks
    with pytest.raises(RuntimeError,match='No executable'):
        cli.execute(robot)


def test_cartesian_approach_is_retimed_before_collision_validation_and_saved(tmp_path,monkeypatch):
    robot,_,_=fake_robot(tmp_path,.5)
    robot.args.mode='cartesian';robot.args.velocity=.08;robot.args.acceleration=.08
    result=RobotTrajectory();result.joint_trajectory.joint_names=['joint']
    for i in range(21):
        point=JointTrajectoryPoint();point.positions=[.1+.02*i]
        point.velocities=[0.];point.accelerations=[0.];point.time_from_start.sec=i
        result.joint_trajectory.points.append(point)
    end=RobotState();end.joint_state.name=['joint'];end.joint_state.position=[.5]
    target=robot.fk(end);seen=[]
    monkeypatch.setattr(cli,'compute_cartesian_route',lambda *a:(result,1.,.001,'straight',[target]))
    def validate(trajectory,start):
        assert cli.duration(trajectory.joint_trajectory.points[-1])==80.
        cli.validate_trajectory(trajectory,robot.names,robot.limits)
        seen.extend(cli.collision_samples(trajectory,limits=robot.limits))
    robot.validate_path=validate
    cli.plan(robot,target,approach=(.05,.02))
    record=read(tmp_path/'plan.json')
    assert seen and record['approach_timing']['slowdown_ratio']==4.
    assert record['duration_s']==80. and record['executable']


def test_planner_cannot_silently_replace_revolution_count(tmp_path,monkeypatch):
    robot,_,_=fake_robot(tmp_path,0.)
    monkeypatch.setattr(cli,'fit_trajectory_dynamics',lambda *args:1.)
    with pytest.raises(RuntimeError,match='revolution counts'):
        cli.plan(robot,None,joint_goal={'joint':2*math.pi})
    assert read(tmp_path/'plan.json')['executable'] is False


def test_explicit_scene_validator_can_authorize_joint_session_but_must_match_scene(tmp_path,monkeypatch):
    robot,_,_=fake_robot(tmp_path,.5)
    monkeypatch.setattr(cli,'fit_trajectory_dynamics',lambda *args:1.)
    cli.plan(robot,None,joint_goal={'joint':.5},execution_validator=lambda robot:dict(scene_hash='scene'))
    record=read(tmp_path/'plan.json')
    assert record['executable'] and record['joint_execution_validation']['scene_hash']=='scene'
    with pytest.raises(RuntimeError,match='unchanged scene'):
        cli.plan(robot,None,joint_goal={'joint':.5},execution_validator=lambda robot:dict(scene_hash='different'))
    assert not read(tmp_path/'plan.json')['executable']


def test_joint_session_executes_through_existing_consumed_plan_checks(tmp_path,monkeypatch):
    robot,_,checks=fake_robot(tmp_path,.5)
    monkeypatch.setattr(cli,'fit_trajectory_dynamics',lambda *args:1.)
    cli.plan(robot,None,joint_goal={'joint':.5},execution_validator=lambda robot:dict(scene_hash='scene'))
    robot.wait=lambda future,timeout:future.result()
    completed=False
    original_measured=robot.measured
    def measured():
        if not completed:return original_measured()
        state=RobotState();state.joint_state.name=['joint'];state.joint_state.position=[.5]
        return state,robot.fk(state),{'joint':.5}
    robot.measured=measured
    result=SimpleNamespace(status=4,result=SimpleNamespace(error_code=SimpleNamespace(val=1)))
    class Future:
        def __init__(self,value):self.value=value
        def done(self):return True
        def result(self):return self.value
    class Client:
        def __init__(self,*args):pass
        def wait_for_server(self,**kwargs):return True
        def send_goal_async(self,goal):
            assert not read(tmp_path/'plan.json')['executable']
            assert list(goal.trajectory.joint_trajectory.points[-1].positions)==[.5]
            return Future(SimpleNamespace(accepted=True,get_result_async=self.result))
        def result(self):
            nonlocal completed
            completed=True
            return Future(result)
        def destroy(self):pass
    monkeypatch.setattr(cli,'ActionClient',Client)
    confirmations=[]
    cli.execute(robot,compact=True,confirmation=lambda record:confirmations.append(record['id']) or True)
    assert completed and len(confirmations)==1
    assert not read(tmp_path/'plan.json')['executable']
    # Live MoveIt snapshots cannot certify immutable scene revisions. Preserve
    # both full validations rather than authorizing an unsafe cache shortcut.
    assert checks.count('path') == 2


def test_lifting_only_continuous_joints_preserves_count_across_pi_boundary():
    trajectory=RobotTrajectory();trajectory.joint_trajectory.joint_names=['spin','bounded']
    for value in [3.1,-3.1,-3.0]:
        point=JointTrajectoryPoint();point.positions=[value,-3.1]
        trajectory.joint_trajectory.points.append(point)
    cli.lift_continuous_trajectory(trajectory,{'spin':3.1,'bounded':-3.1},
        '<robot><joint name="spin" type="continuous"/><joint name="bounded" type="revolute"/></robot>')
    assert trajectory.joint_trajectory.points[-1].positions==pytest.approx([2*math.pi-3.,-3.1])
    assert trajectory.joint_trajectory.points[1].positions[0]>math.pi


def test_execution_second_collision_pass_can_still_block_dispatch(tmp_path,monkeypatch):
    robot,_,_=fake_robot(tmp_path,.5)
    monkeypatch.setattr(cli,'fit_trajectory_dynamics',lambda *args:1.)
    cli.plan(robot,None,joint_goal={'joint':.5},execution_validator=lambda robot:dict(scene_hash='scene'))
    def reject(*args):raise RuntimeError('fresh collision query rejected')
    robot.validate_path=reject
    def no_dispatch(*args):pytest.fail('Action client created before collision validation succeeded')
    monkeypatch.setattr(cli,'ActionClient',no_dispatch)
    with pytest.raises(RuntimeError,match='fresh collision query rejected'):
        cli.execute(robot,compact=True,confirmation=lambda record:True)


def test_path_bounds_check_interpolation_not_only_knots():
    trajectory=RobotTrajectory();trajectory.joint_trajectory.joint_names=['joint']
    for position,velocity,seconds in [(0.,1.,0),(0.,-1.,1)]:
        point=JointTrajectoryPoint();point.positions=[position];point.velocities=[velocity]
        point.accelerations=[0.];point.time_from_start.sec=seconds
        trajectory.joint_trajectory.points.append(point)
    with pytest.raises(RuntimeError,match='path bounds'):
        cli.check_joint_path_bounds(trajectory,{'joint':(-.01,.01)})


def test_session_cancels_action_on_observation_fault_and_destroys_client(tmp_path,monkeypatch):
    robot,_,_=fake_robot(tmp_path,.5)
    monkeypatch.setattr(cli,'fit_trajectory_dynamics',lambda *args:1.)
    cli.plan(robot,None,joint_goal={'joint':.5},execution_validator=lambda robot:dict(scene_hash='scene'))
    calls=[]
    class Future:
        def __init__(self,value=None,done=True):self.value=value;self.finished=done
        def done(self):return self.finished
        def result(self):return self.value
    def cancel():calls.append('cancel');return Future()
    handle=SimpleNamespace(accepted=True,get_result_async=lambda:Future(done=False),cancel_goal_async=cancel)
    class Client:
        def __init__(self,*args):pass
        def wait_for_server(self,**kwargs):return True
        def send_goal_async(self,goal):return Future(handle)
        def destroy(self):calls.append('destroy')
    monkeypatch.setattr(cli,'ActionClient',Client)
    robot.wait=lambda future,timeout:future.result()
    def camera_failure(seconds):raise RuntimeError('camera stream lost')
    robot.spin_for=camera_failure
    with pytest.raises(RuntimeError,match='camera stream lost'):
        cli.execute(robot,compact=True,confirmation=lambda record:True)
    assert calls==['cancel','destroy']
    assert not read(tmp_path/'plan.json')['executable']


def test_long_slow_search_validation_uses_geometry_and_keeps_finite_budget():
    trajectory=RobotTrajectory();trajectory.joint_trajectory.joint_names=['joint']
    for position,seconds in [(0.,0),(.1,60)]:
        point=JointTrajectoryPoint();point.positions=[position];point.velocities=[0.]
        point.accelerations=[0.];point.time_from_start.sec=seconds
        trajectory.joint_trajectory.points.append(point)
    # Duration alone must not exhaust the budget. A geometrically insufficient
    # budget still rejects, even though bounds and endpoints are valid.
    cli.check_joint_path_bounds(trajectory,{'joint':(-.01,.11)})
    with pytest.raises(ValueError,match='sample budget'):
        cli.check_joint_path_bounds(trajectory,{'joint':(-.01,.11)},max_samples=10)
    cli.check_joint_path_bounds(trajectory,{'joint':(-.01,.11)},max_samples=100000)
