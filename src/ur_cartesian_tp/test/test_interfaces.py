"""Exercise the installed Humble interfaces without connecting to any robot."""
import copy
import importlib.util
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest
from launch import LaunchContext
from moveit_msgs.msg import RobotTrajectory, RobotState
from rcl_interfaces.msg import ParameterValue
from moveit_msgs.srv import GetCartesianPath, GetMotionPlan
from rosidl_runtime_py.convert import message_to_ordereddict
from rosidl_runtime_py.set_message import set_message_fields
from trajectory_msgs.msg import JointTrajectoryPoint

from ur_cartesian_tp import cli
from ur_cartesian_tp.dual_quaternion import DualQuaternion
from ur_cartesian_tp.storage import read, write


def test_cli_load_and_local_commands(tmp_path, capsys):
    assert cli.main(['--data-dir', str(tmp_path), 'list-poses']) == 0
    assert cli.main(['--data-dir', str(tmp_path), 'show-pose', 'missing']) == 2
    assert 'REFUSED' in capsys.readouterr().err


def test_invalid_request_invalidates_old_plan(tmp_path):
    write(tmp_path/'plan.json', {'executable': True})
    assert cli.main(['--data-dir', str(tmp_path), 'plan-pose', '0', '0', '0', '0', '0', '0', '2']) == 2
    assert read(tmp_path/'plan.json')['executable'] is False


def test_message_serialization_round_trip():
    trajectory = RobotTrajectory()
    trajectory.joint_trajectory.joint_names = ['joint']
    point = JointTrajectoryPoint()
    point.positions, point.velocities, point.accelerations = [0.1], [0.0], [0.0]
    point.time_from_start.sec = 1
    trajectory.joint_trajectory.points = [point]
    saved = json.loads(json.dumps(message_to_ordereddict(trajectory)))
    restored = RobotTrajectory()
    set_message_fields(restored, copy.deepcopy(saved))
    assert restored == trajectory
    # Execution must still be able to save/consume the original plan record.
    json.dumps({'trajectory': saved, 'executable': False}, allow_nan=False)
    assert cli.pose_message(DualQuaternion.from_pose((1, 2, 3), (0, 0, 0, 1))).position.z == 3


def load_launch():
    path = Path(__file__).resolve().parents[1]/'launch'/'moveit.launch.py'
    spec = importlib.util.spec_from_file_location('tp_moveit_launch', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_launch_and_model_discovery_with_installed_ur_description(tmp_path, monkeypatch):
    monkeypatch.setenv("ROS_LOG_DIR", str(tmp_path/"ros_logs"))
    context = LaunchContext()
    context.launch_configurations.update(ur_type='ur3e', kinematics_params_file='',
                                         controller='scaled_joint_trajectory_controller', launch_rviz='false')
    launch_module = load_launch()
    nodes = launch_module.setup(context)
    assert len(nodes) == 1
    kinematics = launch_module.cartesian_kinematics({'ur_manipulator': {}})['ur_manipulator']
    assert kinematics['kinematics_solver_timeout'] == 0.05
    # Node parameters are normalized by launch; independently reconstruct URDF
    # from the exact inputs used by the wrapper to exercise chain discovery.
    import xacro
    from ament_index_python.packages import get_package_share_directory
    root = Path(get_package_share_directory('ur_description'))
    mapping = {'name': 'ur', 'ur_type': 'ur3e', 'prefix': '', 'robot_ip': '192.168.1.102',
               'safety_limits': 'true', 'safety_pos_margin': '0.15', 'safety_k_position': '20'}
    for key, file in [('joint_limit_params', 'joint_limits.yaml'), ('kinematics_params', 'default_kinematics.yaml'),
                      ('physical_params', 'physical_parameters.yaml'), ('visual_params', 'visual_parameters.yaml')]:
        mapping[key] = str(root/'config'/'ur3e'/file)
    urdf = xacro.process_file(str(root/'urdf'/'ur.urdf.xacro'), mappings=mapping).toxml()
    srdf = xacro.process_file(str(Path(get_package_share_directory('ur_moveit_config'))/'srdf'/'ur.srdf.xacro'),
                              mappings={'name': 'ur', 'prefix': ''}).toxml()
    robot = object.__new__(cli.Robot)
    robot.args = cli.parser().parse_args(['status'])
    robot.limits = {}
    # Whitespace differences must not cause calibration mismatch.
    pretty = ET.tostring(ET.fromstring(urdf), encoding='unicode')
    robot.parameters = lambda node, names: [urdf, srdf] if len(names) == 2 else [pretty]
    robot.parameter_values = lambda node, names: [ParameterValue() for _ in names]
    model = robot.discover_model()
    assert model['chain']['tip_link'] == 'tool0'
    assert robot.names == ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
                           'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
    robot.parameters = lambda node, names: [urdf, srdf] if len(names) == 2 else [pretty.replace('0.15185', '0.16185')]
    with pytest.raises(RuntimeError, match='differ'):
        robot.discover_model()


@pytest.mark.parametrize('command', [['plan', 'target'], ['move-xyz', '10', '10', '0']])
def test_cartesian_partial_path_never_saves_executable_plan(tmp_path, command):
    robot = object.__new__(cli.Robot)
    robot.args = cli.parser().parse_args(['--data-dir', str(tmp_path), '--mode', 'cartesian']+command)
    start_pose = DualQuaternion.from_pose((0.1, 0.1, 0.2), (0, 0, 0, 1))
    robot.discover_model = lambda: None
    robot.measured = lambda: (RobotState(), start_pose, {})
    robot.stationary = robot.measured
    robot.fk = lambda state: start_pose
    robot.valid_state = lambda state: None
    robot.scene_hash = lambda: 'scene'
    def call(kind, name, request, timeout):
        assert kind is GetCartesianPath
        assert request.avoid_collisions
        assert isinstance(request.start_state, RobotState)
        assert request.waypoints
        result = GetCartesianPath.Response()
        result.error_code.val, result.fraction = 1, 0.5
        return result
    robot.call = call
    target = DualQuaternion.from_pose((0.11, 0.11, 0.2), (0, 0, 0, 1))
    with pytest.raises(RuntimeError, match='Cartesian path'):
        cli.plan(robot, target)
    assert read(tmp_path/'plan.json')['executable'] is False


def test_execution_requires_terminal_and_does_not_touch_ros(tmp_path, monkeypatch):
    write(tmp_path/'plan.json', {'executable': True, 'id': 'test'})
    robot = object.__new__(cli.Robot)
    robot.args = cli.parser().parse_args(['--data-dir', str(tmp_path), 'execute'])
    monkeypatch.setattr(cli.sys.stdin, 'isatty', lambda: False)
    with pytest.raises(RuntimeError, match='interactive terminal'):
        cli.execute(robot)
    assert read(tmp_path/'plan.json')['executable'] is True


def test_execution_cancel_and_expiry_stop_before_ros(tmp_path, monkeypatch):
    import time
    robot = object.__new__(cli.Robot)
    robot.args = cli.parser().parse_args(['--data-dir', str(tmp_path), 'execute'])
    monkeypatch.setattr(cli.sys.stdin, 'isatty', lambda: True)
    record = {'executable': True, 'id': 'test', 'created': time.time()-400}
    write(tmp_path/'plan.json', record)
    monkeypatch.setattr('builtins.input', lambda prompt: 'cancel')
    cli.execute(robot)
    assert read(tmp_path/'plan.json')['executable'] is True
    monkeypatch.setattr('builtins.input', lambda prompt: 'MOVE')
    with pytest.raises(RuntimeError, match='expired'):
        cli.execute(robot)


def test_negative_scientific_pose_arguments():
    args = cli.parser().parse_args(['plan-pose', '-1e-5', '0.2', '0.3', '-0.7', '-2.2e-5', '0', '0.7'])
    assert args.pose[0] == -1e-5
    assert args.pose[4] == -2.2e-5


def test_cartesian_refinement_preserves_target_and_checks():
    from types import SimpleNamespace
    args = cli.parser().parse_args(['--mode', 'cartesian', 'plan', 'target'])
    current = DualQuaternion.from_pose([0.1, 0.1, 0.2], [0, 0, 0, 1])
    target = cli.relative_xyz_target(current, [10, -5, 0])
    calls = []
    def call(kind, name, request, timeout):
        calls.append(request)
        assert request.avoid_collisions
        assert request.jump_threshold == 2.0
        assert request.revolute_jump_threshold == 0.2
        assert cli.pose_error(cli.from_message(request.waypoints[-1]), target)[0] < 1e-12
        result = GetCartesianPath.Response()
        result.error_code.val = 1
        result.fraction = 0.5 if len(calls) == 1 else 1.0
        return result
    _, fraction, step = cli.compute_cartesian(SimpleNamespace(args=args, call=call), RobotState(), current, target)
    assert fraction == 1 and step == 0.0025
    assert len(calls) == 2


def test_cartesian_invalid_fraction_is_rejected():
    from types import SimpleNamespace
    args = cli.parser().parse_args(['--mode', 'cartesian', 'plan', 'target'])
    current = DualQuaternion.from_pose([0.1, 0.1, 0.2], [0, 0, 0, 1])
    def call(*unused):
        result = GetCartesianPath.Response()
        result.error_code.val, result.fraction = 1, float('nan')
        return result
    with pytest.raises(RuntimeError, match='invalid path fraction'):
        cli.compute_cartesian(SimpleNamespace(args=args, call=call), RobotState(), current,
                              cli.relative_xyz_target(current, [1, 0, 0]))


def test_axis_fallback_plans_whole_route_from_original_start():
    from types import SimpleNamespace
    args = cli.parser().parse_args(['move-xyz', '10', '-10', '10'])
    current = DualQuaternion.from_pose([0.1, 0.2, 0.3], [0, 0, 0, 1])
    target = cli.relative_xyz_target(current, [10, -10, 10])
    start = RobotState()
    requests = []
    def call(kind, name, request, timeout):
        requests.append(request)
        assert request.start_state == start
        assert request.avoid_collisions and request.revolute_jump_threshold == 0.2
        response = GetCartesianPath.Response()
        response.error_code.val = 1
        response.fraction = 0.5 if len(requests) <= 3 else 1.0
        return response
    _, fraction, _, label, route = cli.compute_cartesian_route(
        SimpleNamespace(args=args, call=call), start, current, target)
    assert fraction == 1 and label.startswith('X ->')
    assert len(requests) == 4
    for point, expected in zip(route, [(0.11, 0.2, 0.3), (0.11, 0.19, 0.3), (0.11, 0.19, 0.31)]):
        assert point.to_pose()[0] == pytest.approx(expected)
    previous = current.to_pose()[0]
    for waypoint in requests[-1].waypoints:
        position = cli.from_message(waypoint).to_pose()[0]
        assert sum(abs(a-b) > 1e-9 for a, b in zip(previous, position)) <= 1
        previous = position
    assert previous == pytest.approx(target.to_pose()[0])


def test_fallback_does_not_mask_service_errors_or_override_straight_only(monkeypatch):
    from types import SimpleNamespace
    current = DualQuaternion.from_pose([0.1, 0.2, 0.3], [0, 0, 0, 1])
    target = cli.relative_xyz_target(current, [10, 10, 0])
    for extra, error in [([], RuntimeError('service failure')),
                         (['--straight-only'], cli.PartialCartesianPath('partial'))]:
        calls = []
        def fail(*args, **kwargs):
            calls.append(1)
            raise error
        monkeypatch.setattr(cli, 'compute_cartesian', fail)
        robot = SimpleNamespace(args=cli.parser().parse_args(['move-xyz', '10', '10', '0']+extra))
        with pytest.raises(type(error)):
            cli.compute_cartesian_route(robot, RobotState(), current, target)
        assert len(calls) == 1


def test_move_z_uses_current_measured_pose_and_preserves_orientation():
    current = DualQuaternion.from_pose([0.01, 0.22, 0.69], [0, 0, 0, 1])
    lower = cli.relative_z_target(current, -20)
    assert lower.to_pose()[0] == pytest.approx((0.01, 0.22, 0.67))
    assert lower.to_pose()[1] == current.to_pose()[1]
    assert cli.parser().parse_args(['move-z', '-20']).millimetres == -20
    assert cli.parser().parse_args(['move-axis', 'x', '-20']).axis == 'x'
    assert cli.relative_axis_target(current, 'x', 10).to_pose()[0] == pytest.approx((0.02, 0.22, 0.69))
    assert cli.relative_axis_target(current, 'y', -15).to_pose()[0] == pytest.approx((0.01, 0.205, 0.69))
    assert cli.parser().parse_args(['move-xyz', '10', '-15', '5']).millimetres == [10, -15, 5]
    assert cli.relative_xyz_target(current, [10, -15, 5]).to_pose()[0] == pytest.approx((0.02, 0.205, 0.695))
    for distance in (0, 301, float('nan')):
        with pytest.raises(ValueError, match='distance'):
            cli.relative_z_target(current, distance)
    with pytest.raises(ValueError, match='Total distance'):
        cli.relative_xyz_target(current, [250, 250, 0])
    absolute = cli.absolute_xyz_target(current, [0.1, -0.2, 0.5])
    assert absolute.to_pose()[0] == pytest.approx((0.1, -0.2, 0.5))
    assert absolute.to_pose()[1] == current.to_pose()[1]
    assert cli.parser().parse_args(['move-to', '0.1', '-0.2', '0.5']).metres == [0.1, -0.2, 0.5]
    oriented = cli.absolute_xyz_target(current, [0.1, -0.2, 0.5], [0, 0, 90])
    assert oriented.to_pose()[1] == pytest.approx((0, 0, 2**-0.5, 2**-0.5))
    assert cli.parser().parse_args(['move-to', '0.1', '-0.2', '0.5', '--rpy', '0', '0', '90']).rpy == [0, 0, 90]
    assert cli.default_mode('move-to') == 'cartesian'
    assert cli.default_mode('move-xyz') == 'cartesian'
    assert cli.default_mode('plan-pose') == 'pose'


def test_scene_fingerprint_tracks_geometry_but_not_tcp_telemetry():
    from geometry_msgs.msg import TransformStamped
    from moveit_msgs.srv import GetPlanningScene
    response = GetPlanningScene.Response()
    telemetry = TransformStamped()
    telemetry.header.frame_id, telemetry.child_frame_id = 'tool0_controller', 'world'
    camera = TransformStamped()
    camera.header.frame_id, camera.child_frame_id = 'camera', 'world'
    response.scene.fixed_frame_transforms = [telemetry, camera]
    robot = object.__new__(cli.Robot)
    robot.call = lambda *args, **kwargs: response
    initial = robot.scene_hash()
    telemetry.transform.translation.x = 0.001
    assert robot.scene_hash() == initial
    camera.transform.translation.x = 0.001
    assert robot.scene_hash() != initial


def test_grasp_tcp_motion_does_not_change_collision_scene_but_external_geometry_is_rejected():
    from geometry_msgs.msg import TransformStamped
    from moveit_msgs.msg import CollisionObject
    from moveit_msgs.srv import GetPlanningScene
    response=GetPlanningScene.Response()
    tcp=TransformStamped();tcp.header.frame_id='grasp_tcp';tcp.child_frame_id='world'
    response.scene.fixed_frame_transforms=[tcp]
    robot=object.__new__(cli.Robot);robot.call=lambda *args,**kwargs:response
    before=robot.scene_hash()
    tcp.transform.translation.x=.15;tcp.transform.rotation.z=.2
    assert robot.scene_hash()==before
    box=CollisionObject();box.id='external_box';box.header.frame_id='grasp_tcp'
    response.scene.world.collision_objects=[box]
    with pytest.raises(RuntimeError,match='live TCP telemetry'):robot.scene_snapshot()
    box.header.frame_id='base_link'
    assert robot.scene_hash()!=before


def test_calibration_gate_rejects_mismatched_active_driver(tmp_path):
    import yaml
    from ament_index_python.packages import get_package_share_directory
    from ur_cartesian_tp.model import description, joint_origins
    source = Path(get_package_share_directory('ur_description'))/'config'/'ur3e'/'default_kinematics.yaml'
    calibration = tmp_path/'calibration.yaml'
    calibration.write_text(source.read_text())
    robot = object.__new__(cli.Robot)
    robot.args = cli.parser().parse_args(['--calibration-file', str(calibration), 'status'])
    robot.driver_description = description('ur3e', str(calibration))
    robot.names = list(joint_origins(robot.driver_description))
    robot.require_calibration()
    altered = yaml.safe_load(calibration.read_text())
    altered['kinematics']['shoulder']['x'] += 0.001
    calibration.write_text(yaml.safe_dump(altered))
    with pytest.raises(RuntimeError, match='factory calibration'):
        robot.require_calibration()


def test_taught_pose_invalid_after_calibration_change(tmp_path):
    robot = object.__new__(cli.Robot)
    robot.args = cli.parser().parse_args(['--data-dir', str(tmp_path), 'plan', 'home'])
    robot.discover_model = lambda: None
    robot.driver_geometry_hash = 'new-calibration'
    pose = DualQuaternion.from_pose((0, 0, 0), (0, 0, 0, 1))
    with pytest.raises(RuntimeError, match='teach and save'):
        cli.plan(robot, pose, taught_geometry_hash='old-calibration')
    assert read(tmp_path/'plan.json')['executable'] is False


def test_measurement_uses_joint_sample_covered_by_slower_tf(monkeypatch):
    from collections import deque
    from types import SimpleNamespace
    from geometry_msgs.msg import TransformStamped
    from sensor_msgs.msg import JointState
    from rclpy.time import Time
    import time
    robot = object.__new__(cli.Robot)
    robot.args = cli.parser().parse_args(['status'])
    robot.spin_for = lambda seconds: None
    robot.names, robot.limits = ['joint'], {'joint': (-1, 1, 1, 1)}
    from rclpy.clock import ClockType
    now = Time(seconds=100, clock_type=ClockType.ROS_TIME)
    robot.get_clock = lambda: SimpleNamespace(now=lambda: now)
    old, new = JointState(), JointState()
    old.header.stamp, new.header.stamp = Time(seconds=99.94).to_msg(), Time(seconds=99.99).to_msg()
    old.name, new.name = ['joint'], ['joint']
    old.position, new.position = [0.1], [0.2]
    robot.joints, robot.received = new, time.monotonic()
    robot.joint_history = deque([old, new])
    transform = TransformStamped()
    transform.header.stamp = Time(seconds=99.95).to_msg()
    transform.transform.rotation.w = 1.0
    robot.buffer = SimpleNamespace(lookup_transform=lambda *args: transform,
                                   can_transform=lambda *args: True)
    state, _, joints = robot.measured()
    assert state.joint_state.header.stamp == old.header.stamp
    assert list(state.joint_state.position) == [0.1]
    assert joints == {'joint': 0.1}
    # A temporarily stale TF sample must be retried, not accepted as current.
    transform.header.stamp = Time(seconds=98).to_msg()
    def catch_up(*args, **kwargs):
        transform.header.stamp = Time(seconds=99.95).to_msg()
    robot.spin_for=lambda seconds:catch_up(robot,timeout_sec=seconds)
    state, _, _ = robot.measured()
    assert state.joint_state.header.stamp == old.header.stamp


def test_read_only_service_timeout_is_retried_once_and_names_the_service():
    from rcl_interfaces.srv import GetParameters
    from types import SimpleNamespace
    robot=object.__new__(cli.Robot);attempts=[];destroyed=[]
    client=SimpleNamespace(wait_for_service=lambda **k:True,call_async=lambda request:object())
    robot.create_client=lambda *a:client;robot.destroy_client=lambda c:destroyed.append(c)
    def wait(*args):
        attempts.append(1)
        if len(attempts)==1:raise RuntimeError('ROS request timed out')
        return 'parameters'
    robot.wait=wait
    assert robot.call(GetParameters,'/move_group/get_parameters',GetParameters.Request(),.01)=='parameters'
    assert len(attempts)==2 and len(destroyed)==2
    robot.wait=lambda *a:(_ for _ in ()).throw(RuntimeError('ROS request timed out'))
    with pytest.raises(RuntimeError,match='/move_group/get_parameters'):
        robot.call(GetParameters,'/move_group/get_parameters',GetParameters.Request(),.01)


def test_gripper_write_timeout_is_never_retried():
    from ur_msgs.srv import SetIO
    from types import SimpleNamespace
    robot=object.__new__(cli.Robot);requests=[];destroyed=[]
    client=SimpleNamespace(wait_for_service=lambda **k:True,call_async=lambda request:requests.append(request))
    robot.create_client=lambda *a:client;robot.destroy_client=lambda c:destroyed.append(c)
    robot.wait=lambda *a:(_ for _ in ()).throw(RuntimeError('ROS request timed out'))
    with pytest.raises(RuntimeError,match='/io_and_status_controller/set_io'):
        robot.call(SetIO,'/io_and_status_controller/set_io',SetIO.Request(),.01)
    assert len(requests)==1 and len(destroyed)==1


def test_cartesian_robot_exposes_live_signal_gate_used_by_teaching():
    import time
    from types import SimpleNamespace
    robot=object.__new__(cli.Robot)
    robot.args=SimpleNamespace(state_age=1.)
    robot.io_received=time.monotonic()
    robot.signals={'program':(SimpleNamespace(data=True),0),
                  'robot_mode':(SimpleNamespace(mode=7),0),
                  'safety_mode':(SimpleNamespace(mode=1),0)}
    robot.check_signals()
    robot.signals['program'][0].data=False
    with pytest.raises(RuntimeError,match='program is not running'):robot.check_signals()
    robot.signals['program'][0].data=True
    robot.io_received=time.monotonic()-2
    with pytest.raises(RuntimeError,match='heartbeat'):robot.check_signals()
    robot.io_received=time.monotonic();robot.signals['safety_mode'][0].mode=3
    with pytest.raises(RuntimeError,match='safety mode'):robot.check_signals()


def test_cartesian_teaching_keeps_two_turn_wrist_reference_without_loosening_start_gate():
    import math
    from types import SimpleNamespace
    trajectory=RobotTrajectory();trajectory.joint_trajectory.joint_names=['wrist_3_joint','bounded']
    for spin in (-2.95,-2.951):
        point=JointTrajectoryPoint();point.positions=[spin,1.1];trajectory.joint_trajectory.points.append(point)
    measured={'wrist_3_joint':-2.95+4*math.pi,'bounded':1.1}
    robot=object.__new__(cli.Robot);robot.args=SimpleNamespace(start_tolerance=.005)
    with pytest.raises(RuntimeError,match='start state'):robot.assert_start(trajectory,measured)
    cli.lift_continuous_trajectory(trajectory,measured,
        '<robot><joint name="wrist_3_joint" type="continuous"/><joint name="bounded" type="revolute"/></robot>')
    robot.assert_start(trajectory,measured)
    assert trajectory.joint_trajectory.points[-1].positions[0]==pytest.approx(measured['wrist_3_joint']-.001)
    assert trajectory.joint_trajectory.points[-1].positions[1]==1.1
    with pytest.raises(RuntimeError,match='start state'):
        robot.assert_start(trajectory,dict(measured,wrist_3_joint=measured['wrist_3_joint']+.01))
