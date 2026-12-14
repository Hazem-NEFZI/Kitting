"""Measured-state CLI. Only execute() contains a motion-producing action call."""
import argparse
from collections import deque
import re
import copy
import fcntl
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy, ReliabilityPolicy
from rcl_interfaces.srv import GetParameters
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from ur_msgs.msg import IOStates
from geometry_msgs.msg import Pose
from shape_msgs.msg import SolidPrimitive
from controller_manager_msgs.srv import ListControllers
from control_msgs.action import FollowJointTrajectory
from ur_dashboard_msgs.msg import RobotMode, SafetyMode
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import (
    RobotState, RobotTrajectory, Constraints, PositionConstraint,
    OrientationConstraint, JointConstraint, DisplayTrajectory, PlanningSceneComponents,
)
from moveit_msgs.srv import (
    GetMotionPlan, GetCartesianPath, GetPositionFK, GetStateValidity, GetPlanningScene,
)
from rosidl_runtime_py.convert import message_to_ordereddict
from rosidl_runtime_py.set_message import set_message_fields
from tf2_ros import Buffer, TransformListener, TransformException

from .dual_quaternion import DualQuaternion, unit, pose_error
from .storage import read, write, name_path
from .model import description as calibrated_description, joint_origins
from .performance import phase, timed, operation, check_collision_window
from .validation import (
    check_workspace, check_positions, duration, validate_trajectory,
    stretch_trajectory, collision_samples, nearest_equivalent,
    fit_trajectory_dynamics, validate_position_bounds,
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def robot_geometry(root):
    """Canonical link/joint geometry, independent of XML whitespace."""
    if isinstance(root, str):
        root = ET.fromstring(root)
    def canonical(element):
        return [element.tag, sorted(element.attrib.items()),
                (element.text or '').strip(), [canonical(e) for e in element]]
    return [canonical(e) for e in root if e.tag in ('joint', 'link')]


def pose_message(dq):
    t, q = dq.to_pose()
    p = Pose()
    p.position.x, p.position.y, p.position.z = t
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = q
    return p


def from_message(p):
    return DualQuaternion.from_pose((p.position.x, p.position.y, p.position.z),
                                   (p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w))


def pose_data(dq):
    t, q = dq.to_pose()
    return {'translation_m': list(t), 'quaternion_xyzw': list(q)}


def data_pose(data):
    return DualQuaternion.from_pose(data['translation_m'], unit(data['quaternion_xyzw'], strict=True))


class Robot(Node):
    def __init__(self, args):
        super().__init__('ur_cartesian_tp_cli')
        self.args = args
        self.joints = None
        self.joint_history = deque(maxlen=1000)
        self.received = 0.0
        self.signals = {}
        self.io_received = 0.0
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.create_subscription(JointState, '/joint_states', self.on_joints, qos_profile_sensor_data)
        # UR status values publish on changes, with transient-local durability.
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(IOStates, '/io_and_status_controller/io_states',
                                 lambda msg: setattr(self, 'io_received', time.monotonic()), 10)
        for key, topic, kind in [
            ('program', '/io_and_status_controller/robot_program_running', Bool),
            ('robot_mode', '/io_and_status_controller/robot_mode', RobotMode),
            ('safety_mode', '/io_and_status_controller/safety_mode', SafetyMode),
        ]:
            self.create_subscription(kind, topic,
                                     lambda msg, key=key: self.on_signal(key, msg), latched)
        self.limits = {}
        self.names = []
        self.model_hash = None
        self.driver_description = None
        self.description = None
        self.semantic = None

    def on_joints(self, msg):
        self.joints, self.received = msg, time.monotonic()
        self.joint_history.append(copy.deepcopy(msg))

    def on_signal(self, key, msg):
        self.signals[key] = (msg, time.monotonic())

    def spin_for(self, seconds):
        end = time.monotonic()+seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=min(0.1, end-time.monotonic()))

    def wait(self, future, timeout=15):
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout)
        if not future.done():
            future.cancel()
            raise RuntimeError('ROS request timed out')
        if future.exception():
            raise RuntimeError(str(future.exception()))
        return future.result()

    def call(self, kind, name, request, timeout=15):
        # Only idempotent reads may be retried after a cancelled timeout.
        # Gripper I/O, controller switching, scene updates and trajectory requests
        # must never be resubmitted when their acceptance is uncertain.
        read_only = getattr(kind, '__name__', '') in {
            'GetParameters', 'ListControllers', 'GetPlanningScene',
            'GetPositionFK', 'GetStateValidity'}
        for attempt in range(2 if read_only else 1):
            client = self.create_client(kind, name)
            try:
                if not client.wait_for_service(timeout_sec=2):
                    raise RuntimeError('Missing service: ' + name)
                with phase(self, 'planner' if kind in (GetMotionPlan, GetCartesianPath) else 'rpc',
                           service=name, attempt=attempt+1):
                    return self.wait(client.call_async(request), timeout)
            except RuntimeError as error:
                if str(error) == 'ROS request timed out' and read_only and attempt == 0:
                    print('Read-only ROS query delayed: '+name+'; retrying once.', flush=True)
                    continue
                raise RuntimeError('ROS service '+name+': '+str(error)) from error
            finally:
                self.destroy_client(client)

    def parameter_values(self, node, names):
        request = GetParameters.Request()
        request.names = names
        response = self.call(GetParameters, node.rstrip('/')+'/get_parameters', request, 5)
        if len(response.values) != len(names):
            raise RuntimeError('Incomplete parameter response from '+node)
        return response.values

    def parameters(self, node, names):
        values = self.parameter_values(node, names)
        if any(p.type != 4 for p in values):
            raise RuntimeError('Missing string parameters on '+node+': '+str(names))
        return [p.string_value for p in values]

    @timed('discover_model')
    def discover_model(self):
        self.description, self.semantic = self.parameters(
            self.args.move_group, ['robot_description', 'robot_description_semantic'])
        driver_description = self.parameters(self.args.state_publisher, ['robot_description'])[0]
        self.driver_description = driver_description
        urdf, driver = ET.fromstring(self.description), ET.fromstring(driver_description)
        # Compare geometry/kinematics, ignoring driver-only ros2_control metadata.
        self.driver_geometry_hash = digest(robot_geometry(driver))
        if robot_geometry(urdf) != robot_geometry(driver):
            raise RuntimeError('MoveIt and driver robot geometry/kinematics differ; use matching calibration')
        srdf = ET.fromstring(self.semantic)
        groups = [g.attrib['name'] for g in srdf.findall('group')]
        group = srdf.find("group[@name='%s']" % self.args.group)
        if group is None or group.find('chain') is None:
            raise RuntimeError('Requested group is not a chain; available groups: ' + str(groups))
        chain = group.find('chain')
        joint_by_child = {j.find('child').attrib['link']: j for j in urdf.findall('joint')}
        tip = chain.attrib['tip_link']
        # Custom TCP must be a fixed descendant of the chain's IK tip.
        reference = self.args.frame
        if reference not in {e.attrib['name'] for e in urdf.findall('link')}:
            raise RuntimeError('Reference frame must be a fixed frame in the loaded robot model')
        while reference in joint_by_child:
            joint = joint_by_child[reference]
            if joint.attrib['type'] != 'fixed':
                raise RuntimeError('Reference frame is attached to a moving joint')
            reference = joint.find('parent').attrib['link']
        tool = self.args.tool
        while tool != tip:
            joint = joint_by_child.get(tool)
            if joint is None or joint.attrib['type'] != 'fixed':
                raise RuntimeError('Tool must be the group tip or its fixed descendant in the URDF')
            tool = joint.find('parent').attrib['link']
        link = tip
        names = []
        while link != chain.attrib['base_link']:
            joint = joint_by_child.get(link)
            if joint is None:
                raise RuntimeError('Broken SRDF/URDF chain')
            if joint.attrib['type'] != 'fixed':
                if joint.attrib['type'] not in ('revolute', 'continuous'):
                    raise RuntimeError('This CLI requires revolute/continuous UR joints')
                name = joint.attrib['name']
                limit = joint.find('limit')
                if joint.attrib['type'] == 'continuous':
                    lo, hi = -math.inf, math.inf
                else:
                    lo, hi = float(limit.attrib['lower']), float(limit.attrib['upper'])
                safety = joint.find('safety_controller')
                if safety is not None:
                    lo = max(lo, float(safety.attrib.get('soft_lower_limit', -math.inf)))
                    hi = min(hi, float(safety.attrib.get('soft_upper_limit', math.inf)))
                self.limits[name] = (lo, hi, float(limit.attrib['velocity']), self.args.joint_acceleration_limit)
                names.append(name)
            link = joint.find('parent').attrib['link']
        self.names = list(reversed(names))
        if len(self.names) != 6:
            raise RuntimeError('Expected six discovered arm joints')
        # Apply MoveIt's live limits as well as URDF bounds. Missing overrides
        # retain the URDF limits; configured limits only tighten validation.
        keys = ('has_position_limits', 'min_position', 'max_position',
                'has_velocity_limits', 'max_velocity', 'has_acceleration_limits', 'max_acceleration')
        parameter_names = ['robot_description_planning.joint_limits.'+n+'.'+k
                           for n in self.names for k in keys]
        values = self.parameter_values(self.args.move_group, parameter_names)
        for i, name in enumerate(self.names):
            entry = dict(zip(keys, values[i*len(keys):(i+1)*len(keys)]))
            lo, hi, velocity, acceleration = self.limits[name]
            def enabled(key):
                return entry[key].type == 1 and entry[key].bool_value
            def number(key):
                p = entry[key]
                if p.type not in (2, 3):
                    raise RuntimeError('Missing numeric MoveIt limit: '+name+'.'+key)
                v = float(p.integer_value if p.type == 2 else p.double_value)
                if not math.isfinite(v):
                    raise RuntimeError('Nonfinite MoveIt limit')
                return v
            if enabled('has_position_limits'):
                lo, hi = max(lo, number('min_position')), min(hi, number('max_position'))
            if enabled('has_velocity_limits'):
                velocity = min(velocity, number('max_velocity'))
            if enabled('has_acceleration_limits'):
                acceleration = min(acceleration, number('max_acceleration')*self.args.acceleration)
            velocity *= self.args.velocity
            if lo >= hi or velocity <= 0 or acceleration <= 0:
                raise RuntimeError('Invalid joint limits: '+name)
            self.limits[name] = (lo, hi, velocity, acceleration)
        self.model_hash = digest([self.description, self.semantic, self.args.group, self.args.frame, self.args.tool,
                                  [message_to_ordereddict(v) for v in values]])
        return {'robot_name': urdf.attrib['name'], 'groups': groups,
                'chain': chain.attrib, 'links': [e.attrib['name'] for e in urdf.findall('link')]}

    @timed('measurement')
    def measured(self):
        self.spin_for(0.1)
        if self.joints is None or time.monotonic()-self.received > self.args.state_age:
            raise RuntimeError('No fresh measured /joint_states')
        # TF is published more slowly than the measured joint stream. Choose
        # a measured sample already covered by TF instead of extrapolating the
        # latest 500 Hz sample into TF's future. Still query at its exact stamp.
        # TF can briefly lag the high-rate joint stream during ROS startup or
        # under load. Wait for a timestamp-covered sample, then apply the
        # existing strict freshness check before accepting it.
        deadline = time.monotonic()+3
        sample = None
        while sample is None:
            try:
                covered = self.buffer.lookup_transform(self.args.frame, self.args.tool, Time()).header.stamp
                cutoff = Time.from_msg(covered).nanoseconds
                now_ns = self.get_clock().now().nanoseconds
                sample = next((m for m in reversed(list(self.joint_history))
                               if 0 < Time.from_msg(m.header.stamp).nanoseconds <= cutoff
                               and -0.1e9 <= now_ns-Time.from_msg(m.header.stamp).nanoseconds
                               <= self.args.state_age*1e9), None)
            except TransformException:
                pass
            if sample is None:
                if time.monotonic() > deadline:
                    raise RuntimeError('Tool TF did not catch up to a fresh joint sample within 3 s')
                self.spin_for(.02)
        stamp = Time.from_msg(sample.header.stamp)
        age = (self.get_clock().now()-stamp).nanoseconds*1e-9
        if age < -0.1 or age > self.args.state_age or stamp.nanoseconds == 0:
            raise RuntimeError('Joint-state timestamp is stale, zero, or in the future')
        if len(sample.name) != len(sample.position) or len(set(sample.name)) != len(sample.name):
            raise RuntimeError('Malformed measured joint state')
        values = dict(zip(sample.name, sample.position))
        if not self.names:
            if len(values) != 6 or not all(math.isfinite(v) for v in values.values()):
                raise RuntimeError('Teaching requires six finite measured joints')
            names = list(sample.name)
        else:
            names = self.names
            if any(n not in values for n in names):
                raise RuntimeError('Measured joints do not match MoveIt model')
            check_positions(names, [values[n] for n in names], self.limits)
        # Query TF at the SAME measurement time, never a silently stale latest pose.
        end = time.monotonic()+2
        while not self.buffer.can_transform(self.args.frame, self.args.tool, stamp):
            if time.monotonic() > end:
                raise RuntimeError('No tool TF at measured joint timestamp; check frame names')
            self.spin_for(.05)
        transform = self.buffer.lookup_transform(self.args.frame, self.args.tool, stamp).transform
        dq = DualQuaternion.from_pose(
            (transform.translation.x, transform.translation.y, transform.translation.z),
            (transform.rotation.x, transform.rotation.y, transform.rotation.z, transform.rotation.w))
        if sample.velocity:
            if len(sample.velocity) != len(sample.name):
                raise RuntimeError('Malformed measured joint velocities')
            if any(not math.isfinite(v) for v in sample.velocity):
                raise RuntimeError('Nonfinite measured joint velocity')
        if (self.get_clock().now()-stamp).nanoseconds*1e-9 > self.args.state_age:
            raise RuntimeError('Measurement expired while waiting for TF')
        state = RobotState()
        state.joint_state = copy.deepcopy(sample)
        state.is_diff = True  # Keep attached objects in MoveIt's current scene.
        return state, dq, {n: values[n] for n in names}

    @timed('fk')
    def fk(self, state):
        req = GetPositionFK.Request()
        req.header.frame_id = self.args.frame
        req.fk_link_names = [self.args.tool]
        req.robot_state = state
        result = self.call(GetPositionFK, '/compute_fk', req)
        if result.error_code.val != 1 or len(result.pose_stamped) != 1:
            raise RuntimeError('MoveIt FK failed: ' + str(result.error_code.val))
        if result.pose_stamped[0].header.frame_id != self.args.frame:
            raise RuntimeError('FK returned an unexpected reference frame')
        return from_message(result.pose_stamped[0].pose)

    @timed('calibration')
    def require_calibration(self):
        if not self.names or not self.driver_description:
            raise RuntimeError('Robot model is unavailable for calibration verification')
        path = Path(self.args.calibration_file).expanduser()
        if not path.is_file():
            raise RuntimeError('Factory calibration file is required before execution: '+str(path))
        expected = joint_origins(calibrated_description(self.args.ur_type, str(path)))
        actual = joint_origins(self.driver_description or '')
        if any(n not in actual or n not in expected or
               any(abs(a-b) > 1e-8 for a, b in zip(actual[n], expected[n])) for n in self.names):
            raise RuntimeError('Active driver does not use extracted factory calibration; restart driver and MoveIt with the same calibration file, then re-save poses')

    @timed('readiness')
    def readiness(self):
        req = ListControllers.Request()
        result = self.call(ListControllers, self.args.controller_manager+'/list_controllers', req, 5)
        controllers = {c.name: c.state for c in result.controller}
        if controllers.get('io_and_status_controller') != 'active':
            raise RuntimeError('UR I/O and status controller is not active')
        active = [n for n in ('scaled_joint_trajectory_controller', 'joint_trajectory_controller')
                  if controllers.get(n) == 'active']
        if active != [self.args.controller]:
            raise RuntimeError('Expected only selected trajectory controller active: ' + str(controllers))
        config_names = ['moveit_simple_controller_manager.'+self.args.controller+'.'+key
                        for key in ('default', 'type', 'action_ns', 'joints')]
        config = self.parameter_values(self.args.move_group, config_names)
        if (config[0].type != 1 or not config[0].bool_value or
                config[1].string_value != 'FollowJointTrajectory' or
                config[2].string_value != 'follow_joint_trajectory' or
                set(config[3].string_array_value) != set(self.names)):
            raise RuntimeError('MoveIt does not prefer the selected active UR controller or joint mapping differs')
        claimed = next(c.claimed_interfaces for c in result.controller if c.name == self.args.controller)
        if any(n+'/position' not in claimed for n in self.names):
            raise RuntimeError('Active UR controller does not claim all six joint position interfaces')
        client = ActionClient(self, FollowJointTrajectory, '/'+self.args.controller+'/follow_joint_trajectory')
        try:
            if not client.wait_for_server(timeout_sec=2):
                raise RuntimeError('Active controller has no FollowJointTrajectory action')
        finally:
            client.destroy()
        self.spin_for(0.2)
        self.check_signals()
        self.require_calibration()
        return controllers

    def check_signals(self):
        """Check live heartbeat and latched UR safety/program state without RPC."""
        for key in ('program', 'robot_mode', 'safety_mode'):
            if key not in self.signals:
                raise RuntimeError('Missing latched UR readiness signal: ' + key)
        if time.monotonic()-self.io_received > self.args.state_age:
            raise RuntimeError('UR I/O heartbeat is stale or absent')
        if not self.signals['program'][0].data:
            raise RuntimeError('UR External Control program is not running')
        if self.signals['robot_mode'][0].mode != RobotMode.RUNNING:
            raise RuntimeError('Robot mode is not RUNNING')
        if self.signals['safety_mode'][0].mode not in (SafetyMode.NORMAL, SafetyMode.REDUCED):
            raise RuntimeError('Robot safety mode prohibits motion')

    @timed('scene_snapshot')
    def scene_snapshot(self):
        req = GetPlanningScene.Request()
        req.components.components = (PlanningSceneComponents.SCENE_SETTINGS |
            PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS |
            PlanningSceneComponents.WORLD_OBJECT_GEOMETRY | PlanningSceneComponents.OCTOMAP |
            PlanningSceneComponents.TRANSFORMS | PlanningSceneComponents.ALLOWED_COLLISION_MATRIX |
            PlanningSceneComponents.LINK_PADDING_AND_SCALING)
        scene = message_to_ordereddict(self.call(GetPlanningScene, '/get_planning_scene', req).scene)
        # State timestamps and transform stamps do not describe scene geometry.
        scene['robot_state']['joint_state'] = {}
        scene['robot_state']['multi_dof_joint_state'] = {}
        def remove_stamps(value):
            if isinstance(value, dict):
                for key, child in list(value.items()):
                    if key == 'stamp':
                        value[key] = {}
                    else:
                        remove_stamps(child)
            elif isinstance(value, list):
                for child in value:
                    remove_stamps(child)
        remove_stamps(scene)
        # The UR driver's tool0_controller frame is live TCP telemetry, not a
        # fixed planning-scene frame. Its measurement noise must not invalidate
        # a plan. Reject collision geometry referenced to this telemetry frame.
        objects = list(scene['world']['collision_objects'])
        objects += [a['object'] for a in scene['robot_state']['attached_collision_objects']]
        # grasp_tcp is an externally published tool0 child: its world transform
        # changes with the measured joints, just like controller TCP telemetry.
        # Collision attachments use model link tool0, never these external frames.
        live_tcp_frames = {'tool0_controller', 'grasp_tcp'}
        if any(o['header']['frame_id'] in live_tcp_frames for o in objects):
            raise RuntimeError('Collision geometry must use a model frame, not live TCP telemetry (tool0_controller/grasp_tcp)')
        scene['fixed_frame_transforms'] = [t for t in scene['fixed_frame_transforms']
            if not live_tcp_frames.intersection((t['header']['frame_id'], t['child_frame_id']))]
        return scene

    @timed('scene_hash')
    def scene_hash(self):
        return digest(self.scene_snapshot())

    def valid_state(self, state):
        req = GetStateValidity.Request()
        req.robot_state, req.group_name = state, self.args.group
        if not self.call(GetStateValidity, '/check_state_validity', req, 5).valid:
            raise RuntimeError('State is invalid/colliding in the configured MoveIt scene')

    @timed('path_validation')
    def validate_path(self, trajectory, start):
        budget = getattr(self.args, 'validation_samples', 5000)
        validate_trajectory(trajectory, self.names, self.limits, budget)
        client = getattr(self, 'validity_client', None)
        if client is None:
            client = self.create_client(GetStateValidity, '/check_state_validity')
            self.validity_client = client
        if not client.wait_for_service(timeout_sec=2.):
            raise RuntimeError('Collision validation service unavailable')
        def requests():
            for positions in collision_samples(trajectory, max_samples=budget):
                check_positions(trajectory.joint_trajectory.joint_names, positions, self.limits)
                request = GetStateValidity.Request()
                request.group_name = self.args.group
                request.robot_state = copy.deepcopy(start)
                joint = request.robot_state.joint_state
                # Keep measured extra joints explicitly pinned in each request.
                mapping = dict(zip(joint.name, joint.position))
                mapping.update(zip(trajectory.joint_trajectory.joint_names, positions))
                joint.name, joint.position = list(mapping), list(mapping.values())
                joint.velocity, joint.effort = [], []
                yield request
        with phase(self, 'collision_check') as timing:
            count = check_collision_window(requests(), client.call_async,
                                           lambda future: self.wait(future, 5))
            timing['samples'] = count
        print(f'Collision validation complete: {count} samples, bounded pipeline of 8.', flush=True)
        return count

    def destroy_node(self):
        client = getattr(self, 'validity_client', None)
        if client is not None:
            self.destroy_client(client)
            self.validity_client = None
        return super().destroy_node()

    @timed('stationary')
    def stationary(self):
        state, pose, joints = self.measured()
        if state.joint_state.velocity and any(abs(v) > 0.01 for v in state.joint_state.velocity):
            raise RuntimeError('Robot is moving; stop using the pendant before planning/executing')
        self.spin_for(0.2)
        state, pose, second = self.measured()
        if state.joint_state.velocity and any(abs(v) > 0.01 for v in state.joint_state.velocity):
            raise RuntimeError('Robot is moving')
        if any(abs(second[n]-v) > 0.001 for n, v in joints.items()):
            raise RuntimeError('Robot moved during stationary-state check')
        return state, pose, second

    def assert_start(self, trajectory, measured):
        jt = trajectory.joint_trajectory
        if any(abs(measured[n]-p) > self.args.start_tolerance
               for n, p in zip(jt.joint_names, jt.points[0].positions)):
            raise RuntimeError('Robot moved or planner changed the start state; replan')


class PartialCartesianPath(RuntimeError):
    """Only incomplete paths allow a different Cartesian route to be tried."""


def axis_route(current, target):
    position, orientation = current.to_pose()
    goal, _ = target.to_pose()
    position = list(position)
    corners = []
    for axis in range(3):
        if abs(position[axis]-goal[axis]) > 1e-9:
            position[axis] = goal[axis]
            corners.append(DualQuaternion.from_pose(position, orientation))
    return corners


def compute_cartesian(robot, start, current, target, route=None):
    """Try finer sampling of the SAME route; never execute a partial result."""
    args = robot.args
    steps = sorted({args.cartesian_step, min(args.cartesian_step, 0.0025),
                    min(args.cartesian_step, 0.001)}, reverse=True)
    best = 0.0
    for step in steps:
        waypoints = []
        previous = current
        for corner in (route if route is not None else [target]):
            distance, angle = pose_error(previous, corner)
            count = max(1, math.ceil(distance/step), math.ceil(angle/0.02))
            if len(waypoints)+count > 1000:
                raise RuntimeError('Too many Cartesian waypoints; choose a nearer target')
            waypoints.extend(pose_message(previous.interpolate(corner, i/count)) for i in range(1, count+1))
            previous = corner
        req = GetCartesianPath.Request()
        req.header.frame_id, req.group_name, req.link_name = args.frame, args.group, args.tool
        req.start_state, req.avoid_collisions = start, True
        req.max_step, req.jump_threshold = step, 2.0
        if hasattr(req, 'revolute_jump_threshold'):
            req.revolute_jump_threshold = 0.2
        req.waypoints = waypoints
        supports_scaling = hasattr(req, 'max_velocity_scaling_factor')
        if supports_scaling:
            req.max_velocity_scaling_factor, req.max_acceleration_scaling_factor = args.velocity, args.acceleration
        result = robot.call(GetCartesianPath, '/compute_cartesian_path', req, args.planning_time+10)
        if result.error_code.val != 1:
            raise RuntimeError('Cartesian service failed, MoveIt code: '+str(result.error_code.val))
        fraction = result.fraction
        if not math.isfinite(fraction) or not 0 <= fraction <= 1:
            raise RuntimeError('Cartesian service returned an invalid path fraction')
        best = max(best, fraction)
        print(f'Cartesian path: {fraction*100:.1f}% at {step*1000:g} mm sampling', flush=True)
        if fraction >= 1-1e-9:
            if not supports_scaling:
                stretch_trajectory(result.solution, args.velocity, args.acceleration)
            return result.solution, fraction, step
    raise PartialCartesianPath(
        f'MoveIt computed only {best*100:.1f}% of the requested Cartesian path. No motion sent. '
        'Finer sampling did not produce a complete path. IK, joint/jump limits or collisions '
        'may prevent this line; use a different target or a nonsingular starting pose.')


def compute_cartesian_route(robot, start, current, target):
    try:
        trajectory, fraction, step = compute_cartesian(robot, start, current, target)
        return trajectory, fraction, step, 'straight', [target]
    except PartialCartesianPath:
        if robot.args.command != 'move-xyz' or getattr(robot.args, 'straight_only', False):
            raise
        route = axis_route(current, target)
        if len(route) < 2:
            raise
        for corner in route:
            check_workspace(corner.to_pose()[0], robot.args.workspace)
        print('Straight path incomplete. Planning the entire X -> Y -> Z alternative; no motion sent.', flush=True)
        trajectory, fraction, step = compute_cartesian(robot, start, current, target, route=route)
        return trajectory, fraction, step, 'X -> Y -> Z (zero offsets skipped)', route


def check_joint_path_bounds(trajectory, bounds, max_samples=5000):
    """Check interpolated motion, including overshoot, against search-only bounds."""
    names = trajectory.joint_trajectory.joint_names
    if set(bounds) != set(names):
        raise RuntimeError('Joint path bounds must cover every trajectory joint')
    try:
        validate_position_bounds(trajectory, bounds)
    except ValueError as error:
        raise RuntimeError('Search trajectory leaves joint path bounds: '+str(error)) from error
    for positions in collision_samples(trajectory, max_samples=max_samples):
        for name, value in zip(names, positions):
            lo, hi = bounds[name]
            if not math.isfinite(lo) or not math.isfinite(hi) or not lo <= value <= hi:
                raise RuntimeError('Search trajectory leaves joint path bounds: '+name)


def lift_continuous_trajectory(trajectory, joints, description):
    """Explicitly unwrap continuous joints from the measured revolution count.

    Only continuous joints may change representation. The caller must still
    validate the lifted path and its exact requested endpoint before execution.
    """
    continuous = {j.attrib['name'] for j in ET.fromstring(description).findall('joint')
                  if j.attrib['type'] == 'continuous'}
    for i, name in enumerate(trajectory.joint_trajectory.joint_names):
        if name not in continuous:
            continue
        previous = joints[name]
        for point in trajectory.joint_trajectory.points:
            positions = list(point.positions)
            positions[i] += 2*math.pi*round((previous-positions[i])/(2*math.pi))
            previous = positions[i]
            point.positions = positions


@operation('plan')
def plan(robot, target, taught_geometry_hash=None, compact=False, joint_goal=None,
         joint_path_bounds=None, execution_validator=None, unwrap_continuous=False,
         approach=None):
    args = robot.args
    pending = Path(args.data_dir)/'plan.json'
    # A failed new request cannot leave an earlier plan available for execution.
    write(pending, {'executable': False, 'reason': 'New planning request started'})
    robot.discover_model()
    if taught_geometry_hash is not None and taught_geometry_hash != robot.driver_geometry_hash:
        raise RuntimeError('Saved pose uses different calibration/geometry; teach and save it again')
    start, current, joints = robot.stationary()
    if joint_goal is not None:
        if args.mode != 'pose':
            raise ValueError('Joint-goal recovery preview requires pose planning mode')
        check_positions(robot.names,[joint_goal[n] for n in robot.names],robot.limits)
        goal_state=copy.deepcopy(start)
        goal_state.joint_state.name=list(robot.names)
        goal_state.joint_state.position=[joint_goal[n] for n in robot.names]
        goal_state.joint_state.velocity=[];goal_state.joint_state.effort=[]
        target=robot.fk(goal_state)
    if callable(target):
        target = target(current)
    if any(e > tol for e, tol in zip(pose_error(current, robot.fk(start)), (0.002, 0.01))):
        raise RuntimeError('Measured TF and MoveIt FK disagree; check calibration and TCP')
    distance, angle = pose_error(current, target)
    if distance < 1e-6 and angle < 1e-6 and (joint_goal is None or all(abs(joint_goal[n]-joints[n])<1e-6 for n in robot.names)):
        raise ValueError('Target is the current pose; no movement requested')
    if compact:
        xyz = target.to_pose()[0]
        print(f"Planning {args.mode} path to x={xyz[0]:.3f}, y={xyz[1]:.3f}, z={xyz[2]:.3f} m "
              f'in {args.frame}...', flush=True)
    check_workspace(target.to_pose()[0], args.workspace)
    robot.valid_state(start)
    scene = robot.scene_hash()
    fraction = None
    cartesian_step_used = None
    route_name, route = 'pose', [target]
    if args.mode == 'pose':
        req = GetMotionPlan.Request()
        motion = req.motion_plan_request
        motion.group_name, motion.start_state = args.group, start
        motion.allowed_planning_time = args.planning_time
        motion.num_planning_attempts = 3
        motion.max_velocity_scaling_factor = args.velocity
        motion.max_acceleration_scaling_factor = args.acceleration
        motion.workspace_parameters.header.frame_id = args.frame
        motion.workspace_parameters.min_corner.x, motion.workspace_parameters.min_corner.y, motion.workspace_parameters.min_corner.z = args.workspace[:3]
        motion.workspace_parameters.max_corner.x, motion.workspace_parameters.max_corner.y, motion.workspace_parameters.max_corner.z = args.workspace[3:]
        pc = PositionConstraint()
        pc.header.frame_id, pc.link_name, pc.weight = args.frame, args.tool, 1.0
        sphere = SolidPrimitive()
        sphere.type, sphere.dimensions = SolidPrimitive.SPHERE, [args.position_tolerance]
        pc.constraint_region.primitives = [sphere]
        pc.constraint_region.primitive_poses = [pose_message(target)]
        oc = OrientationConstraint()
        oc.header.frame_id, oc.link_name, oc.weight = args.frame, args.tool, 1.0
        oc.orientation = pose_message(target).orientation
        oc.absolute_x_axis_tolerance = args.orientation_tolerance
        oc.absolute_y_axis_tolerance = args.orientation_tolerance
        oc.absolute_z_axis_tolerance = args.orientation_tolerance
        constraints = Constraints()
        constraints.position_constraints, constraints.orientation_constraints = [pc], [oc]
        if joint_goal is not None:
            constraints=Constraints()
            for name in robot.names:
                constraint=JointConstraint()
                constraint.joint_name=name;constraint.position=joint_goal[name]
                constraint.tolerance_above=constraint.tolerance_below=.0005
                constraint.weight=1.
                constraints.joint_constraints.append(constraint)
        motion.goal_constraints = [constraints]
        if joint_path_bounds is not None:
            if joint_goal is None or set(joint_path_bounds) != set(robot.names):
                raise ValueError('Search bounds require a complete joint goal')
            for name in robot.names:
                lo, hi = joint_path_bounds[name]
                if not math.isfinite(lo) or not math.isfinite(hi) or lo > hi:
                    raise ValueError('Invalid search path bounds')
                constraint = JointConstraint()
                constraint.joint_name = name
                constraint.position = (lo+hi)/2
                constraint.tolerance_above = constraint.tolerance_below = (hi-lo)/2
                constraint.weight = 1.
                motion.path_constraints.joint_constraints.append(constraint)
        response = robot.call(GetMotionPlan, '/plan_kinematic_path', req, args.planning_time+10).motion_plan_response
        code, trajectory = response.error_code.val, response.trajectory
        if code == 1 and trajectory.joint_trajectory.points and joint_goal is None:
            jt = trajectory.joint_trajectory
            goal_positions = [nearest_equivalent(p, joints[n], *robot.limits[n][:2])
                              for n, p in zip(jt.joint_names, jt.points[-1].positions)]
            if any(abs(a-b) > 1e-6 for a, b in zip(goal_positions, jt.points[-1].positions)):
                # An IK solution may use full-turn-equivalent angles. Select
                # their nearest bounded equivalents, then ask MoveIt to plan
                # AGAIN. Never edit the old trajectory and assume it is valid.
                print('Replanning to nearest equivalent joint endpoint...', flush=True)
                local_goal = Constraints()
                for name, position in zip(jt.joint_names, goal_positions):
                    constraint = JointConstraint()
                    constraint.joint_name, constraint.position = name, position
                    constraint.tolerance_above = constraint.tolerance_below = 1e-5
                    constraint.weight = 1.0
                    local_goal.joint_constraints.append(constraint)
                motion.goal_constraints = [local_goal]
                response = robot.call(GetMotionPlan, '/plan_kinematic_path', req,
                                      args.planning_time+10).motion_plan_response
                code, trajectory = response.error_code.val, response.trajectory
    else:
        trajectory, fraction, cartesian_step_used, route_name, route = compute_cartesian_route(robot, start, current, target)
        code = 1
    if code != 1:
        raise RuntimeError('MoveIt planning failed, error code: ' + str(code))
    if unwrap_continuous:
        lift_continuous_trajectory(trajectory, joints, robot.description)
    approach_evidence=None
    if approach is not None:
        if args.mode!='cartesian' or joint_goal is not None:
            raise ValueError('Adaptive approach requires a Cartesian route')
        radius,near_scale=approach
        if not (math.isfinite(radius) and .02<=radius<=.10
                and math.isfinite(near_scale) and .01<=near_scale<=args.velocity<=.10):
            raise ValueError('Invalid adaptive approach limits')
        probe=copy.deepcopy(start);jt=trajectory.joint_trajectory
        probe.joint_state.name=list(jt.joint_names)
        probe.joint_state.velocity=[];probe.joint_state.effort=[]
        last_outside=0.
        for point in jt.points:
            probe.joint_state.position=list(point.positions)
            if pose_error(robot.fk(probe),target)[0]>radius:
                last_outside=duration(point)
        from .approach_timing import slow_approach
        approach_evidence=slow_approach(trajectory,last_outside,args.velocity/near_scale)
        approach_evidence.update(radius_m=radius,travel_scaling=args.velocity,near_scaling=near_scale)
        print(f'Adaptive target approach: travel {args.velocity:g}, final {near_scale:g}; slowing over final {radius*1000:g} mm. Not obstacle proximity control.',flush=True)
    with phase(robot, 'dynamics_fit'):
        timing_scale = fit_trajectory_dynamics(trajectory, robot.names, robot.limits,
                                             getattr(args, 'validation_samples', 5000))
    if timing_scale > 1:
        print(f'Slowed the plan by {timing_scale:.2f}x to meet interpolated joint limits.', flush=True)
    robot.assert_start(trajectory, joints)
    print('Checking trajectory against the current planning scene...', flush=True)
    robot.validate_path(trajectory, start)
    if joint_path_bounds is not None:
        check_joint_path_bounds(trajectory, joint_path_bounds, getattr(args, 'validation_samples', 5000))
    endpoint_state = copy.deepcopy(start)
    endpoint_state.joint_state.name = list(trajectory.joint_trajectory.joint_names)
    endpoint_state.joint_state.position = list(trajectory.joint_trajectory.points[-1].positions)
    if joint_goal is not None:
        final_joints=dict(zip(trajectory.joint_trajectory.joint_names,trajectory.joint_trajectory.points[-1].positions))
        if any(abs(final_joints[n]-joint_goal[n])>.001 for n in robot.names):
            raise RuntimeError('Joint-goal plan does not preserve requested joint angles/revolution counts')
    endpoint = robot.fk(endpoint_state)
    errors = pose_error(endpoint, target)
    if errors[0] > args.position_tolerance*1.1 or errors[1] > args.orientation_tolerance*1.8:
        raise RuntimeError('Planned endpoint does not reach target within tolerances: ' + str(errors))
    if robot.scene_hash() != scene:
        raise RuntimeError('Scene changed during planning; replan')
    _, _, fresh = robot.measured()
    robot.assert_start(trajectory, fresh)
    try:
        readiness = robot.readiness()
    except RuntimeError as exc:
        readiness = {'motion_unavailable': str(exc)}
    record = {
        'schema': 1, 'executable': True, 'created': time.time(),
        'model_hash': robot.model_hash, 'scene_hash': scene,
        'frame': args.frame, 'tool': args.tool, 'group': args.group, 'controller': args.controller,
        'mode': args.mode, 'fraction': fraction, 'cartesian_step_m': cartesian_step_used, 'start_joints': joints,
        'route': route_name, 'route_waypoints': [pose_data(corner) for corner in route],
        'start_pose': pose_data(current), 'requested_pose': pose_data(target),
        'planned_endpoint': pose_data(endpoint), 'endpoint_error_m_rad': errors,
        'duration_s': duration(trajectory.joint_trajectory.points[-1]),
        'velocity_scaling': args.velocity, 'acceleration_scaling': args.acceleration,
        'workspace': args.workspace, 'joint_acceleration_limit': args.joint_acceleration_limit,
        'trajectory': message_to_ordereddict(trajectory),
        'readiness_at_plan': readiness,
    }
    if approach_evidence is not None:
        record['approach_timing']=approach_evidence
    if joint_goal is not None:
        record.update(executable=False,requested_joints_rad=joint_goal,
            reason='Joint recovery preview only: mounted-tool/environment collision model and full search transitions require validation')
        if execution_validator is not None:
            evidence = execution_validator(robot)
            if not isinstance(evidence, dict) or evidence.get('scene_hash') != scene:
                raise RuntimeError('Joint execution requires validation of the unchanged scene')
            record.update(executable=True, joint_execution_validation=evidence,
                          reason='Joint search validated against the verified configured scene')
    if joint_path_bounds is not None:
        record['joint_path_bounds'] = joint_path_bounds
    record['id'] = digest(record)[:12]
    write(pending, record)
    show_review(record, compact=compact)
    publisher = robot.create_publisher(DisplayTrajectory, '/display_planned_path', 1)
    try:
        display = DisplayTrajectory()
        display.trajectory_start, display.trajectory = start, [trajectory]
        with phase(robot, 'display'):
            publisher.publish(display)
            robot.spin_for(0.5)
    finally:
        robot.destroy_publisher(publisher)
    if not compact:
        print('PLAN ONLY. No motion was sent. Use review-plan, then execute separately.')


def show_review(record, compact=False):
    if record.get('route', '').startswith('X ->'):
        print('REVIEW ALTERNATIVE ROUTE: '+record['route'])
        for corner in record['route_waypoints']:
            print('  Via x/y/z (m): '+', '.join(f'{v:.4f}' for v in corner['translation_m']))
    if compact:
        start = record['start_pose']['translation_m']
        target = record['requested_pose']['translation_m']
        error = record['endpoint_error_m_rad']
        print('Start  x/y/z (m): ' + ', '.join(f'{v:.3f}' for v in start))
        print('Target x/y/z (m): ' + ', '.join(f'{v:.3f}' for v in target))
        print(f"Path: {record['mode']}; planned duration: {record['duration_s']:.1f} s; endpoint error: "
              f'{error[0]*1000:.1f} mm, {math.degrees(error[1]):.2f}°')
        return
    print(json.dumps({k: v for k, v in record.items() if k != 'trajectory'}, indent=2))


def relative_axis_target(current, axis, millimetres):
    if axis not in ('x', 'y', 'z'):
        raise ValueError('Axis must be x, y, or z')
    offsets = [0.0, 0.0, 0.0]
    offsets['xyz'.index(axis)] = millimetres
    return relative_xyz_target(current, offsets)


def relative_xyz_target(current, millimetres):
    if (len(millimetres) != 3 or not all(math.isfinite(v) for v in millimetres)
            or not 0 < math.sqrt(sum(v*v for v in millimetres)) <= 300):
        raise ValueError('Total distance must be above zero and at most 300 mm')
    position, quaternion = current.to_pose()
    translation = [p + delta / 1000 for p, delta in zip(position, millimetres)]
    return DualQuaternion.from_pose(translation, quaternion)


def rpy_degrees_quaternion(rpy):
    if len(rpy) != 3 or not all(math.isfinite(v) for v in rpy):
        raise ValueError('Roll, pitch, yaw must be three finite angles in degrees')
    roll, pitch, yaw = [math.radians(v) / 2 for v in rpy]
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return unit((sr*cp*cy-cr*sp*sy, cr*sp*cy+sr*cp*sy,
                 cr*cp*sy-sr*sp*cy, cr*cp*cy+sr*sp*sy))


def absolute_xyz_target(current, metres, rpy=None):
    if len(metres) != 3 or not all(math.isfinite(v) for v in metres):
        raise ValueError('Target must contain three finite coordinates in metres')
    _, quaternion = current.to_pose()
    if rpy is not None:
        quaternion = rpy_degrees_quaternion(rpy)
    return DualQuaternion.from_pose(metres, quaternion)


def relative_z_target(current, millimetres):
    return relative_axis_target(current, 'z', millimetres)


@operation('execute')
def execute(robot, compact=False, confirmation=None):
    args = robot.args
    path = Path(args.data_dir)/'plan.json'
    record = read(path)
    if not record.get('executable'):
        raise RuntimeError('No executable reviewed plan; compute a new plan')
    if not compact:
        show_review(record)
    if confirmation is None and not sys.stdin.isatty():
        raise RuntimeError('Execution requires an interactive terminal')
    print('Check the RViz path and clear the robot workspace. Keep the pendant ready.')
    try:
        approved = (input('Type MOVE to move the real robot: ').strip() == 'MOVE'
                    if confirmation is None else confirmation(record) is True)
    except EOFError:
        approved = False
    if not approved:
        print('Cancelled. No motion sent.')
        return
    # Recheck after confirmation; time spent reading cannot make a stale plan valid.
    age = time.time()-record['created']
    if not math.isfinite(age) or age < 0 or age > args.plan_age:
        raise RuntimeError('Plan expired; replan and review again')
    if read(path) != record:
        raise RuntimeError('Saved plan changed during review')
    body = {k: v for k, v in record.items() if k != 'id'}
    if digest(body)[:12] != record['id']:
        raise RuntimeError('Saved plan integrity check failed; compute a fresh plan')
    check_workspace(data_pose(record['requested_pose']).to_pose()[0], args.workspace)
    if any(record[k] != getattr(args, k) for k in ('frame', 'tool', 'group', 'controller')):
        raise RuntimeError('Plan frame/tool/group/controller differs from current configuration')
    if record['mode'] == 'cartesian':
        fraction = record['fraction']
        if not math.isfinite(fraction) or not 1-1e-9 <= fraction <= 1:
            raise RuntimeError('Partial or invalid Cartesian path cannot execute')
    if (record['velocity_scaling'] > args.velocity or record['acceleration_scaling'] > args.acceleration or
            record['joint_acceleration_limit'] > args.joint_acceleration_limit):
        raise RuntimeError('Plan exceeds current speed/acceleration caps; use matching options or replan slower')
    robot.discover_model()
    if robot.model_hash != record['model_hash']:
        raise RuntimeError('Robot model changed; replan')
    start, _, joints = robot.stationary()
    trajectory = RobotTrajectory()
    # Humble's set_message_fields replaces nested list entries in its input
    # mapping with ROS messages. Keep the saved JSON record untouched so it
    # can be atomically marked consumed before any motion request is sent.
    set_message_fields(trajectory, copy.deepcopy(record['trajectory']))
    validate_trajectory(trajectory, robot.names, robot.limits, getattr(args, 'validation_samples', 5000))
    robot.assert_start(trajectory, joints)
    robot.readiness()
    if robot.scene_hash() != record['scene_hash']:
        raise RuntimeError('Planning scene changed; replan')
    robot.validate_path(trajectory, start)
    if 'joint_path_bounds' in record:
        check_joint_path_bounds(trajectory, record['joint_path_bounds'], getattr(args, 'validation_samples', 5000))
    # Validation can take time; repeat readiness, freshness, expiry and scene checks.
    start, _, joints = robot.stationary()
    robot.assert_start(trajectory, joints)
    robot.readiness()
    if time.time()-record['created'] > args.plan_age or robot.scene_hash() != record['scene_hash']:
        raise RuntimeError('Plan expired or scene changed during validation; replan')
    action = ActionClient(robot, ExecuteTrajectory, '/execute_trajectory')
    motion_started = time.monotonic()
    try:
        if not action.wait_for_server(timeout_sec=2):
            raise RuntimeError('MoveIt ExecuteTrajectory action is unavailable')
        record['executable'] = False
        record['reason'] = 'Consumed before execution dispatch; never retry this plan automatically'
        write(path, record)
        goal = ExecuteTrajectory.Goal()
        goal.trajectory = trajectory
        try:
            handle = robot.wait(action.send_goal_async(goal), 5)
        except (KeyboardInterrupt, RuntimeError):
            print('Execution acceptance is unknown. Use pendant Stop before retrying.', file=sys.stderr)
            raise
        if not handle.accepted:
            raise RuntimeError('MoveIt rejected execution; plan remains consumed')
        result_future = handle.get_result_async()
        deadline = time.monotonic()+max(60, record['duration_s']*20)
        try:
            while not result_future.done():
                robot.spin_for(0.1)
                if time.monotonic() > deadline:
                    raise RuntimeError('Execution result timeout')
                # Do not call the measured TF gate here: motion can introduce TF delay.
                if time.monotonic()-robot.received > args.state_age:
                    raise RuntimeError('Measured joint stream lost during execution')
                for key in ('program', 'robot_mode', 'safety_mode'):
                    if key not in robot.signals:
                        raise RuntimeError('Readiness signal lost during execution: '+key)
                if time.monotonic()-robot.io_received > args.state_age:
                    raise RuntimeError('UR I/O heartbeat lost during execution')
                if (not robot.signals['program'][0].data or
                        robot.signals['robot_mode'][0].mode != RobotMode.RUNNING or
                        robot.signals['safety_mode'][0].mode not in (SafetyMode.NORMAL, SafetyMode.REDUCED)):
                    raise RuntimeError('Robot readiness lost during execution')
        except (KeyboardInterrupt, RuntimeError):
            try:
                robot.wait(handle.cancel_goal_async(), 3)
            except (KeyboardInterrupt, RuntimeError):
                print('Cancellation could not be confirmed.', file=sys.stderr)
            finally:
                print('Use the pendant stop if the robot has not stopped.', file=sys.stderr)
            raise
        result = result_future.result()
        if result.status != 4 or result.result.error_code.val != 1:
            raise RuntimeError('Execution failed: status=%s MoveIt=%s' % (result.status, result.result.error_code.val))
    finally:
        action.destroy()
        robot.timings.append(dict(name='motion', seconds=time.monotonic()-motion_started))
    _, measured_pose, _ = robot.measured()
    error = pose_error(measured_pose, data_pose(record['requested_pose']))
    print('MoveIt execution succeeded. Measured endpoint error (m, rad):', error)
    if error[0] > args.position_tolerance*1.1 or error[1] > args.orientation_tolerance*1.8:
        raise RuntimeError('Measured endpoint differs from target; investigate TCP/calibration')
    if 'requested_joints_rad' in record:
        _, _, actual = robot.measured()
        if any(abs(actual[n]-v) > args.start_tolerance for n, v in record['requested_joints_rad'].items()):
            raise RuntimeError('Measured joints/revolution counts differ from requested search target')


def status(robot):
    output = {'reference_frame': robot.args.frame, 'tool_frame': robot.args.tool,
              'group': robot.args.group, 'selected_controller': robot.args.controller,
              'nodes': [ns.rstrip('/')+'/'+name for name, ns in robot.get_node_names_and_namespaces()],
              'motion_unavailable_reasons': []}
    try:
        output['model'] = robot.discover_model()
    except (RuntimeError, ValueError, ET.ParseError) as exc:
        output['motion_unavailable_reasons'].append(str(exc))
    try:
        _, pose, joints = robot.measured()
        output['measured_joints_rad'] = joints
        output['measured_tool_pose'] = pose_data(pose)
    except (RuntimeError, ValueError, TransformException) as exc:
        output['motion_unavailable_reasons'].append(str(exc))
    try:
        result = robot.call(ListControllers, robot.args.controller_manager+'/list_controllers',
                            ListControllers.Request(), 3)
        output['controllers'] = {c.name: c.state for c in result.controller}
        output['readiness'] = robot.readiness()
    except RuntimeError as exc:
        output['motion_unavailable_reasons'].append(str(exc))
    output['ur_signals'] = {k: {'value': message_to_ordereddict(v[0]),
                               'received_age_s': time.monotonic()-v[1]}
                            for k, v in robot.signals.items()}
    output['tf_frames_yaml'] = robot.buffer.all_frames_as_yaml()
    output['moveit_services'] = [n for n, _ in robot.get_service_names_and_types()
                                 if n in ('/compute_fk', '/plan_kinematic_path', '/compute_cartesian_path',
                                          '/get_planning_scene', '/check_state_validity')]
    print(json.dumps(output, indent=2))
    return 0 if not output['motion_unavailable_reasons'] else 2


class CartesianArgumentParser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Python 3.10 argparse otherwise mistakes -1e-5 for an option.
        self._negative_number_matcher = re.compile(r'^-(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$')


def parser():
    p = CartesianArgumentParser(description=__doc__)
    p.add_argument('--data-dir', default=str(Path.home()/'ros2_tp_ws'/'tp_data'))
    p.add_argument('--ur-type', default='ur3e', choices=['ur3e', 'ur3', 'ur5e', 'ur5', 'ur10e', 'ur10'])
    p.add_argument('--calibration-file', default=str(Path.home()/'ros2_tp_ws'/'tp_data'/'ur3e_calibration.yaml'))
    p.add_argument('--frame', default='base_link')
    p.add_argument('--tool', default='tool0')
    p.add_argument('--group', default='ur_manipulator')
    p.add_argument('--move-group', default='/move_group')
    p.add_argument('--state-publisher', default='/robot_state_publisher')
    p.add_argument('--controller-manager', default='/controller_manager')
    p.add_argument('--controller', choices=['scaled_joint_trajectory_controller', 'joint_trajectory_controller'],
                   default='scaled_joint_trajectory_controller')
    p.add_argument('--state-age', type=float, default=1.0)
    p.add_argument('--plan-age', type=float, default=120.0)
    p.add_argument('--start-tolerance', type=float, default=0.005)
    p.add_argument('--velocity', type=float, default=0.05)
    p.add_argument('--acceleration', type=float, default=0.05)
    p.add_argument('--joint-acceleration-limit', type=float, default=0.25,
                   help='Independent validation cap in rad/s² (UR MoveIt default 5 * 0.05)')
    p.add_argument('--workspace', nargs=6, type=float, default=[-0.6, -0.6, -0.1, 0.6, 0.6, 0.9],
                   metavar=('XMIN', 'YMIN', 'ZMIN', 'XMAX', 'YMAX', 'ZMAX'))
    p.add_argument('--position-tolerance', type=float, default=0.001)
    p.add_argument('--orientation-tolerance', type=float, default=0.005)
    p.add_argument('--planning-time', type=float, default=5.0)
    p.add_argument('--validation-samples', type=int, default=5000,
                   help='Finite collision-validation budget; joint travel per interval at most 0.005 rad')
    p.add_argument('--cartesian-step', type=float, default=0.005)
    p.add_argument('--mode', choices=['pose', 'cartesian'], default=None,
                   help='Defaults to cartesian for move shortcuts, pose for plan commands')
    sub = p.add_subparsers(dest='command', required=True)
    for name in ('status', 'list-poses', 'review-plan', 'execute'):
        sub.add_parser(name)
    for name in ('save-pose', 'show-pose', 'plan', 'move'):
        sp = sub.add_parser(name)
        sp.add_argument('name')
        if name == 'save-pose':
            sp.add_argument('--overwrite', action='store_true')
    sp = sub.add_parser('plan-joints',help='Preview joint-space recovery; never directly executable')
    sp.add_argument('degrees',nargs=6,type=float,metavar='DEG')
    sp = sub.add_parser('plan-pose')
    sp.add_argument('pose', nargs=7, type=float, metavar='VALUE')
    sp = sub.add_parser('move-z', help='Move up/down from the current pose; millimetres, positive is up')
    sp.add_argument('millimetres', type=float)
    sp = sub.add_parser('move-axis', help='Move along a base_link axis from the current pose')
    sp.add_argument('axis', choices=('x', 'y', 'z'))
    sp.add_argument('millimetres', type=float)
    sp = sub.add_parser('move-xyz', help='Move on x, y, z together in base_link; millimetres')
    sp.add_argument('millimetres', nargs=3, type=float, metavar='MM')
    sp.add_argument('--straight-only', action='store_true', help='Disable the X -> Y -> Z Cartesian fallback')
    sp = sub.add_parser('move-to', help='Move to absolute x, y, z in base_link metres')
    sp.add_argument('metres', nargs=3, type=float, metavar='M')
    sp.add_argument('--rpy', nargs=3, type=float, metavar=('ROLL', 'PITCH', 'YAW'),
                    help='Optional target orientation in degrees; otherwise keep current orientation')
    return p


def default_mode(command):
    return ('cartesian' if command in
            ('move', 'move-z', 'move-axis', 'move-xyz', 'move-to') else 'pose')


def main(argv=None):
    args = parser().parse_args(argv)
    if args.mode is None:
        args.mode = default_mode(args.command)
    robot = None
    initialized = False
    lock = None
    try:
        if not 1 <= args.validation_samples <= 100000:
            raise ValueError('Validation sample budget must be 1..100000')
        for key in ('state_age', 'plan_age', 'start_tolerance', 'joint_acceleration_limit',
                    'position_tolerance', 'orientation_tolerance', 'planning_time', 'cartesian_step'):
            value = getattr(args, key)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(key+' must be finite and positive')
        if args.cartesian_step > 0.005:
            raise ValueError('Cartesian sampling step must be at most 0.005 m')
        if args.start_tolerance > 0.01 or args.state_age > 2 or args.plan_age > 300:
            raise ValueError('Caps: start tolerance 0.01 rad, state age 2 s, plan age 300 s')
        for value in (args.velocity, args.acceleration):
            if not math.isfinite(value) or not 0 < value <= 0.2:
                raise ValueError('Conservative scaling must be in (0,0.2]')
        check_workspace(args.workspace[:3], args.workspace)
        data = Path(args.data_dir)
        if args.command in ('plan', 'plan-pose', 'plan-joints', 'move', 'move-z', 'move-axis', 'move-xyz', 'move-to', 'execute'):
            data.mkdir(parents=True, exist_ok=True)
            lock = (data/'motion.lock').open('a')
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('Another planning/execution command owns this data directory')
        if args.command in ('plan', 'plan-pose', 'plan-joints', 'move', 'move-z', 'move-axis', 'move-xyz', 'move-to'):
            write(data/'plan.json', {'executable': False, 'reason': 'New planning request started'})
        if args.command == 'list-poses':
            for path in sorted((data/'poses').glob('*.json')):
                print(path.stem)
            return 0
        if args.command == 'show-pose':
            print(json.dumps(read(name_path(data, args.name)), indent=2))
            return 0
        if args.command == 'review-plan':
            record = read(data/'plan.json')
            show_review(record)
            print('Plan age (s):', round(time.time()-record.get('created', 0), 1))
            return 0
        target = None
        taught_geometry_hash = None
        if args.command in ('plan', 'move'):
            saved = read(name_path(data, args.name))
            if saved['frame'] != args.frame or saved['tool'] != args.tool:
                raise ValueError('Saved pose frame/tool differs; use matching --frame and --tool')
            target = data_pose(saved)
            taught_geometry_hash = saved.get('source_driver_geometry_hash')
        elif args.command == 'plan-pose':
            target = DualQuaternion.from_pose(args.pose[:3], unit(args.pose[3:], strict=True))
        if target is not None:
            check_workspace(target.to_pose()[0], args.workspace)
        rclpy.init(args=[])
        initialized = True
        robot = Robot(args)
        robot.spin_for(2)
        if args.command in ('move-z', 'move-axis', 'move-xyz', 'move-to'):
            if args.command == 'move-to':
                target = lambda current: absolute_xyz_target(current, args.metres, args.rpy)
            elif args.command == 'move-xyz':
                target = lambda current: relative_xyz_target(current, args.millimetres)
            else:
                axis = 'z' if args.command == 'move-z' else args.axis
                target = lambda current: relative_axis_target(current, axis, args.millimetres)
        if args.command == 'status':
            return status(robot)
        if args.command == 'save-pose':
            path = name_path(data, args.name)
            if path.exists() and not args.overwrite:
                raise ValueError('Pose exists; use --overwrite to replace deliberately')
            state, pose, joints = robot.measured()
            driver_description = robot.parameters(args.state_publisher, ['robot_description'])[0]
            source_hash = digest(robot_geometry(driver_description))
            record = {'schema': 1, 'name': args.name, 'frame': args.frame, 'tool': args.tool,
                      'captured': time.time(), 'source_driver_geometry_hash': source_hash, 'joint_stamp': message_to_ordereddict(state.joint_state.header.stamp),
                      'measured_joints_rad': joints, **pose_data(pose)}
            write(path, record)
            print(json.dumps(record, indent=2))
            print('Saved measured pose. No planning or motion request was made.')
        elif args.command == 'plan-joints':
            names=('shoulder_pan_joint','shoulder_lift_joint','elbow_joint','wrist_1_joint','wrist_2_joint','wrist_3_joint')
            if not all(math.isfinite(value) for value in args.degrees):
                raise ValueError('Joint goal angles must be finite')
            joint_goal={name:math.radians(value) for name,value in zip(names,args.degrees)}
            plan(robot,None,joint_goal=joint_goal)
        elif target is not None:
            combined = args.command in ('move', 'move-z', 'move-axis', 'move-xyz', 'move-to')
            plan(robot, target, taught_geometry_hash, compact=combined)
            if combined:
                execute(robot, compact=True)
        elif args.command == 'execute':
            execute(robot)
        return 0
    except (RuntimeError, ValueError, OSError, KeyError, ET.ParseError, TransformException) as exc:
        print('REFUSED: '+str(exc), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print('Interrupted.', file=sys.stderr)
        return 130
    finally:
        if lock is not None:
            lock.close()
        if robot is not None:
            robot.destroy_node()
        if initialized and rclpy.ok():
            rclpy.shutdown()
