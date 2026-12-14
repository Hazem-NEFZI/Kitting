"""Real UR3e pose feedback through velocity commands; never calls MoveIt."""
import argparse
import fcntl
import math
from pathlib import Path
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy, ReliabilityPolicy
from rclpy.time import Time
from rcl_interfaces.srv import GetParameters
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64MultiArray
from ur_msgs.msg import IOStates
from ur_dashboard_msgs.msg import RobotMode, SafetyMode
from controller_manager_msgs.srv import ListControllers, SwitchController
from tf2_ros import Buffer, TransformListener, TransformException

from .model import description as calibrated_description, joint_origins
from .kinematics import Kinematics, feedback_velocity, orientation_error, rpy_matrix
from .motion_profile import JointVelocityProfile, stage_time_limit, stall_time_limit

TRAJECTORY = 'scaled_joint_trajectory_controller'
VELOCITY = 'forward_velocity_controller'
VELOCITY_TYPE = 'ur_velocity_watchdog/WatchdogVelocityController'
JOINT_SPEED = 0.08
JOINT_ACCELERATION = 0.15
JOINT_JERK = 0.75
CONTROL_PERIOD = 0.02
DEFAULT_MAX_TRANSLATION_MM = 1000.0
POSITION_TOLERANCE = 0.0015
ORIENTATION_TOLERANCE = 0.01
WORKSPACE_MIN = np.array([-0.6, -0.6, -0.1])
WORKSPACE_MAX = np.array([0.6, 0.6, 0.9])


def target_from_input(position, rotation, args):
    maximum = getattr(args, 'max_distance_mm', DEFAULT_MAX_TRANSLATION_MM)
    if not math.isfinite(maximum) or maximum <= 0:
        raise ValueError('Maximum distance must be a finite positive number of millimetres')
    if args.command in ('move-xyz', 'preview-xyz'):
        offset = np.asarray(args.mm, dtype=float)
        if offset.shape != (3,) or not np.isfinite(offset).all() or not 0 < np.linalg.norm(offset) <= maximum:
            raise ValueError(f'Combined offset must be above zero and at most {maximum:g} mm')
        goal_position, goal_rotation = position + offset/1000, rotation.copy()
    else:
        goal_position = np.asarray(args.xyz, dtype=float)
        if goal_position.shape != (3,) or not np.isfinite(goal_position).all():
            raise ValueError('Target needs three finite base_link coordinates in metres')
        if args.rpy is not None and not np.isfinite(args.rpy).all():
            raise ValueError('Roll/pitch/yaw must be finite')
        goal_rotation = rotation.copy() if args.rpy is None else rpy_matrix(*np.radians(args.rpy))
        if np.linalg.norm(goal_position-position) > maximum/1000:
            raise ValueError(f'Target must be within {maximum:g} mm of the current tool pose')
    if not np.all((goal_position >= WORKSPACE_MIN) & (goal_position <= WORKSPACE_MAX)):
        raise ValueError('Target outside the configured base_link workspace')
    if np.linalg.norm(goal_position-position) < 1e-6 and np.linalg.norm(orientation_error(goal_rotation, rotation)) < 1e-6:
        raise ValueError('Target equals the current pose')
    orientation_error(goal_rotation, rotation)  # Enforce the per-move rotation cap.
    return goal_position, goal_rotation


def joint_and_workspace_guard(model, joints, velocity, position, speed_limit=JOINT_SPEED):
    if not math.isfinite(speed_limit) or not JOINT_SPEED<=speed_limit<=.10:
        raise ValueError('Joint speed limit must be 0.08..0.10 rad/s')
    if not np.isfinite(velocity).all() or max(abs(velocity)) > speed_limit+1e-9:
        raise RuntimeError('Computed joint velocity exceeds limit')
    predicted = {name: joints[name]+velocity[i]*0.25 for i, name in enumerate(model.names)}
    for name, value in predicted.items():
        lower, upper, _ = model.limits[name]
        if not lower+0.05 <= value <= upper-0.05:
            raise RuntimeError('Velocity would approach joint limit: '+name)
    next_position, _, _ = model.fk_jacobian(predicted)
    if not (np.all(position >= WORKSPACE_MIN) and np.all(position <= WORKSPACE_MAX)
            and np.all(next_position >= WORKSPACE_MIN) and np.all(next_position <= WORKSPACE_MAX)):
        raise RuntimeError('Velocity would leave the configured workspace')


def axis_target(current_position, final_position, axis_index):
    """Keep completed coordinates fixed while correcting the next axis."""
    result = np.asarray(current_position, dtype=float).copy()
    result[:axis_index+1] = final_position[:axis_index+1]
    return result


def stage_extent(current_position, current_rotation, goal_position, goal_rotation):
    linear = float(np.linalg.norm(goal_position-current_position))
    angular = float(np.linalg.norm(orientation_error(goal_rotation, current_rotation)))
    return max(linear, 0.05*angular)


def needs_axis_fallback(args):
    return (args.command == 'move-xyz' and
            np.count_nonzero(np.abs(np.asarray(args.mm)) > 1e-9) > 1)


def print_pose_diagnostics(model, joints):
    _, _, jacobian = model.fk_jacobian(joints)
    smallest = float(np.linalg.svd(jacobian, compute_uv=False)[-1])
    print('Measured joints (rad):', {name: round(float(joints[name]), 6)
                                      for name in model.names})
    print(f'Jacobian smallest singular value: {smallest:.6g}')


class Robot(Node):
    def __init__(self, args):
        super().__init__('ur_velocity_tp_servo')
        self.args = args
        self.joints = None
        self.received = 0.0
        self.io_received = 0.0
        self.signals = {}
        self._service_clients = {}
        self.buffer = Buffer()
        self.tf_listener = TransformListener(self.buffer, self)
        self.create_subscription(JointState, '/joint_states', self.on_joints, qos_profile_sensor_data)
        self.create_subscription(IOStates, '/io_and_status_controller/io_states',
                                 lambda msg: setattr(self, 'io_received', time.monotonic()), 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        for key, topic, kind in (
            ('program', '/io_and_status_controller/robot_program_running', Bool),
            ('robot_mode', '/io_and_status_controller/robot_mode', RobotMode),
            ('safety_mode', '/io_and_status_controller/safety_mode', SafetyMode),
        ):
            self.create_subscription(kind, topic, lambda msg, k=key: self.signals.__setitem__(k, msg), latched)
        self.publisher = self.create_publisher(Float64MultiArray, '/forward_velocity_controller/commands', 1)
        self.model = None

    def on_joints(self, message):
        self.joints, self.received = message, time.monotonic()

    def spin_for(self, seconds):
        end = time.monotonic()+seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=min(0.02, end-time.monotonic()))

    def wait_for_fresh_streams(self, since, timeout=1.0):
        deadline = time.monotonic()+timeout
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=min(0.02, deadline-time.monotonic()))
            if self.io_received > since and self.received > since:
                return
        raise RuntimeError('No fresh UR I/O and joint-state samples after confirmation or controller switch')

    def call(self, kind, name, request, timeout=5):
        if name not in self._service_clients:
            self._service_clients[name] = self.create_client(kind, name)
        client = self._service_clients[name]
        if not client.wait_for_service(timeout_sec=2):
            raise RuntimeError('Service unavailable: '+name)
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout)
        if not future.done() or future.exception():
            raise RuntimeError('Service failed or timed out: '+name)
        return future.result()

    def load_model(self):
        request = GetParameters.Request()
        request.names = ['robot_description']
        result = self.call(GetParameters, '/robot_state_publisher/get_parameters', request)
        if len(result.values) != 1 or result.values[0].type != 4:
            raise RuntimeError('Driver robot_description unavailable')
        active = result.values[0].string_value
        calibration = Path(self.args.calibration_file).expanduser()
        if not calibration.is_file():
            raise RuntimeError('Real robot calibration file missing: '+str(calibration))
        expected = calibrated_description(str(calibration))
        a, b = joint_origins(active), joint_origins(expected)
        if a.keys() != b.keys() or any(any(abs(x-y) > 1e-8 for x, y in zip(a[n], b[n])) for n in a):
            raise RuntimeError('Active robot model differs from the factory calibration file')
        self.model = Kinematics(active)
        return self.model

    def measured(self):
        message = self.joints
        if message is None or time.monotonic()-self.received > 0.25:
            raise RuntimeError('Joint-state stream is stale or absent')
        stamp = Time.from_msg(message.header.stamp)
        age = (self.get_clock().now()-stamp).nanoseconds*1e-9
        if stamp.nanoseconds == 0 or not -0.1 <= age <= 0.25:
            raise RuntimeError('Measured joint timestamp is stale')
        if len(message.name) != len(message.position) or len(set(message.name)) != len(message.name):
            raise RuntimeError('Malformed joint state')
        values = dict(zip(message.name, message.position))
        if self.model is None or any(n not in values or not math.isfinite(values[n]) for n in self.model.names):
            raise RuntimeError('Measured joints do not match the calibrated model')
        return {n: values[n] for n in self.model.names}

    def readiness(self, velocity_active=False):
        self.check_signals()
        response = self.call(ListControllers, '/controller_manager/list_controllers', ListControllers.Request())
        states = {controller.name: controller for controller in response.controller}
        if VELOCITY not in states or states[VELOCITY].type != VELOCITY_TYPE:
            raise RuntimeError('Driver needs ur_velocity_watchdog controller configuration; see README')
        expected = {VELOCITY: 'active', TRAJECTORY: 'inactive'} if velocity_active else {
            VELOCITY: 'inactive', TRAJECTORY: 'active'}
        if any(states.get(n) is None or states[n].state != state for n, state in expected.items()):
            raise RuntimeError('Unexpected arm controller states')
        return states

    def check_signals(self):
        if time.monotonic()-self.io_received > 0.5:
            raise RuntimeError('UR I/O heartbeat is stale')
        if ('program' not in self.signals or not self.signals['program'].data or
            'robot_mode' not in self.signals or self.signals['robot_mode'].mode != RobotMode.RUNNING or
            'safety_mode' not in self.signals or
            self.signals['safety_mode'].mode not in (SafetyMode.NORMAL, SafetyMode.REDUCED)):
            raise RuntimeError('UR program, mode, or safety state is not ready')

    def restore_trajectory(self):
        response = self.call(ListControllers, '/controller_manager/list_controllers', ListControllers.Request())
        states = {controller.name: controller.state for controller in response.controller}
        if states.get(VELOCITY) == 'inactive' and states.get(TRAJECTORY) == 'active':
            return
        self.switch(TRAJECTORY, VELOCITY)
        self.readiness()

    def switch(self, activate, deactivate):
        request = SwitchController.Request()
        request.activate_controllers = [activate]
        request.deactivate_controllers = [deactivate]
        request.strictness = SwitchController.Request.STRICT
        request.timeout.sec = 3
        if not self.call(SwitchController, '/controller_manager/switch_controller', request, 5).ok:
            raise RuntimeError('Controller switch failed')

    def zero(self):
        message = Float64MultiArray()
        message.data = [0.0]*6
        self.publisher.publish(message)

    def check_initial_tf(self, position, rotation):
        deadline = time.monotonic()+2
        while True:
            try:
                transform = self.buffer.lookup_transform('base_link', 'tool0', Time()).transform
                measured = np.array([transform.translation.x, transform.translation.y, transform.translation.z])
                quaternion = np.array([transform.rotation.x, transform.rotation.y,
                                       transform.rotation.z, transform.rotation.w])
                x, y, z, w = quaternion
                tf_rotation = np.array([
                    [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                    [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                    [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
                if np.linalg.norm(position-measured) > 0.003 or np.linalg.norm(orientation_error(rotation, tf_rotation)) > 0.015:
                    raise RuntimeError('URDF forward kinematics and measured tool TF disagree')
                return
            except TransformException:
                if time.monotonic() > deadline:
                    raise RuntimeError('No measured tool TF')
                rclpy.spin_once(self, timeout_sec=0.02)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--calibration-file', default=str(Path.home()/'ros2_tp_ws/tp_data/ur3e_calibration.yaml'))
    p.add_argument('--data-dir', default=str(Path.home()/'ros2_tp_ws/tp_data'))
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('status')
    for name in ('move-xyz', 'preview-xyz'):
        sp = sub.add_parser(name)
        sp.add_argument('mm', nargs=3, type=float, metavar='MM')
        sp.add_argument('--max-distance-mm', type=float, default=DEFAULT_MAX_TRANSLATION_MM,
                        help=f'Maximum combined translation for this command (default: {DEFAULT_MAX_TRANSLATION_MM:g} mm)')
    sp = sub.add_parser('move-to')
    sp.add_argument('xyz', nargs=3, type=float, metavar='M')
    sp.add_argument('--rpy', nargs=3, type=float, metavar='DEG')
    sp.add_argument('--max-distance-mm', type=float, default=DEFAULT_MAX_TRANSLATION_MM,
                    help=f'Maximum translation from the current pose (default: {DEFAULT_MAX_TRANSLATION_MM:g} mm)')
    return p


def drive_stage(robot, model, goal_position, goal_rotation, total_deadline,
                stage_timeout, stall_timeout, max_joint_speed=JOINT_SPEED,max_linear_speed=.010):
    """Return None on convergence, or a reason for geometric nonconvergence."""
    if not math.isfinite(max_joint_speed) or not JOINT_SPEED<=max_joint_speed<=.10:
        raise ValueError('Stage joint speed must be 0.08..0.10 rad/s')
    if not math.isfinite(max_linear_speed) or not .010<=max_linear_speed<=.0125:
        raise ValueError('Stage linear speed must be 0.010..0.0125 m/s')
    started = time.monotonic()
    last_progress = started
    prior_time = started
    best_error = math.inf
    profile = JointVelocityProfile(6, max_joint_speed, JOINT_ACCELERATION, JOINT_JERK)
    stable = 0
    extended = False
    hard_stage_timeout = min(180.0, max(2*stage_timeout, stage_timeout+20.0))
    try:
        while True:
            # spin_once may return immediately for every pending callback. Drain
            # callbacks until the next tick instead of publishing at their rate.
            robot.spin_for(max(0.0, prior_time+CONTROL_PERIOD-time.monotonic()))
            now = time.monotonic()
            elapsed = now-prior_time
            if elapsed > 0.15:
                raise RuntimeError('Velocity feedback timing gap exceeded the watchdog timeout')
            if now > total_deadline:
                raise RuntimeError('Total feedback move time limit reached')
            robot.check_signals()
            joints = robot.measured()
            position, rotation, jacobian = model.fk_jacobian(joints)
            linear_error = goal_position-position
            angular_error = orientation_error(goal_rotation, rotation)
            position_error = float(np.linalg.norm(linear_error))
            rotation_error = float(np.linalg.norm(angular_error))
            within_tolerance = (position_error < POSITION_TOLERANCE and
                                rotation_error < ORIENTATION_TOLERANCE)
            if now-started > hard_stage_timeout:
                return 'stage time limit reached'
            if now-started > stage_timeout and not extended:
                print('Move is still progressing; allowing more time at the current robot speed.')
                extended = True
            if not within_tolerance:
                metric = position_error + 0.05*rotation_error
                if metric < best_error-0.00005:
                    best_error = metric
                    last_progress = now
                if now-last_progress > stall_timeout:
                    return 'pose error stopped decreasing'
                if now-started > 2.0 and metric > best_error+0.002:
                    return 'pose error increased'
            desired = (np.zeros(6) if within_tolerance else
                       feedback_velocity(jacobian, linear_error, angular_error, max_joint_speed,max_linear_velocity=max_linear_speed))
            # A late tick must not produce a large numerical integration jump.
            # Using less than the elapsed time also respects the physical-time
            # acceleration/jerk bounds conservatively during that delay.
            dt = min(elapsed, 0.05)
            velocity = profile.step(desired, dt)
            joint_and_workspace_guard(model, joints, velocity, position,speed_limit=max_joint_speed)
            command = Float64MultiArray()
            command.data = [float(value) for value in velocity]
            robot.publisher.publish(command)
            if within_tolerance and np.max(np.abs(velocity)) < 0.003:
                stable += 1
                if stable >= 5:
                    return None
            else:
                stable = 0
            prior_time = now
    finally:
        robot.zero()
        robot.spin_for(0.18)
        if 'position_error' in locals():
            print(f'Stage final sampled error: {position_error*1000:.2f} mm, '
                  f'{math.degrees(rotation_error):.2f} deg.')
            print_pose_diagnostics(model, joints)


def run(robot, args):
    model = robot.load_model()
    robot.spin_for(1)
    robot.readiness()
    joints = robot.measured()
    robot.spin_for(0.25)
    second = robot.measured()
    if any(abs(second[n]-joints[n]) > 0.001 for n in model.names):
        raise RuntimeError('Robot moved while measuring the start pose')
    position, rotation, _ = model.fk_jacobian(second)
    robot.check_initial_tf(position, rotation)
    if args.command == 'status':
        print('Ready. Measured tool xyz (m):', [round(float(x), 4) for x in position])
        print('Joint velocity controller: watchdog installed, inactive')
        print_pose_diagnostics(model, second)
        return
    target_position, target_rotation = target_from_input(position, rotation, args)
    print('Current xyz (m):', [round(float(x), 4) for x in position])
    print('Target  xyz (m):', [round(float(x), 4) for x in target_position])
    print(f'Translation limit for this command: {args.max_distance_mm:g} mm.')
    extent = stage_extent(position, rotation, target_position, target_rotation)
    combined_limit = stage_time_limit(extent)
    print(f'Velocity feedback at {1/CONTROL_PERIOD:.0f} Hz; max joint speed {JOINT_SPEED:.2f} rad/s; '
          f'combined stage allowed {combined_limit:.0f} s.')
    if args.command in ('move-xyz', 'preview-xyz') and np.count_nonzero(args.mm) > 1:
        print('If the combined move stalls, fallback is X, then Y, then Z.')
    if args.command == 'preview-xyz':
        _, _, jacobian = model.fk_jacobian(second)
        velocity = feedback_velocity(jacobian, target_position-position,
                                     orientation_error(target_rotation, rotation))
        joint_and_workspace_guard(model, second, velocity, position)
        print('Desired joint velocity before smoothing (rad/s):',
              [round(float(x), 4) for x in velocity])
        print_pose_diagnostics(model, second)
        print('PREVIEW ONLY. No controller switch or robot motion.')
        return
    if not sys.stdin.isatty():
        raise RuntimeError('Real robot motion requires an interactive terminal')
    try:
        answer = input('Check physical clearance and keep the pendant ready. Type MOVE: ').strip()
    except EOFError:
        answer = ''
    if answer != 'MOVE':
        print('Cancelled. No motion sent.')
        return
    robot.wait_for_fresh_streams(time.monotonic())
    robot.readiness()
    confirmed = robot.measured()
    if any(abs(confirmed[n]-second[n]) > 0.005 for n in model.names):
        raise RuntimeError('Robot moved while waiting for confirmation; restart this command')
    switch_attempted = False
    total_deadline = time.monotonic()+min(300.0, 5.0+4*combined_limit)
    try:
        switch_attempted = True
        robot.switch(VELOCITY, TRAJECTORY)
        robot.wait_for_fresh_streams(time.monotonic())
        robot.readiness(velocity_active=True)
        reason = drive_stage(robot, model, target_position, target_rotation,
                             total_deadline, combined_limit, stall_time_limit(extent))
        if reason is None and args.command == 'move-xyz':
            settled_joints = robot.measured()
            settled_position, settled_rotation, _ = model.fk_jacobian(settled_joints)
            if (np.linalg.norm(target_position-settled_position) > 0.0025 or
                np.linalg.norm(orientation_error(target_rotation, settled_rotation)) > 0.015):
                reason = 'settled pose moved outside tolerance'
        if reason is not None:
            if not needs_axis_fallback(args):
                raise RuntimeError('Target was not reached: '+reason)
            print('Combined move did not converge ('+reason+'). Trying X, Y, Z separately.')
            for index, axis_name in enumerate('XYZ'):
                robot.readiness(velocity_active=True)
                current_joints = robot.measured()
                current_position, current_rotation, _ = model.fk_jacobian(current_joints)
                intermediate = axis_target(current_position, target_position, index)
                axis_extent = stage_extent(current_position, current_rotation,
                                           intermediate, target_rotation)
                print(f'{axis_name} target xyz (m):', [round(float(x), 4) for x in intermediate])
                axis_reason = drive_stage(robot, model, intermediate, target_rotation,
                                          total_deadline, stage_time_limit(axis_extent),
                                          stall_time_limit(axis_extent))
                if axis_reason is not None:
                    raise RuntimeError(f'{axis_name} fallback stopped: {axis_reason}; '
                                       'final target has not been reached')
    finally:
        if switch_attempted:
            for _ in range(8):
                robot.zero()
                rclpy.spin_once(robot, timeout_sec=0.025)
            try:
                robot.restore_trajectory()
            except RuntimeError as error:
                raise RuntimeError('Could not restore trajectory controller; use pendant Stop. '+str(error)) from error
    robot.spin_for(0.2)
    final_joints = robot.measured()
    final_position, final_rotation, _ = model.fk_jacobian(final_joints)
    final_error = float(np.linalg.norm(target_position-final_position))
    final_orientation_error = float(np.linalg.norm(orientation_error(target_rotation, final_rotation)))
    if final_error > 0.0025 or final_orientation_error > 0.015:
        raise RuntimeError(f'Stopped, but final pose error is {final_error*1000:.2f} mm, '
                           f'{math.degrees(final_orientation_error):.2f} deg')
    print(f'Target reached. Measured final error: {final_error*1000:.2f} mm, '
          f'{math.degrees(final_orientation_error):.2f} deg.')


def main(argv=None):
    args = parser().parse_args(argv)
    lock = None
    initialized = False
    robot = None
    try:
        data = Path(args.data_dir)
        data.mkdir(parents=True, exist_ok=True)
        lock = (data/'velocity.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rclpy.init(args=[])
        initialized = True
        robot = Robot(args)
        robot.spin_for(2)
        run(robot, args)
        return 0
    except (RuntimeError, ValueError, OSError, BlockingIOError, KeyboardInterrupt) as error:
        print('STOPPED: '+str(error), file=sys.stderr)
        return 2
    finally:
        if robot is not None:
            robot.destroy_node()
        if initialized and rclpy.ok():
            rclpy.shutdown()
        if lock is not None:
            lock.close()
