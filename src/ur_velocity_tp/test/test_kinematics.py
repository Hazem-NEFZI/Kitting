from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from ur_velocity_tp.model import description
from ur_velocity_tp.kinematics import Kinematics, feedback_velocity, orientation_error, rpy_matrix
from ur_velocity_tp.cli import target_from_input, joint_and_workspace_guard, axis_target, needs_axis_fallback
from ur_velocity_tp.motion_profile import stage_time_limit, stall_time_limit
from ur_velocity_tp import cli


@pytest.fixture(scope='module')
def model():
    calibration = Path.home()/'ros2_tp_ws/tp_data/ur3e_calibration.yaml'
    if not calibration.is_file():
        pytest.skip('Real UR3e calibration file unavailable')
    return Kinematics(description(str(calibration)))


def test_calibrated_fk_matches_reported_real_home(model):
    joints = dict(zip(model.names, [0.0, -np.pi/2, 0.0, -np.pi/2, 0.0, 0.0]))
    position, rotation, jacobian = model.fk_jacobian(joints)
    # The reported real calibrated home measurement was close to this pose.
    assert position == pytest.approx([0.00989, 0.22345, 0.69438], abs=0.003)
    assert rotation.T @ rotation == pytest.approx(np.eye(3), abs=1e-8)
    assert jacobian.shape == (6, 6)


def test_jacobian_matches_finite_differences(model):
    q = dict(zip(model.names, [0.1, -1.8, 0.6, -1.3, 0.2, 0.1]))
    position, rotation, jacobian = model.fk_jacobian(q)
    for i, name in enumerate(model.names):
        perturbed = dict(q)
        perturbed[name] += 1e-6
        new_position, new_rotation, _ = model.fk_jacobian(perturbed)
        assert (new_position-position)/1e-6 == pytest.approx(jacobian[:3, i], abs=1e-5)
        assert orientation_error(new_rotation, rotation)/1e-6 == pytest.approx(jacobian[3:, i], abs=1e-5)


def test_feedback_reduces_small_pose_error_without_exceeding_speed(model):
    q = dict(zip(model.names, [0.1, -1.8, 0.6, -1.3, 0.2, 0.1]))
    start, _, _ = model.fk_jacobian(q)
    target = start + [0.002, -0.001, 0.001]
    initial_error = np.linalg.norm(target-start)
    for _ in range(80):
        position, rotation, jacobian = model.fk_jacobian(q)
        velocity = feedback_velocity(jacobian, target-position, np.zeros(3))
        assert np.max(np.abs(velocity)) <= 0.08 + 1e-9
        q = {name: q[name] + velocity[i]*0.05 for i, name in enumerate(model.names)}
    assert np.linalg.norm(target-model.fk_jacobian(q)[0]) < initial_error/2


def test_targets_and_guards(model):
    q = dict(zip(model.names, [0.1, -1.8, 0.6, -1.3, 0.2, 0.1]))
    p, R, _ = model.fk_jacobian(q)
    args = SimpleNamespace(command='move-xyz', mm=[1, 2, -3])
    goal, orientation = target_from_input(p, R, args)
    assert goal == pytest.approx(p + [0.001, 0.002, -0.003])
    assert orientation == pytest.approx(R)
    larger_goal, _ = target_from_input(p, R, SimpleNamespace(command='move-xyz', mm=[0, 0, -80]))
    assert larger_goal == pytest.approx(p + [0, 0, -0.08])
    with pytest.raises(ValueError):
        target_from_input(p, R, SimpleNamespace(command='move-xyz', mm=[100, 100, 0],
                                               max_distance_mm=100))
    joint_and_workspace_guard(model, q, np.zeros(6), p)
    with pytest.raises(RuntimeError):
        joint_and_workspace_guard(model, q, np.array([0.2, 0, 0, 0, 0, 0]), p)


def test_orientation_error():
    assert orientation_error(rpy_matrix(0, 0, 0.1), np.eye(3)) == pytest.approx([0, 0, 0.1])
    assert orientation_error(np.eye(3), np.eye(3)) == pytest.approx([0, 0, 0])


def test_configurable_distance_keeps_workspace_and_orientation_constraints():
    position, rotation = np.array([0.0, 0.2, 0.5]), np.eye(3)
    args = cli.parser().parse_args(['preview-xyz', '120', '0', '0',
                                    '--max-distance-mm', '150'])
    target, target_rotation = target_from_input(position, rotation, args)
    assert target == pytest.approx([0.12, 0.2, 0.5])
    assert target_rotation == pytest.approx(rotation)
    with pytest.raises(ValueError, match='at most 150 mm'):
        args.mm = [120, 120, 0]
        target_from_input(position, rotation, args)
    with pytest.raises(ValueError, match='workspace'):
        args.mm = [120, 0, 0]
        target_from_input(np.array([0.59, 0.2, 0.5]), rotation, args)
    absolute = cli.parser().parse_args(['move-to', '0.12', '0.2', '0.5',
                                       '--max-distance-mm', '150'])
    assert target_from_input(position, rotation, absolute)[0] == pytest.approx(target)
    absolute.max_distance_mm = 100
    with pytest.raises(ValueError, match='within 100 mm'):
        target_from_input(position, rotation, absolute)


def test_default_one_metre_allowance_keeps_workspace_checks():
    args = cli.parser().parse_args(['preview-xyz', '1000', '0', '0'])
    assert args.max_distance_mm == 1000
    rotation = np.eye(3)
    # Pure input validation at synthetic endpoints, not a reachable-arm claim.
    target, _ = target_from_input(np.array([-0.5, 0.0, 0.4]), rotation, args)
    assert target == pytest.approx([0.5, 0.0, 0.4])
    args.mm = [1001, 0, 0]
    with pytest.raises(ValueError, match='at most 1000 mm'):
        target_from_input(np.array([-0.5, 0.0, 0.4]), rotation, args)
    args.mm = [1000, 0, 0]
    with pytest.raises(ValueError, match='workspace'):
        target_from_input(np.array([0.0, 0.0, 0.4]), rotation, args)


@pytest.mark.parametrize('maximum', [0, -1, np.nan, np.inf])
def test_invalid_translation_limits_are_rejected(maximum):
    args = SimpleNamespace(command='move-xyz', mm=[120, 0, 0], max_distance_mm=maximum)
    with pytest.raises(ValueError, match='finite positive'):
        target_from_input(np.array([0, 0.2, 0.5]), np.eye(3), args)


def test_feedback_is_continuous_at_the_former_damping_threshold():
    below = np.diag([0.05-1e-7, 1, 1, 1, 1, 1])
    above = np.diag([0.05+1e-7, 1, 1, 1, 1, 1])
    a = feedback_velocity(below, [0.002, 0, 0], [0, 0, 0])
    b = feedback_velocity(above, [0.002, 0, 0], [0, 0, 0])
    assert np.linalg.norm(a-b) < 1e-6


def test_axis_fallback_uses_original_target_after_partial_combined_motion():
    final = np.array([0.026, 0.207, 0.659])
    partial = np.array([0.019, 0.215, 0.656])
    assert axis_target(partial, final, 0) == pytest.approx([0.026, 0.215, 0.656])
    after_x = np.array([0.0257, 0.2148, 0.6561])
    assert axis_target(after_x, final, 1) == pytest.approx([0.026, 0.207, 0.6561])
    after_y = np.array([0.0258, 0.2074, 0.6562])
    assert axis_target(after_y, final, 2) == pytest.approx(final)


def test_single_axis_stall_does_not_retry_the_same_move():
    assert not needs_axis_fallback(SimpleNamespace(command='move-xyz', mm=[0, -5, 0]))
    assert needs_axis_fallback(SimpleNamespace(command='move-xyz', mm=[5, -5, 0]))
    assert not needs_axis_fallback(SimpleNamespace(command='move-to'))


def test_feedback_stage_converges_and_reports_a_stall(model, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(cli.time, 'monotonic', lambda: clock[0])

    class FakeRobot:
        def __init__(self, frozen=False, joint_angles=None, speed_scale=1.0):
            self.joints = dict(zip(model.names, joint_angles if joint_angles is not None
                                   else [0.1, -1.8, 0.6, -1.3, 0.2, 0.1]))
            self.velocity = np.zeros(6)
            self.frozen = frozen
            self.speed_scale = speed_scale
            self.publisher = SimpleNamespace(publish=lambda msg: setattr(
                self, 'velocity', np.asarray(msg.data)))

        def advance(self, seconds):
            clock[0] += seconds
            if not self.frozen:
                self.joints = {name: self.joints[name]+self.velocity[i]*seconds*self.speed_scale
                               for i, name in enumerate(model.names)}

        def spin_for(self, seconds):
            self.advance(seconds)

        def measured(self):
            return self.joints.copy()

        def check_signals(self):
            pass

        def readiness(self, velocity_active=False):
            assert velocity_active

        def zero(self):
            self.velocity = np.zeros(6)

    monkeypatch.setattr(cli.rclpy, 'spin_once',
                        lambda robot, timeout_sec: robot.advance(timeout_sec))
    robot = FakeRobot()
    start, rotation, _ = model.fk_jacobian(robot.measured())
    target = start + [0.003, -0.002, 0.001]
    reason = cli.drive_stage(robot, model, target, rotation, 120.0, 25.0, 5.0)
    actual_position, actual_rotation, _ = model.fk_jacobian(robot.measured())
    assert reason is None, (reason, np.linalg.norm(target-actual_position),
                            np.linalg.norm(orientation_error(rotation, actual_rotation)), clock[0])
    assert np.linalg.norm(target-model.fk_jacobian(robot.measured())[0]) < cli.POSITION_TOLERANCE

    clock[0] = 100.0
    long_move = FakeRobot()
    start, rotation, _ = model.fk_jacobian(long_move.measured())
    target = start + [0, 0, -0.08]
    distance = 0.08
    long_reason = cli.drive_stage(long_move, model, target, rotation, 200.0,
                                  stage_time_limit(distance), stall_time_limit(distance))
    actual_position, actual_rotation, _ = model.fk_jacobian(long_move.measured())
    assert long_reason is None, (long_reason, np.linalg.norm(target-actual_position),
                                 np.linalg.norm(orientation_error(rotation, actual_rotation)), clock[0])
    assert np.linalg.norm(target-model.fk_jacobian(long_move.measured())[0]) < cli.POSITION_TOLERANCE

    clock[0] = 100.0
    home_move = FakeRobot(joint_angles=[0, -np.pi/2, 0, -np.pi/2, 0, 0])
    start, rotation, _ = model.fk_jacobian(home_move.measured())
    target = start + [0, 0, -0.04]
    home_reason = cli.drive_stage(home_move, model, target, rotation, 200.0,
                                  stage_time_limit(0.04), stall_time_limit(0.04))
    assert home_reason is None, (home_reason,
                                 np.linalg.norm(target-model.fk_jacobian(home_move.measured())[0]))

    clock[0] = 100.0
    slower_move = FakeRobot(speed_scale=0.3)
    start, rotation, _ = model.fk_jacobian(slower_move.measured())
    target = start + [0, 0, -0.01]
    # Exercise the progress-based extension with a deliberately short nominal budget.
    nominal = 5.0
    slow_reason = cli.drive_stage(slower_move, model, target, rotation, 200.0,
                                  nominal, stall_time_limit(0.01))
    assert slow_reason is None, (slow_reason, clock[0],
                                 np.linalg.norm(target-model.fk_jacobian(slower_move.measured())[0]))
    assert clock[0]-100.0 > nominal

    clock[0] = 100.0
    frozen = FakeRobot(frozen=True)
    start, rotation, _ = model.fk_jacobian(frozen.measured())
    assert cli.drive_stage(frozen, model, start+[0.005, 0, 0], rotation,
                           120.0, 15.0, 4.0) == 'pose error stopped decreasing'
    assert np.all(frozen.velocity == 0)


@pytest.mark.parametrize('offset', [[0.005, 0, 0], [0, -0.005, 0],
                                  [0, 0, 0.005], [0.01, -0.01, 0.01]])
@pytest.mark.parametrize('transfer',[False,True])
def test_feedback_with_actuator_lag_has_no_back_and_forth(model, monkeypatch, offset,transfer):
    clock = [100.0]
    monkeypatch.setattr(cli.time, 'monotonic', lambda: clock[0])

    class LaggedRobot:
        def __init__(self):
            self.q = np.array([0.1, -1.8, 0.6, -1.3, 0.2, 0.1])
            self.velocity = np.zeros(6)
            self.command = np.zeros(6)
            self.positions = []
            self.publish_times = []
            self.publisher = SimpleNamespace(publish=self.publish)

        def publish(self, message):
            self.command = np.array(message.data)
            self.publish_times.append(clock[0])

        def spin_for(self, seconds):
            # Exact integration of a first-order velocity response, tau=100ms.
            decay = np.exp(-seconds/0.1)
            self.q += (self.command*seconds +
                       (self.velocity-self.command)*0.1*(1-decay))
            self.velocity = self.command+(self.velocity-self.command)*decay
            clock[0] += seconds
            self.positions.append(model.fk_jacobian(self.measured())[0])

        def measured(self):
            return dict(zip(model.names, self.q))

        def check_signals(self):
            pass

        def zero(self):
            self.command = np.zeros(6)

    robot = LaggedRobot()
    start, rotation, _ = model.fk_jacobian(robot.measured())
    target = start+offset
    options={'max_joint_speed':.095,'max_linear_speed':.0125} if transfer else {}
    reason = cli.drive_stage(robot, model, target, rotation, 160.0, 30.0, 10.0,**options)
    assert reason is None
    distance = np.linalg.norm(offset)
    progress = (np.array(robot.positions)-start) @ (np.array(offset)/distance)
    assert np.min(np.diff(progress)) > -0.00002  # No reversal larger than 20 micrometres/tick.
    assert max(progress) < distance+0.0002
    assert np.linalg.norm(target-robot.positions[-1]) < 0.0025
    assert np.min(np.diff(robot.publish_times)) >= cli.CONTROL_PERIOD-1e-9


def test_feedback_timing_gap_stops_instead_of_restarting(model, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(cli.time, 'monotonic', lambda: clock[0])
    stopped = []
    robot = SimpleNamespace(spin_for=lambda seconds: clock.__setitem__(0, clock[0]+0.16),
                            zero=lambda: stopped.append(True))
    with pytest.raises(RuntimeError, match='timing gap'):
        cli.drive_stage(robot, model, np.zeros(3), np.eye(3), 160.0, 25.0, 10.0)
    assert stopped == [True]


@pytest.mark.parametrize('options',[{'max_joint_speed':.11},{'max_linear_speed':.02}])
def test_stage_rejects_excessive_transfer_limits_before_actuation(options):
    with pytest.raises(ValueError,match='Stage'):
        cli.drive_stage(None,None,None,None,0,0,0,**options)
