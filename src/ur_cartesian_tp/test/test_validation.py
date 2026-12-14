import math
import pytest
from moveit_msgs.msg import RobotTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint
from ur_cartesian_tp.validation import (
    check_workspace, check_positions, validate_trajectory, stretch_trajectory,
    collision_samples, duration,
    fit_trajectory_dynamics,
)
from ur_cartesian_tp.storage import write, read, name_path


def trajectory():
    t = RobotTrajectory()
    t.joint_trajectory.joint_names = ['joint']
    for x, seconds in ((0.0, 0), (0.1, 1)):
        p = JointTrajectoryPoint()
        p.positions, p.velocities, p.accelerations = [x], [0.0], [0.0]
        p.time_from_start.sec = seconds
        t.joint_trajectory.points.append(p)
    return t


LIMITS = {'joint': (-1, 1, 1, 1)}


def test_reject_unbounded_targets():
    with pytest.raises(ValueError):
        check_workspace((2, 0, 0), [-1, -1, -1, 1, 1, 1])
    with pytest.raises(ValueError):
        check_positions(['joint'], [math.nan], LIMITS)
    with pytest.raises(ValueError):
        check_positions(['joint'], [2], LIMITS)


def test_timing_dilation_and_controller_interpolation():
    t = trajectory()
    validate_trajectory(t, ['joint'], LIMITS)
    samples = list(collision_samples(t))
    assert samples[0] == [0]
    assert samples[-1] == pytest.approx([0.1])
    assert samples[len(samples)//2] == pytest.approx([0.05])
    stretch_trajectory(t, 0.1, 0.1)
    assert duration(t.joint_trajectory.points[-1]) == 10
    validate_trajectory(t, ['joint'], LIMITS)


def test_untimed_and_invalid_trajectories_rejected():
    t = trajectory()
    t.joint_trajectory.points[-1].time_from_start.sec = 0
    with pytest.raises(ValueError):
        validate_trajectory(t, ['joint'], LIMITS)
    t = trajectory()
    t.joint_trajectory.points[-1].velocities = [2.0]
    with pytest.raises(ValueError):
        validate_trajectory(t, ['joint'], LIMITS)


def test_interpolation_detects_between_point_overshoot():
    t = trajectory()
    t.joint_trajectory.points[0].positions = [0.9]
    t.joint_trajectory.points[-1].positions = [0.9]
    t.joint_trajectory.points[0].velocities = [1.0]
    t.joint_trajectory.points[-1].velocities = [-1.0]
    assert max(p[0] for p in collision_samples(t)) > 1


def test_interpolated_dynamics_are_checked_between_waypoints():
    # Both waypoint velocities/accelerations are zero, but the quintic
    # interpolant reaches 0.1875 rad/s between them.
    with pytest.raises(ValueError, match='Interpolated'):
        validate_trajectory(trajectory(), ['joint'], {'joint': (-1, 1, 0.15, 1)})
    short = trajectory()
    short.joint_trajectory.points[-1].time_from_start.sec = 0
    short.joint_trajectory.points[-1].time_from_start.nanosec = 1000000
    short.joint_trajectory.points[-1].positions = [0.001]
    with pytest.raises(ValueError, match='Interpolated'):
        validate_trajectory(short, ['joint'], LIMITS)


def test_single_point_trajectory_is_not_executable():
    t = trajectory()
    t.joint_trajectory.points = t.joint_trajectory.points[1:]
    with pytest.raises(ValueError):
        validate_trajectory(t, ['joint'], LIMITS)


def test_planning_slowdown_preserves_positions_and_meets_interpolated_limits():
    t = trajectory()
    positions = [list(p.positions) for p in t.joint_trajectory.points]
    limits = {'joint': (-1, 1, 0.15, 0.4)}
    factor = fit_trajectory_dynamics(t, ['joint'], limits)
    assert factor > 1.25
    assert [list(p.positions) for p in t.joint_trajectory.points] == positions
    assert duration(t.joint_trajectory.points[-1]) == pytest.approx(factor)
    validate_trajectory(t, ['joint'], limits)


def test_storage_and_path_validation(tmp_path):
    p = name_path(tmp_path, 'home')
    write(p, {'translation_m': [1, 2, 3]})
    assert read(p)['translation_m'] == [1, 2, 3]
    with pytest.raises(ValueError):
        name_path(tmp_path, '../bad')
    with pytest.raises(ValueError):
        write(p, {'invalid': math.nan})
    assert read(p)['translation_m'] == [1, 2, 3]


def test_joint_endpoint_avoids_unnecessary_full_turns():
    from ur_cartesian_tp.validation import nearest_equivalent
    assert nearest_equivalent(4.8, -1.57, -6.1, 6.1) == pytest.approx(4.8-2*math.pi)
    assert nearest_equivalent(-0.3, 0.0, -3.0, 3.0) == pytest.approx(-0.3)
    assert nearest_equivalent(0.1, 2*math.pi, -math.inf, math.inf) == pytest.approx(2*math.pi+0.1)
    with pytest.raises(ValueError):
        nearest_equivalent(2, 0, -0.1, 0.1)
