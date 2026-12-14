"""Offline regressions for continuous bounds and discrete collision sampling."""
import math
import random
from types import SimpleNamespace

import pytest
from moveit_msgs.msg import RobotTrajectory, RobotState
from trajectory_msgs.msg import JointTrajectoryPoint

from ur_cartesian_tp import cli
from ur_cartesian_tp.validation import (
    polynomial_bounds, collision_samples, validate_trajectory,
    validate_position_bounds, stretch_trajectory, trajectory_segments,
)
from ur_cartesian_tp.performance import phase, operation


def polynomial_trajectory(c):
    def value(u):
        return sum(x*u**i for i, x in enumerate(c))
    def derivative(u, order):
        return float(sum(x*math.factorial(i)/math.factorial(i-order)*u**(i-order)
                         for i, x in enumerate(c) if i >= order))
    t = RobotTrajectory()
    t.joint_trajectory.joint_names = ['joint']
    for u in (0, 1):
        p = JointTrajectoryPoint()
        p.positions, p.velocities, p.accelerations = [value(u)], [derivative(u, 1)], [derivative(u, 2)]
        p.time_from_start.sec = u
        t.joint_trajectory.points.append(p)
    return t


def test_two_interval_counterexample_rejected_by_continuous_bounds():
    t = polynomial_trajectory([0, .005, -.025, .04, -.02, 0])
    samples = list(collision_samples(t))
    assert len(samples) == 3
    assert max(abs(p[0]) for p in samples) < 1e-12
    with pytest.raises(ValueError, match='Interpolated joint limit'):
        validate_trajectory(t, ['joint'], {'joint': (-1, .0001, 1, 1)})
    with pytest.raises(ValueError, match='path bounds'):
        validate_position_bounds(t, {'joint': (-1, .0001)})
    with pytest.raises(RuntimeError, match='path bounds'):
        cli.check_joint_path_bounds(t, {'joint': (-1, .0001)})


@pytest.mark.parametrize('c', [
    [0.], [1., 0., 0., 0., 1e-25], [0., 1., -2., 1.],
    [.0625, -.5, 1.5, -2., 1.], [0., 1e-16, -1e-16],
    [1e6, -1e6, 1e6, -1e6, 1e6, -1e6],
])
def test_conservative_enclosure_handles_degenerate_and_repeated_roots(c):
    lo, hi = polynomial_bounds(c)
    for j in range(1001):
        u = j/1000
        value = sum(v*u**i for i, v in enumerate(c))
        assert lo-1e-9 <= value <= hi+1e-9


def test_random_quintics_spacing_and_interval_excursions():
    rng = random.Random(738)
    for _ in range(30):
        t = polynomial_trajectory([rng.uniform(-.08, .08) for _ in range(6)])
        samples = list(collision_samples(t))
        n = len(samples)-1
        _, segments = next(trajectory_segments(t))
        coefficients, _, speed, _ = segments[0]
        assert speed/n <= .005
        for j in range(n):
            for k in range(11):
                u = (j+k/10)/n
                q = sum(v*u**i for i, v in enumerate(coefficients))
                assert abs(q-samples[j][0]) <= .005+1e-12


def test_continuous_dynamics_detects_peak_between_old_ten_ms_samples():
    # qdot = 1.1 - .2*(u-.335)^2. Old 10 ms samples miss its true peak.
    t = polynomial_trajectory([0., 1.1-.2*.335**2, .2*.335, -.2/3])
    with pytest.raises(ValueError, match='Interpolated velocity'):
        validate_trajectory(t, ['joint'], {'joint': (-10., 10., 1.099998, 1.)})


def test_uniform_dilation_does_not_inflate_samples_and_budget_is_finite():
    t = polynomial_trajectory([0., 0., 0., 1., -1.5, .6])
    before = list(collision_samples(t))
    stretch_trajectory(t, .01, .01)
    after = list(collision_samples(t))
    assert len(before) == len(after)
    for a, b in zip(before, after):
        assert a == pytest.approx(b, abs=1e-12)
    with pytest.raises(ValueError, match='sample budget'):
        list(collision_samples(t, max_samples=2))


def test_nonfinite_coefficients_and_missing_acceleration_fail_closed():
    for value in (math.inf, math.nan):
        with pytest.raises(ValueError, match='Nonfinite'):
            polynomial_bounds([0., value])
    t = polynomial_trajectory([0., .1])
    t.joint_trajectory.points[-1].accelerations = []
    with pytest.raises(ValueError, match='acceleration'):
        validate_trajectory(t, ['joint'], {'joint': (-1, 1, 1, 1)})


def test_shared_robot_pipeline_pins_extra_joints_and_never_dispatches():
    robot = object.__new__(cli.Robot)
    robot.args = SimpleNamespace(validation_samples=5000, group='arm')
    robot.names, robot.limits = ['joint'], {'joint': (-1, 1, 1, 1)}
    requests = []
    class Client:
        def wait_for_service(self, **kwargs): return True
        def call_async(self, request):
            requests.append(request)
            return SimpleNamespace(valid=True, cancel=lambda: None)
    robot.create_client = lambda *args: Client()
    robot.wait = lambda future, timeout: future
    state = RobotState()
    state.is_diff = True
    state.joint_state.name, state.joint_state.position = ['joint', 'finger'], [0., .012]
    count = robot.validate_path(polynomial_trajectory([0., .1]), state)
    assert count == len(requests) > 2
    assert all(dict(zip(r.robot_state.joint_state.name, r.robot_state.joint_state.position))['finger'] == .012
               for r in requests)
    assert list(state.joint_state.position) == [0., .012]
    assert next(t for t in robot.timings if t['name']=='collision_check')['samples'] == count


def test_phase_failure_and_integrity_independent_operation_report(tmp_path):
    robot = SimpleNamespace(args=SimpleNamespace(data_dir=str(tmp_path)))
    @operation('test')
    def failed(robot):
        with phase(robot, 'work'):
            raise RuntimeError('failure')
    with pytest.raises(RuntimeError, match='failure'):
        failed(robot)
    assert robot.timing_history[-1]['completed'] is False
    assert robot.timings[-1]['failed']
    assert (tmp_path/'test_timing.json').is_file()
    assert not (tmp_path/'plan.json').exists()
