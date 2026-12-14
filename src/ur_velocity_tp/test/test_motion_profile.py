import numpy as np
import pytest

from ur_velocity_tp.motion_profile import JointVelocityProfile, stage_time_limit, stall_time_limit


def test_longer_distances_receive_more_time():
    assert stage_time_limit(0.005) == 25.0
    assert stage_time_limit(0.05) > stage_time_limit(0.005)
    assert stage_time_limit(0.10) > stage_time_limit(0.05)
    assert stage_time_limit(0.20) == 150.0
    assert stall_time_limit(0.10) > stall_time_limit(0.005)


def test_velocity_ramp_bounds_speed_acceleration_and_jerk():
    profile = JointVelocityProfile(6, max_speed=0.08, max_acceleration=0.15, max_jerk=0.75)
    velocities = []
    accelerations = []
    for desired in ([0.08]*60 + [-0.08]*100 + [0.0]*100):
        velocity = profile.step([desired]*6, 0.035)
        velocities.append(float(velocity[0]))
        accelerations.append(float(profile.acceleration[0]))
    assert np.max(np.abs(velocities)) <= 0.08 + 1e-9
    assert np.max(np.abs(accelerations)) <= 0.15 + 1e-9
    assert np.max(np.abs(np.diff(accelerations))) <= 0.75*0.035 + 1e-9
    assert velocities[0] < 0.001
    assert abs(velocities[-1]) < 0.001


def test_velocity_profile_rejects_invalid_commands():
    profile = JointVelocityProfile(6, 0.08, 0.15, 0.75)
    with pytest.raises(ValueError):
        profile.step([0.2]*6, 0.035)
    with pytest.raises(ValueError):
        profile.step([0.0]*5, 0.035)
    with pytest.raises(ValueError):
        profile.step([0.0]*6, 0)


@pytest.mark.parametrize('speed', [0.003, 0.01, 0.04, 0.08])
@pytest.mark.parametrize('direction', [-1, 1])
def test_constant_velocity_request_does_not_overshoot_or_ring(speed, direction):
    profile = JointVelocityProfile(1, 0.08, 0.15, 0.75)
    values = np.array([direction*profile.step([direction*speed], 0.02)[0]
                       for _ in range(500)])
    assert np.all(np.diff(values) >= -1e-10)
    assert values.max() <= speed+1e-10
    assert values[-1] == pytest.approx(speed, abs=1e-6)


def test_ramp_stops_without_reversing_joint_direction():
    profile = JointVelocityProfile(1, 0.08, 0.15, 0.75)
    for _ in range(300):
        profile.step([0.01], 0.02)
    stopping = [profile.step([0.0], 0.02)[0] for _ in range(300)]
    assert min(stopping) >= -1e-10
    assert np.all(np.diff(stopping) <= 1e-10)
    assert stopping[-1] < 1e-6
