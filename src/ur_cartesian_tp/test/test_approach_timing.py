import copy
import math
import pytest
from moveit_msgs.msg import RobotTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint
from ur_cartesian_tp.approach_timing import slow_approach
from ur_cartesian_tp.validation import duration,fit_trajectory_dynamics,validate_trajectory,collision_samples


def path():
    result=RobotTrajectory();result.joint_trajectory.joint_names=['joint']
    for i in range(21):
        t=i/10
        p=JointTrajectoryPoint();p.positions=[.1*t];p.velocities=[.1];p.accelerations=[0.]
        ns=round(t*1e9);p.time_from_start.sec,p.time_from_start.nanosec=divmod(ns,10**9)
        result.joint_trajectory.points.append(p)
    return result


def test_smooth_time_warp_preserves_positions_and_applies_chain_rule():
    result=path();original=copy.deepcopy(result)
    slow_approach(result,1.,4.)
    points=result.joint_trajectory.points
    assert [p.positions for p in points]==[p.positions for p in original.joint_trajectory.points]
    assert duration(points[-1])==pytest.approx(3.5)
    assert points[10].velocities==pytest.approx([.1])
    assert points[-1].velocities==pytest.approx([.025])
    assert points[15].velocities==pytest.approx([.1/2.5])
    assert points[15].accelerations==pytest.approx([-.1*4.5/2.5**3])
    assert list(points[10].accelerations)==list(points[-1].accelerations)==[0.]
    limits={'joint':(-1,1,.2,.3)}
    fit_trajectory_dynamics(result,['joint'],limits)
    validate_trajectory(result,['joint'],limits)
    assert len(list(collision_samples(result,limits=limits)))>20


def test_already_near_uses_slow_speed_for_whole_path():
    result=path();slow_approach(result,0.,4.)
    for i,p in enumerate(result.joint_trajectory.points):
        assert duration(p)==pytest.approx(i*.4)
        assert p.velocities==pytest.approx([.025])


@pytest.mark.parametrize('fault',['nan','missing_derivatives','duplicate_time','bad_ratio','late_start'])
def test_malformed_inputs_never_partially_mutate_trajectory(fault):
    result=path();start=1.;ratio=4.
    if fault=='nan':result.joint_trajectory.points[-1].velocities=[math.nan]
    elif fault=='missing_derivatives':result.joint_trajectory.points[-1].accelerations=[]
    elif fault=='duplicate_time':result.joint_trajectory.points[-1].time_from_start=result.joint_trajectory.points[-2].time_from_start
    elif fault=='bad_ratio':ratio=.5
    elif fault=='late_start':start=2.
    before=[duration(p) for p in result.joint_trajectory.points]
    with pytest.raises(ValueError):slow_approach(result,start,ratio)
    assert [duration(p) for p in result.joint_trajectory.points]==before
