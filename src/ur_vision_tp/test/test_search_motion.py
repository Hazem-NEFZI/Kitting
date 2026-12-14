"""Hardware-free search controller checks using calibrated FK and simulated feedback."""
import json
from pathlib import Path
import numpy as np
import pytest
from ur_vision_tp.search_motion import SupervisedSearch,move_joints,segment_guard


@pytest.fixture(scope='module')
def geometry():
    from ur_velocity_tp.model import description
    from ur_velocity_tp.kinematics import Kinematics
    root=Path(__file__).resolve().parents[3]
    model=Kinematics(description(str(root/'tp_data/ur3e_calibration.yaml')))
    candidate=json.loads((root/'tp_data/vision/handeye/calibration_20261020T142658/candidate.json').read_text())
    centre=dict(zip(model.names,np.radians([90,-90,90,-90,-90,360])))
    return model,centre,np.array(candidate['T_tool0_camera']),np.array([0.,0.,.15272])


class FakeRobot:
    def __init__(self,model,centre):
        self.model=model;self.q=dict(centre);self.t=100.;self.commands=[];self.velocity=np.zeros(6)
        self.publisher=self;self.restored=False;self.switches=[];self.fail=False
    def publish(self,message):
        self.velocity=np.array(message.data);self.commands.append(self.velocity.copy())
    def zero(self):
        self.velocity=np.zeros(6);self.commands.append(self.velocity.copy())
    def measured(self):return dict(self.q)
    def spin_for(self,seconds):
        self.t+=seconds
        for i,n in enumerate(self.model.names):self.q[n]+=self.velocity[i]*seconds
    def check_signals(self):
        if self.fail:raise RuntimeError('injected stale state')
    def call(self,*args):
        return type('Result',(),dict(values=[type('Value',(),dict(string_array_value=self.model.names))()]))()
    def switch(self,*args):self.switches.append(args)
    def wait_for_fresh_streams(self,*args):pass
    def readiness(self,**kwargs):pass
    def restore_trajectory(self):self.restored=True


def test_photo_centre_and_small_sweep_preserve_unwrapped_wrist_and_fixed_joints(geometry):
    model,centre,mount,tcp=geometry;robot=FakeRobot(model,centre)
    motion=SupervisedSearch(robot,centre,mount,tcp)
    assert len(motion.targets)==27
    assert min(q['wrist_3_joint'] for q in motion.targets)==pytest.approx(np.radians(355))
    assert max(q['wrist_3_joint'] for q in motion.targets)==pytest.approx(np.radians(365))
    assert not robot.commands and not robot.switches


def test_wrong_start_pose_is_not_automatically_recovered(geometry):
    model,centre,mount,tcp=geometry;robot=FakeRobot(model,centre)
    robot.q['wrist_3_joint']=0.
    with pytest.raises(RuntimeError,match='no angle wrapping'):
        SupervisedSearch(robot,centre,mount,tcp)
    assert not robot.commands and not robot.switches


def test_joint_move_is_smooth_and_commands_only_search_joints(geometry):
    model,centre,mount,tcp=geometry;robot=FakeRobot(model,centre);goal=dict(centre)
    goal['wrist_2_joint']+=np.radians(1.)
    move_joints(robot,goal,centre,centre,mount,tcp,clock=lambda:robot.t)
    assert abs(robot.q['wrist_2_joint']-goal['wrist_2_joint'])<np.radians(.16)
    velocities=np.array(robot.commands)
    assert np.max(abs(velocities))<=.03+1e-9
    for i,n in enumerate(model.names):
        if n not in ('shoulder_pan_joint','wrist_2_joint','wrist_3_joint'):
            assert np.all(velocities[:,i]==0)
    assert np.all(robot.commands[-1]==0)


def test_motion_fault_sends_zero_and_restoration_remains_available(geometry):
    model,centre,mount,tcp=geometry;robot=FakeRobot(model,centre);goal=dict(centre)
    goal['wrist_2_joint']+=.01;robot.fail=True
    with pytest.raises(RuntimeError,match='stale'):
        move_joints(robot,goal,centre,centre,mount,tcp,clock=lambda:robot.t)
    assert np.all(robot.commands[-1]==0)


def test_inactive_move_forbidden_and_close_restores_controller(geometry):
    model,centre,mount,tcp=geometry;robot=FakeRobot(model,centre)
    motion=SupervisedSearch(robot,centre,mount,tcp)
    with pytest.raises(RuntimeError,match='not active'):motion.move(0)
    motion.start();assert motion.active
    motion.close();assert robot.restored and not motion.active
    assert np.all(robot.commands[-1]==0)


def test_forbidden_joint_and_large_search_range_rejected(geometry):
    model,centre,mount,tcp=geometry;goal=dict(centre)
    goal['shoulder_lift_joint']+=.01
    with pytest.raises(RuntimeError,match='cannot command'):
        segment_guard(model,centre,goal,centre,mount,tcp)
    with pytest.raises(ValueError,match='<=5'):
        SupervisedSearch(FakeRobot(model,centre),centre,mount,tcp,10.)


def test_stalled_joint_feedback_times_out_and_zeros(geometry):
    model,centre,mount,tcp=geometry;robot=FakeRobot(model,centre);goal=dict(centre)
    goal['wrist_2_joint']+=np.radians(1.)
    def frozen(seconds):robot.t+=seconds
    robot.spin_for=frozen
    with pytest.raises(RuntimeError,match='stalled'):
        move_joints(robot,goal,centre,centre,mount,tcp,clock=lambda:robot.t)
    assert robot.t<120 and np.all(robot.commands[-1]==0)
