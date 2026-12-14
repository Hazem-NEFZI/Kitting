"""Alignment geometry: bounded updates and frozen support/destination heights."""
import numpy as np
import pytest
from ur_vision_tp.pick_alignment import alignment_proposal


def setup_scene():
    scene = dict(cap_base_m=[.1, .2, .128], marker_base_m=[0., .3, .006])
    points = [('above_pick', np.array([.1, .2, .4])),
              ('pick', np.array([.1, .2, .3])),
              ('lift', np.array([.1, .2, .4])),
              ('place', np.array([0., .3, .3]))]
    return scene, points


def test_small_error_does_not_request_correction():
    scene, points = setup_scene()
    r = alignment_proposal(scene, scene, points, np.eye(3), np.zeros(3), np.array([.101, .2, .4]))
    assert r['aligned']
    assert r['error_m'] == pytest.approx(.001)


def test_update_moves_pick_xy_only_and_limits_correction():
    scene, points = setup_scene()
    observed = dict(scene, cap_base_m=[.108, .206, .129])
    r = alignment_proposal(scene, observed, points, np.eye(3), np.zeros(3), np.array([.1, .2, .4]))
    assert not r['aligned']
    assert np.linalg.norm(r['correction_grasp']-[.1, .2, .4]) == pytest.approx(.005)
    assert np.allclose(dict(r['points'])['pick'], [.108, .206, .3])
    assert np.array_equal(dict(r['points'])['place'], dict(points)['place'])
    assert np.array_equal(dict(points)['pick'], [.1, .2, .3])


@pytest.mark.parametrize('change,message', [
    (dict(cap_base_m=[.12, .2, .128]), '15 mm'),
    (dict(cap_base_m=[.1, .2, .133]), 'height'),
    (dict(marker_base_m=[.01, .3, .006]), 'destination')])
def test_changed_scene_cannot_authorize_descent(change, message):
    scene, points = setup_scene()
    with pytest.raises(RuntimeError, match=message):
        alignment_proposal(scene, dict(scene, **change), points, np.eye(3), np.zeros(3), np.array([.1, .2, .4]))


def test_alignment_refuses_wrong_hover_height():
    scene, points = setup_scene()
    with pytest.raises(RuntimeError, match='height'):
        alignment_proposal(scene, scene, points, np.eye(3), np.zeros(3), np.array([.1, .2, .35]))


def test_ik_worker_keeps_joint_callbacks_running_before_result_is_used():
    import threading
    from ur_vision_tp.pick_alignment import plan_while_stationary
    ready=threading.Event()
    class Robot:
        callbacks=0
        zeros=0
        fresh=False
        active=False
        def measured(self):return {'j':0.}
        def zero(self):self.zeros+=1
        def spin_for(self,seconds):
            self.callbacks+=1
            if self.callbacks>=3:ready.set()
        def check_signals(self):pass
        def wait_for_fresh_streams(self,since):self.fresh=True
        def readiness(self,velocity_active=False):self.active=velocity_active
    robot=Robot()
    def calculate():
        assert ready.wait(1), 'ROS callbacks were blocked by planning'
        return 'planned'
    assert plan_while_stationary(robot,calculate)=='planned'
    assert robot.callbacks>=3 and robot.zeros>=3
    assert robot.fresh and robot.active


def test_stationary_planning_still_rejects_joint_motion():
    import threading
    from ur_vision_tp.pick_alignment import plan_while_stationary
    release=threading.Event()
    class Robot:
        moved=False
        def measured(self):return {'j':.01 if self.moved else 0.}
        def zero(self):pass
        def spin_for(self,seconds):self.moved=True
        def wait_for_fresh_streams(self,since):pass
        def check_signals(self):pass
    try:
        with pytest.raises(RuntimeError,match='Robot moved'):
            plan_while_stationary(Robot(),lambda:release.wait(1))
    finally:
        release.set()


def test_planning_checks_heartbeat_only_after_fresh_io():
    import threading
    from ur_vision_tp.pick_alignment import plan_while_stationary
    ready=threading.Event()
    class Robot:
        fresh=False
        def measured(self):return {'j':0.}
        def zero(self):pass
        def spin_for(self,seconds):self.fresh=False
        def wait_for_fresh_streams(self,since):self.fresh=True;ready.set()
        def check_signals(self):assert self.fresh,'Cached heartbeat checked before draining fresh I/O'
        def readiness(self,velocity_active=False):self.check_signals()
    assert plan_while_stationary(Robot(),lambda:ready.wait(1)) is True


def test_planning_does_not_ignore_real_io_loss():
    import threading
    from ur_vision_tp.pick_alignment import plan_while_stationary
    release=threading.Event()
    class Robot:
        def measured(self):return {'j':0.}
        def zero(self):pass
        def spin_for(self,seconds):pass
        def wait_for_fresh_streams(self,since):raise RuntimeError('No fresh UR I/O')
    try:
        with pytest.raises(RuntimeError,match='No fresh UR I/O'):
            plan_while_stationary(Robot(),lambda:release.wait(1))
    finally:release.set()
