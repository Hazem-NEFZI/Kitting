"""Offline route and no-release-on-failure checks. No hardware connections."""
import numpy as np
import pytest
from ur_vision_tp.kitting import targets, execute_route


def recipe():
    return dict(T_base_tool_orientation=np.eye(4).tolist(), pick_offset_m=[0, 0, .13],
                place_offset_m=[0, 0, .25], clearance_m=.06)


def test_route_keeps_transit_above_both_contacts_and_retreats():
    scene = dict(cap_base_m=[.1, .2, .13], marker_base_m=[0, .25, .006])
    points, _ = targets(scene, recipe()); p = dict(points)
    assert [n for n, _ in points] == ['above_pick', 'pick', 'lift', 'above_place', 'place', 'retreat']
    assert np.allclose(p['pick'], [.1, .2, .26])
    assert np.allclose(p['place'], [0, .25, .256])
    assert p['lift'][2] == p['above_place'][2] == pytest.approx(.32)
    assert np.allclose(p['retreat'], p['above_place'])


@pytest.mark.parametrize('bad', [float('nan'), -.01, .5])
def test_invalid_clearance_refused(bad):
    r = recipe(); r['clearance_m'] = bad
    with pytest.raises(ValueError):
        targets(dict(cap_base_m=[0, 0, .1], marker_base_m=[0, 0, 0]), r)


def test_far_transfer_refused():
    with pytest.raises(ValueError, match='300 mm'):
        targets(dict(cap_base_m=[-.2, 0, .1], marker_base_m=[.2, 0, 0]), recipe())


def test_failure_after_grip_preserves_grip_and_restores_controller(monkeypatch):
    import ur_velocity_tp.cli as velocity
    import ur_vision_tp.kitting as module
    # Advance the gripper dwell without sleeping or ROS nodes.
    ticks = iter(range(1000)); monkeypatch.setattr(module.time, 'monotonic', lambda: next(ticks))
    class Robot:
        model = type('Model', (), dict(names=['j'], fk_jacobian=lambda self, q: (np.array([0., 0., .3]), np.eye(3), np.eye(6))))()
        io = []; restored = False
        def check_signals(self): pass
        def call(self, kind, name, req):
            if name.endswith('get_parameters'):
                return type('Response', (), dict(values=[type('Value', (), dict(string_array_value=['j']))()]))()
            self.io.append(req.state)
            return type('Response', (), dict(success=True))()
        def spin_for(self, duration): pass
        def measured(self): return {'j': 0.}
        def switch(self, *args): pass
        def wait_for_fresh_streams(self, *args): pass
        def readiness(self, **kwargs): pass
        def zero(self): pass
        def restore_trajectory(self): self.restored = True
    calls = []
    def stage(*args):
        calls.append(1)
        return 'injected loss' if len(calls) == 3 else None
    monkeypatch.setattr(velocity, 'drive_stage', stage)
    monkeypatch.setattr('rclpy.spin_once', lambda *args, **kwargs: None)
    robot = Robot()
    # Initial clearance and pick succeed; lift fails after close.
    points = [('pick', np.array([0., 0., .3])), ('lift', np.array([0., 0., .36])), ('place', np.array([0., 0., .3]))]
    with pytest.raises(RuntimeError, match='injected loss'):
        execute_route(robot, points, np.eye(3), [])
    assert robot.io == [0., 1.]  # No release following the failed lift.
    assert robot.restored


def test_rejected_spread_preserves_evidence_without_target(tmp_path):
    import json
    from ur_vision_tp.kitting import check_scene_spread
    rows = [dict(cap_base_m=[0, 0, .1], marker_base_m=[0, 0, 0]),
            dict(cap_base_m=[0, 0, .108], marker_base_m=[0, 0, 0])]
    with pytest.raises(RuntimeError, match='cap_peak_to_peak_mm'):
        check_scene_spread(rows, {}, tmp_path)
    report = json.loads(next(tmp_path.glob('rejected_scan_*.json')).read_text())
    assert report['usable_for_teaching'] is False
    assert report['robot_motion'] is False
    assert report['cap_peak_to_peak_mm'][2] == pytest.approx(8)
    assert report['samples'] == rows


def test_stable_spread_keeps_all_observations(tmp_path):
    from ur_vision_tp.kitting import check_scene_spread
    rows = [dict(cap_base_m=[0, 0, .1], marker_base_m=[0, 0, 0]),
            dict(cap_base_m=[0, 0, .102], marker_base_m=[0, 0, .001])]
    cap, marker, spread = check_scene_spread(rows, {}, tmp_path)
    assert len(cap) == len(marker) == 2
    assert spread['cap_peak_to_peak_mm'][2] == pytest.approx(2)
    assert not list(tmp_path.iterdir())


def test_marker_plane_cap_ray_recovers_known_height_with_distortion():
    import cv2
    from ur_vision_tp.kitting import cap_from_marker_plane
    from ur_vision_tp.calibration import Calibration
    cal = Calibration.from_dict(dict(width=640, height=480, frame_id='camera_color_optical_frame',
        distortion_model='plumb_bob', k=[600, 0, 320, 0, 600, 240, 0, 0, 1], d=[.1, -.03, 0, 0, 0]))
    plane = np.eye(4); plane[:3, :3] = np.diag([1., -1., -1.]); plane[:3, 3] = [0, 0, .45]
    point = np.array([.04, -.02, .328])
    pixels, _ = cv2.projectPoints(point.reshape(1, 3), np.zeros(3), np.zeros(3), cal.k, cal.d)
    recovered = cap_from_marker_plane(dict(centre_px=pixels.reshape(2)), cal, plane)
    assert np.allclose(recovered, point, atol=1e-7)
    assert (plane[:3, :3].T @ (recovered-plane[:3, 3]))[2] == pytest.approx(.122)


def test_marker_plane_cap_ray_rejects_behind_camera_and_parallel_ray():
    from ur_vision_tp.kitting import cap_from_marker_plane
    from ur_vision_tp.calibration import Calibration
    cal = Calibration.from_dict(dict(width=640, height=480, frame_id='camera_color_optical_frame',
        distortion_model='plumb_bob', k=[600, 0, 320, 0, 600, 240, 0, 0, 1], d=[0]*5))
    plane = np.eye(4); plane[2, 3] = -1
    with pytest.raises(ValueError, match='depth'):
        cap_from_marker_plane(dict(centre_px=[320, 240]), cal, plane)
    plane[:3, :3] = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    with pytest.raises(ValueError, match='oblique'):
        cap_from_marker_plane(dict(centre_px=[320, 240]), cal, plane)


@pytest.mark.parametrize('approach_only', [False, True])
def test_visual_failure_or_approach_only_prevents_descent_and_grip(monkeypatch, approach_only):
    import ur_velocity_tp.cli as velocity
    import ur_vision_tp.kitting as module
    ticks = iter(range(1000)); monkeypatch.setattr(module.time, 'monotonic', lambda: next(ticks))
    class Robot:
        model = type('Model', (), dict(names=['j'], fk_jacobian=lambda self, q: (np.array([0., 0., .3]), np.eye(3), np.eye(6))))()
        io = []; restored = False
        def check_signals(self): pass
        def call(self, kind, name, req):
            if name.endswith('get_parameters'):
                return type('Response', (), dict(values=[type('Value', (), dict(string_array_value=['j']))()]))()
            self.io.append(req.state)
            return type('Response', (), dict(success=True))()
        def spin_for(self, duration): pass
        def measured(self): return {'j': 0.}
        def switch(self, *args): pass
        def wait_for_fresh_streams(self, *args): pass
        def readiness(self, **kwargs): pass
        def zero(self): pass
        def restore_trajectory(self): self.restored = True
    calls = []
    def stage(*args): calls.append(args[2].copy()); return None
    def lost_camera(*args): raise RuntimeError('injected marker loss')
    monkeypatch.setattr(velocity, 'drive_stage', stage)
    monkeypatch.setattr('rclpy.spin_once', lambda *args, **kwargs: None)
    robot = Robot()
    points = [('above_pick', np.array([0., 0., .3])), ('pick', np.array([0., 0., .2]))]
    if approach_only:
        execute_route(robot, points, np.eye(3), [], align_callback=lost_camera, approach_only=True)
    else:
        with pytest.raises(RuntimeError, match='marker loss'):
            execute_route(robot, points, np.eye(3), [], align_callback=lost_camera)
    assert len(calls) == 2  # Initial clearance + hover; no descent.
    assert robot.io == [0.]  # Initial empty-gripper open only, never grip.
    assert robot.restored


def test_faster_speed_is_reserved_for_above_place_transfer():
    from ur_vision_tp.kitting import stage_speed_options
    assert stage_speed_options('above_place')==dict(max_joint_speed=.095,max_linear_speed=.0125)
    for name in ['above_pick','pick','lift','place','retreat','visual_alignment_correction','initial_vertical_clearance']:
        assert stage_speed_options(name)=={}


def test_transfer_requires_actual_controller_to_support_speed_before_io():
    from types import SimpleNamespace
    from ur_vision_tp.kitting import execute_route
    class Robot:
        model=SimpleNamespace(names=['j'])
        def call(self,kind,name,request):
            if request.names==['joints']:
                return SimpleNamespace(values=[SimpleNamespace(string_array_value=['j'])])
            assert request.names==['max_velocity']
            return SimpleNamespace(values=[SimpleNamespace(double_value=.08)])
    with pytest.raises(RuntimeError,match='Watchdog max_velocity'):
        execute_route(Robot(),[('above_place',np.array([0.,0.,.3]))],np.eye(3),[])
