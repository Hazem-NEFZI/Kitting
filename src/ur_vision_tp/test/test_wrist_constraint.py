"""Calibrated-model checks only; no robot connections."""
from pathlib import Path
import numpy as np
import pytest
from ur_vision_tp.wrist_constraint import solve_contact, require_wrist, ANGLE
from ur_velocity_tp.model import description
from ur_velocity_tp.kinematics import Kinematics


def test_angle_guard_rejects_wrong_joint_before_actuation():
    require_wrist({'wrist_2_joint': ANGLE+.001})
    for value in [ANGLE+.02, float('nan'), np.pi/2]:
        with pytest.raises(RuntimeError, match='Wrist 2'):
            require_wrist({'wrist_2_joint': value})


def test_reachable_contact_preserves_grasp_point_with_exact_wrist():
    root = Path(__file__).resolve().parents[3]
    model = Kinematics(description(str(root/'tp_data/ur3e_calibration.yaml')))
    truth = dict(zip(model.names, [.9, -1.5, 1.3, -1.4, ANGLE, 1.6]))
    p, r, _ = model.fk_jacobian(truth); tcp = np.array([0, 0, .15272]); goal = p+r@tcp
    seed = dict(truth); seed['elbow_joint'] += .02; seed['wrist_2_joint'] += .01
    solved = solve_contact(model, seed, goal, r[:, 2], tcp)
    assert solved['joints']['wrist_2_joint'] == ANGLE
    assert np.linalg.norm(solved['tool_position']+solved['rotation']@tcp-goal) < .0005
    assert solved['tilt_error_deg'] < .2
    with pytest.raises(RuntimeError, match='No local'):
        solve_contact(model, truth, np.array([3., 0, 0]), r[:, 2], tcp)


@pytest.mark.parametrize('tilt_deg,position_error,accepted', [(.53, 0., True), (5.1, 0., False), (.53, .0006, False)])
def test_approach_tolerance_does_not_relax_tcp_limit(monkeypatch, tilt_deg, position_error, accepted):
    import ur_vision_tp.wrist_constraint as module
    from scipy.spatial.transform import Rotation
    class Model:
        names = ['a', 'b', 'c', 'd', 'wrist_2_joint', 'e']
        limits = {n: (-6., 6., 1.) for n in names}
        def fk_jacobian(self, q):
            return np.array([position_error, 0., .3]), Rotation.from_euler('x', tilt_deg, degrees=True).as_matrix(), np.eye(6)
    # Isolate FK acceptance from optimizer convergence to test independent gates.
    monkeypatch.setattr(module, 'least_squares', lambda residual, initial, **kwargs:
                        type('Result', (), dict(status=1, x=initial))())
    model = Model(); seed = dict.fromkeys(model.names, 0.); seed['wrist_2_joint'] = ANGLE
    args = (model, seed, np.array([0., 0., .3]), np.array([0., 0., 1.]), np.zeros(3))
    if accepted:
        result = solve_contact(*args)
        assert result['joints']['wrist_2_joint'] == ANGLE
        assert result['tilt_error_deg'] == pytest.approx(.53)
    else:
        with pytest.raises(RuntimeError, match='No local'):
            solve_contact(*args)


def test_route_seeks_downward_axis_but_preserves_taught_grasp_point(monkeypatch):
    import ur_vision_tp.wrist_constraint as module
    from scipy.spatial.transform import Rotation
    taught = Rotation.from_euler('y', 12, degrees=True).as_matrix()
    tcp = np.array([0., 0., .15272]); point = np.array([.1, .2, .3]); calls = []
    def solve(model, seed, grasp, axis, offset):
        calls.append((grasp.copy(), axis.copy()))
        return dict(joints=seed, tool_position=point)
    monkeypatch.setattr(module, 'solve_contact', solve)
    module.constrained_route(None, {}, [('pick', point)], taught, tcp)
    assert np.allclose(calls[0][0], point+taught@tcp)
    assert np.array_equal(calls[0][1], [0., 0., -1.])


def test_calibrated_downward_target_with_fixed_wrist():
    root = Path(__file__).resolve().parents[3]
    model = Kinematics(description(str(root/'tp_data/ur3e_calibration.yaml')))
    q = dict(zip(model.names, [.888066, -1.430976, 1.185078, -1.407893, -1.570865, 1.60963]))
    p, r, _ = model.fk_jacobian(q); tcp = np.array([0., 0., .15272])
    result = solve_contact(model, q, p+r@tcp, np.array([0., 0., -1.]), tcp)
    assert result['joints']['wrist_2_joint'] == ANGLE
    assert result['tcp_error_mm'] <= .5
    assert result['tilt_error_deg'] <= 5


def test_saved_straight_start_escapes_local_minimum_without_relaxing_bounds():
    import json
    from ur_vision_tp.kitting import targets
    from ur_vision_tp.wrist_constraint import constrained_route
    root=Path(__file__).resolve().parents[3]
    source=root/'tp_data/vision/kitting/planning_input_1794822570638185731.json'
    if not source.exists():pytest.skip('Local captured planning evidence')
    data=json.loads(source.read_text())
    model=Kinematics(description(str(root/'tp_data/ur3e_calibration.yaml')))
    points,rotation=targets(data['scene'],data['recipe'])
    route=constrained_route(model,data['seed_joints'],points,rotation,np.array([0,0,.15272]))
    assert route['above_pick']['solver_attempts']>1
    prior=data['seed_joints']
    for target in route.values():
        assert target['tcp_error_mm']<=.5
        assert target['tilt_error_deg']<=5
        assert target['joints']['wrist_2_joint']==ANGLE
        for name in model.names:
            assert model.limits[name][0]<=target['joints'][name]<=model.limits[name][1]
            if name!='wrist_2_joint':
                assert abs(target['joints'][name]-prior[name])<=np.pi/2+1e-8
        prior=target['joints']


def test_repeated_exact_waypoint_reuses_certified_solution(monkeypatch):
    from types import SimpleNamespace
    import ur_vision_tp.wrist_constraint as module
    calls=[];point=np.array([.1,.2,.3])
    def solve(model,seed,grasp,axis,tcp):
        calls.append(grasp.copy())
        return dict(joints={'joint':0.},tool_position=point.copy())
    monkeypatch.setattr(module,'solve_contact',solve)
    result=module.constrained_route(SimpleNamespace(names=['joint']),{'joint':0.},
        [('hover',point),('lift',point)],np.eye(3),np.zeros(3))
    assert len(calls)==1
    assert result['hover'] is not result['lift']


def test_waypoint_cache_does_not_skip_local_joint_bound_check(monkeypatch):
    from types import SimpleNamespace
    import ur_vision_tp.wrist_constraint as module
    calls=[];point=np.array([.1,.2,.3]);other=point+np.array([.01,0,0])
    def solve(model,seed,grasp,axis,tcp):
        calls.append(grasp.copy())
        return dict(joints={'joint':2. if len(calls)==2 else 0.},tool_position=grasp.copy())
    monkeypatch.setattr(module,'solve_contact',solve)
    module.constrained_route(SimpleNamespace(names=['joint']),{'joint':0.},
        [('hover',point),('other',other),('lift',point)],np.eye(3),np.zeros(3))
    assert len(calls)==3
