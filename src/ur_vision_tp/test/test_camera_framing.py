"""Projection/route checks without hardware or GUI."""
import numpy as np
from ur_vision_tp.camera_framing import hover_coverage,framed_route


def candidate():
    return dict(T_tool0_camera=np.eye(4).tolist(),camera_calibration=dict(width=640,height=480,
        frame_id='camera_color_optical_frame',distortion_model='plumb_bob',
        k=[600,0,320,0,600,240,0,0,1],d=[0]*5))


def test_projected_target_edge_rejected_and_raised_hover_fits():
    solution=dict(rotation=np.diag([1.,-1.,-1.]),tool_position=np.array([0,0,.3]))
    scene=dict(cap_base_m=[0,.09,.128],marker_base_m=[0,0,.006])
    assert not hover_coverage(solution,scene,candidate())['fits']
    solution['tool_position'][2]=.5
    assert hover_coverage(solution,scene,candidate())['fits']


def test_raise_hover_without_changing_pick_or_place(monkeypatch):
    import ur_vision_tp.camera_framing as module
    def solve(model,seed,points,rotation,tcp):
        return {n:dict(tool_position=p,rotation=rotation) for n,p in points}
    monkeypatch.setattr(module,'constrained_route',solve)
    points=[('above_pick',np.array([0.,0.,.3])),('pick',np.array([0.,0.,.2])),
            ('lift',np.array([0.,0.,.3])),('above_place',np.array([0.,0.,.3])),
            ('place',np.array([0.,0.,.2])),('retreat',np.array([0.,0.,.3]))]
    scene=dict(cap_base_m=[0.,.09,.128],marker_base_m=[0.,0.,.006])
    route,_,coverage=framed_route(None,{},points,np.diag([1.,-1.,-1.]),np.zeros(3),scene,candidate())
    assert 0<coverage['extra_hover_mm']<=120
    assert coverage['fits']
    assert np.array_equal(dict(route)['pick'],dict(points)['pick'])
    assert np.array_equal(dict(route)['place'],dict(points)['place'])
    assert dict(points)['above_pick'][2]==.3


def test_fixed_plane_mode_requires_cap_coverage_but_reports_marker_out_of_view():
    solution=dict(rotation=np.diag([1.,-1.,-1.]),tool_position=np.array([0.,0.,.4]))
    scene=dict(cap_base_m=[0.,0.,.128],marker_base_m=[.5,0.,.006])
    assert not hover_coverage(solution,scene,candidate())['fits']
    coverage=hover_coverage(solution,scene,candidate(),require_marker=False)
    assert coverage['fits']
    assert coverage['targets']['cap']['fully_visible']
    assert not coverage['targets']['marker']['fully_visible']
    assert not coverage['marker_required']
    scene['cap_base_m']=[.5,0.,.128]
    assert not hover_coverage(solution,scene,candidate(),require_marker=False)['fits']
