"""Known-horizontal plane fit, including replay of unstable real marker poses."""
from pathlib import Path
import json
import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from ur_vision_tp.marker_plane import horizontal_marker
from ur_vision_tp.markers import square_points
from ur_vision_tp.calibration import Calibration


def cal():
    return Calibration.from_dict(dict(width=640,height=480,frame_id='camera_color_optical_frame',
        distortion_model='plumb_bob',k=[600,0,320,0,600,240,0,0,1],d=[0]*5))


def test_known_horizontal_marker_recovered_from_perturbed_initial_tilt():
    camera=np.eye(4);camera[:3,:3]=np.diag([1.,-1.,-1.]);camera[:3,3]=[0,0,.5]
    board=np.eye(4);board[:3,:3]=Rotation.from_euler('z',.3).as_matrix();board[:3,3]=[.05,.02,.006]
    t=np.linalg.inv(camera)@board
    uv,_=cv2.projectPoints(square_points(.079),cv2.Rodrigues(t[:3,:3])[0],t[:3,3],cal().k,cal().d)
    initial=t.copy();initial[:3,:3]=initial[:3,:3]@Rotation.from_euler('x',3,degrees=True).as_matrix()
    result=horizontal_marker(uv.reshape(4,2),cal(),camera,initial)
    assert np.allclose(result['T_base_marker'],board,atol=1e-6)
    assert np.array_equal(result['T_base_marker'][:3,2],[0,0,1])


def test_saved_pose_replay_keeps_reprojection_gate_and_reduces_plane_height_range():
    from ur_velocity_tp.model import description
    from ur_velocity_tp.kinematics import Kinematics
    root=Path(__file__).resolve().parents[3]
    source=root/'tp_data/vision/kitting/rejected_scan_1794317713224216051.json'
    if not source.exists():pytest.skip('Local real-image evidence')
    candidate=json.loads((root/'tp_data/vision/handeye/calibration_20261020T142658/candidate.json').read_text())
    camera_cal=Calibration.from_dict(candidate['camera_calibration'])
    model=Kinematics(description(str(root/'tp_data/ur3e_calibration.yaml')))
    mount=np.array(candidate['T_tool0_camera']);heights=[];rejected=0
    for row in json.loads(source.read_text())['samples']:
        p,r,_=model.fk_jacobian(row['joints']);a=np.eye(4);a[:3,:3]=r;a[:3,3]=p
        try:
            out=horizontal_marker(row['marker_corners_px'],camera_cal,a@mount,row['marker_pose_candidates'][0]['T_camera_marker'])
        except ValueError:
            rejected+=1;continue
        assert out['reprojection_rms_px']<=1.5
        heights.append(out['T_base_marker'][2,3])
    assert len(heights)>=20
    assert rejected>0
    assert np.ptp(heights)<.006


def test_cached_plane_is_fixed_in_base_while_camera_moves():
    from ur_vision_tp.marker_plane import cached_horizontal_plane
    reference=dict(horizontal_plane_preview=True,marker_base_m=[.1,.2,.006])
    camera=np.eye(4);camera[:3,:3]=Rotation.from_euler('zy',[.4,.2]).as_matrix();camera[:3,3]=[.2,-.1,.5]
    b,t=cached_horizontal_plane(reference,camera)
    assert np.allclose(camera@t,b)
    assert np.allclose(b[:3,3],reference['marker_base_m'])
    assert np.array_equal(b[:3,2],[0,0,1])
    with pytest.raises(ValueError):
        cached_horizontal_plane(dict(reference,horizontal_plane_preview=False),camera)


def test_flat_constraint_resolves_similar_pnp_branches(monkeypatch):
    from ur_vision_tp import marker_plane
    marker=dict(corners_px=[],pose_candidates=[dict(T_camera_marker='a'),dict(T_camera_marker='b')])
    def fit(corners,cal,camera,seed,**kwargs):
        transform=np.eye(4);transform[0,3]=.1 if seed=='a' else .1001
        return dict(T_base_marker=transform,reprojection_rms_px=.3)
    monkeypatch.setattr(marker_plane,'horizontal_marker',fit)
    result=marker_plane.resolve_horizontal_marker(marker,None,None)
    assert result['T_base_marker'][0,3]==.1


def test_flat_constraint_keeps_genuine_position_ambiguity_rejected(monkeypatch):
    from ur_vision_tp import marker_plane
    marker=dict(corners_px=[],pose_candidates=[dict(T_camera_marker='a'),dict(T_camera_marker='b')])
    def fit(corners,cal,camera,seed,**kwargs):
        transform=np.eye(4);transform[0,3]=.1 if seed=='a' else .12
        return dict(T_base_marker=transform,reprojection_rms_px=.3)
    monkeypatch.setattr(marker_plane,'horizontal_marker',fit)
    import pytest
    with pytest.raises(ValueError,match='remains ambiguous'):
        marker_plane.resolve_horizontal_marker(marker,None,None)


def test_invalid_flat_branches_cannot_authorize_marker(monkeypatch):
    from ur_vision_tp import marker_plane
    def fail(*args,**kwargs):raise ValueError('bad reprojection')
    monkeypatch.setattr(marker_plane,'horizontal_marker',fail)
    import pytest
    with pytest.raises(ValueError,match='No valid horizontal'):
        marker_plane.resolve_horizontal_marker(dict(corners_px=[],pose_candidates=[dict(T_camera_marker=None)]),None,None)


def test_front_facing_real_pnp_alternatives_recover_same_flat_marker():
    from ur_vision_tp.marker_plane import resolve_horizontal_marker
    from ur_vision_tp.markers import pose_candidates
    camera=np.eye(4);camera[:3,:3]=np.diag([1.,-1.,-1.]);camera[:3,3]=[0,0,.5]
    camera[:3,:3]=Rotation.from_euler('x',.5,degrees=True).as_matrix()@camera[:3,:3]
    board=np.eye(4);board[:3,3]=[.01,.005,.006]
    transform=np.linalg.inv(camera)@board
    uv,_=cv2.projectPoints(square_points(.079),cv2.Rodrigues(transform[:3,:3])[0],transform[:3,3],cal().k,cal().d)
    corners=uv.reshape(4,2)
    alternatives=pose_candidates(corners,cal(),.079)
    assert len(alternatives)==2
    assert alternatives[1]['reprojection_point_rms_px']-alternatives[0]['reprojection_point_rms_px']<.5
    result=resolve_horizontal_marker(dict(corners_px=corners,pose_candidates=alternatives),cal(),camera)
    assert np.allclose(result['T_base_marker'],board,atol=1e-6)


def test_diagnostic_fit_opt_in_does_not_change_default_gate():
    from ur_vision_tp.marker_plane import resolve_horizontal_marker
    d=json.loads((Path(__file__).parent/'fixtures/lying_marker_fit_20261130.json').read_text())
    c=Calibration.from_dict(d['calibration']);a=np.array(d['T_base_camera']);m=d['markers'][0]
    with pytest.raises(ValueError,match='1.5 px'):
        resolve_horizontal_marker(m,c,a)
    result=resolve_horizontal_marker(m,c,a,max_error_px=2.5)
    assert 1.5<result['reprojection_rms_px']<=2.5
    with pytest.raises(ValueError,match='1.5 px'):
        resolve_horizontal_marker(m,c,a)


@pytest.mark.parametrize('limit',[float('nan'),1.,3.])
def test_marker_fit_limit_cannot_be_unbounded(limit):
    with pytest.raises(ValueError,match='limit'):
        horizontal_marker(None,None,None,None,max_error_px=limit)
