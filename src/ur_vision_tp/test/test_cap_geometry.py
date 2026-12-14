"""Known-plane reconstruction at different image positions and viewing angles."""
import json
from pathlib import Path
import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from ur_vision_tp.calibration import Calibration
from ur_vision_tp.cap_geometry import reconstruct_cap


def calibration():
    return Calibration.from_dict(dict(width=640, height=480, frame_id='camera_color_optical_frame',
        distortion_model='plumb_bob', k=[600,0,320,0,600,240,0,0,1], d=[.08,-.02,.001,0,0]))


@pytest.mark.parametrize('xy,angle', [([0,0],0), ([.12,.06],0), ([-.12,-.06],0), ([.1,-.04],35)])
def test_off_centre_cap_recovers_position(xy, angle):
    cal = calibration(); t = np.eye(4)
    t[:3,:3] = Rotation.from_euler('y', angle, degrees=True).as_matrix()@np.diag([1.,-1.,-1.])
    t[:3,3] = [0,0,.5]; origin = t[:3,3]+.122*t[:3,2]
    centre = origin+t[:3,:2]@np.array(xy)
    theta = np.linspace(0, 2*np.pi, 120, endpoint=False)
    circle = centre+(.013*np.c_[np.cos(theta),np.sin(theta)])@t[:3,:2].T
    pixels,_ = cv2.projectPoints(circle,np.zeros(3),np.zeros(3),cal.k,cal.d)
    result = reconstruct_cap(dict(outline_px=pixels.reshape(-1,2)),cal,t)
    assert np.allclose(result['camera_centre_m'],centre,atol=1e-6)
    assert result['reconstructed_diameter_mm'] == pytest.approx(26,abs=.001)


def test_wrong_size_circle_rejected():
    cal = calibration(); t = np.eye(4); t[:3,:3] = np.diag([1.,-1.,-1.]);t[2,3]=.5
    theta=np.linspace(0,2*np.pi,80,endpoint=False)
    cloud=np.c_[.03*np.cos(theta),.03*np.sin(theta),np.full(80,.378)]
    uv,_=cv2.projectPoints(cloud,np.zeros(3),np.zeros(3),cal.k,cal.d)
    with pytest.raises(ValueError,match='26 mm circle'):
        reconstruct_cap(dict(outline_px=uv.reshape(-1,2)),cal,t)


def test_saved_off_centre_image_uses_plane_without_frontal_depth_gate():
    from ur_vision_tp.bottle_detection import candidates
    root=Path(__file__).resolve().parents[3]/'tp_data/vision/kitting'
    stem=root/'failed_scene_1794315852057249908'
    if not stem.with_suffix('.json').exists():pytest.skip('Local real-image evidence')
    d=json.loads(stem.with_suffix('.json').read_text())
    row=next(r for r in reversed(d['rejected_samples']) if 'T_base_marker' in r)
    cal=Calibration.from_dict(row['camera_calibration'])
    caps,_=candidates(cv2.imread(str(stem.with_suffix('.png'))),min_axis_ratio=.35)
    assert len(caps)==1
    result=reconstruct_cap(caps[0],cal,row['markers'][0]['pose_candidates'][0]['T_camera_marker'])
    assert 22<=result['reconstructed_diameter_mm']<=30
    assert result['radial_error_p90_mm']<=2


def test_viewer_overlay_handles_no_detections_without_robot_interfaces():
    from ur_vision_tp.camera_view import annotate
    image=np.zeros((480,640,3),dtype=np.uint8)
    output=annotate(image,calibration())
    assert output.shape==image.shape
    assert not np.array_equal(output,image)


def test_saved_cap_with_side_outline_outliers_retains_broad_circle_consensus():
    from ur_vision_tp.bottle_detection import candidates
    from ur_vision_tp.marker_plane import horizontal_marker
    root=Path(__file__).resolve().parents[3]/'tp_data/vision/kitting'
    stem=root/'failed_scene_1794822752556209434'
    if not stem.with_suffix('.json').exists():pytest.skip('Local real-image evidence')
    data=json.loads(stem.with_suffix('.json').read_text())
    row=next(r for r in data['rejected_samples'] if 'T_base_marker' in r)
    cal=Calibration.from_dict(row['camera_calibration'])
    a=np.array(row['T_base_tool0'])@np.array(data['T_tool0_camera'])
    plane=horizontal_marker(row['markers'][0]['corners_px'],cal,a,row['markers'][0]['pose_candidates'][0]['T_camera_marker'])
    caps,_=candidates(cv2.imread(str(stem.with_suffix('.png'))),min_axis_ratio=.35)
    result=reconstruct_cap(caps[0],cal,plane['T_camera_marker'])
    assert result['all_outline_radial_error_p90_mm']>2
    assert result['radial_error_p90_mm']<1
    assert result['ransac_inliers']>=np.ceil(result['outline_points']*2/3)
    assert result['maximum_inlier_angular_gap_deg']<=90
    assert 22<=result['reconstructed_diameter_mm']<=30


def test_partial_circle_arc_cannot_authorize_a_cap():
    cal=calibration();t=np.eye(4);t[:3,:3]=np.diag([1.,-1.,-1.]);t[2,3]=.5
    theta=np.linspace(0,np.pi,100)
    cloud=np.c_[.013*np.cos(theta),.013*np.sin(theta),np.full(100,.378)]
    pixels,_=cv2.projectPoints(cloud,np.zeros(3),np.zeros(3),cal.k,cal.d)
    with pytest.raises(ValueError):
        reconstruct_cap(dict(outline_px=pixels.reshape(-1,2)),cal,t)
