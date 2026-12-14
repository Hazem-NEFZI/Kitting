"""Lying-bottle metric reconstruction and upright object rotation, no actuation."""
import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from ur_vision_tp.calibration import Calibration
from ur_vision_tp.lying_bottle import reconstruct_axis


def scene(yaw=0., distortion=False):
    cal = Calibration.from_dict(dict(width=640, height=480,
        frame_id='camera_color_optical_frame', distortion_model='plumb_bob',
        k=[600, 0, 320, 0, 600, 240, 0, 0, 1],
        d=[.12, -.06, .001, -.002, 0] if distortion else [0]*5))
    camera = np.eye(4)
    camera[:3, :3] = Rotation.from_euler('x', 165, degrees=True).as_matrix()
    camera[:3, 3] = [0., .1, .6]
    axis = np.array([np.cos(yaw), np.sin(yaw), 0.])
    centre = np.array([.02, -.02, .02])
    endpoints = np.array([centre+.064*axis, centre-.064*axis])
    optical = (endpoints-camera[:3, 3]) @ camera[:3, :3]
    uv, _ = cv2.projectPoints(optical, np.zeros(3), np.zeros(3), cal.k, cal.d)
    return cal, camera, endpoints, axis, uv.reshape(2, 2)


@pytest.mark.parametrize('yaw', [0., .7, 2.4, -1.5])
@pytest.mark.parametrize('distortion', [False, True])
def test_recovers_axis_and_rotation_to_upright(yaw, distortion):
    cal, camera, endpoints, axis, uv = scene(yaw, distortion)
    result = reconstruct_axis(uv, cal, camera, .006, 40.)
    assert np.allclose(result['cap_face_centre_base_m'], endpoints[0], atol=1e-7)
    assert np.allclose(result['bottom_to_cap_axis_base'], axis, atol=1e-7)
    rotvec = np.array(result['upright_object_rotation_axis_base'])*np.radians(result['upright_object_rotation_angle_deg'])
    assert np.allclose(Rotation.from_rotvec(rotvec).apply(axis), [0, 0, 1], atol=1e-7)
    assert result['robot_motion'] is False
    assert result['grasp_authorized'] is False


def test_rejects_wrong_length_and_unmeasured_diameter():
    cal, camera, _, _, uv = scene()
    with pytest.raises(ValueError, match='disagrees'):
        reconstruct_axis(uv, cal, camera, .006, 40., length_mm=90.)
    with pytest.raises(ValueError, match='diameter'):
        reconstruct_axis(uv, cal, camera, .006, float('nan'))


def test_rejects_outside_image_and_near_coincident_endpoints():
    cal, camera, _, _, uv = scene()
    with pytest.raises(ValueError, match='outside'):
        reconstruct_axis([[-1., 20.], uv[1]], cal, camera, .006, 40.)
    with pytest.raises(ValueError, match='25 pixels'):
        reconstruct_axis([uv[0], uv[0]+1], cal, camera, .006, 40.)


def test_rejects_camera_pointing_away_from_table():
    cal, _, _, _, uv = scene()
    camera = np.eye(4); camera[2, 3] = .6
    with pytest.raises(ValueError, match='depth'):
        reconstruct_axis(uv, cal, camera, .006, 40.)


def test_failed_capture_saves_image_and_reasons_without_authorizing_grasp(tmp_path):
    import json
    from ur_vision_tp.lying_bottle import save_failed_capture
    image=np.full((24,32,3),80,np.uint8)
    path=save_failed_capture(tmp_path/'failed',image,{'missing marker':3},[2])
    report=json.loads(path.read_text())
    assert report['last_decoded_ids']==[2]
    assert report['rejection_counts']=={'missing marker':3}
    assert report['grasp_authorized'] is False
    assert np.array_equal(cv2.imread(str(path.parent/report['image_file'])),image)


def test_failed_capture_without_image_does_not_invent_one(tmp_path):
    import json
    from ur_vision_tp.lying_bottle import save_failed_capture
    path=save_failed_capture(tmp_path/'failed',None,{},[])
    assert json.loads(path.read_text())['image_file'] is None
