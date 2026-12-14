import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from sensor_msgs.msg import CameraInfo, Image

from ur_vision_tp.acquisition import RGBReader, validate_pair
from ur_vision_tp.calibration import Calibration
from ur_vision_tp import cli
from ur_vision_tp.markers import detect, marker_image, pose_candidates, square_points


def calibration():
    return Calibration.from_dict({'width': 640, 'height': 480,
        'frame_id': 'camera_color_optical_frame', 'distortion_model': 'plumb_bob',
        'k': [600, 0, 320, 0, 600, 240, 0, 0, 1], 'd': [0]*5})


def sensor_pair():
    c = calibration()
    image, info = Image(), CameraInfo()
    for msg in (image, info):
        msg.header.frame_id = c.frame_id
        msg.header.stamp.sec = 100
        msg.width, msg.height = c.width, c.height
    info.k, info.d, info.distortion_model = c.k.reshape(-1).tolist(), c.d.tolist(), c.distortion_model
    image.encoding, image.step = 'rgb8', c.width*3
    image.data = bytes(image.height*image.step)
    return image, info


def test_calibrated_rgb_pair_and_freshness():
    image, info = sensor_pair()
    assert validate_pair(image, info, 100_100_000_000).width == 640
    with pytest.raises(ValueError, match='stale'):
        validate_pair(image, info, 101_000_000_000)
    info.header.stamp.nanosec = 20_000_000
    with pytest.raises(ValueError, match='5 ms'):
        validate_pair(image, info, 100_100_000_000)


def test_pair_collector_handles_message_order_duplicates_and_changed_intrinsics():
    reader = SimpleNamespace(_images=OrderedDict(), _infos=OrderedDict(), samples=[],
                             last_pair=None, last_error='',
                             get_clock=lambda: SimpleNamespace(now=lambda:
                                 SimpleNamespace(nanoseconds=100_100_000_000)))
    reader._match = lambda: RGBReader._match(reader)
    image, info = sensor_pair()
    RGBReader._store(reader, reader._infos, info)
    assert reader.last_pair is None
    RGBReader._store(reader, reader._images, image)
    assert reader.samples == [100_000_000_000]
    RGBReader._store(reader, reader._images, image)
    assert len(reader.samples) == 1
    image.header.stamp.nanosec = info.header.stamp.nanosec = 20_000_000
    info.k[0] += 10
    RGBReader._store(reader, reader._infos, info)
    with pytest.raises(RuntimeError, match='changed'):
        RGBReader._store(reader, reader._images, image)


@pytest.mark.parametrize('defect', ['frame', 'resolution', 'payload', 'depth', 'uncalibrated', 'crop'])
def test_invalid_camera_pairs_are_rejected(defect):
    image, info = sensor_pair()
    if defect == 'frame':
        info.header.frame_id = 'different_frame'
    elif defect == 'resolution':
        info.width = 1280
    elif defect == 'payload':
        image.data = b''
    elif defect == 'depth':
        image.encoding = '16UC1'
    elif defect == 'uncalibrated':
        info.k = [0.0]*9
    elif defect == 'crop':
        info.roi.x_offset = 10
    with pytest.raises(ValueError):
        validate_pair(image, info, 100_100_000_000)


def test_pose_recovers_known_metric_target_with_distortion():
    c = calibration()
    distorted = c.to_dict()
    distorted['d'] = [0.08, -0.02, 0.001, -0.001, 0]
    c = Calibration.from_dict(distorted)
    rvec, tvec = np.array([2.9, 0.1, -0.15]), np.array([0.02, -0.01, 0.5])
    corners, _ = cv2.projectPoints(square_points(0.08), rvec, tvec, c.k, c.d)
    candidates = pose_candidates(corners, c, 0.08)
    assert len(candidates) == 2  # Do not hide planar pose ambiguity.
    assert candidates[0]['translation_m'] == pytest.approx(tvec, abs=1e-6)
    assert candidates[0]['reprojection_point_rms_px'] < 1e-6
    assert np.asarray(candidates[0]['T_camera_marker'])[:3, 3] == pytest.approx(tvec)


def synthetic_scene():
    c = calibration()
    marker = marker_image('DICT_4X4_50', 0, 300)
    # Crop the intentional white print margin and warp only the black square.
    marker = marker[30:-30, 30:-30]
    rvec, tvec = np.array([2.9, 0.1, -0.15]), np.array([0.02, -0.01, 0.5])
    corners, _ = cv2.projectPoints(square_points(0.08), rvec, tvec, c.k, c.d)
    warp = cv2.getPerspectiveTransform(np.float32([[0, 0], [299, 0], [299, 299], [0, 299]]),
                                       corners.astype(np.float32).reshape(4, 2))
    grey = cv2.warpPerspective(marker, warp, (c.width, c.height),
                               flags=cv2.INTER_NEAREST, borderValue=255)
    return cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR), c


def test_detection_from_rendered_image_and_no_marker_case():
    image, c = synthetic_scene()
    found = detect(image, c, side_m=0.08)
    assert [item['id'] for item in found] == [0]
    assert found[0]['pose_candidates'][0]['translation_m'][2] == pytest.approx(0.5, abs=0.01)
    assert detect(np.full_like(image, 255), c, side_m=0.08) == []
    without_size = detect(image, c)
    assert without_size[0]['pose_candidates'] == []
    assert without_size[0]['pose_status'] == 'size_not_supplied'


def test_real_rgb_marker_with_wooden_frame_shadow():
    # User-provided D435 RGB capture; no robot pose/physical size is assumed.
    image = cv2.imread(str(Path(__file__).parent/'data/frame_shadow_marker.png'))
    found = detect(image, calibration())
    assert [item['id'] for item in found] == [0]
    assert found[0]['detector_profile'] == 'frame_shadow'
    corners = np.array(found[0]['corners_px'], dtype=np.float32)
    assert 32000 < abs(cv2.contourArea(corners)) < 36000
    assert found[0]['pose_candidates'] == []


def test_snapshot_detection_integrity_and_annotation(tmp_path):
    image, c = synthetic_scene()
    cli.write_png(tmp_path/'image.png', image)
    cli.write_json(tmp_path/'metadata.json', {
        'schema': 1, 'image_file': 'image.png', 'calibration': c.to_dict(),
        'image_sha256': hashlib.sha256((tmp_path/'image.png').read_bytes()).hexdigest()})
    args = SimpleNamespace(capture=tmp_path, dictionary='DICT_4X4_50', marker_size_mm=80)
    result = cli.detect_capture(args)
    assert result['robot_motion'] is False
    assert result['depth_used'] is False
    assert len(result['markers']) == 1
    from pathlib import Path
    output = Path(result['detection_directory'])
    assert (output/'annotated.png').is_file()
    assert json.loads((output/'detections.json').read_text())['camera_frame'] == c.frame_id
    (tmp_path/'image.png').write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed'):
        cli.detect_capture(args)


def test_artifacts_cannot_silently_overwrite_previous_evidence(tmp_path):
    path = tmp_path/'marker.png'
    cli.write_png(path, marker_image('DICT_4X4_50', 0))
    with pytest.raises(FileExistsError):
        cli.write_png(path, marker_image('DICT_4X4_50', 1))


@pytest.mark.parametrize('side', [0, -0.01, float('nan'), float('inf')])
def test_invalid_marker_size(side):
    with pytest.raises(ValueError):
        square_points(side)
