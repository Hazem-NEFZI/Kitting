"""Saved real-image regression for a visible framed marker under uneven light."""
import json
from pathlib import Path
import cv2
import pytest
from ur_vision_tp.calibration import Calibration
from ur_vision_tp.markers import detect


def test_framed_marker_uneven_light_decodes_without_relaxing_dictionary():
    capture = Path(__file__).resolve().parents[3]/'tp_data/vision/captures/20261110T112046_capture_58161064'
    if not capture.exists():
        pytest.skip('Local real-image evidence not distributed with package')
    cal = Calibration.from_dict(json.loads((capture/'metadata.json').read_text())['calibration'])
    image = cv2.imread(str(capture/'image.png'))
    found = detect(image, cal, side_m=.079)
    assert [m['id'] for m in found] == [0]
    assert found[0]['detector_profile'] == 'frame_shadow_wide'
    assert found[0]['pose_candidates'][0]['reprojection_point_rms_px'] < 1.5


def test_saved_wider_view_marker_decodes_with_dictionary_validation():
    root = Path(__file__).resolve().parents[3]/'tp_data/vision/kitting'
    stem = root/'failed_scene_1794317142165274770'
    if not stem.with_suffix('.json').exists():
        pytest.skip('Local real-image evidence')
    d=json.loads(stem.with_suffix('.json').read_text())
    row=next(r for r in d['rejected_samples'] if 'camera_calibration' in r)
    cal=Calibration.from_dict(row['camera_calibration'])
    markers=detect(cv2.imread(str(stem.with_suffix('.png'))),cal,side_m=.079)
    assert [m['id'] for m in markers]==[0]
    assert markers[0]['detector_profile']=='uneven_light_large_window'
    assert markers[0]['pose_candidates'][0]['reprojection_point_rms_px']<1.5


def test_other_marker_id_does_not_stop_requested_destination_fallback(monkeypatch):
    import numpy as np
    from ur_vision_tp import markers
    calibration=Calibration.from_dict(dict(width=200,height=200,frame_id='camera',distortion_model='plumb_bob',k=[200,0,100,0,200,100,0,0,1],d=[0]*5))
    image=np.full((200,200,3),255,np.uint8);calls=[]
    one=np.array([[[10,10],[40,10],[40,40],[10,40]]],np.float32)
    zero=np.array([[[90,90],[150,90],[150,150],[90,150]]],np.float32)
    def detect_frame(*args,**kwargs):
        calls.append(True)
        if len(calls)<3:return [one],np.array([[1]],np.int32),[]
        return [one,zero],np.array([[1],[0]],np.int32),[]
    if hasattr(cv2.aruco,'ArucoDetector'):
        class Detector:
            def __init__(self,*args):pass
            def detectMarkers(self,*args):return detect_frame(*args)
        monkeypatch.setattr(cv2.aruco,'ArucoDetector',Detector)
    else:monkeypatch.setattr(cv2.aruco,'detectMarkers',detect_frame)
    found=markers.detect(image,calibration,target_ids={0})
    assert [row['id'] for row in found]==[1,0]
    assert len(calls)==3 and found[-1]['detector_profile']=='frame_shadow_wide'
    assert np.allclose(found[-1]['corners_px'],zero.reshape(4,2))


def test_two_marker_fixture_keeps_both_ids():
    import numpy as np
    root=Path(__file__).resolve().parents[3]
    path=Path(__file__).parent/'fixtures/two_markers_0_1.png'
    candidate=json.loads((root/'tp_data/vision/handeye/calibration_20261020T142658/candidate.json').read_text())
    found=detect(cv2.imread(str(path)),Calibration.from_dict(candidate['camera_calibration']),side_m=.079,target_ids={0})
    assert {row['id'] for row in found}>={0,1}
