import json
from pathlib import Path
import cv2
import numpy as np
import pytest
from ur_vision_tp.calibration import Calibration
from ur_vision_tp.cap_selection import appearance_candidates,select_cap


def geometry():
    cal=Calibration.from_dict(dict(width=640,height=480,frame_id='camera_color_optical_frame',
        distortion_model='plumb_bob',k=[600,0,320,0,600,240,0,0,1],d=[0]*5))
    plane=np.eye(4);plane[:3,:3]=np.diag([1.,-1.,-1.]);plane[2,3]=.5
    return cal,plane


def test_duplicate_profiles_are_one_cap_but_two_physical_caps_rejected():
    cal,plane=geometry();image=np.full((480,640,3),50,np.uint8)
    cv2.circle(image,(320,240),21,(255,255,255),-1)
    found=appearance_candidates(image)
    assert len(found)==2
    cap,_=select_cap(found,cal,plane)
    assert cap['segmentation_profile']=='standard'
    cv2.circle(image,(420,240),21,(255,255,255),-1)
    with pytest.raises(ValueError,match='Multiple metric-valid'):
        select_cap(appearance_candidates(image),cal,plane)


def test_wrong_size_white_patch_is_filtered_before_uniqueness():
    cal,plane=geometry();image=np.full((480,640,3),50,np.uint8)
    cv2.circle(image,(320,240),21,(255,255,255),-1)
    cv2.circle(image,(420,240),12,(255,255,255),-1)
    cap,result=select_cap(appearance_candidates(image),cal,plane)
    assert np.linalg.norm(np.array(cap['centre_px'])-[320,240])<1
    assert 22<=result['reconstructed_diameter_mm']<=30


def test_replay_bright_cap_separates_shoulder_without_relaxing_metric_gate():
    from ur_vision_tp.markers import detect
    from ur_vision_tp.marker_plane import horizontal_marker
    stem=Path(__file__).resolve().parents[3]/'tp_data/vision/kitting/failed_scene_1794828472850275483'
    if not stem.with_suffix('.json').exists():pytest.skip('Local real camera evidence')
    d=json.loads(stem.with_suffix('.json').read_text())
    row=next(r for r in d['rejected_samples'] if 'T_base_tool0' in r)
    cal=Calibration.from_dict(row['camera_calibration'])
    image=cv2.imread(str(stem.with_suffix('.png')))
    base=np.array(row['T_base_tool0'])@np.array(d['T_tool0_camera'])
    marker=next(m for m in detect(image,cal,'DICT_4X4_50',.079) if m['id']==0)
    fitted=horizontal_marker(marker['corners_px'],cal,base,marker['pose_candidates'][0]['T_camera_marker'])
    found=appearance_candidates(image)
    with pytest.raises(ValueError,match='No cap contour'):
        select_cap([c for c in found if c['segmentation_profile']=='standard'],cal,fitted['T_camera_marker'])
    cap,result=select_cap(found,cal,fitted['T_camera_marker'])
    assert cap['segmentation_profile']=='bright_top'
    assert 26<result['reconstructed_diameter_mm']<27
    assert result['ransac_inliers']>=np.ceil(result['outline_points']*2/3)
    assert result['maximum_inlier_angular_gap_deg']<=90


def test_distant_small_cap_keeps_metric_size_gate():
    cal,plane=geometry()
    plane[2,3]=.9  # 26 mm cap projects to about 20 pixels across.
    image=np.full((480,640,3),50,np.uint8)
    cv2.circle(image,(320,240),10,(255,255,255),-1)
    _,result=select_cap(appearance_candidates(image),cal,plane)
    assert 22<=result['reconstructed_diameter_mm']<=30
    image[:]=50
    cv2.circle(image,(320,240),6,(255,255,255),-1)
    assert appearance_candidates(image)  # Proposal, not a grasp authorization.
    with pytest.raises(ValueError,match='No cap contour'):
        select_cap(appearance_candidates(image),cal,plane)


def test_automatic_upright_uses_same_cap_as_posture_not_nearby_bright_fixtures():
    from ur_vision_tp.cap_selection import match_posture_cap
    identified=dict(bbox_xywh=[100,100,30,30],label='bottle')
    fixture=dict(bbox_xywh=[200,100,30,30],label='fixture')
    bright_mask=dict(bbox_xywh=[105,105,20,20],label='same cap')
    observation=dict(candidate='upright',bbox=[100,100,30,30])
    assert match_posture_cap([fixture,identified,bright_mask],observation)==[identified,bright_mask]
    assert match_posture_cap([fixture],observation)==[]
    assert match_posture_cap([identified],dict(candidate='unknown'))==[]
