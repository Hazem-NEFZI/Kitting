from pathlib import Path
import cv2
import numpy as np
import pytest
from ur_vision_tp.lying_detection import candidates

FIXTURE=Path(__file__).parent/'fixtures/lying_bottle_overhead_20261130.jpg'


def bottle(equal_ends=False):
    image=np.full((480,640,3),60,np.uint8)
    cv2.rectangle(image,(280,160),(320,270),(220,220,220),-1)
    cv2.rectangle(image,(287 if not equal_ends else 280,270),(313 if not equal_ends else 320,295),(245,245,245),-1)
    return image


def test_real_bottle_cap_direction_matches_manual_observation():
    rows=candidates(cv2.imread(str(FIXTURE)),1.)
    assert len(rows)==1
    assert np.linalg.norm(np.array(rows[0]['cap_face_px'])-[417.64,305.10])<3
    assert np.linalg.norm(np.array(rows[0]['bottom_face_px'])-[414.79,146.17])<3


@pytest.mark.parametrize('turn',[0,1,2,3])
def test_rotated_bottle_keeps_cap_end_order(turn):
    image=np.ascontiguousarray(np.rot90(bottle(),turn))
    rows=candidates(image,1.)
    assert len(rows)==1
    # Transform expected cap point with the same exact quarter turns.
    p=np.array([300.,295.]);height,width=480,640
    for _ in range(turn):p=np.array([p[1],width-1-p[0]]);height,width=width,height
    assert np.linalg.norm(np.array(rows[0]['cap_face_px'])-p)<3


def test_equal_ends_and_non_overhead_view_do_not_guess_cap():
    assert not candidates(bottle(True),1.)
    assert not candidates(bottle(),.8)


def test_clipped_bottle_is_rejected():
    image=np.roll(bottle(),-285,axis=0)
    assert not candidates(image,1.)


def test_multiple_bottles_remain_multiple_proposals():
    image=bottle();image=np.maximum(image,np.roll(image,120,axis=1))
    assert len(candidates(image,1.))==2


def test_cap_grip_proposal_is_inside_narrow_cap_toward_body():
    row=candidates(cv2.imread(str(FIXTURE)),1.)[0]
    cap=np.array(row['cap_face_px']);bottom=np.array(row['bottom_face_px'])
    grip=np.array(row['cap_grip_centre_px'])
    assert np.allclose(grip,cap+(bottom-cap)*(12.5/128))
    assert row['cap_to_shoulder_width_ratio']<=.85


def test_rotated_label_gap_and_dim_body_are_recovered_without_guessing_equal_ends():
    image=bottle();cv2.rectangle(image,(279,205),(321,214),(160,20,20),-1)
    transform=cv2.getRotationMatrix2D((300,225),45,1)
    rotated=cv2.warpAffine(image,transform,(640,480),borderValue=(60,60,60))
    rows=candidates(rotated,1.)
    assert len(rows)==1
    expected=transform@np.array([300.,295.,1.])
    assert np.linalg.norm(np.array(rows[0]['cap_face_px'])-expected)<4
    dim=bottle();dim[np.all(dim==220,axis=2)]=[120,120,120]
    result=candidates(dim,1.)
    assert len(result)==1 and result[0]['segmentation_profile'].endswith('v110')
    assert not candidates(bottle(True),1.)


def test_metric_body_width_rejects_smaller_same_shape_fixture():
    from ur_vision_tp.calibration import Calibration
    from ur_vision_tp.lying_detection import reconstruct
    cal=Calibration.from_dict(dict(width=640,height=480,frame_id='camera',distortion_model='plumb_bob',k=[600,0,320,0,600,240,0,0,1],d=[0]*5))
    camera=np.eye(4);camera[:3,:3]=np.diag([1.,-1.,-1.]);camera[2,3]=.5
    proposal=dict(cap_face_px=[320,240],bottom_face_px=[320,80],body_width_px=50.,cap_width_px=32.5)
    scene=reconstruct(proposal,cal,camera,[0,0,.006])
    assert scene['reconstructed_length_mm']==pytest.approx(128.)
    with pytest.raises(ValueError,match='body width'):
        reconstruct(dict(proposal,body_width_px=25.,cap_width_px=16.25),cal,camera,[0,0,.006])


def test_fully_visible_near_bottle_is_not_rejected_by_small_area_limit():
    frame=cv2.imread(str(FIXTURE.with_name('lying_bottle_near_camera_20261116.png')))
    rows=candidates(frame,1.)
    assert len(rows)==1
    assert rows[0]['cap_face_px'][1]>rows[0]['bottom_face_px'][1]
    assert rows[0]['body_width_px']>80
