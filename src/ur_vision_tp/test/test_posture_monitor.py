"""Appearance monitoring never authorizes a grasp or silently preserves old pose."""
import cv2
import numpy as np
import pytest
from ur_vision_tp.posture_monitor import appearance,PostureTracker


def bottle(lying):
    im=np.full((480,640,3),45,np.uint8)
    if lying:
        cv2.rectangle(im,(290,150),(330,255),(220,220,220),-1)
        cv2.rectangle(im,(297,255),(323,278),(240,240,240),-1)
    else:cv2.circle(im,(320,240),18,(240,240,240),-1)
    return im


def test_overhead_hypotheses_are_not_grasp_authorizations():
    assert appearance(bottle(True),1.)['candidate']=='lying'
    assert appearance(bottle(False),1.)['candidate']=='upright'
    assert appearance(bottle(True),.8)['candidate']=='unknown'
    assert appearance(np.full((480,640,3),45,np.uint8),1.)['candidate']=='unknown'


def test_ambiguous_objects_stay_unknown():
    im=bottle(True);cv2.circle(im,(420,240),18,(240,240,240),-1)
    assert appearance(im,1.)['candidate']=='unknown'


def observation(label='lying',x=200):
    return dict(candidate=label,bbox=[x,100,40,128] if label!='unknown' else None,reason='test evidence')


def test_switch_invalidates_immediately_and_reconfirms_with_distinct_frames():
    t=PostureTracker()
    for i in range(4):t.update(observation(),i+1,i*.15,[0]*6)
    assert t.snapshot(.46)['posture']=='lying'
    t.update(observation('upright'),5,.6,[0]*6)
    assert t.snapshot(.6)['posture']=='unknown' and t.generation==1
    for i in range(3):t.update(observation('upright'),6+i,.75+i*.15,[0]*6)
    result=t.snapshot(1.06)
    assert result['posture']=='upright' and not result['grasp_authorized']
    assert not result['automatic_dispatch_enabled']


def test_duplicates_stale_frames_and_camera_motion_cannot_preserve_confirmation():
    t=PostureTracker()
    for i in range(4):t.update(observation(),i+1,i*.15,[0]*6)
    for i in range(10):t.update(observation(),4,.5,[0]*6)
    assert t.count==4
    assert t.snapshot(2.)['posture']=='unknown'
    t.update(observation(),5,2.,[.1]*6)
    assert t.snapshot(2.)['posture']=='unknown'
    assert t.generation==1


def test_translation_restarts_confirmation():
    t=PostureTracker()
    for i in range(4):t.update(observation(),i+1,i*.15,[0]*6)
    t.update(observation(x=220),5,.6,[0]*6)
    assert t.snapshot(.6)['posture']=='unknown' and t.generation==1


def test_brief_unknown_timing_misses_do_not_flap_stable_posture():
    t=PostureTracker()
    for i in range(4):t.update(observation(),i+1,i*.15,[0]*6)
    t.update(observation('unknown'),5,.6,[0]*6)
    t.update(observation('unknown'),6,.75,[0]*6)
    assert t.snapshot(.76)['posture']=='lying' and t.generation==0
    t.update(observation(),7,.9,[0]*6)
    assert t.snapshot(.91)['posture']=='lying' and t.generation==0
    t.update(observation('upright'),8,1.05,[0]*6)
    assert t.snapshot(1.06)['posture']=='unknown' and t.generation==1


def test_small_bright_fixture_does_not_hide_known_lying_bottle():
    from ur_vision_tp.lying_detection import candidates as lying_candidates
    image=bottle(True);cv2.circle(image,(430,200),7,(255,255,255),-1)
    proposals=lying_candidates(image,1.)
    result=appearance(image,1.,expected_cap_diameter_px=36,lying_proposals=proposals)
    assert result['candidate']=='lying'
    # A second bottle-sized round object must still make the scene ambiguous.
    cv2.circle(image,(430,300),18,(255,255,255),-1)
    assert appearance(image,1.,36,proposals)['candidate']=='unknown'


def test_size_checked_oblique_cap_is_not_lost_to_round_only_gate():
    image=np.full((480,640,3),45,np.uint8)
    cv2.ellipse(image,(320,240),(20,14),0,0,360,(240,240,240),-1)
    assert appearance(image,1.,expected_cap_diameter_px=40,lying_proposals=[])['candidate']=='upright'


def test_actual_failed_upright_revalidation_frame_is_lying():
    from pathlib import Path
    import cv2
    from ur_vision_tp.lying_detection import candidates as lying_candidates
    from ur_vision_tp.posture_monitor import appearance
    image=cv2.imread(str(Path(__file__).parent/'fixtures/lying_bottle_revalidation_20261209.png'))
    proposals=lying_candidates(image,.999)
    assert len(proposals)==1
    assert appearance(image,.999,60,proposals)['candidate']=='lying'
