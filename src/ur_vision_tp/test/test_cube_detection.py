import cv2
import numpy as np
from ur_vision_tp.cube_detection import candidates


def test_square_survives_small_bright_distractor_and_long_strip():
    im=np.full((480,640,3),65,np.uint8)
    cv2.rectangle(im,(280,210),(350,280),(245,245,245),-1)
    cv2.circle(im,(550,200),8,(255,255,255),-1)
    cv2.rectangle(im,(10,10),(180,22),(255,255,255),-1)
    found,_=candidates(im)
    assert len(found)==1
    assert np.linalg.norm(np.array(found[0]['centre_px'])-[315,245])<1


def test_blank_dark_scene_is_not_a_cube():
    assert candidates(np.zeros((480,640,3),np.uint8))[0]==[]
