import cv2
import numpy as np
from ur_vision_tp.bottle_detection import candidates


def test_round_cap_rejects_small_bolt_and_square():
    im=np.full((480,640,3),70,np.uint8)
    cv2.circle(im,(330,240),27,(250,250,250),-1)
    cv2.circle(im,(590,100),6,(250,250,250),-1)
    cv2.rectangle(im,(60,60),(110,110),(250,250,250),-1)
    found,_=candidates(im)
    assert len(found)==1
    assert np.linalg.norm(np.array(found[0]['centre_px'])-[330,240])<1


def test_no_cap_in_dark_scene():
    assert candidates(np.zeros((480,640,3),np.uint8))[0]==[]
