import numpy as np
import pytest
from ur_vision_tp.calibration import Calibration
from ur_vision_tp.bottle_localization import approximate_cap_centre


def test_known_frontal_circle_recovers_depth_and_frame_conversion():
    cal=Calibration.from_dict(dict(width=640,height=480,frame_id='camera_color_optical_frame',distortion_model='plumb_bob',k=[600,0,320,0,600,240,0,0,1],d=[0]*5))
    theta=np.linspace(0,2*np.pi,80,endpoint=False)
    z=.3;point=np.array([.01,-.02,z]);radius=.013
    xy=point[:2]+radius*np.stack([np.cos(theta),np.sin(theta)],axis=1)
    pixels=xy/z*600+[320,240]
    a=np.eye(4);a[:3,3]=[.2,.1,.4];x=np.eye(4);x[:3,3]=[.06,.03,.02]
    result=approximate_cap_centre(dict(outline_px=pixels),cal,.026,a,x)
    assert np.allclose(result['camera_centre_m'],point,atol=1e-6)
    assert np.allclose(result['base_centre_m'],point+a[:3,3]+x[:3,3],atol=1e-6)
    with pytest.raises(ValueError):approximate_cap_centre(dict(outline_px=pixels),cal,float('nan'),a,x)


def test_oblique_outline_does_not_produce_a_position():
    cal=Calibration.from_dict(dict(width=640,height=480,frame_id='camera_color_optical_frame',distortion_model='plumb_bob',k=[600,0,320,0,600,240,0,0,1],d=[0]*5))
    theta=np.linspace(0,2*np.pi,80,endpoint=False)
    pixels=np.stack([320+30*np.cos(theta),240+15*np.sin(theta)],axis=1)
    with pytest.raises(ValueError,match='oblique'):
        approximate_cap_centre(dict(outline_px=pixels),cal,.026,np.eye(4),np.eye(4))
