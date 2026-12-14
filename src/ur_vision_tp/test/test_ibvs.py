import cv2
import numpy as np
from ur_vision_tp.ibvs import velocity
from ur_vision_tp.calibration import Calibration


def test_image_jacobian_matches_camera_motion_with_mounting_offset():
    cal=Calibration.from_dict(dict(width=640,height=480,frame_id='camera_color_optical_frame',distortion_model='plumb_bob',k=[600,0,320,0,600,240,0,0,1],d=[0]*5))
    a=np.eye(4);x=np.eye(4);x[:3,3]=[.06,.03,.02]
    points=np.array([[-.04,-.04,.5],[.04,-.04,.5],[.04,.04,.5],[-.04,.04,.5]])
    world=points+x[:3,3]
    def project(a):
        cb=np.linalg.inv(a@x);p=(cb[:3,:3]@world.T).T+cb[:3,3]
        return p[:,:2]/p[:,2:]
    norm=project(a);uv=norm*600+[320,240]
    _,H,_=velocity(uv,uv+2,cal,.5,a,x,np.eye(6))
    for k in range(6):
        moved=a.copy();delta=np.zeros(6);delta[k]=1e-6
        moved[:3,3]+=delta[:3];moved[:3,:3]=cv2.Rodrigues(delta[3:])[0]
        numeric=((project(moved)-norm)/1e-6).ravel()
        assert np.allclose(H[:,k],numeric,atol=1e-5)
    speed,H,_=velocity(uv,uv+2,cal,.5,a,x,np.eye(6))
    error=((uv-(uv+2))/600).ravel()
    assert error@(H@speed)<0
    assert np.linalg.norm(speed)<=.020000001
    speed,_,_=velocity(uv,uv,cal,.5,a,x,np.eye(6))
    assert np.allclose(speed,0)


def test_two_pixel_deadband_suppresses_recorded_stationary_jitter():
    cal=Calibration.from_dict(dict(width=640,height=480,frame_id='camera_color_optical_frame',distortion_model='plumb_bob',k=[600,0,320,0,600,240,0,0,1],d=[0]*5))
    corners=np.array([[260.,180.],[380.,180.],[380.,300.],[260.,300.]])
    for error in (1.25,1.45,1.78,2.):
        target=corners+np.array([error,0.])
        q,_,rms=velocity(corners,target,cal,.5,np.eye(4),np.eye(4),np.eye(6))
        assert rms<=2. and np.allclose(q,0)
    q,H,_=velocity(corners,corners+[3.,0.],cal,.5,np.eye(4),np.eye(4),np.eye(6))
    assert np.linalg.norm(q)>0
