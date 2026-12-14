import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from ur_vision_tp.calibration import Calibration
from ur_vision_tp.markers import square_points, pose_candidates
from ur_vision_tp.handeye import solve, inverse, unpack


def fixture_observations():
    rng=np.random.default_rng(7)
    k=np.array([[600.,0,320],[0,600.,240],[0,0,1]])
    cal=Calibration.from_dict(dict(width=640,height=480,frame_id='camera_color_optical_frame',
                                  distortion_model='plumb_bob',k=k.flatten().tolist(),d=[0.]*5))
    x=unpack(np.array([.1,-.15,-1.5,-.063,.035,.028]))
    y=unpack(np.array([.3,.1,.2,.3,.15,.1]))
    obs=[]
    for i in range(12):
        b=unpack(np.r_[rng.uniform(-.5,.5,3),rng.uniform(-.06,.06,2),rng.uniform(.3,.5)])
        a=y@inverse(b)@inverse(x)
        uv,_=cv2.projectPoints(square_points(.079),Rotation.from_matrix(b[:3,:3]).as_rotvec(),b[:3,3],k,np.zeros(5))
        uv=uv.reshape(4,2)+rng.normal(0,.05,(4,2))
        obs.append(dict(name=str(i),A=a.tolist(),corners=uv.tolist(),k=k.tolist(),d=[0.]*5,
                        candidates=pose_candidates(uv,cal,.079)))
    return obs,x


def test_recovers_frame_direction_and_scale_without_using_held_out_pose():
    obs,x=fixture_observations()
    result=solve(obs,.079,trials=2)
    fitted=np.array(result['T_tool0_camera'])
    assert np.linalg.norm(fitted[:3,3]-x[:3,3]) < .001
    assert np.linalg.norm(Rotation.from_matrix(fitted[:3,:3].T@x[:3,:3]).as_rotvec()) < .005
    assert max(r['point_rms_px'] for r in result['leave_one_pose_out']) < .5
    assert result['approved_for_robot_motion'] is False


def test_pose_outlier_is_not_silently_certified():
    obs,_=fixture_observations()
    obs[-1]['corners']=(np.array(obs[-1]['corners'])+25).tolist()
    result=solve(obs,.079,trials=4)
    assert not result['training'][-1]['used_in_final_fit']
    assert not result['offline_pixel_screen_passed']
    assert result['leave_one_pose_out'][-1]['point_rms_px'] > 10


def test_insufficient_poses_rejected():
    with pytest.raises(ValueError,match='eight'):
        solve([],.079)


def test_duplicate_robot_poses_rejected():
    obs,_=fixture_observations()
    for o in obs:o['A']=obs[0]['A']
    with pytest.raises(ValueError,match='two different axes'):
        solve(obs,.079)
