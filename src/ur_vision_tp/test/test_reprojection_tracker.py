import cv2
import numpy as np
from ur_vision_tp.reprojection_tracker import ReprojectionTracker
from ur_vision_tp.markers import square_points,pose_candidates
from ur_vision_tp.calibration import Calibration


def test_common_frame_corner_fit_tracks_moving_camera_and_rejects_outlier():
    cal=Calibration.from_dict(dict(width=640,height=480,frame_id='camera_color_optical_frame',distortion_model='plumb_bob',k=[600,0,320,0,600,240,0,0,1],d=[0]*5))
    board=np.eye(4);board[:3,:3]=cv2.Rodrigues(np.array([.3,.1,0.]))[0];board[2,3]=.5
    tracker=ReprojectionTracker();x=np.eye(4)
    for i in range(16):
        a=np.eye(4);a[0,3]=i*.0005
        cb=np.linalg.inv(a)@board
        corners=cv2.projectPoints(square_points(.079),cv2.Rodrigues(cb[:3,:3])[0],cb[:3,3],cal.k,cal.d)[0].reshape(4,2)
        result=tracker.update(1_000_000_000+i*33_000_000,a,x,corners,cal,.079,pose_candidates(corners,cal,.079))
    assert result is not None and np.allclose(result,board,atol=1e-5)
    old=tracker.board.copy()
    bad=corners+30
    assert tracker.update(1_550_000_000,a,x,bad,cal,.079,[]) is None
    assert np.allclose(tracker.board,old)
    assert tracker.update(2_000_000_000,a,x,corners,cal,.079,[]) is None
    assert tracker.board is None


def test_saved_target_and_live_fit_agree_and_correction_points_back():
    import json
    from pathlib import Path
    from ur_vision_tp.reprojection_tracker import refine_reference
    from ur_vision_tp.pbvs_control import tool_target,pose_error
    path=Path(__file__).resolve().parents[3]/'tp_data/vision/desired_views/20261023T092431_stationary.json'
    d=json.loads(path.read_text());cal=Calibration.from_dict(d['calibration'])
    b=refine_reference(d['corners_px'],cal,.079,np.array(d['pose_candidates'][0]['T_camera_marker']))
    live=refine_reference(d['corners_px'],cal,.079,b)
    e,w=pose_error(tool_target(live,b,np.eye(4)),np.eye(4))
    assert np.linalg.norm(e)<1e-5 and np.linalg.norm(w)<1e-4
    for axis in range(3):
        a=np.eye(4);a[axis,3]=.005
        cb=np.linalg.inv(a)@b
        corners=cv2.projectPoints(square_points(.079),cv2.Rodrigues(cb[:3,:3])[0],cb[:3,3],cal.k,cal.d)[0].reshape(4,2)
        tracker=ReprojectionTracker();tracker.board=b.copy()
        for i in range(10):
            result=tracker.update(1_000_000_000+i*33_000_000,a,np.eye(4),corners,cal,.079,[])
        assert result is not None
        e,w=pose_error(tool_target(result,b,np.eye(4)),a)
        assert e[axis]<-.0049
        assert np.linalg.norm(w)<1e-4


def test_rejected_bootstrap_seed_is_discarded_without_refresh(monkeypatch):
    from types import SimpleNamespace
    cal=Calibration.from_dict(dict(width=640,height=480,frame_id='camera_color_optical_frame',distortion_model='plumb_bob',k=[600,0,320,0,600,240,0,0,1],d=[0]*5))
    tracker=ReprojectionTracker();tracker.board=np.eye(4);tracker.board[2,3]=.5
    corners=cv2.projectPoints(square_points(.079),np.zeros(3),np.array([0.,0.,.5]),cal.k,cal.d)[0].reshape(4,2)
    def rejected(fun,initial,**kwargs):
        result=initial.copy();result[3]+=.006
        return SimpleNamespace(x=result,success=True,nfev=1)
    monkeypatch.setattr('ur_vision_tp.reprojection_tracker.least_squares',rejected)
    assert tracker.update(1_000_000_000,np.eye(4),np.eye(4),corners,cal,.079,[]) is None
    assert tracker.board is None and not tracker.has_accepted_fit
    assert 'board shift exceeds 5 mm' in tracker.status['rejection_reasons']
