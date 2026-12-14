import cv2
import numpy as np
import pytest
from ur_vision_tp.pbvs_control import BoardEstimator,tool_target,pose_error,guard_error


def t(x=0,y=0,z=0):
    a=np.eye(4);a[:3,3]=[x,y,z];return a


def test_motion_compensation_does_not_average_moving_camera_frames():
    board=t(.3,.2,.01);mount=t(.06,.03,.02);f=BoardEstimator()
    for i in range(9):
        robot=t(.3+i*.001,.1,.4)
        robot[:3,:3]=cv2.Rodrigues(np.array([0.,i*.005,0.]))[0]
        camera_board=np.linalg.inv(robot@mount)@board
        b=f.update(1_000_000_000+i*33_000_000,robot,mount,camera_board)
    assert np.allclose(b,board)


def test_transient_orientation_outlier_rejected_in_common_frame():
    f=BoardEstimator();board=t(.3,.2,.01)
    for i in range(9):
        b=board.copy()
        if i in (0,3,5):b[:3,:3]=cv2.Rodrigues(np.array([0.,.03,0.]))[0]
        result=f.update(1_000_000_000+i*33_000_000,np.eye(4),np.eye(4),b)
    assert np.allclose(result,board)


def test_tool_target_preserves_mounting_offset_and_frame_direction():
    wanted=t(.3,.2,.4);wanted[:3,:3]=cv2.Rodrigues(np.array([.2,.1,.3]))[0]
    mount=t(.06,.03,.02);board=t(.3,.2,.01)
    desired_camera_board=np.linalg.inv(wanted@mount)@board
    assert np.allclose(tool_target(board,desired_camera_board,mount),wanted)


def test_out_of_bounds_visual_correction_stops():
    with pytest.raises(RuntimeError):guard_error(np.array([.031,0,0]),np.zeros(3))
    with pytest.raises(RuntimeError):guard_error(np.zeros(3),np.array([0,0,.18]))


def test_camera_loss_stops_instead_of_reusing_target(monkeypatch):
    from ur_vision_tp.execute import VisualFeedback
    f=VisualFeedback.__new__(VisualFeedback);f.goal=np.eye(4);f.valid_time=1.;f.reason='lost';f.accepted_image_stamp=None;f.diagnostics={}
    monkeypatch.setattr('ur_vision_tp.execute.time.monotonic',lambda:1.121)
    with pytest.raises(RuntimeError,match='unavailable'):f.require_fresh()


def test_execution_requires_explicit_separate_command():
    from ur_vision_tp.cli import parser
    assert parser().parse_args(['return-view']).command=='return-view'
    assert parser().parse_args(['preview']).command=='preview'


def test_vision_robot_initializes_without_ros_node_attribute_collisions(monkeypatch,tmp_path):
    import rclpy
    from ur_vision_tp.execute import VisionRobot
    from ur_vision_tp.cli import parser
    monkeypatch.setenv('ROS_DOMAIN_ID','117')
    monkeypatch.setenv('ROS_LOCALHOST_ONLY','1')
    monkeypatch.setenv('ROS_LOG_DIR',str(tmp_path))
    rclpy.init(args=[]);robot=None
    try:
        robot=VisionRobot(parser().parse_args(['return-view']))
        assert robot.last_pair is None
        assert len(robot.history)==0
        assert robot.vision_enabled
    finally:
        if robot is not None:robot.destroy_node()
        rclpy.shutdown()


def test_restore_attempt_survives_callback_failure(monkeypatch):
    from types import SimpleNamespace
    from ur_vision_tp.execute import stop_and_restore
    calls=[]
    robot=SimpleNamespace(vision_enabled=True,zero=lambda:calls.append('zero'),
                          restore_trajectory=lambda:calls.append('restore'))
    def broken_callback(*args,**kwargs):raise RuntimeError('camera callback failed')
    monkeypatch.setattr('ur_vision_tp.execute.rclpy.spin_once',broken_callback)
    stop_and_restore(robot)
    assert not robot.vision_enabled
    assert calls.count('zero')==8
    assert calls[-1]=='restore'


def test_terminal_pause_gap_is_skipped_without_interpolating_old_joints():
    from ur_vision_tp.pbvs_control import synchronized_joints
    history=[(1_000_000_000,{'j':0.}),(6_000_000_000,{'j':1.})]
    q,reason=synchronized_joints(history,5_999_000_000,['j'])
    assert q is None
    assert '5000.0 ms' in reason
    history.append((6_002_000_000,{'j':1.002}))
    q,reason=synchronized_joints(history,6_001_000_000,['j'])
    assert q['j']==pytest.approx(1.001)
    assert not reason


def test_joint_sync_never_extrapolates_and_accepts_exact_sample():
    from ur_vision_tp.pbvs_control import synchronized_joints
    history=[(1_000_000_000,{'j':.1}),(1_020_000_000,{'j':.2})]
    assert synchronized_joints(history,1_021_000_000,['j'])[0] is None
    assert synchronized_joints(history,999_000_000,['j'])[0] is None
    assert synchronized_joints(history,1_010_000_000,['j'])[0] is None
    assert synchronized_joints(history,1_020_000_000,['j'])[0]['j']==.2


def test_post_confirmation_reset_discards_only_visual_sync_buffers():
    from types import SimpleNamespace
    from collections import deque,OrderedDict
    from ur_vision_tp.execute import VisionRobot
    r=SimpleNamespace(history=deque([1]),_images=OrderedDict([(1,2)]),_infos=OrderedDict([(1,3)]),
                      samples=[1],last_pair='old',joints='latest_measured',pose_sync_reason='')
    VisionRobot.reset_visual_streams(r)
    assert not r.history and not r._images and not r._infos and not r.samples
    assert r.last_pair is None
    assert r.joints=='latest_measured'


def test_uses_covered_image_while_newer_frame_waits_for_joints():
    from types import SimpleNamespace as S
    from collections import deque
    from ur_vision_tp.execute import select_synchronized_pair
    def pair(t):return (S(header=S(stamp=S(sec=1,nanosec=t))),None,None)
    old,new=pair(40_000_000),pair(70_000_000)
    robot=S(matched_pairs=deque([old,new]),pose_sync_reason='future joints',
            get_clock=lambda:S(now=lambda:S(nanoseconds=1_080_000_000)),
            pose_at=lambda t:np.eye(4) if t==1_040_000_000 else None)
    chosen,a,_,waits=select_synchronized_pair(robot,1_010_000_000)
    assert chosen is old and np.allclose(a,np.eye(4)) and waits==1
    # Once the newer frame is covered it is used, never replaced by an old target.
    robot.pose_at=lambda t:np.eye(4)
    assert select_synchronized_pair(robot,1_040_000_000)[0] is new


def test_queued_stale_images_are_never_reused():
    from types import SimpleNamespace as S
    from ur_vision_tp.execute import select_synchronized_pair
    old=(S(header=S(stamp=S(sec=1,nanosec=0))),None,None)
    robot=S(matched_pairs=[old],get_clock=lambda:S(now=lambda:S(nanoseconds=1_121_000_000)),
            pose_at=lambda t:pytest.fail('Stale frame must not query FK'))
    assert select_synchronized_pair(robot,None)[0] is None


def test_expands_window_without_lowering_consensus_fraction():
    f=BoardEstimator();result=None
    # Last nine contain five good poses; last twelve contain eight.
    for i in range(12):
        board=t(.3,.2,.01)
        if i in (3,5,7,9):
            board[:3,:3]=cv2.Rodrigues(np.array([0.,.03,0.]))[0]
        result=f.update(1_000_000_000+i*33_000_000,np.eye(4),np.eye(4),board)
    assert result is not None
    assert f.status['window_size']==12 and f.status['inliers']==8
    assert np.allclose(result,t(.3,.2,.01))


def test_current_outlier_cannot_refresh_old_consensus():
    f=BoardEstimator()
    for i in range(15):
        board=t(.3,.2,.01)
        if i==14:board[:3,:3]=cv2.Rodrigues(np.array([0.,.1,0.]))[0]
        result=f.update(1_000_000_000+i*33_000_000,np.eye(4),np.eye(4),board)
    assert result is None
    assert not f.status['latest_inlier']


def test_expanded_window_cannot_bridge_camera_outage():
    f=BoardEstimator()
    for i in range(15):
        f.update(1_000_000_000+i*33_000_000,np.eye(4),np.eye(4),t())
    assert f.update(2_000_000_000,np.eye(4),np.eye(4),t()) is None
    assert f.status['samples']==1 and f.status['gap_resets']==1


def test_matching_image_with_conflicting_pose_refuses_motion():
    from types import SimpleNamespace
    from ur_vision_tp.execute import check_visual_agreement
    f=SimpleNamespace(goal=t(.01),corners_error=.21)
    with pytest.raises(RuntimeError,match='Image matched, pose uncertain'):
        check_visual_agreement(f,t())
    f.goal=t(.001)
    check_visual_agreement(f,t())


def test_matching_image_with_pose_uncertainty_blocks_at_observed_y_trial():
    from types import SimpleNamespace
    from ur_vision_tp.execute import check_visual_agreement
    f=SimpleNamespace(goal=t(.00382),corners_error=1.19)
    with pytest.raises(RuntimeError,match='Image matched, pose uncertain'):
        check_visual_agreement(f,t())
    f.goal=t(.00228)
    check_visual_agreement(f,t())


def test_ibvs_loss_zeros_and_ends_attempt_without_resume():
    from types import SimpleNamespace
    from ur_vision_tp.execute import IBVSFeedback,FeedbackLost,require_control_feedback
    calls=[]
    feedback=IBVSFeedback.__new__(IBVSFeedback)
    def missing():raise RuntimeError('marker feedback stale')
    feedback.require_fresh=missing
    with pytest.raises(FeedbackLost,match='marker feedback stale'):
        require_control_feedback(SimpleNamespace(zero=lambda:calls.append('zero')),feedback)
    assert calls==['zero']


def test_fresh_ibvs_feedback_never_issues_a_stop():
    from types import SimpleNamespace
    from ur_vision_tp.execute import IBVSFeedback,require_control_feedback
    feedback=IBVSFeedback.__new__(IBVSFeedback);feedback.require_fresh=lambda:None
    require_control_feedback(SimpleNamespace(zero=lambda:pytest.fail('Fresh feedback must not stop')),feedback)
