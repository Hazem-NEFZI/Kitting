import pytest
from ur_vision_tp.acquisition import camera_qos
from ur_vision_tp.transport import summarize
from rclpy.qos import ReliabilityPolicy, DurabilityPolicy


def test_reliable_camera_queue_is_bounded_and_volatile():
    q=camera_qos()
    assert q.reliability==ReliabilityPolicy.RELIABLE
    assert q.durability==DurabilityPolicy.VOLATILE
    assert q.depth==5
    assert camera_qos('best_effort').reliability==ReliabilityPolicy.BEST_EFFORT
    with pytest.raises(ValueError):camera_qos('unknown')


def frames():
    return [(i/30.,1_000_000_000+int(i/30.*1e9),.01) for i in range(1,301)]


def test_stream_requires_continuity_not_just_median_rate():
    data=frames()
    assert summarize(data,0.,10.01)['passed']
    gappy=[r for r in data if not 4.<r[0]<4.5]
    result=summarize(gappy,0.,10.01)
    assert not result['passed']
    assert result['max_arrival_gap_ms']>400


def test_reliable_delayed_backlog_does_not_pass():
    data=frames()
    data[100]=(data[100][0],data[100][1],.3)
    assert not summarize(data,0.,10.01)['passed']


def test_end_of_stream_loss_and_no_frames_fail():
    assert not summarize(frames()[:270],0.,10.)['passed']
    assert not summarize([],0.,10.)['passed']
