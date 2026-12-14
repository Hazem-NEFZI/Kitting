"""Catch ROS Node attribute collisions before reaching the real robot."""
from types import SimpleNamespace
import pytest
import rclpy

from ur_velocity_tp import cli
from ur_velocity_tp.cli import Robot, parser


def test_servo_node_initializes_and_cleans_up(monkeypatch, tmp_path):
    monkeypatch.setenv('ROS_DOMAIN_ID', '117')
    monkeypatch.setenv('ROS_LOCALHOST_ONLY', '1')
    monkeypatch.setenv('ROS_LOG_DIR', str(tmp_path))
    rclpy.init(args=[])
    robot = None
    try:
        robot = Robot(parser().parse_args(['status']))
        assert robot.get_name() == 'ur_velocity_tp_servo'
        assert robot._service_clients == {}
    finally:
        if robot is not None:
            robot.destroy_node()
        rclpy.shutdown()


def test_refresh_waits_for_both_streams_after_terminal_confirmation(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(cli.time, 'monotonic', lambda: clock[0])
    streams = SimpleNamespace(io_received=99.0, received=99.0)

    def receive_after_delay(node, timeout_sec):
        clock[0] += timeout_sec
        if clock[0] > 100.06:
            node.io_received = clock[0]
        if clock[0] > 100.10:
            node.received = clock[0]

    monkeypatch.setattr(cli.rclpy, 'spin_once', receive_after_delay)
    Robot.wait_for_fresh_streams(streams, since=100.0, timeout=0.3)
    assert streams.io_received > 100.0 and streams.received > 100.0

    stale = SimpleNamespace(io_received=99.0, received=99.0)
    monkeypatch.setattr(cli.rclpy, 'spin_once',
                        lambda node, timeout_sec: clock.__setitem__(0, clock[0]+timeout_sec))
    with pytest.raises(RuntimeError, match='No fresh UR I/O'):
        Robot.wait_for_fresh_streams(stale, since=clock[0], timeout=0.1)
