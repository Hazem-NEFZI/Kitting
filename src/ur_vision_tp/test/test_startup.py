"""Validate the real ROS node constructor on an isolated domain, without hardware."""
import rclpy
from ur_vision_tp.acquisition import RGBReader


def test_reader_initializes_without_robot_command_interfaces(monkeypatch, tmp_path):
    monkeypatch.setenv('ROS_DOMAIN_ID', '118')
    monkeypatch.setenv('ROS_LOCALHOST_ONLY', '1')
    monkeypatch.setenv('ROS_LOG_DIR', str(tmp_path))
    node = None
    rclpy.init(args=[])
    try:
        node = RGBReader('/test/color/image_raw', '/test/color/camera_info')
        assert node.get_name() == 'ur_vision_rgb_reader'
        assert list(node.clients) == []
        assert all('commands' not in publisher.topic_name for publisher in node.publishers)
        assert len(list(node.subscriptions)) == 2
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()
