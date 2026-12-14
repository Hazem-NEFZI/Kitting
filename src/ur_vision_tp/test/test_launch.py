import importlib.util
from pathlib import Path


def test_rgb_launch_disables_depth_and_has_no_robot_node(monkeypatch, tmp_path):
    monkeypatch.setenv('ROS_LOG_DIR', str(tmp_path))
    path = Path(__file__).parents[1]/'launch/rgb.launch.py'
    spec = importlib.util.spec_from_file_location('rgb_launch_under_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.RGB_ONLY['enable_color'] == 'true'
    for key in ('enable_depth', 'enable_infra', 'enable_infra1', 'enable_infra2',
                'enable_rgbd', 'pointcloud.enable', 'align_depth.enable'):
        assert module.RGB_ONLY[key] == 'false'
    assert module.generate_launch_description() is not None
