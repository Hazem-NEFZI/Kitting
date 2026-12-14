"""Launch only the RealSense RGB sensor. Never launches the UR driver."""
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


RGB_ONLY = {
    'enable_color': 'true', 'enable_depth': 'false',
    'enable_infra': 'false', 'enable_infra1': 'false', 'enable_infra2': 'false',
    'enable_gyro': 'false', 'enable_accel': 'false', 'enable_motion': 'false',
    'enable_rgbd': 'false', 'pointcloud.enable': 'false', 'align_depth.enable': 'false',
}


def generate_launch_description():
    driver = Path(get_package_share_directory('realsense2_camera'))/'launch/rs_launch.py'
    arguments = dict(RGB_ONLY, camera_name='camera', camera_namespace='camera')
    arguments['rgb_camera.color_profile'] = LaunchConfiguration('color_profile')
    arguments['serial_no'] = LaunchConfiguration('serial_no')
    return LaunchDescription([
        DeclareLaunchArgument('color_profile', default_value='640,480,30',
                              description='RGB width,height,fps; actual profile must be checked'),
        DeclareLaunchArgument('serial_no', default_value="''"),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(driver)),
                                 launch_arguments=arguments.items()),
    ])
