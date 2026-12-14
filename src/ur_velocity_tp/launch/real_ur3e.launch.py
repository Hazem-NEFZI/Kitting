"""Start the real UR3e driver with the velocity watchdog available."""
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    driver = PathJoinSubstitution([
        FindPackageShare('ur_robot_driver'), 'launch', 'ur_control.launch.py'])
    return LaunchDescription([
        DeclareLaunchArgument('robot_ip', default_value='192.168.1.102'),
        DeclareLaunchArgument('kinematics_params_file', default_value=str(
            Path.home()/'ros2_tp_ws/tp_data/ur3e_calibration.yaml')),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(driver),
            launch_arguments={
                'ur_type': 'ur3e',
                'robot_ip': LaunchConfiguration('robot_ip'),
                'kinematics_params_file': LaunchConfiguration('kinematics_params_file'),
                'runtime_config_package': 'ur_velocity_watchdog',
                'initial_joint_controller': 'scaled_joint_trajectory_controller',
                'headless_mode': 'false',
                'launch_rviz': 'false',
            }.items(),
        ),
    ])
