"""Installed UR MoveIt configuration with explicit model and shared calibration.

Unlike the vendor launch in this installation, exposes kinematics_params_file
so planning and driver use identical extracted factory calibration. No driver,
Servo, controller switching, or motion is started by this launch.
"""
from pathlib import Path
import yaml
import xacro
from ur_cartesian_tp.model import description as robot_description
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def cartesian_kinematics(kinematics):
    """Give Cartesian waypoint IK a useful search window near singular poses."""
    kinematics['ur_manipulator']['kinematics_solver_timeout'] = 0.05
    kinematics['ur_manipulator']['kinematics_solver_attempts'] = 5
    return kinematics


def setup(context):
    value = lambda key: LaunchConfiguration(key).perform(context)
    model = value('ur_type')
    config = Path(get_package_share_directory('ur_moveit_config'))
    calibration = value('kinematics_params_file')
    urdf = robot_description(model, calibration)
    srdf = xacro.process_file(str(config/'srdf'/'ur.srdf.xacro'), mappings={'name': 'ur', 'prefix': ''}).toxml()
    def load(name):
        return yaml.safe_load((config/'config'/name).read_text())
    pipeline = {
        'planning_plugin': 'ompl_interface/OMPLPlanner',
        'request_adapters': 'default_planner_request_adapters/AddTimeOptimalParameterization '
                            'default_planner_request_adapters/FixWorkspaceBounds '
                            'default_planner_request_adapters/FixStartStateBounds '
                            'default_planner_request_adapters/FixStartStateCollision '
                            'default_planner_request_adapters/FixStartStatePathConstraints',
        'start_state_max_bounds_error': 0.01,
        **load('ompl_planning.yaml'),
    }
    controllers = load('controllers.yaml')
    # Installed UR config allows KDL only 5 ms per IK attempt.
    kinematics = cartesian_kinematics(
        load('kinematics.yaml')['/**']['ros__parameters']['robot_description_kinematics'])
    selected = value('controller')
    for name in controllers['controller_names']:
        controllers[name]['default'] = name == selected
    params = {
        'robot_description': urdf, 'robot_description_semantic': srdf,
        'publish_robot_description_semantic': True,
        'robot_description_kinematics': kinematics,
        'robot_description_planning': load('joint_limits.yaml'),
        'move_group': pipeline,
        'moveit_controller_manager': 'moveit_simple_controller_manager/MoveItSimpleControllerManager',
        'moveit_simple_controller_manager': controllers,
        'moveit_manage_controllers': False,
        'trajectory_execution.allowed_start_tolerance': 0.005,
        'trajectory_execution.execution_duration_monitoring': False,
        'publish_planning_scene': True, 'publish_geometry_updates': True,
        'publish_state_updates': True, 'publish_transforms_updates': True,
        'use_sim_time': False,
    }
    # The executable already names its main node move_group. A process-wide
    # __node remap also renames internal helper nodes, creating duplicate names
    # and competing /move_group/get_parameters servers. Preserve helper names.
    nodes = [Node(package='moveit_ros_move_group', executable='move_group',
                  output='screen', parameters=[params])]
    if value('launch_rviz').lower() == 'true':
        nodes.append(Node(package='rviz2', executable='rviz2', output='screen',
                          arguments=['-d', str(config/'rviz'/'view_robot.rviz')], parameters=[params]))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('ur_type', choices=['ur3e', 'ur3', 'ur5e', 'ur5', 'ur10e', 'ur10']),
        DeclareLaunchArgument('kinematics_params_file', default_value=''),
        DeclareLaunchArgument('controller', default_value='scaled_joint_trajectory_controller',
                              choices=['scaled_joint_trajectory_controller', 'joint_trajectory_controller']),
        DeclareLaunchArgument('launch_rviz', default_value='true'),
        OpaqueFunction(function=setup),
    ])
