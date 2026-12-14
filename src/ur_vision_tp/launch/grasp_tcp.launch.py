"""Publish the configured tool0 -> grasp_tcp TF only. No hardware commands."""
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument,OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ur_vision_tp.tool_geometry import load_tcp


def setup(context):
    data,t=load_tcp(LaunchConfiguration('tcp_file').perform(context))
    # Config currently has zero rotation; derive the quaternion for future measured configurations.
    from scipy.spatial.transform import Rotation
    q=Rotation.from_matrix(t[:3,:3]).as_quat()
    args=[]
    for key,value in zip(('--x','--y','--z','--qx','--qy','--qz','--qw'),list(t[:3,3])+list(q)):
        args.extend([key,str(float(value))])
    args.extend(['--frame-id',data['parent_frame'],'--child-frame-id',data['child_frame']])
    return [Node(package='tf2_ros',executable='static_transform_publisher',name='grasp_tcp_frame',arguments=args)]


def generate_launch_description():
    path=Path(get_package_share_directory('ur_vision_tp'))/'config/grasp_tcp.json'
    return LaunchDescription([DeclareLaunchArgument('tcp_file',default_value=str(path)),OpaqueFunction(function=setup)])
