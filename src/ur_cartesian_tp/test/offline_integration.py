"""Manual offline smoke test: synthetic joints, isolated DDS, NO motion actions.

Run after sourcing the build. Requires ROS_DOMAIN_ID=97 and
ROS_LOCALHOST_ONLY=1. Uses real installed MoveIt services but no robot driver.
"""
import importlib.util
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import threading
import time

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
import yaml
import xacro
from ament_index_python.packages import get_package_share_directory


def main():
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument('--mode', choices=['both', 'pose', 'cartesian'], default='both')
    mode = arguments.parse_args().mode
    if os.environ.get('ROS_DOMAIN_ID') != '97' or os.environ.get('ROS_LOCALHOST_ONLY') != '1':
        raise RuntimeError('Requires isolated ROS_DOMAIN_ID=97 ROS_LOCALHOST_ONLY=1')
    directory = Path(tempfile.mkdtemp(prefix='ur-tp-offline-'))
    os.environ['ROS_LOG_DIR'] = str(directory/'logs')
    root = Path(get_package_share_directory('ur_description'))
    mappings = {'name': 'ur', 'ur_type': 'ur3e', 'prefix': '', 'robot_ip': '192.168.1.102',
                'safety_limits': 'true', 'safety_pos_margin': '0.15', 'safety_k_position': '20'}
    for key, name in [('joint_limit_params', 'joint_limits.yaml'), ('kinematics_params', 'default_kinematics.yaml'),
                      ('physical_params', 'physical_parameters.yaml'), ('visual_params', 'visual_parameters.yaml')]:
        mappings[key] = str(root/'config'/'ur3e'/name)
    urdf = xacro.process_file(str(root/'urdf'/'ur.urdf.xacro'), mappings=mappings).toxml()
    params = directory/'rsp.yaml'
    params.write_text(yaml.safe_dump({'robot_state_publisher': {'ros__parameters': {'robot_description': urdf}}}))
    processes, logs = [], []
    node = executor = thread = None
    try:
        for command in [
            ['ros2', 'run', 'robot_state_publisher', 'robot_state_publisher', '--ros-args', '--params-file', str(params)],
            ['ros2', 'launch', 'ur_cartesian_tp', 'moveit.launch.py', 'ur_type:=ur3e', 'launch_rviz:=false'],
        ]:
            log = (directory/('process-%s.log' % len(processes))).open('w')
            logs.append(log)
            processes.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
        rclpy.init()
        node = Node('tp_synthetic_test_state')
        publisher = node.create_publisher(JointState, '/joint_states', 10)
        def publish():
            msg = JointState()
            msg.header.stamp = node.get_clock().now().to_msg()
            msg.name = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
                        'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
            msg.position = [0.0, -1.3, 1.4, -1.6, -1.57, 0.0]
            msg.velocity = [0.0]*6
            publisher.publish(msg)
        node.create_timer(0.02, publish)
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        thread = threading.Thread(target=executor.spin, daemon=True)
        thread.start()
        deadline = time.monotonic()+25
        while '/plan_kinematic_path' not in dict(node.get_service_names_and_types()):
            if time.monotonic() > deadline or any(p.poll() is not None for p in processes):
                raise RuntimeError('Offline MoveIt did not start; inspect logs in '+str(directory))
            time.sleep(0.1)
        time.sleep(2)
        command = ['ros2', 'run', 'ur_cartesian_tp', 'cartesian', '--data-dir', str(directory/'data')]
        def run(arguments, expected=0):
            result = subprocess.run(command+arguments, text=True, capture_output=True, timeout=70)
            print(result.stdout, flush=True)
            print(result.stderr, flush=True)
            if result.returncode != expected:
                raise RuntimeError('Offline command failed: '+str(arguments)+' code '+str(result.returncode))
        run(['status'], expected=2)  # Missing real controller/readiness is expected.
        run(['save-pose', 'synthetic'])
        saved = json.loads((directory/'data'/'poses'/'synthetic.json').read_text())
        target = saved['translation_m'][:]
        target[2] += 0.005
        values = list(map(str, target+saved['quaternion_xyzw']))
        if mode in ('both', 'cartesian'):
            run(['--mode', 'cartesian', 'plan-pose']+values)
        if mode in ('both', 'pose'):
            run(['plan-pose']+values)
        run(['review-plan'])
        print('OFFLINE INTEGRATION PASSED. Synthetic state only; no execution requested.')
    finally:
        if executor is not None:
            executor.shutdown(timeout_sec=2)
        if thread is not None:
            thread.join(timeout=2)
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
        for process in processes:
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=3)
        for log in logs:
            log.close()
        print('Offline artifacts:', directory)


if __name__ == '__main__':
    main()
