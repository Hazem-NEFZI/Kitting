"""Real MoveIt collision smoke test, isolated DDS, synthetic joints, no driver.

Run with ROS_DOMAIN_ID=98 ROS_LOCALHOST_ONLY=1. This program has no motion,
controller, gripper, or robot-network client calls.
"""
import itertools
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from moveit_msgs.msg import RobotState,PlanningSceneComponents,Constraints,JointConstraint
from moveit_msgs.srv import ApplyPlanningScene,GetPlanningScene,GetStateValidity,GetMotionPlan
from rcl_interfaces.srv import GetParameters
import yaml

from ur_velocity_tp.model import description
from ur_velocity_tp.kinematics import Kinematics
from ur_vision_tp.scene_geometry import load_scene_model_inputs
from ur_vision_tp.scene_setup import scene_diff,validate_model_in_scene
from ur_vision_tp.search_execution import scene_contract_draft,validate_scene_contract,sweep_bounds
from ur_vision_tp.search_execution import check_collision_window


def main():
    if os.environ.get('ROS_DOMAIN_ID')!='98' or os.environ.get('ROS_LOCALHOST_ONLY')!='1':
        raise RuntimeError('Requires isolated ROS_DOMAIN_ID=98 ROS_LOCALHOST_ONLY=1')
    root=Path(__file__).resolve().parents[3]
    directory=Path(tempfile.mkdtemp(prefix='ur-kitting-scene-offline-'))
    os.environ['ROS_LOG_DIR']=str(directory/'logs')
    calibration=root/'tp_data/ur3e_calibration.yaml'
    text=description(str(calibration));model=Kinematics(text)
    params=directory/'rsp.yaml'
    params.write_text(yaml.safe_dump({'robot_state_publisher':{'ros__parameters':{'robot_description':text}}}))
    geometry=load_scene_model_inputs(root/'tp_data/vision/search/workspace_measurements_20261126.json',
        root/'tp_data/vision/handeye/calibration_20261020T142658/candidate.json',
        root/'src/ur_vision_tp/config/grasp_tcp.json',root/'src/ur_vision_tp/config/d435_collision_reference.json')
    processes=[];logs=[];node=None;report={};setup_process=None
    try:
        for command in [
            ['ros2','run','robot_state_publisher','robot_state_publisher','--ros-args','--params-file',str(params)],
            ['ros2','launch','ur_cartesian_tp','moveit.launch.py','ur_type:=ur3e',
             'kinematics_params_file:='+str(calibration),'launch_rviz:=false']]:
            log=(directory/f'process-{len(processes)}.log').open('w');logs.append(log)
            processes.append(subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True))
        rclpy.init(args=[]);node=Node('offline_kitting_collision_checks')
        publisher=node.create_publisher(JointState,'/joint_states',10)
        view=json.loads((root/'tp_data/vision/search/views/table_centre_pendant_20261130.json').read_text())
        centre=[view['joints'][name] for name in model.names]
        def publish():
            msg=JointState();msg.header.stamp=node.get_clock().now().to_msg()
            msg.name=model.names;msg.position=centre;msg.velocity=[0.]*6;publisher.publish(msg)
        node.create_timer(.02,publish)
        def call(kind,name,request):
            client=node.create_client(kind,name)
            try:
                deadline=time.monotonic()+30
                while not client.wait_for_service(timeout_sec=.1):
                    rclpy.spin_once(node,timeout_sec=.02)
                    if time.monotonic()>deadline or any(p.poll() is not None for p in processes):
                        raise RuntimeError('Offline service unavailable: '+name)
                future=client.call_async(request)
                rclpy.spin_until_future_complete(node,future,timeout_sec=20)
                if not future.done() or future.exception():raise RuntimeError('Offline service failed: '+name)
                return future.result()
            finally:node.destroy_client(client)
        request=GetPlanningScene.Request();request.components.components=PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
        matrix=call(GetPlanningScene,'/get_planning_scene',request).scene.allowed_collision_matrix
        # A global __node remap used to rename an internal MoveIt helper too.
        # Its competing parameter service made model queries intermittent.
        deadline=time.monotonic()+1.
        while time.monotonic()<deadline:rclpy.spin_once(node,timeout_sec=.02)
        names=node.get_node_names_and_namespaces()
        count=sum(name=='move_group' and namespace=='/' for name,namespace in names)
        if count!=1:raise RuntimeError('Expected exactly one /move_group node, got '+str(count))
        for _ in range(12):
            request=GetParameters.Request();request.names=['robot_description','robot_description_semantic']
            result=call(GetParameters,'/move_group/get_parameters',request)
            if len(result.values)!=2 or any(value.type!=4 or not value.string_value for value in result.values):
                raise RuntimeError('MoveIt description parameter query failed')
        report['move_group_node_count']=count
        report['description_parameter_queries_passed']=12
        request=ApplyPlanningScene.Request();request.scene=scene_diff(geometry,matrix)
        if not call(ApplyPlanningScene,'/apply_planning_scene',request).success:raise RuntimeError('Scene apply failed')
        from tf2_ros import Buffer,TransformListener
        from ur_cartesian_tp import cli
        buffer=Buffer();listener=TransformListener(buffer,node)
        def spin_for(seconds):
            deadline=time.monotonic()+seconds
            while time.monotonic()<deadline:rclpy.spin_once(node,timeout_sec=.01)
        adapter=SimpleNamespace(call=call,buffer=buffer,spin_for=spin_for)
        validate_model_in_scene(adapter,geometry)
        snapshot=cli.Robot.scene_snapshot(adapter)
        contract=scene_contract_draft(snapshot)
        contract.update(environment_verified=True,measurement_notes='Synthetic isolated integration fixture; not physical approval.')
        validate_scene_contract(snapshot,contract)
        report['installed_geometry_and_contract_checked']=True
        setup_log=(directory/'scene-setup-cli.log').open('w');logs.append(setup_log)
        setup_process=subprocess.Popen(['ros2','run','ur_vision_tp','kitting-search',
            '--calibration-file',str(calibration),
            '--candidate',str(root/'tp_data/vision/handeye/calibration_20261020T142658/candidate.json'),
            'model-scene','--apply',
            '--data-dir',str(directory/'cli-data'),'--output',str(directory/'cli-model.json'),
            '--scene-contract',str(directory/'cli-contract.json')],
            stdout=setup_log,stderr=subprocess.STDOUT,start_new_session=True)
        deadline=time.monotonic()+45
        while setup_process.poll() is None:
            rclpy.spin_once(node,timeout_sec=.02)
            if time.monotonic()>deadline:raise RuntimeError('Isolated scene-setup CLI timed out')
        if setup_process.returncode!=0:raise RuntimeError('Isolated scene-setup CLI failed; inspect '+str(directory/'scene-setup-cli.log'))
        installed_contract=json.loads((directory/'cli-contract.json').read_text())
        if installed_contract.get('environment_verified') is not False:raise RuntimeError('Scene apply must not approve physical execution')
        report['scene_setup_cli_no_motion']=dict(success=True,environment_verified=False)
        def check(values):
            request=GetStateValidity.Request();request.group_name='ur_manipulator'
            state=RobotState();state.is_diff=True;state.joint_state.name=model.names
            state.joint_state.position=values;request.robot_state=state
            result=call(GetStateValidity,'/check_state_validity',request)
            return dict(joints_rad=values,valid=result.valid,contacts=[dict(first=c.contact_body_1,second=c.contact_body_2,depth_m=c.depth) for c in result.contacts])
        report['search_centre']=check(centre)
        report['grid_checks']=[]
        for base in range(0,181,15):
            q=centre.copy();q[0]=np.radians(base)
            report['grid_checks'].append(check(q))
        unsafe=None
        for shoulder,elbow,wrist1 in itertools.product([0,-30,30],[0,45,90],[-90,0,90]):
            q=np.radians([90,shoulder,elbow,wrist1,-90,0]).tolist()
            p,r,_=model.fk_jacobian(dict(zip(model.names,q)))
            if (p+r@np.array([0,0,.15]))[2]<-.03:
                result=check(q)
                if any('table_search_envelope' in (c['first'],c['second']) for c in result['contacts']):
                    unsafe=result;break
        report['deliberate_table_collision']=unsafe
        def plan(start,goal,bounds=None):
            request=GetMotionPlan.Request();motion=request.motion_plan_request
            motion.group_name='ur_manipulator';motion.allowed_planning_time=5.;motion.num_planning_attempts=3
            motion.max_velocity_scaling_factor=.04;motion.max_acceleration_scaling_factor=.04
            state=RobotState();state.is_diff=True;state.joint_state.name=model.names
            state.joint_state.position=start;motion.start_state=state
            constraints=Constraints()
            for name,value in zip(model.names,goal):
                joint=JointConstraint();joint.joint_name=name;joint.position=value
                joint.tolerance_above=joint.tolerance_below=.0005;joint.weight=1.
                constraints.joint_constraints.append(joint)
            motion.goal_constraints=[constraints]
            if bounds is not None:
                for name,(lo,hi) in bounds.items():
                    joint=JointConstraint();joint.joint_name=name;joint.position=(lo+hi)/2
                    joint.tolerance_above=joint.tolerance_below=(hi-lo)/2;joint.weight=1.
                    motion.path_constraints.joint_constraints.append(joint)
            result=call(GetMotionPlan,'/plan_kinematic_path',request).motion_plan_response
            if result.error_code.val!=1:raise RuntimeError('Offline motion planning failed: '+str(result.error_code.val))
            cli.lift_continuous_trajectory(result.trajectory,dict(zip(model.names,start)),text)
            from ur_cartesian_tp.validation import fit_trajectory_dynamics
            limits={n:(lo,hi,velocity*.04,.2) for n,(lo,hi,velocity) in model.limits.items()}
            fit_trajectory_dynamics(result.trajectory,model.names,limits,max_samples=100000)
            endpoint=dict(zip(result.trajectory.joint_trajectory.joint_names,result.trajectory.joint_trajectory.points[-1].positions))
            if any(abs(endpoint[n]-v)>.001 for n,v in zip(model.names,goal)):raise RuntimeError('Offline plan endpoint mismatch')
            if bounds is not None:cli.check_joint_path_bounds(result.trajectory,bounds,max_samples=100000)
            from ur_cartesian_tp.validation import collision_samples
            client=node.create_client(GetStateValidity,'/check_state_validity')
            if not client.wait_for_service(timeout_sec=2.):raise RuntimeError('Collision service unavailable')
            def requests():
                for positions in collision_samples(result.trajectory,max_samples=100000):
                    request=GetStateValidity.Request();request.group_name='ur_manipulator'
                    request.robot_state=copy.deepcopy(state)
                    request.robot_state.joint_state.position=list(positions)
                    yield request
            def wait(future):
                rclpy.spin_until_future_complete(node,future,timeout_sec=5.)
                if not future.done() or future.exception():raise RuntimeError('Pipeline service failed')
                return future.result()
            validation_start=time.monotonic()
            try:sample_count=check_collision_window(requests(),client.call_async,wait)
            finally:node.destroy_client(client)
            final_time=result.trajectory.joint_trajectory.points[-1].time_from_start
            return dict(success=True,trajectory_points=len(result.trajectory.joint_trajectory.points),
                        collision_samples_checked=sample_count,collision_validation_elapsed_s=time.monotonic()-validation_start,
                        duration_s=final_time.sec+final_time.nanosec*1e-9,speed_scale=.04)
        recovery_start=[1.464204,-2.049399,.163936,-1.267118,-.989518,.20044]
        report['recovery_start']=check(recovery_start)
        if not report['recovery_start']['valid']:raise RuntimeError('Recorded random starting pose collides in the new model')
        report['recovery_plan']=plan(recovery_start,centre)
        next_view=centre.copy();next_view[0]+=np.radians(15.)
        bounds=sweep_bounds(dict(zip(model.names,centre)),dict(zip(model.names,next_view)),dict(zip(model.names,centre)))
        for name,value in zip(model.names[1:],centre[1:]):bounds[name]=(value-.001,value+.001)
        report['constrained_sweep_plan']=plan(centre,next_view,bounds)
        report.update(robot_driver_started=False,motion_or_gripper_requests_sent=False,domain_id=98)
        (directory/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        invalid=[row for row in report['grid_checks'] if not row['valid']]
        print(json.dumps(dict(centre=report['search_centre'],sampled_grid_states=len(report['grid_checks']),
            invalid_grid_states=len(invalid),deliberate_table_collision_detected=unsafe is not None,
            invalid_contacts=invalid[:3],recovery_plan=report['recovery_plan'],
            constrained_sweep_plan=report['constrained_sweep_plan'],report=str(directory/'report.json')),indent=2),flush=True)
        if not report['search_centre']['valid']:raise RuntimeError('Generated assembly collides at search centre')
        if unsafe is None:raise RuntimeError('Deliberate table collision was not detected')
        if invalid:raise RuntimeError('Some requested sweep views collide; inspect report before hardware experimentation')
        from offline_support_lift import run as support_lift_checks
        report['supported_first_lift']=support_lift_checks(node,call,model,root)
        print('OFFLINE MOVEIT COLLISION INTEGRATION PASSED. No robot driver or motion requests.')
    finally:
        (directory/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        if setup_process is not None and setup_process.poll() is None:
            os.killpg(setup_process.pid,signal.SIGTERM);setup_process.wait(timeout=5)
        if node is not None:node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
        for process in processes:
            if process.poll() is None:os.killpg(process.pid,signal.SIGINT)
        for process in processes:
            try:process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGTERM);process.wait(timeout=3)
        for log in logs:log.close()
        print('Offline artifacts: '+str(directory),flush=True)


if __name__=='__main__':main()
