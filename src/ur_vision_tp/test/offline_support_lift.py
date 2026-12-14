"""Real MoveIt/FCL support-contact checks; called only by isolated smoke test."""
import copy
import json
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from moveit_msgs.msg import RobotState
from moveit_msgs.srv import GetStateValidity,GetCartesianPath,ApplyPlanningScene,GetPlanningScene
from moveit_msgs.msg import PlanningSceneComponents
from rosidl_runtime_py.convert import message_to_ordereddict
from geometry_msgs.msg import Pose
from ur_cartesian_tp.dual_quaternion import DualQuaternion
from ur_cartesian_tp.validation import fit_trajectory_dynamics
from ur_vision_tp.lying_teach import measured_support_scene,supported_geometry,geometry_attachment,destination_pose
from ur_vision_tp.support_contact import SupportContact,enable_supported_lift,validate_attachment
from ur_velocity_tp.model import description
import rclpy


def run(node,call,model,root):
    f=json.loads((root/'src/ur_vision_tp/test/fixtures/measured_support_20261214.json').read_text())
    scene=measured_support_scene(f['scene'],f['report'],f['candidate'],0.)
    geometry=supported_geometry(scene,f['grasp_pose'],np.array([0,0,.15272]),'y',0.)
    geometry['calibration_tool_pose']=f['grasp_pose']
    # Deterministically reproduce the 25-micrometre supported overlap.
    rotation=Rotation.from_quat(f['grasp_pose']['quaternion_xyzw'])
    geometry['centre_tool_m']=(np.array(geometry['centre_tool_m'])+rotation.inv().apply([0,0,-.000025])).tolist()
    apply=ApplyPlanningScene.Request();apply.scene.is_diff=True;apply.scene.robot_state.is_diff=True
    apply.scene.robot_state.attached_collision_objects=[geometry_attachment(geometry,None,None)]
    if not call(ApplyPlanningScene,'/apply_planning_scene',apply).success:raise RuntimeError('Offline support attachment failed')
    query=GetPlanningScene.Request();query.components.components=PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS
    attached=call(GetPlanningScene,'/get_planning_scene',query).scene.robot_state.attached_collision_objects
    actual=next(item for item in attached if item.object.id=='teaching_held_bottle')
    validate_attachment(message_to_ordereddict(actual),message_to_ordereddict(geometry_attachment(geometry,None,None)))
    state=RobotState();state.is_diff=True;state.joint_state.name=model.names
    state.joint_state.position=[f['grasp_joints'][n] for n in model.names]
    def fk(s):
        p,r,_=model.fk_jacobian(dict(zip(s.joint_state.name,s.joint_state.position)))
        return DualQuaternion.from_pose(p,Rotation.from_matrix(r).as_quat())
    origin=dict(translation_m=fk(state).to_pose()[0],quaternion_xyzw=fk(state).to_pose()[1])
    q=GetStateValidity.Request();q.robot_state=state;q.group_name='ur_manipulator'
    initial=call(GetStateValidity,'/check_state_validity',q)
    if initial.valid or not initial.contacts:raise RuntimeError('Failed to reproduce tangent bottle/table collision')
    robot=SimpleNamespace(args=SimpleNamespace(mode='cartesian',frame='base_link',tool='tool0',group='ur_manipulator',validation_samples=100000),
        description=description(str(root/'tp_data/ur3e_calibration.yaml')),
        names=model.names,limits={n:(lo,hi,velocity*.01,.05) for n,(lo,hi,velocity) in model.limits.items()},
        call=lambda kind,name,request,timeout=15:call(kind,name,request),readiness=lambda:None,
        fk=fk,create_client=node.create_client)
    def wait(future,timeout):
        rclpy.spin_until_future_complete(node,future,timeout_sec=timeout)
        if not future.done() or future.exception():raise RuntimeError('Offline support RPC failed')
        return future.result()
    robot.wait=wait
    policy=SupportContact(origin,.01,geometry);enable_supported_lift(robot,policy)
    robot.valid_state(state)
    request=GetCartesianPath.Request();request.header.frame_id='base_link';request.group_name='ur_manipulator'
    request.link_name='tool0';request.start_state=state;request.max_step=.001;request.jump_threshold=2.
    pose=Pose();p=np.array(origin['translation_m'])+[0,0,.01];r=origin['quaternion_xyzw']
    pose.position.x,pose.position.y,pose.position.z=p
    pose.orientation.x,pose.orientation.y,pose.orientation.z,pose.orientation.w=r
    request.waypoints=[pose];request.avoid_collisions=True
    result=robot.call(GetCartesianPath,'/compute_cartesian_path',request,20)
    if result.error_code.val!=1 or result.fraction<1-1e-9:raise RuntimeError('Offline support path incomplete')
    fit_trajectory_dynamics(result.solution,robot.names,robot.limits,max_samples=100000)
    first=robot.validate_path(result.solution,state);second=robot.validate_path(result.solution,state)
    # A deeper table intersection must still fail with the same policy.
    deeper=copy.deepcopy(initial);deeper.contacts[0].depth=.0002
    try:policy.check_state(robot,state,deeper)
    except RuntimeError:pass
    else:raise RuntimeError('Deep support penetration was accepted')
    other=copy.deepcopy(initial);other.contacts[0].contact_body_1='unreviewed_obstacle'
    try:policy.check_state(robot,state,other)
    except RuntimeError:pass
    else:raise RuntimeError('Unrelated collision was accepted')
    # Saved-destination transport uses strict collisions, with no support policy.
    lifted=copy.deepcopy(state);lifted.joint_state.position=[f['lift_joints'][n] for n in model.names]
    position,quaternion=fk(lifted).to_pose()
    target,q=destination_pose(position,quaternion,geometry,scene['evidence']['marker_base_m'],.046,f['lift_pose'])
    transport=GetCartesianPath.Request();transport.header.frame_id='base_link';transport.group_name='ur_manipulator'
    transport.link_name='tool0';transport.start_state=lifted;transport.max_step=.001;transport.jump_threshold=2.
    waypoint=Pose();waypoint.position.x,waypoint.position.y,waypoint.position.z=target
    waypoint.orientation.x,waypoint.orientation.y,waypoint.orientation.z,waypoint.orientation.w=q
    transport.waypoints=[waypoint];transport.avoid_collisions=True
    transported=call(GetCartesianPath,'/compute_cartesian_path',transport)
    if transported.error_code.val!=1 or transported.fraction<1-1e-9:raise RuntimeError('Offline destination path incomplete')
    fit_trajectory_dynamics(transported.solution,robot.names,robot.limits,max_samples=100000)
    from ur_cartesian_tp.cli import Robot
    transport_first=Robot.validate_path(robot,transported.solution,lifted)
    transport_second=Robot.validate_path(robot,transported.solution,lifted)
    # A nonuniform time warp changes quintic interpolation, so validate the
    # resulting path independently through real FCL on both passes too.
    from ur_cartesian_tp.approach_timing import slow_approach
    from ur_cartesian_tp.validation import duration
    adaptive=copy.deepcopy(transported.solution)
    last_outside=0.;probe=copy.deepcopy(lifted)
    probe.joint_state.name=list(adaptive.joint_trajectory.joint_names)
    for point in adaptive.joint_trajectory.points:
        probe.joint_state.position=list(point.positions)
        if np.linalg.norm(np.asarray(fk(probe).to_pose()[0])-target)>.05:
            last_outside=duration(point)
    timing=slow_approach(adaptive,last_outside,4.)
    fit_trajectory_dynamics(adaptive,robot.names,robot.limits,max_samples=100000)
    adaptive_passes=[Robot.validate_path(robot,adaptive,lifted),Robot.validate_path(robot,adaptive,lifted)]
    # Release bookkeeping must produce one world bottle, not a detached copy
    # plus a second object with a different ID. No gripper commands are sent.
    from ur_vision_tp.lying_teach import attach_bottle,OBJECT,WORLD_OBJECT
    # The first-lift test deliberately injected 25 micrometres of penetration.
    # Release evidence must instead use the actual saved carry calibration.
    teaching_bytes=(root/'tp_data/vision/lying_bottle/teaching.json').read_bytes()
    teaching=json.loads(teaching_bytes)
    release_geometry=teaching['carry_geometry']
    for stage in ('place','retreat'):
        if not np.allclose(f[stage+'_pose']['translation_m'],teaching['points'][stage]['tool_pose']['translation_m'],rtol=0,atol=1e-9):
            raise RuntimeError('Release fixture changed; capture a new isolated baseline')
    release=copy.deepcopy(state);release.joint_state.position=[f['place_joints'][n] for n in model.names]
    query=GetPlanningScene.Request();query.components.components=(
        PlanningSceneComponents.WORLD_OBJECT_GEOMETRY|PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS)
    robot.scene_snapshot=lambda:message_to_ordereddict(call(GetPlanningScene,'/get_planning_scene',query).scene)
    attach_bottle(robot,None,None,remove=True,release_pose=fk(release).to_pose(),geometry=release_geometry)
    detached=robot.scene_snapshot()
    ids=[o['id'] for o in detached['world']['collision_objects']]
    if ids.count(OBJECT)!=1 or WORLD_OBJECT in ids:
        raise RuntimeError('Release produced duplicate/missing world bottle geometry')
    if any(o['object']['id']==OBJECT for o in detached['robot_state']['attached_collision_objects']):
        raise RuntimeError('Bottle remained attached after release')
    check=GetStateValidity.Request();check.robot_state=release;check.group_name='ur_manipulator'
    release_result=call(GetStateValidity,'/check_state_validity',check)
    release_contacts=[dict(first=c.contact_body_1,second=c.contact_body_2,depth_mm=c.depth*1000) for c in release_result.contacts]
    print('RELEASE MODEL DIAGNOSTIC (not a full-cycle success): '+json.dumps(release_contacts),flush=True)
    # Compare an explicitly UNVERIFIED manufacturer-based finger candidate.
    # This scene is isolated and is never copied into the real robot domain.
    from ur_vision_tp.gripper_candidate import build as finger_candidate
    from ur_vision_tp.scene_setup import scene_diff
    candidate=finger_candidate(json.loads((root/'tp_data/vision/search/generated_scene.json').read_text()),
                               json.loads((root/'src/ur_vision_tp/config/grasp_tcp.json').read_text()))
    query.components.components|=PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
    matrix=call(GetPlanningScene,'/get_planning_scene',query).scene.allowed_collision_matrix
    update=ApplyPlanningScene.Request();update.scene=scene_diff(candidate,matrix)
    if not call(ApplyPlanningScene,'/apply_planning_scene',update).success:
        raise RuntimeError('Isolated finger candidate scene failed')
    candidate_result=call(GetStateValidity,'/check_state_validity',check)
    candidate_contacts=[dict(first=c.contact_body_1,second=c.contact_body_2,depth_mm=c.depth*1000) for c in candidate_result.contacts]
    print('UNVERIFIED FINGER CANDIDATE RELEASE DIAGNOSTIC: '+json.dumps(candidate_contacts),flush=True)
    # FCL reports the shared assembly ID, hiding which primitive intersects.
    # Isolate each primitive in this hardware-free diagnostic only. These
    # reduced scenes are never execution approvals; restore the full assembly
    # even if a diagnostic request fails. Do not edit the ACM or bottle shape.
    component_contacts=[]
    try:
        assembly=next(a for a in candidate['attached'] if a['id']=='tool_search_assembly')
        for component in assembly['components']:
            isolated=copy.deepcopy(candidate)
            next(a for a in isolated['attached'] if a['id']=='tool_search_assembly')['components']=[component]
            part_update=ApplyPlanningScene.Request();part_update.scene=scene_diff(isolated,matrix)
            if not call(ApplyPlanningScene,'/apply_planning_scene',part_update).success:
                raise RuntimeError('Isolated component diagnostic scene failed')
            result_part=call(GetStateValidity,'/check_state_validity',check)
            component_contacts.append(dict(component=component['name'],valid=result_part.valid,
                contacts=[dict(first=c.contact_body_1,second=c.contact_body_2,depth_mm=c.depth*1000)
                          for c in result_part.contacts]))
    finally:
        if not call(ApplyPlanningScene,'/apply_planning_scene',update).success:
            raise RuntimeError('Failed to restore complete offline candidate assembly')
    print('PER-COMPONENT RELEASE DIAGNOSTIC: '+json.dumps(component_contacts),flush=True)
    # Compare the reported-dimension fingers with the measured narrow cap.
    # This is still a proposal: do not activate either model in the live domain.
    from ur_vision_tp.gripper_candidate import build_measured
    from ur_vision_tp.bottle_profile import components as bottle_components
    from ur_vision_tp.scene_setup import primitive,message_pose
    measured=build_measured(json.loads((root/'tp_data/vision/search/generated_scene.json').read_text()),
                            json.loads((root/'src/ur_vision_tp/config/grasp_tcp.json').read_text()))
    profile=bottle_components(release_geometry,json.loads((root/'src/ur_vision_tp/config/lying_bottle_task.json').read_text()))
    measured_update=ApplyPlanningScene.Request();measured_update.scene=scene_diff(measured,matrix)
    from moveit_msgs.msg import CollisionObject
    bottle=CollisionObject();bottle.id=OBJECT;bottle.header.frame_id='base_link';bottle.operation=bottle.ADD
    tool_position,tool_quaternion=fk(release).to_pose()
    tool=np.eye(4);tool[:3,:3]=Rotation.from_quat(tool_quaternion).as_matrix();tool[:3,3]=tool_position
    for part in profile:
        bottle.primitives.append(primitive(part['primitive'],part['dimensions_m']))
        bottle.primitive_poses.append(message_pose(tool@np.array(part['T_tool0_shape'])))
    measured_update.scene.world.collision_objects.append(bottle)
    if not call(ApplyPlanningScene,'/apply_planning_scene',measured_update).success:
        raise RuntimeError('Isolated measured finger/cap scene failed')
    measured_result=call(GetStateValidity,'/check_state_validity',check)
    measured_contacts=[dict(first=c.contact_body_1,second=c.contact_body_2,depth_mm=c.depth*1000)
                       for c in measured_result.contacts]
    print('MEASURED FINGER/CAP RELEASE DIAGNOSTIC: '+json.dumps(measured_contacts),flush=True)
    # Resolve shoulder interference by proposing a bounded REAL tool motion.
    # Keep the world bottle at exactly the same placement. The new pickup
    # target must use the same local offset and adjusted carry calibration.
    from ur_vision_tp.grasp_clearance import propose,shift_pose
    correction=propose(release_geometry,json.loads((root/'src/ur_vision_tp/config/lying_bottle_task.json').read_text()),measured)
    from ur_cartesian_tp.cli import pose_data
    corrected_pose=shift_pose(pose_data(fk(release)),correction['delta_tool_m'])
    # Keep the recorded joint branch. Unconstrained service IK may return a
    # distant equivalent posture even for a 6 mm displacement. A local solve
    # proposes joints only; exact FK and real FCL below remain mandatory.
    from scipy.optimize import least_squares
    initial_joints=np.asarray(release.joint_state.position)
    goal_rotation=Rotation.from_quat(corrected_pose['quaternion_xyzw'])
    def residual(joints):
        probe=copy.deepcopy(release);probe.joint_state.position=joints.tolist()
        position,quaternion=fk(probe).to_pose()
        return np.r_[np.asarray(position)-corrected_pose['translation_m'],
                     .1*(goal_rotation.inv()*Rotation.from_quat(quaternion)).as_rotvec()]
    lower=np.maximum(initial_joints-.25,[model.limits[n][0] for n in model.names])
    upper=np.minimum(initial_joints+.25,[model.limits[n][1] for n in model.names])
    solved=least_squares(residual,initial_joints,bounds=(lower,upper),
                         xtol=1e-12,ftol=1e-12,gtol=1e-12,max_nfev=200)
    if not solved.success:raise RuntimeError('Local IK failed for capward corrected release proposal')
    corrected_release=copy.deepcopy(release)
    corrected_release.joint_state.position=solved.x.tolist()
    if max(abs(a-b) for a,b in zip(corrected_release.joint_state.position,release.joint_state.position))>.25:
        raise RuntimeError('Correction IK changed joint branch')
    check.robot_state=corrected_release
    corrected_result=call(GetStateValidity,'/check_state_validity',check)
    if not corrected_result.valid:raise RuntimeError('Corrected release still collides')
    from ur_cartesian_tp.dual_quaternion import pose_error
    errors=pose_error(fk(corrected_release),DualQuaternion.from_pose(corrected_pose['translation_m'],corrected_pose['quaternion_xyzw']))
    if errors[0]>.001 or errors[1]>np.radians(.2):raise RuntimeError('Correction IK endpoint mismatch')
    corrected_retreat_pose=shift_pose(f['retreat_pose'],correction['delta_tool_m'])
    corrected_request=GetCartesianPath.Request();corrected_request.header.frame_id='base_link'
    corrected_request.group_name='ur_manipulator';corrected_request.link_name='tool0'
    corrected_request.start_state=corrected_release;corrected_request.max_step=.001;corrected_request.jump_threshold=2.
    end=Pose();end.position.x,end.position.y,end.position.z=corrected_retreat_pose['translation_m']
    end.orientation.x,end.orientation.y,end.orientation.z,end.orientation.w=corrected_retreat_pose['quaternion_xyzw']
    corrected_request.waypoints=[end];corrected_request.avoid_collisions=True
    corrected_path=call(GetCartesianPath,'/compute_cartesian_path',corrected_request)
    if corrected_path.error_code.val!=1 or corrected_path.fraction<1-1e-9:
        raise RuntimeError('Corrected retreat proposal is incomplete')
    fit_trajectory_dynamics(corrected_path.solution,robot.names,robot.limits,max_samples=100000)
    corrected_samples=[Robot.validate_path(robot,corrected_path.solution,corrected_release),
                       Robot.validate_path(robot,corrected_path.solution,corrected_release)]
    print('CORRECTED RELEASE/RETREAT PROPOSAL: '+json.dumps(dict(shift_m=correction['shift_m'],
        release_valid=corrected_result.valid,retreat_fraction=corrected_path.fraction,samples=corrected_samples)),flush=True)
    # Never label a colliding start as a validated retreat. If it is valid,
    # check every interpolated sample of the actual taught retreat with FCL.
    retreat_samples=None
    if measured_result.valid:
        check.robot_state=release
        retreat=GetCartesianPath.Request();retreat.header.frame_id='base_link';retreat.group_name='ur_manipulator'
        retreat.link_name='tool0';retreat.start_state=release;retreat.max_step=.001;retreat.jump_threshold=2.
        end=Pose();ep=f['retreat_pose']
        end.position.x,end.position.y,end.position.z=ep['translation_m']
        end.orientation.x,end.orientation.y,end.orientation.z,end.orientation.w=ep['quaternion_xyzw']
        retreat.waypoints=[end];retreat.avoid_collisions=True
        path=call(GetCartesianPath,'/compute_cartesian_path',retreat)
        if path.error_code.val==1 and path.fraction>=1-1e-9:
            fit_trajectory_dynamics(path.solution,robot.names,robot.limits,max_samples=100000)
            retreat_samples=[Robot.validate_path(robot,path.solution,release),Robot.validate_path(robot,path.solution,release)]
    attach_bottle(robot,None,None,geometry=geometry)
    restored=robot.scene_snapshot()
    if any(o['id']==OBJECT for o in restored['world']['collision_objects']):
        raise RuntimeError('Reattachment left a stale world bottle')
    if getattr(robot,'validity_client',None) is not None:node.destroy_client(robot.validity_client)
    import hashlib
    return dict(initial_contact_depth_mm=[c.depth*1000 for c in initial.contacts],
        path_fraction=result.fraction,first_pass_samples=first,second_pass_samples=second,
        deep_contact_rejected=True,other_contact_rejected=True,attachment_roundtrip_verified=True,
        destination_fraction=transported.fraction,destination_strict_samples=[transport_first,transport_second],
        adaptive_timing=timing,adaptive_strict_samples=adaptive_passes,
        release_single_object_verified=True,release_valid=release_result.valid,
        release_contacts=release_contacts,candidate_release_valid=candidate_result.valid,
        candidate_release_contacts=candidate_contacts,candidate_physical_review_required=True,
        candidate_component_diagnostics=component_contacts,
        measured_finger_cap_release_valid=measured_result.valid,
        measured_finger_cap_contacts=measured_contacts,measured_retreat_samples=retreat_samples,
        capward_correction=correction,corrected_release_valid=corrected_result.valid,
        corrected_release_pose=corrected_pose,corrected_retreat_pose=corrected_retreat_pose,
        corrected_retreat_fraction=corrected_path.fraction,corrected_retreat_samples=corrected_samples,
        release_teaching_sha256=hashlib.sha256(teaching_bytes).hexdigest(),
        full_cycle_validated=False,robot_motion=False)
