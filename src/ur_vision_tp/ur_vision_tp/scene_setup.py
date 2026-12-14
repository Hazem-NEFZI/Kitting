"""Export, install and explicitly review a conservative MoveIt scene. No motion."""
import copy
import fcntl
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .scene_geometry import TABLE_ID, TOOL_ID, load_scene_model_inputs
from .search_execution import geometry_hash, scene_contract_draft, validate_scene_contract


def message_pose(transform):
    from geometry_msgs.msg import Pose
    from scipy.spatial.transform import Rotation
    from .tracking import checked_transform
    transform=checked_transform(transform)
    result=Pose()
    result.position.x,result.position.y,result.position.z=map(float,transform[:3,3])
    result.orientation.x,result.orientation.y,result.orientation.z,result.orientation.w=map(float,Rotation.from_matrix(transform[:3,:3]).as_quat())
    return result


def primitive(shape, dimensions):
    from shape_msgs.msg import SolidPrimitive
    result=SolidPrimitive()
    sizes={'box':3,'cylinder':2}
    values=np.asarray(dimensions,float)
    if shape not in sizes or values.shape!=(sizes[shape],) or not np.isfinite(values).all() or np.any(values<=0):
        raise ValueError('Invalid collision primitive')
    result.type={'box':SolidPrimitive.BOX,'cylinder':SolidPrimitive.CYLINDER}[shape]
    result.dimensions=values.tolist()
    return result


def collision_matrix_with_base_mount(existing):
    """Preserve all entries; allow table contact with the stationary base only."""
    from moveit_msgs.msg import AllowedCollisionEntry
    result=copy.deepcopy(existing)
    if len(result.entry_values)!=len(result.entry_names) or any(len(row.enabled)!=len(result.entry_names) for row in result.entry_values):
        raise ValueError('Malformed allowed collision matrix')
    for name in (TABLE_ID,'base_link','base_link_inertia'):
        if name not in result.entry_names:
            result.entry_names.append(name)
            for row in result.entry_values:row.enabled.append(False)
            row=AllowedCollisionEntry();row.enabled=[False]*len(result.entry_names)
            result.entry_values.append(row)
    index=result.entry_names.index(TABLE_ID)
    for name in ('base_link','base_link_inertia'):
        other=result.entry_names.index(name)
        result.entry_values[index].enabled[other]=True
        result.entry_values[other].enabled[index]=True
    return result


def scene_diff(model, existing_matrix):
    from moveit_msgs.msg import PlanningScene, CollisionObject, AttachedCollisionObject, ObjectColor
    result=PlanningScene();result.is_diff=True;result.robot_state.is_diff=True
    result.name='student_kitting_conservative_workspace'
    for data in model['world']:
        obj=CollisionObject();obj.id=data['id'];obj.header.frame_id=data['frame']
        obj.pose.orientation.w=1.;obj.operation=CollisionObject.ADD
        obj.primitives=[primitive(data['primitive'],data['dimensions_m'])]
        obj.primitive_poses=[message_pose(data['T_frame_shape'])]
        result.world.collision_objects.append(obj)
    for data in model['attached']:
        obj=AttachedCollisionObject();obj.link_name=data['link_name'];obj.touch_links=data['touch_links']
        obj.object.id=data['id'];obj.object.header.frame_id=data['link_name']
        obj.object.pose.orientation.w=1.;obj.object.operation=CollisionObject.ADD
        for component in data['components']:
            obj.object.primitives.append(primitive(component['primitive'],component['dimensions_m']))
            obj.object.primitive_poses.append(message_pose(component['T_tool0_shape']))
        result.robot_state.attached_collision_objects.append(obj)
    result.allowed_collision_matrix=collision_matrix_with_base_mount(existing_matrix)
    for name,values in ((TABLE_ID,(.2,.7,.3,.35)),(TOOL_ID,(1.,.65,.15,.6))):
        color=ObjectColor();color.id=name
        color.color.r,color.color.g,color.color.b,color.color.a=values
        result.object_colors.append(color)
    return result


def validate_model_in_scene(robot, model):
    """Compare actual primitive dimensions/poses, not just object IDs."""
    from moveit_msgs.srv import GetPlanningScene
    from moveit_msgs.msg import PlanningSceneComponents
    request=GetPlanningScene.Request()
    request.components.components=(PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS |
        PlanningSceneComponents.WORLD_OBJECT_GEOMETRY | PlanningSceneComponents.ALLOWED_COLLISION_MATRIX)
    actual=robot.call(GetPlanningScene,'/get_planning_scene',request).scene
    expected=scene_diff(model,actual.allowed_collision_matrix)
    worlds={o.id:o for o in actual.world.collision_objects}
    attachments={o.object.id:o for o in actual.robot_state.attached_collision_objects}
    def pose_matrix(pose):
        from scipy.spatial.transform import Rotation
        quat=np.array([pose.orientation.x,pose.orientation.y,pose.orientation.z,pose.orientation.w])
        if not np.isfinite(quat).all() or not np.isclose(np.linalg.norm(quat),1.,atol=1e-6):
            raise ValueError('Invalid pose returned by MoveIt')
        matrix=np.eye(4);matrix[:3,:3]=Rotation.from_quat(quat).as_matrix()
        matrix[:3,3]=[pose.position.x,pose.position.y,pose.position.z]
        return matrix
    def same_object(a,b):
        if len(a.primitives)!=len(b.primitives) or len(a.primitive_poses)!=len(b.primitive_poses) or a.meshes or a.planes:
            return False
        frame=np.eye(4)
        if a.header.frame_id!=b.header.frame_id:
            from rclpy.time import Time
            deadline=time.monotonic()+2.
            while True:
                try:
                    tf=robot.buffer.lookup_transform(b.header.frame_id,a.header.frame_id,Time()).transform
                    break
                except Exception as error:
                    if time.monotonic()>deadline:raise ValueError('Cannot resolve collision object frame') from error
                    robot.spin_for(.02)
            from geometry_msgs.msg import Pose
            pose=Pose();pose.position.x=tf.translation.x;pose.position.y=tf.translation.y;pose.position.z=tf.translation.z
            pose.orientation=tf.rotation;frame=pose_matrix(pose)
        for ap,bp,at,bt in zip(a.primitives,b.primitives,a.primitive_poses,b.primitive_poses):
            if ap.type!=bp.type or len(ap.dimensions)!=len(bp.dimensions) or not np.allclose(ap.dimensions,bp.dimensions,atol=1e-9,rtol=0):return False
            if not np.allclose(frame@pose_matrix(a.pose)@pose_matrix(at),pose_matrix(b.pose)@pose_matrix(bt),atol=1e-8,rtol=0):return False
        return True
    for obj in expected.world.collision_objects:
        if obj.id not in worlds or not same_object(worlds[obj.id],obj):
            raise ValueError('Generated table geometry is not installed unchanged; apply and review the scene again')
    for obj in expected.robot_state.attached_collision_objects:
        saved=attachments.get(obj.object.id)
        if saved is None or saved.link_name!=obj.link_name or set(saved.touch_links)!=set(obj.touch_links) or not same_object(saved.object,obj.object):
            raise ValueError('Generated mounted-tool geometry is not installed unchanged; apply and review the scene again')


def state_check(robot, state):
    from moveit_msgs.srv import GetStateValidity
    request=GetStateValidity.Request();request.robot_state=state;request.group_name=robot.args.group
    result=robot.call(GetStateValidity,'/check_state_validity',request,10)
    return dict(valid=bool(result.valid),contacts=[dict(first=c.contact_body_1,second=c.contact_body_2,depth_m=c.depth) for c in result.contacts])


def file_hashes(paths):
    return {str(Path(path).expanduser().resolve()):hashlib.sha256(Path(path).expanduser().read_bytes()).hexdigest() for path in paths}


def reusable_review(model, contract, live_scene):
    """Reuse actual operator review only for identical model, inputs and live solids."""
    if contract.get('generated_model_sha256')!=geometry_hash(model):return False
    try:
        validate_scene_contract(live_scene,contract)
        current=scene_contract_draft(live_scene)
        return all(current[k]==contract.get(k) for k in ('world_geometry_sha256','attached_geometry_sha256'))
    except (ValueError,OSError,KeyError,TypeError):return False


def reviewed_geometry(contract, draft, explicit_review=False):
    """Only an explicit new review may bind a contract to changed live solids."""
    keys=('world_geometry_sha256','attached_geometry_sha256')
    changed=any(draft[k]!=contract.get(k) for k in keys)
    if changed and not explicit_review:
        raise ValueError('Collision geometry changed since review; inspect the scene again')
    result=copy.deepcopy(contract)
    if changed:
        for key in (*keys,'table_object_ids','fixture_object_ids','tool_attachment_ids'):
            result[key]=copy.deepcopy(draft[key])
        result['environment_verified']=False
        result['measurement_notes']=''
    return result


def main(args):
    from .kitting_trials import write_json
    if args.apply and args.approve_reviewed:
        raise ValueError('Apply first, inspect RViz, then approve in a separate invocation')
    if args.approve_reviewed and not args.cleared_table:
        raise ValueError('Reviewed approval requires --cleared-table: the whole recovery/search swept volume must be clear')
    paths=(args.measurements,args.candidate,args.tcp_file,args.camera_reference)
    protected={Path(path).expanduser().resolve() for path in paths}
    for name in ('calibration_file','search_view'):
        if hasattr(args,name):protected.add(Path(getattr(args,name)).expanduser().resolve())
    outputs=[args.output]
    if hasattr(args,'scene_contract'):outputs.append(args.scene_contract)
    resolved=[Path(path).expanduser().resolve() for path in outputs]
    if len(set(resolved))!=len(resolved) or any(path in protected for path in resolved):
        raise ValueError('Model/contract output paths must be distinct and cannot overwrite measurements, calibration, TCP or search views')
    model=load_scene_model_inputs(*paths,tabletop_z_m=args.tabletop_z_m,
        margin_m=args.margin_mm/1000,connector_margin_m=args.connector_margin_mm/1000)
    model['input_files_sha256']=file_hashes(paths)
    if not args.apply and not args.approve_reviewed:
        args.output.parent.mkdir(parents=True,exist_ok=True);write_json(args.output,model)
        print('OFFLINE MODEL ONLY: no ROS initialization, arm commands or gripper I/O.')
        print('Saved collision geometry: '+str(args.output))
        print('Table cylinder radius %.0f mm; conservative gripper radius %.1f mm; padded D435 transformed through saved hand-eye calibration.' % (model['world'][0]['dimensions_m'][1]*1000,model['attached'][0]['components'][0]['dimensions_m'][1]*1000))
        return 0
    import rclpy
    from moveit_msgs.srv import ApplyPlanningScene,GetPlanningScene
    from moveit_msgs.msg import PlanningSceneComponents
    from ur_cartesian_tp import cli
    robot=None;locks=[];initialized=False
    try:
        for name in ('velocity.lock','motion.lock'):
            path=args.data_dir/name;path.parent.mkdir(parents=True,exist_ok=True)
            lock=path.open('a');locks.append(lock);fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        options=cli.parser().parse_args(['--calibration-file',str(args.calibration_file),'status'])
        rclpy.init(args=[]);initialized=True;robot=cli.Robot(options)
        robot.spin_for(2);robot.discover_model();robot.require_calibration()
        from ur_velocity_tp.model import description
        candidate=json.loads(args.candidate.read_text())
        if hashlib.sha256(description(str(args.calibration_file.expanduser().resolve())).encode()).hexdigest()!=candidate['model_sha256']:
            raise ValueError('Hand-eye calibration does not match the configured robot model')
        start,_,joints=robot.stationary()
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.scene_contract.parent.mkdir(parents=True,exist_ok=True)
        preserve_review=False
        if args.apply and args.scene_contract.is_file() and args.output.is_file():
            previous=json.loads(args.scene_contract.read_text())
            installed=json.loads(args.output.read_text())
            if geometry_hash(installed)==geometry_hash(model) and reusable_review(model,previous,robot.scene_snapshot()):
                validate_model_in_scene(robot,model)
                preserve_review=True
        if args.apply and not preserve_review:
            # Invalidate approval before any scene mutation, including failed applies.
            write_json(args.scene_contract,dict(schema=1,environment_verified=False,
                measurement_notes='',reason='Scene geometry setup started; review required'))
            request=GetPlanningScene.Request();request.components.components=PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
            matrix=robot.call(GetPlanningScene,'/get_planning_scene',request).scene.allowed_collision_matrix
            request=ApplyPlanningScene.Request();request.scene=scene_diff(model,matrix)
            if not robot.call(ApplyPlanningScene,'/apply_planning_scene',request,15).success:
                raise RuntimeError('MoveIt rejected the scene update')
            validate_model_in_scene(robot,model)
            write_json(args.output,model)
            draft=scene_contract_draft(robot.scene_snapshot())
            draft.update(generated_model_sha256=geometry_hash(model),generated_model_path=str(args.output.resolve()),
                input_files_sha256=dict(model['input_files_sha256'],**file_hashes([args.output])),
                workspace_policy=model['workspace_policy'],workspace_cleared=False,
                generation_assumptions=model['assumptions'],generation_margins_m=model['margins_m'])
            write_json(args.scene_contract,draft)
            print('Collision geometry installed in MoveIt. No arm commands or gripper I/O.')
            print('Review table height, gripper, camera, bridge and connector reserves in RViz. Approval is still false.')
        else:
            installed=json.loads(args.output.read_text())
            contract=json.loads(args.scene_contract.read_text())
            if geometry_hash(installed)!=geometry_hash(model) or contract.get('generated_model_sha256')!=geometry_hash(model):
                raise ValueError('Model inputs changed since installation; apply and review again')
            validate_model_in_scene(robot,model)
            draft=scene_contract_draft(robot.scene_snapshot())
            contract=reviewed_geometry(contract,draft,explicit_review=args.approve_reviewed)
        diagnostics=dict(current_state=state_check(robot,start))
        view=json.loads(args.search_view.read_text())
        target=copy.deepcopy(start);target.joint_state.name=list(robot.names)
        target.joint_state.position=[view['joints'][n] for n in robot.names]
        target.joint_state.velocity=[];target.joint_state.effort=[]
        diagnostics['search_centre']=state_check(robot,target)
        write_json(args.output.with_name(args.output.stem+'_state_checks.json'),diagnostics)
        print('Current/search-centre collision checks: '+json.dumps(diagnostics))
        if preserve_review:
            if not all(check['valid'] for check in diagnostics.values()):raise ValueError('Current/search state is invalid; no motion authorized')
            print('Scene and calibration unchanged: saved operator review preserved. No scene mutation or robot motion.')
        if args.approve_reviewed:
            if not all(check['valid'] for check in diagnostics.values()):
                raise ValueError('Current or search-centre state collides in the configured scene; inspect contacts before approval')
            # Explicit flag attests review; never inferred from a successful apply.
            contract.update(environment_verified=True,workspace_cleared=True,
                measurement_notes='Operator explicitly confirmed the generated table/tool/camera model matches the physical setup, including tabletop frame and secured cables, and confirmed the complete recovery/search swept volume is cleared.')
            validate_scene_contract(robot.scene_snapshot(),contract)
            write_json(args.scene_contract,contract)
            print('Reviewed cleared-workspace contract saved. No arm commands or gripper I/O.')
        print('Model: '+str(args.output)+'; scene contract: '+str(args.scene_contract))
        return 0
    finally:
        if robot is not None:robot.destroy_node()
        if initialized and rclpy.ok():rclpy.shutdown()
        for lock in locks:lock.close()
