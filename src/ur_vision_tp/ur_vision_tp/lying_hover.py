"""Supervised lying-bottle hover validation. Never sends gripper I/O or descends."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

from .lying_auto import ROOT,CANDIDATE,validated_scene


def reobserve(args,model,candidate,reference,expected):
    import rclpy
    from cv_bridge import CvBridge
    from .tracking import TrackingReader,checked_transform
    from .acquisition import stamp_ns,validate_pair
    from .lying_detection import candidates,reconstruct
    from .search_memory import SceneMemory
    node=TrackingReader(args.image_topic,args.info_topic,model.names)
    mount=checked_transform(candidate['T_tool0_camera']);memory=SceneMemory();last=None
    marker_memory=SceneMemory()
    refresh_marker=getattr(args,'refresh_marker',False)
    marker_ready=not refresh_marker
    bridge=CvBridge();deadline=time.monotonic()+8;reason='Waiting for stationary bottle observations'
    try:
        while time.monotonic()<deadline:
            rclpy.spin_once(node,timeout_sec=.02)
            if node.last_pair is None:continue
            image,info,cal=node.last_pair;stamp=stamp_ns(image.header)
            if stamp==last:continue
            last=stamp
            try:
                validate_pair(image,info,node.get_clock().now().nanoseconds,max_age=.12)
                if cal.to_dict()!=candidate['camera_calibration']:raise RuntimeError('Camera calibration changed')
                q,_=node.measured_at(stamp);p,r,_=model.fk_jacobian(q)
                tool=np.eye(4);tool[:3,:3]=r;tool[:3,3]=p;camera=tool@mount
                frame=bridge.imgmsg_to_cv2(image,'bgr8')
                if refresh_marker and not marker_ready:
                    from .markers import detect
                    from .marker_plane import resolve_horizontal_marker
                    markers=[m for m in detect(frame,cal,'DICT_4X4_50',.079,target_ids={0}) if m['id']==0]
                    if len(markers)!=1:
                        raise ValueError('Saved poses retained; show destination marker 0 to refresh its expired observation')
                    fit=resolve_horizontal_marker(markers[0],cal,camera)
                    point=fit['T_base_marker'][:3,3]
                    if np.linalg.norm(point-np.asarray(reference))>.006:
                        raise RuntimeError('Destination moved; saved poses retained, restart search to update the scene')
                    marker_memory.add('marker',point,stamp,time.time(),{})
                    if 'marker' not in marker_memory.entries:continue
                    reference=marker_memory.entries['marker']['position_base_m']
                    marker_ready=True
                    print('Saved destination confirmed by 20 fresh observations.',flush=True)
                proposals=candidates(frame,-camera[2,2])
                if len(proposals)!=1:raise ValueError('Need one lying bottle with an unambiguous cap end')
                scene=reconstruct(proposals[0],cal,camera,reference)
                if np.linalg.norm(np.array(scene['cap_face_centre_base_m'])-expected['cap_face_centre_base_m'])>.006 or np.dot(scene['bottom_to_cap_axis_base'],expected['bottom_to_cap_axis_base'])<np.cos(np.radians(3)):
                    raise RuntimeError('Bottle moved or changed posture; restart the automatic mission')
                scene['detection']='automatic_known_bottle_silhouette'
                scene['evidence']=dict(joints=q,T_base_camera=camera.tolist(),image_stamp_ns=stamp,
                    calibration=cal.to_dict(),candidate_sha256=hashlib.sha256(args.candidate.read_bytes()).hexdigest(),
                    marker_base_m=reference,diagnostic_marker_fit=False)
                memory.add('bottle',scene['cap_face_centre_base_m'],stamp,time.time(),
                           dict(posture='lying',lying_scene=scene))
                if 'bottle' in memory.entries:return scene
            except ValueError as error:reason=str(error)
        raise ValueError('Fresh lying-bottle confirmation failed: '+reason)
    finally:node.destroy_node()


def destination_bound(scene,config):
    """All-yaw square-box bound, padded 5 mm radially and 3 mm above cover."""
    dimensions=np.asarray(config['box_outside_mm'],float)
    height=float(config['placement_support_height_mm'])/1000
    marker=np.asarray(scene['evidence']['marker_base_m'],float)
    support=float(scene['marker_support_mm'])/1000
    if dimensions.shape!=(2,) or marker.shape!=(3,) or not np.isfinite(np.r_[dimensions,marker,height,support]).all():
        raise ValueError('Invalid destination dimensions or marker pose')
    if np.any(dimensions<50) or np.any(dimensions>300) or not .01<=height<=.3 or not 0<=support<=.02:
        raise ValueError('Destination geometry outside configured envelope')
    table=marker[2]-support
    return dict(height_m=height+.005,radius_m=float(np.linalg.norm(dimensions)/2000+.005),
                centre_m=[float(marker[0]),float(marker[1]),float(table+(height+.005)/2-.002)])


def bound_contains_destination(existing, required, base_from_frame=None):
    """Retain a padded bound if it still contains the measured physical box."""
    try:
        frame=existing['header']['frame_id']
        if frame!='base_link' and base_from_frame is None:return False
        primitive=existing['primitives'][0];pose=existing['primitive_poses'][0]
        if len(existing['primitives'])!=1 or primitive['type']!=3:return False
        from scipy.spatial.transform import Rotation
        def matrix(value):
            result=np.eye(4);q=value['orientation'];p=value['position']
            result[:3,:3]=Rotation.from_quat([q[k] for k in ('x','y','z','w')]).as_matrix()
            result[:3,3]=[p[k] for k in ('x','y','z')]
            return result
        transform=matrix(pose)
        if 'pose' in existing:transform=matrix(existing['pose'])@transform
        if frame!='base_link':transform=np.asarray(base_from_frame)@transform
        if not np.allclose(transform[:3,:3],np.eye(3),atol=1e-8):return False
        orientation=pose['orientation']
        if any(abs(orientation[k])>1e-8 for k in ('x','y','z')) or abs(abs(orientation['w'])-1)>1e-8:return False
        height,radius=primitive['dimensions'];position=pose['position']
        centre=transform[:3,3]
        target=np.asarray(required['centre_m'],float)
        if not np.isfinite(np.r_[centre,target,height,radius]).all():return False
        # Keep at least 1 mm clearance beyond the physical square's circumcircle.
        radial=np.linalg.norm(centre[:2]-target[:2])+required['radius_m']-.004
        physical_top=target[2]+required['height_m']/2-.002
        bottom=target[2]-required['height_m']/2
        return bool(radius>=radial and centre[2]+height/2>=physical_top and centre[2]-height/2<=bottom+.001)
    except (KeyError,IndexError,TypeError,ValueError):return False


def read_destination_scene(client, request, spin, clock=time.monotonic):
    """Retry only the idempotent scene read; never retry motion or scene writes."""
    for attempt,timeout in enumerate((3.,5.)):
        future=client.call_async(request)
        deadline=clock()+timeout
        while not future.done() and clock()<deadline:
            spin(timeout_sec=.02)
        if future.done():
            if future.exception():raise RuntimeError('Destination geometry read failed: '+str(future.exception()))
            result=future.result()
            if result is None:raise RuntimeError('Destination geometry read returned no scene')
            return result
        future.cancel()
        if attempt==0:print('MoveIt scene read delayed; retrying read-only request once.',flush=True)
    raise RuntimeError('Destination geometry read timed out after retry; check MoveIt is responsive. Saved poses retained; no hover motion sent')


def install_destination_bound(scene,config):
    """Add a conservative all-yaw box/cover obstacle; no arm or I/O commands."""
    import rclpy
    from rclpy.node import Node
    from moveit_msgs.msg import CollisionObject
    from moveit_msgs.srv import ApplyPlanningScene,GetPlanningScene
    from moveit_msgs.msg import PlanningSceneComponents
    from rosidl_runtime_py.convert import message_to_ordereddict
    from shape_msgs.msg import SolidPrimitive
    from geometry_msgs.msg import Pose
    bound=destination_bound(scene,config)
    node=Node('lying_hover_destination_bound')
    from rclpy.executors import SingleThreadedExecutor
    executor=SingleThreadedExecutor();executor.add_node(node)
    try:
        from tf2_ros import Buffer,TransformListener
        from scipy.spatial.transform import Rotation
        reader=node.create_client(GetPlanningScene,'/get_planning_scene')
        if not reader.wait_for_service(timeout_sec=3.):raise RuntimeError('Planning-scene service unavailable')
        query=GetPlanningScene.Request();query.components.components=PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        snapshot=read_destination_scene(reader,query,executor.spin_once)
        buffer=Buffer();listener=TransformListener(buffer,node)
        for existing in snapshot.scene.world.collision_objects:
            if existing.id!='lying_destination_cover_bound':continue
            base_from_frame=None
            if existing.header.frame_id!='base_link':
                deadline=time.monotonic()+3
                while time.monotonic()<deadline:
                    executor.spin_once(timeout_sec=.02)
                    if buffer.can_transform('base_link',existing.header.frame_id,rclpy.time.Time()):break
                tf=buffer.lookup_transform('base_link',existing.header.frame_id,rclpy.time.Time()).transform
                base_from_frame=np.eye(4);q=tf.rotation
                base_from_frame[:3,:3]=Rotation.from_quat([q.x,q.y,q.z,q.w]).as_matrix()
                base_from_frame[:3,3]=[tf.translation.x,tf.translation.y,tf.translation.z]
            if bound_contains_destination(message_to_ordereddict(existing),bound,base_from_frame):
                print('Existing destination collision bound still contains the box; preserving reviewed geometry.',flush=True)
                return
        client=node.create_client(ApplyPlanningScene,'/apply_planning_scene')
        if not client.wait_for_service(timeout_sec=3.):raise RuntimeError('Planning-scene service unavailable')
        obstacle=CollisionObject();obstacle.header.frame_id='base_link';obstacle.id='lying_destination_cover_bound'
        obstacle.operation=CollisionObject.ADD
        primitive=SolidPrimitive();primitive.type=SolidPrimitive.CYLINDER
        primitive.dimensions=[bound['height_m'],bound['radius_m']]
        pose=Pose();pose.position.x,pose.position.y,pose.position.z=bound['centre_m']
        pose.orientation.w=1.;obstacle.primitives=[primitive];obstacle.primitive_poses=[pose]
        request=ApplyPlanningScene.Request();request.scene.is_diff=True;request.scene.world.collision_objects=[obstacle]
        future=client.call_async(request);executor.spin_until_future_complete(future,timeout_sec=5.)
        if not future.done():future.cancel();raise RuntimeError('Destination geometry update timed out')
        if future.exception() or not future.result().success:raise RuntimeError('Destination geometry update failed')
    finally:
        executor.remove_node(node);executor.shutdown();node.destroy_node()


def corrected_hover_position(stage, config):
    """Apply an explicit base-frame hover trial offset without altering perception."""
    offset=np.asarray(config.get('hover_offset_base_mm',[0,0,0]),float)
    if offset.shape!=(3,) or not np.isfinite(offset).all() or np.linalg.norm(offset)>10:
        raise ValueError('Hover trial offset must be a finite base-frame vector within 10 mm')
    return np.asarray(stage['grasp_position_m'],float)+offset/1000


def hover_jaw_axes(config):
    selected=config.get('hover_jaw_axis')
    if selected is None:return ('x','y','x_reversed','y_reversed')
    if selected not in ('x','y','x_reversed','y_reversed'):
        raise ValueError('Invalid configured hover jaw alignment')
    return (selected,)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--memory',type=Path,default=ROOT/'tp_data/vision/search/memory.json')
    parser.add_argument('--candidate',type=Path,default=CANDIDATE)
    parser.add_argument('--calibration-file',type=Path,default=ROOT/'tp_data/ur3e_calibration.yaml')
    parser.add_argument('--image-topic',default='/camera/camera/color/image_raw')
    parser.add_argument('--info-topic',default='/camera/camera/color/camera_info')
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args(argv);motion=None;lock=None;initialized=False
    try:
        from .lying_plan import horizontal_route,solve_pose
        from .tool_geometry import load_tcp
        from ur_velocity_tp.kinematics import Kinematics
        from ur_velocity_tp.model import description
        report=json.loads(args.memory.read_text())
        # Historical bottle coordinates are a comparison only. A current marker
        # reference and twenty new bottle observations are mandatory below.
        scene=validated_scene(report,args.candidate,now=report['created_at_unix_s'])
        from .search_memory import reference_from_memory
        marker_report=dict(report,kind='destination_marker_memory_v1')
        candidate_data=json.loads(args.candidate.read_text())
        reference_from_memory(marker_report,args.candidate,candidate_data,marker_only=True,historical=True)
        args.refresh_marker=False
        try:
            reference_from_memory(marker_report,args.candidate,candidate_data,marker_only=True)
        except ValueError as error:
            if 'expired or future-dated' not in str(error):raise
            args.refresh_marker=True
            print('Saved poses loaded. Refreshing destination before hover; no search memory discarded.',flush=True)
        candidate=json.loads(args.candidate.read_text());text=description(str(args.calibration_file.resolve()))
        if hashlib.sha256(text.encode()).hexdigest()!=candidate['model_sha256']:raise ValueError('Robot model changed')
        model=Kinematics(text)
        config=json.loads((ROOT/'src/ur_vision_tp/config/lying_bottle_task.json').read_text())
        if config.get('placement_surface')!='rigid_flat_cover':raise ValueError('Need the confirmed flat placement cover')
        _,tcp=load_tcp(ROOT/'src/ur_vision_tp/config/grasp_tcp.json')
        if not np.allclose(tcp[:3,:3],np.eye(3),atol=1e-8):raise ValueError('Hover requires the verified zero-rotation grasp TCP')
        import rclpy
        rclpy.init(args=[]);initialized=True
        lock=(ROOT/'tp_data/velocity.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        scene=reobserve(args,model,candidate,scene['evidence']['marker_base_m'],scene)
        print('Hover trial offset in base_link (mm): '+str(config.get('hover_offset_base_mm',[0,0,0])),flush=True)
        seed=scene['evidence']['joints'];choices=[]
        for jaw in hover_jaw_axes(config):
            route=horizontal_route(scene,config['cap_length_mm'],config['placement_support_height_mm'],jaw);stage=route['stages'][0]
            result=solve_pose(model,seed,corrected_hover_position(stage,config),np.array(stage['tool_rotation']),tcp[:3,3],False,
                              wrist_bounds=np.radians([-95.,-85.]),joint_window_rad=np.pi)
            if result['valid']:
                cost=max(abs(result['joints_rad'][n]-seed[n]) for n in model.names)
                choices.append((cost,jaw,result))
        if not choices:raise ValueError('No accepted IK for the configured hover alignment; no alternate jaw direction or motion authorized')
        _,jaw,goal=min(choices,key=lambda row:row[0])
        install_destination_bound(scene,config)
        from .search_execution import PlannedRaster
        options=argparse.Namespace(candidate=args.candidate,calibration_file=args.calibration_file,
            data_dir=str(ROOT/'tp_data'),scene_contract=ROOT/'tp_data/vision/search/scene_contract.json',
            execute=args.execute,speed_scale=.04,wrist3_reference='nearest',search_mode='base',step_deg=15.)
        view=dict(joints=seed)
        motion=PlannedRaster(options,view)
        motion.cli.plan(motion.robot,None,compact=True,joint_goal=goal['joints_rad'],
                       execution_validator=motion.validate if args.execute else None,unwrap_continuous=True)
        print('HOVER VALIDATION ONLY: stop above the lying cap. No descent, grasp, release or gripper I/O. Jaw convention is a hypothesis: '+jaw,flush=True)
        if not args.execute:return 0
        if not sys.stdin.isatty() or input('Empty capped bottle, clear path, pendant attended. Type HOVER: ').strip()!='HOVER':return 0
        motion.active=True
        motion.cli.execute(motion.robot,compact=True,confirmation=motion.consent)
        print('Lying-cap hover reached. Inspect jaw alignment; cap contact and finger clearance are not yet validated.',flush=True)
        return 0
    except (ValueError,RuntimeError,OSError,KeyError,KeyboardInterrupt) as error:
        print('LYING HOVER STOPPED: '+(str(error) or type(error).__name__),file=sys.stderr,flush=True);return 2
    finally:
        if motion is not None:motion.destroy()
        if lock is not None:lock.close()
        if initialized:
            import rclpy
            if rclpy.ok():rclpy.shutdown()
