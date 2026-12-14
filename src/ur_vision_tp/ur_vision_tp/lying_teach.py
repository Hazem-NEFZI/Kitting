"""Discrete, supervised Cartesian teaching. No automatic grasp sequence replay."""
from .active_calibration import active_candidate

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path.home()/'ros2_tp_ws'
STORE=ROOT/'tp_data/vision/lying_bottle/teaching.json'
STAGES=('hover','pregrasp','grasp','lift','preplace','place','retreat','home')
AXES=('x','y','z','rx','ry','rz')
OBJECT='teaching_held_bottle'
WORLD_OBJECT='teaching_released_bottle'


def motion_scaling(request, memory):
    """Phase-specific scaling; unknown grip never receives empty travel speed."""
    if request['action']=='jog':
        return .02 if request.get('axis')=='z' and request.get('step') in (10,20) else .01
    if request['action']=='goto' and request.get('stage') in ('pregrasp','grasp','place'):
        return .01
    if request['action'] in ('goto','destination'):
        return .08 if memory.get('gripper')=='empty_confirmed' else .04
    return .01


def checked_request(data):
    if not isinstance(data,dict):raise ValueError('Teaching request must be an object')
    action=data.get('action')
    allowed={'jog','record','goto','open','close','clear','calibrate','destination'}
    if action not in allowed:raise ValueError('Unknown teaching action')
    if set(data)-{'action','axis','step','stage','execute','authorize_motion','alignment_confirmed','empty_confirmed','supported_confirmed','destination_confirmed'}:
        raise ValueError('Unknown teaching request fields')
    execute=data.get('execute',False)
    if not isinstance(execute,bool):raise ValueError('Invalid execute flag')
    out=dict(action=action,execute=execute)
    if action=='jog':
        axis=data.get('axis');value=data.get('step')
        if axis not in AXES or isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value):
            raise ValueError('Invalid jog axis or increment')
        large_lift=axis=='z' and value in (10,20)
        if not large_lift and abs(value) not in ((.5,1,2,5) if axis in AXES[:3] else (.5,1,2)):
            raise ValueError('Choose translation 0.5/1/2/5 mm, upward Z lift +10/+20 mm, or rotation 0.5/1/2 degrees')
        out.update(axis=axis,step=float(value))
    if action in ('record','goto'):
        if data.get('stage') not in STAGES:raise ValueError('Unknown teaching stage')
        out['stage']=data['stage']
    if action in ('open','close','clear','calibrate') and not execute:raise ValueError('Gripper commands require explicit execution')
    if execute and data.get('authorize_motion') is not True:raise ValueError('Explicit authorization required for teaching motion or gripper I/O')
    if action=='calibrate' and data.get('supported_confirmed') is not True:
        raise ValueError('Confirm the held bottle is still resting flat on the table at the recorded grasp')
    if action=='destination':
        if data.get('destination_confirmed') is not True:
            raise ValueError('Confirm destination and cover have not moved, and the bottle is securely held')
        out['destination_confirmed']=True
    if action=='clear' and data.get('empty_confirmed') is not True:
        raise ValueError('Confirm the bottle is supported and the fingers are visibly empty')
    if action=='close':
        if data.get('alignment_confirmed') is not True:raise ValueError('Confirm fingers straddle the cap and the empty capped bottle is supervised')
        out['alignment_confirmed']=True
    return out


def snapshot(path=STORE):
    if not path.exists():return dict(schema=1,points={},gripper='unknown',sequence_execution_enabled=False)
    result=json.loads(path.read_text())
    if result.get('schema')!=1 or not isinstance(result.get('points'),dict):raise ValueError('Invalid teaching memory')
    if result.get('gripper','unknown') not in ('unknown','empty_confirmed','possibly_holding','close_commanded_unverified','open_commanded_unverified'):
        raise ValueError('Invalid persistent gripper state; inspect teaching memory')
    return result


def diagnostic_snapshot():
    try:return snapshot()
    except (ValueError,OSError) as error:return dict(error=str(error),sequence_execution_enabled=False)


def save(data,path=STORE):
    from ur_cartesian_tp.storage import write
    write(path,data)


def offset_pose(position,rotation,tcp,axis,step):
    """Base-frame translation, or base-frame rotation about the grasp TCP."""
    position=np.asarray(position,float);rotation=np.asarray(rotation,float);tcp=np.asarray(tcp,float)
    grasp=position+rotation@tcp
    new_rotation=rotation.copy()
    if axis in AXES[:3]:grasp[AXES.index(axis)]+=step/1000
    else:
        vector=np.zeros(3);vector[AXES.index(axis)-3]=np.radians(step)
        new_rotation=Rotation.from_rotvec(vector).as_matrix()@rotation
    return grasp-new_rotation@tcp,new_rotation


def carry_geometry(tcp,jaw_axis):
    """Known 128 x 40 mm bottle envelope, centred 51.5 mm behind cap grip."""
    # Jaw convention y: the bottom-to-cap axis is -tool X; y_reversed is +tool X.
    directions={'y':np.array([-1.,0,0]),'y_reversed':np.array([1.,0,0]),
                'x':np.array([0,1.,0]),'x_reversed':np.array([0,-1.,0])}
    if jaw_axis not in directions:raise ValueError('Teach bottle jaw convention first')
    axis=directions[jaw_axis];centre=np.asarray(tcp)-axis*.0515
    rotation=Rotation.from_rotvec(np.cross([0.,0,1.],axis)*np.pi/2)
    return centre,rotation.as_quat()


def supported_geometry(scene, grasp_pose, tcp, jaw_axis, table_z):
    """Conservative support-aware envelope; never shrink or disable collisions.

    A radius-r bottle on the table is contained by a radius-(r+padding)
    envelope shifted upward by padding, tangent to the SAME support plane.
    """
    cap=np.asarray(scene['cap_face_centre_base_m'],float)
    axis=np.asarray(scene['bottom_to_cap_axis_base'],float)
    length=float(scene['measured_length_mm'])/1000
    radius=float(scene['measured_body_diameter_mm'])/2000
    support=float(scene['marker_support_mm'])/1000
    marker=np.asarray(scene['evidence']['marker_base_m'],float)
    p=np.asarray(grasp_pose['translation_m'],float)
    rotation=Rotation.from_quat(grasp_pose['quaternion_xyzw'])
    if (cap.shape!=(3,) or axis.shape!=(3,) or marker.shape!=(3,) or p.shape!=(3,)
        or not np.isfinite(np.r_[cap,axis,marker,p,length,radius,support,table_z]).all()):
        raise ValueError('Invalid supported-bottle geometry')
    if abs(np.linalg.norm(axis)-1)>1e-6 or abs(axis[2])>.002:
        raise ValueError('Supported model requires a horizontal unit bottle axis')
    if abs(length-.128)>1e-6 or abs(radius-.020)>1e-6:
        raise ValueError('Supported calibration is for the measured 128 x 40 mm bottle only')
    if abs(marker[2]-support-table_z)>.003:
        raise ValueError('Observed table and reviewed collision table differ by more than 3 mm')
    axis=axis.copy();axis[2]=0;axis/=np.linalg.norm(axis)
    observed_grasp=cap-axis*.0125
    measured_grasp=p+rotation.apply(tcp)
    if np.linalg.norm(observed_grasp[:2]-measured_grasp[:2])>.006 or abs(measured_grasp[2]-(table_z+radius))>.010:
        raise ValueError('Recorded grasp does not match the observed cap; reobserve and reteach')
    centre_nominal,q_nominal=carry_geometry(tcp,jaw_axis)
    expected_direction=rotation.apply(Rotation.from_quat(q_nominal).apply([0,0,1.]))
    if np.dot(expected_direction,axis)<np.cos(np.radians(5)):
        raise ValueError('Recorded jaw orientation and observed bottle axis disagree')
    padding=.002
    centre=cap-axis*length/2
    centre[2]=table_z+radius+padding
    local=rotation.inv().apply(centre-p)
    direction=rotation.inv().apply(axis)
    cross=np.cross([0.,0.,1.],direction);angle=np.arccos(np.clip(direction[2],-1,1))
    if np.linalg.norm(cross)<1e-8:raise ValueError('Unexpected vertical bottle axis')
    q=Rotation.from_rotvec(cross/np.linalg.norm(cross)*angle).as_quat()
    return dict(schema=1,centre_tool_m=local.tolist(),quaternion_tool_xyzw=q.tolist(),
                height_m=length+2*padding,radius_m=radius+padding,
                support_z_base_m=float(table_z),nominal_radius_m=radius,
                nominal_centre_base_m=(centre-np.array([0,0,padding])).tolist(),
                source='observed_axis_and_recorded_supported_grasp',
                calibrated_at_unix_s=time.time())


def measured_support_scene(scene, report, candidate, table_z):
    """Validate the measured support plane against every saved marker image.

    Only the explicitly confirmed, supported-grasp calibration uses this plane.
    Search memory, camera calibration and destination geometry stay untouched.
    A free-height monocular fit is not a measurement of the physical tabletop.
    """
    import copy
    from .calibration import Calibration
    from .markers import pose_candidates
    from .marker_plane import resolve_horizontal_marker
    support=float(scene['marker_support_mm'])/1000
    original=np.asarray(scene['evidence']['marker_base_m'],float)
    known_z=table_z+support
    if not np.isfinite(np.r_[table_z,support,original]).all() or original.shape!=(3,):
        raise ValueError('Invalid measured support plane')
    if abs(original[2]-known_z)<=.003:return scene
    # Do not let a physical-plane constraint conceal a large calibration error.
    if abs(original[2]-known_z)>.010:
        raise ValueError('Measured marker plane differs by over 10 mm; verify calibration')
    rows=report.get('entries',{}).get('marker',{}).get('samples',[])
    stamps=[row.get('image_stamp_ns') for row in rows]
    if len(rows)!=20 or any(type(s) is not int or s<=0 for s in stamps) or len(set(stamps))!=20 or stamps!=sorted(stamps):
        raise ValueError('Measured support plane needs 20 distinct marker observations')
    if report.get('camera_calibration')!=candidate.get('camera_calibration'):
        raise ValueError('Measured support plane camera calibration changed')
    cal=Calibration.from_dict(candidate['camera_calibration'])
    mount=np.asarray(candidate['T_tool0_camera'],float)
    side=float(candidate['marker_side_m'])
    positions=[];errors=[]
    for row in rows:
        evidence=row['evidence'];corners=evidence['corners_px']
        marker=dict(corners_px=corners,pose_candidates=pose_candidates(corners,cal,side))
        fit=resolve_horizontal_marker(marker,cal,np.asarray(evidence['T_base_tool0'])@mount,
                                      known_z=known_z,side_m=side,max_error_px=1.5)
        point=fit['T_base_marker'][:3,3]
        if np.linalg.norm(point[:2]-np.asarray(row['position_base_m'])[:2])>.003:
            raise ValueError('Measured support plane changes marker XY by over 3 mm')
        positions.append(point);errors.append(fit['reprojection_rms_px'])
    positions=np.asarray(positions)
    if np.ptp(positions,axis=0).max()>.003:
        raise ValueError('Measured support plane marker observations are inconsistent')
    result=copy.deepcopy(scene)
    # Preserve the accepted bottle XY and axis; support-aware geometry already
    # sets its vertical position from the reviewed table and physical diameter.
    result['evidence']['marker_base_m']=np.median(positions,axis=0).tolist()
    result['evidence']['measured_support_plane']=dict(
        source='reviewed_table_plus_measured_marker_support',marker_z_base_m=known_z,
        original_marker_z_base_m=float(original[2]),observations=20,
        max_reprojection_rms_px=max(errors),fit_limit_px=1.5)
    return result


def destination_pose(position, quaternion, geometry, marker, cover_height, lift_pose):
    """Centre the physical bottle above remembered marker XY, without descent."""
    p=np.asarray(position,float);r=Rotation.from_quat(quaternion);marker=np.asarray(marker,float)
    if (p.shape!=(3,) or marker.shape!=(3,) or not np.isfinite(np.r_[p,marker,cover_height]).all()
            or not 0<=cover_height<=.3):raise ValueError('Invalid destination geometry')
    if geometry.get('source')!='observed_axis_and_recorded_supported_grasp':
        raise ValueError('Calibrate the carried-bottle model before destination transport')
    geometry_parameters(geometry,None,None)
    lift=np.asarray(lift_pose['translation_m'],float)
    if lift.shape!=(3,) or not np.isfinite(lift).all():raise ValueError('Invalid saved Lift pose')
    if p[2]<lift[2]-.002:raise ValueError('Return to the saved Lift height before destination transport')
    origin=geometry['calibration_tool_pose'];cal_r=Rotation.from_quat(origin['quaternion_xyzw'])
    midpoint_local=cal_r.inv().apply(np.asarray(geometry['nominal_centre_base_m'])-np.asarray(origin['translation_m']))
    axis=(r*Rotation.from_quat(geometry['quaternion_tool_xyzw'])).apply([0,0,1.])
    if abs(axis[2])>np.sin(np.radians(2)):raise ValueError('Keep bottle horizontal before destination transport')
    bottom=(p+r.apply(geometry['centre_tool_m']))[2]-.5*geometry['height_m']*abs(axis[2])-geometry['radius_m']*np.sqrt(max(0.,1-axis[2]**2))
    if bottom<cover_height+.030:
        raise ValueError('Lift higher first: bottle envelope needs 30 mm clearance above the cover')
    target=p.copy();target[:2]=marker[:2]-r.apply(midpoint_local)[:2]
    if np.linalg.norm(target[:2]-p[:2])>.5:raise ValueError('Saved destination is over 500 mm away; inspect scene')
    return target,r.as_quat()


def geometry_parameters(geometry,tcp,jaw_axis):
    if geometry is None:
        centre,q=carry_geometry(tcp,jaw_axis);return centre,q,.132,.022
    centre=np.asarray(geometry['centre_tool_m'],float);q=np.asarray(geometry['quaternion_tool_xyzw'],float)
    height=float(geometry['height_m']);radius=float(geometry['radius_m'])
    if (geometry.get('schema')!=1 or centre.shape!=(3,) or q.shape!=(4,)
        or not np.isfinite(np.r_[centre,q,height,radius]).all() or abs(np.linalg.norm(q)-1)>1e-6
        or np.linalg.norm(centre)>.3 or not .128<=height<=.14 or not .022<=radius<=.03):
        raise ValueError('Invalid calibrated carried-bottle envelope')
    return centre,q,height,radius


def geometry_attachment(geometry,tcp,jaw_axis):
    from moveit_msgs.msg import AttachedCollisionObject
    from shape_msgs.msg import SolidPrimitive
    from geometry_msgs.msg import Pose
    item=AttachedCollisionObject();item.link_name='tool0';item.touch_links=['tool0','flange','wrist_3_link']
    item.object.header.frame_id='tool0';item.object.id=OBJECT;item.object.operation=item.object.ADD
    centre,q,height,radius=geometry_parameters(geometry,tcp,jaw_axis)
    primitive=SolidPrimitive();primitive.type=SolidPrimitive.CYLINDER;primitive.dimensions=[height,radius]
    pose=Pose();pose.position.x,pose.position.y,pose.position.z=centre
    pose.orientation.x,pose.orientation.y,pose.orientation.z,pose.orientation.w=q
    item.object.primitives=[primitive];item.object.primitive_poses=[pose]
    return item


def attach_bottle(robot,tcp,jaw_axis,remove=False,release_pose=None,geometry=None):
    from moveit_msgs.msg import AttachedCollisionObject,CollisionObject
    from moveit_msgs.srv import ApplyPlanningScene
    from shape_msgs.msg import SolidPrimitive
    from geometry_msgs.msg import Pose
    item=AttachedCollisionObject();item.link_name='tool0';item.touch_links=['tool0','flange','wrist_3_link']
    item.object.header.frame_id='tool0';item.object.id=OBJECT
    item.object.operation=CollisionObject.REMOVE if remove else CollisionObject.ADD
    if not remove:item=geometry_attachment(geometry,tcp,jaw_axis)
    req=ApplyPlanningScene.Request();req.scene.is_diff=True;req.scene.robot_state.is_diff=True
    req.scene.robot_state.attached_collision_objects=[item]
    if not remove:
        # Removing an absent world object makes Humble reject the scene diff.
        # On the first grasp there is no released bottle in the world yet.
        world_objects=robot.scene_snapshot()['world']['collision_objects']
        if any(obj['id']==WORLD_OBJECT for obj in world_objects):
            world=CollisionObject();world.header.frame_id='base_link';world.id=WORLD_OBJECT;world.operation=CollisionObject.REMOVE
            req.scene.world.collision_objects=[world]
    elif release_pose is not None:
        # Transfer a released bottle to the world instead of making it vanish.
        tool_position,tool_quaternion=release_pose
        tool_rotation=Rotation.from_quat(tool_quaternion)
        centre,quaternion,height,radius=geometry_parameters(geometry,tcp,jaw_axis)
        position=np.asarray(tool_position)+tool_rotation.apply(centre)
        orientation=(tool_rotation*Rotation.from_quat(quaternion)).as_quat()
        # MoveIt detaches REMOVE into the world under the attachment ID.
        # Replace that same object, rather than adding a second ghost bottle.
        world=CollisionObject();world.header.frame_id='base_link';world.id=OBJECT;world.operation=CollisionObject.ADD
        primitive=SolidPrimitive();primitive.type=SolidPrimitive.CYLINDER;primitive.dimensions=[height,radius]
        pose=Pose();pose.position.x,pose.position.y,pose.position.z=position
        pose.orientation.x,pose.orientation.y,pose.orientation.z,pose.orientation.w=orientation
        world.primitives=[primitive];world.primitive_poses=[pose];req.scene.world.collision_objects=[world]
    if not robot.call(ApplyPlanningScene,'/apply_planning_scene',req,5).success:
        raise RuntimeError('Held-bottle collision geometry update failed')


def run(request):
    from ur_cartesian_tp import cli
    from .search_execution import validate_scene_contract
    from .tool_geometry import load_tcp
    import rclpy
    robot=None;locks=[];initialized=False
    try:
        for filename in ('velocity.lock','motion.lock'):
            path=ROOT/'tp_data'/filename;path.parent.mkdir(parents=True,exist_ok=True)
            stream=path.open('a');locks.append(stream);fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        memory=snapshot();action=request['action']
        speed=motion_scaling(request,memory)
        options=cli.parser().parse_args(['--data-dir',str(ROOT/'tp_data/lying_teach_moveit'),
            '--calibration-file',str(ROOT/'tp_data/ur3e_calibration.yaml'),
            '--mode','cartesian','--velocity',str(speed),'--acceleration',str(speed),
            '--joint-acceleration-limit',str(5*speed),'--cartesian-step','.001',
            '--validation-samples','100000','plan-pose','0','0','.5','0','0','0','1'])
        rclpy.init(args=[]);initialized=True;robot=cli.Robot(options)
        robot.spin_for(1);robot.discover_model();robot.require_calibration();robot.readiness()
        state,current,joints=robot.stationary();position,quaternion=current.to_pose()
        rotation=Rotation.from_quat(quaternion).as_matrix()
        _,tcp=load_tcp(ROOT/'src/ur_vision_tp/config/grasp_tcp.json')
        tcp_offset=tcp[:3,3]
        config_path=ROOT/'src/ur_vision_tp/config/lying_bottle_task.json'
        config=json.loads(config_path.read_text())
        candidate=active_candidate(ROOT)
        fingerprint=hashlib.sha256(candidate.read_bytes()+config_path.read_bytes()+
            (ROOT/'src/ur_vision_tp/config/grasp_tcp.json').read_bytes()+robot.model_hash.encode()).hexdigest()
        if action in ('jog','goto','destination'):
            print(f'TEACH speed scaling: {speed:g}; joint acceleration cap {5*speed:g} rad/s². Collision and dynamics validation remain required.',flush=True)
        if memory.get('fingerprint') not in (None,fingerprint):
            raise ValueError('Teaching model/TCP/configuration changed; existing points retained but cannot be replayed')
        memory['fingerprint']=fingerprint
        if action=='record':
            memory['points'][request['stage']]=dict(joints_rad=joints,tool_pose=cli.pose_data(current),
                grasp_base_m=(np.asarray(position)+rotation@tcp_offset).tolist(),gripper=memory.get('gripper','unknown'),
                recorded_at_unix_s=time.time(),model_hash=robot.model_hash)
            save(memory);print('TEACH: saved measured '+request['stage']+' point. No movement.');return 0
        contract_path=ROOT/'tp_data/vision/search/scene_contract.json';contract_bytes=contract_path.read_bytes()
        contract=json.loads(contract_bytes)
        validate_scene_contract(robot.scene_snapshot(),contract)
        if action=='calibrate':
            if memory.get('gripper') not in ('possibly_holding','close_commanded_unverified'):
                raise ValueError('Supported calibration requires the cap to be held; no gripper command is sent')
            grasp=memory['points'].get('grasp')
            if grasp is None or grasp['model_hash']!=robot.model_hash:raise ValueError('Record the grasp pose first')
            from ur_cartesian_tp.dual_quaternion import pose_error
            errors=pose_error(current,cli.data_pose(grasp['tool_pose']))
            if errors[0]>.002 or errors[1]>np.radians(2):
                raise ValueError('Robot left the recorded grasp; supported calibration is not valid while lifted')
            from .lying_auto import validated_scene
            report=json.loads((ROOT/'tp_data/vision/search/memory.json').read_text())
            scene=validated_scene(report,candidate,now=report['created_at_unix_s'])
            generated=json.loads((ROOT/'tp_data/vision/search/generated_scene.json').read_text())
            table=next((obj for obj in generated['world'] if obj['id']=='table_search_envelope'),None)
            if table is None:raise ValueError('Reviewed support table model is missing')
            transform=np.asarray(table['T_frame_shape'],float)
            if table['primitive']!='cylinder' or not np.allclose(transform[:3,:3],np.eye(3),atol=1e-8):
                raise ValueError('Supported model requires the reviewed horizontal table cylinder')
            table_z=float(transform[2,3]+table['dimensions_m'][0]/2)
            scene=measured_support_scene(scene,report,json.loads(candidate.read_text()),table_z)
            geometry=supported_geometry(scene,cli.pose_data(current),tcp_offset,config['hover_jaw_axis'],table_z)
            if 'measured_support_plane' in scene['evidence']:
                geometry['measured_support_plane']=scene['evidence']['measured_support_plane']
                plane=geometry['measured_support_plane']
                print(f"Measured support plane validated: {plane['observations']} images, "
                      f"maximum RMS {plane['max_reprojection_rms_px']:.2f} px (limit 1.5 px).",flush=True)
            geometry['calibration_tool_pose']=cli.pose_data(current)
            hypothetical=geometry_attachment(geometry,tcp_offset,config['hover_jaw_axis'])
            state.attached_collision_objects=[hypothetical]
            from .support_contact import SupportContact,supported_valid_state
            support_policy=SupportContact(cli.pose_data(current),0.,geometry)
            supported_valid_state(robot,state,support_policy)
            if not sys.stdin.isatty() or input('Bottle held at cap and still resting flat on table. Type TEACH: ').strip()!='TEACH':return 0
            _,fresh,_=robot.stationary();robot.check_signals()
            errors=pose_error(fresh,cli.data_pose(grasp['tool_pose']))
            if errors[0]>.002 or errors[1]>np.radians(2):raise ValueError('Robot moved during model review')
            change=pose_error(fresh,current)
            if change[0]>.0005 or change[1]>np.radians(.2):raise ValueError('Robot moved during calibration; no scene update sent')
            attach_bottle(robot,tcp_offset,config['hover_jaw_axis'],geometry=geometry)
            supported_valid_state(robot,robot.stationary()[0],support_policy)
            geometry['support_contact_policy']=dict(schema=1,max_depth_m=.0001,axis='base_link_positive_z')
            memory['carry_geometry']=geometry;save(memory)
            print('TEACH: supported bottle model calibrated. Bottle/table support contact <=0.100 mm; all other collisions reject. No arm motion or gripper I/O; ACM unchanged.',flush=True)
            return 0
        if action=='clear':
            if not sys.stdin.isatty() or input('Bottle supported and fingers visibly empty. Type TEACH: ').strip()!='TEACH':return 0
            _,release,joints=robot.stationary();robot.check_signals()
            attached=robot.scene_snapshot()['robot_state']['attached_collision_objects']
            was_attached=any(obj['object']['id']==OBJECT for obj in attached)
            attach_bottle(robot,tcp_offset,config['hover_jaw_axis'],remove=True,
                          release_pose=release.to_pose() if was_attached else None,geometry=memory.get('carry_geometry'))
            memory['gripper']='empty_confirmed';save(memory)
            print('TEACH: operator confirmed empty fingers; released bottle retained in the world collision scene when its attachment was known.');return 0
        if action in ('open','close'):
            # Gripper is controlled separately; never lift automatically after I/O.
            if not sys.stdin.isatty() or input('Supervised gripper command. Type TEACH: ').strip()!='TEACH':return 0
            robot.stationary();robot.check_signals()
            if action=='close':
                memory['gripper']='possibly_holding';memory.pop('carry_geometry',None);save(memory)
                attach_bottle(robot,tcp_offset,config['hover_jaw_axis'])
            from ur_msgs.srv import SetIO
            req=SetIO.Request();req.fun=1;req.pin=1;req.state=float(action=='close')
            if not robot.call(SetIO,'/io_and_status_controller/set_io',req,5).success:
                raise RuntimeError('Gripper I/O failed; holding state retained; no continuation')
            deadline=time.monotonic()+1.5
            while time.monotonic()<deadline:
                robot.spin_for(.05);robot.check_signals()
            robot.stationary()
            memory['gripper']='close_commanded_unverified' if action=='close' else 'open_commanded_unverified'
            memory.setdefault('events',[]).append(dict(action=action,time_unix_s=time.time(),physical_result_verified=False))
            memory['events']=memory['events'][-100:];save(memory)
            if action=='open':print('Held-bottle geometry retained until you confirm the fingers are visibly empty.',flush=True)
            print('TEACH: '+action+' command accepted; physical grip/release unverified. No arm motion.');return 0
        holding=memory.get('gripper') in ('possibly_holding','close_commanded_unverified','open_commanded_unverified')
        live=robot.scene_snapshot()
        if memory.get('gripper','unknown')=='unknown':
            raise RuntimeError('Confirm visibly empty fingers in NEXUS before the first teaching move')
        if holding and not any(o['object']['id']==OBJECT for o in live['robot_state']['attached_collision_objects']):
            raise RuntimeError('Possible held bottle is missing from collision scene; no arm motion')
        if action=='destination':
            if memory.get('gripper')!='close_commanded_unverified' or not memory.get('carry_geometry'):
                raise ValueError('Destination transport requires a confirmed supervised grasp and calibrated bottle model')
            lift=memory['points'].get('lift')
            if lift is None or lift['model_hash']!=robot.model_hash:
                raise ValueError('Save the current final Lift pose before destination transport')
            from .search_memory import reference_from_memory
            report=json.loads((ROOT/'tp_data/vision/search/memory.json').read_text())
            # Explicit operator confirmation that the unseen destination stayed
            # fixed permits historical reuse, never a silently refreshed age.
            reference=reference_from_memory(report,candidate,json.loads(candidate.read_text()),historical=True)
            if config.get('placement_surface')!='rigid_flat_cover':
                raise ValueError('Destination transport requires the configured rigid flat cover')
            p,q=destination_pose(position,quaternion,memory['carry_geometry'],reference['marker_base_m'],
                                 float(config['placement_support_height_mm'])/1000+float(memory['carry_geometry']['support_z_base_m']),lift['tool_pose'])
            target=cli.DualQuaternion.from_pose(p,q)
            from rosidl_runtime_py.convert import message_to_ordereddict
            from .support_contact import validate_attachment
            actual=next(o for o in live['robot_state']['attached_collision_objects'] if o['object']['id']==OBJECT)
            validate_attachment(actual,message_to_ordereddict(geometry_attachment(memory['carry_geometry'],tcp_offset,config['hover_jaw_axis'])))
            print('DESTINATION ABOVE ONLY: saved marker XY, bottle midpoint centred, current lift Z/orientation preserved. No descent or gripper I/O.',flush=True)
        elif action=='jog':
            p,r=offset_pose(position,rotation,tcp_offset,request['axis'],request['step'])
            target=cli.DualQuaternion.from_pose(p,Rotation.from_matrix(r).as_quat())
        else:
            point=memory['points'].get(request['stage'])
            if point is None:raise ValueError('Record this teaching point first')
            if point['model_hash']!=robot.model_hash:raise ValueError('Teaching robot model changed')
            target=cli.data_pose(point['tool_pose'])
        geometry=memory.get('carry_geometry')
        if (holding and memory.get('gripper')=='close_commanded_unverified'
                and action=='jog' and request['axis']=='z' and request['step']>0
                and geometry and geometry.get('support_contact_policy')==dict(
                    schema=1,max_depth_m=.0001,axis='base_link_positive_z')):
            from ur_cartesian_tp.dual_quaternion import pose_error
            from .support_contact import SupportContact,enable_supported_lift
            origin=geometry['calibration_tool_pose']
            error=pose_error(current,cli.data_pose(origin))
            if error[0]<=.0005 and error[1]<=np.radians(.2):
                # The exact attachment must still be the calibrated cylinder;
                # never authorize contact for a replaced or generic envelope.
                from rosidl_runtime_py.convert import message_to_ordereddict
                from .support_contact import validate_attachment
                expected=message_to_ordereddict(geometry_attachment(geometry,tcp_offset,config['hover_jaw_axis']))
                actual=next(o for o in live['robot_state']['attached_collision_objects'] if o['object']['id']==OBJECT)
                validate_attachment(actual,expected)
                enable_supported_lift(robot,SupportContact(origin,request['step']/1000,geometry))
        initial_scene=cli.digest(live)
        timing_options={'approach':(.05,.02)} if action in ('goto','destination') and speed>.02 else {}
        cli.plan(robot,target,compact=True,unwrap_continuous=True,**timing_options)
        # The Cartesian CLI already validates all sampled states, full fraction,
        # calibration, speed limits and start-state consistency.
        def consent(record):
            if contract_path.read_bytes()!=contract_bytes:raise RuntimeError('Scene review changed; replan')
            scene=robot.scene_snapshot();validate_scene_contract(scene,contract)
            if cli.digest(scene)!=initial_scene:raise RuntimeError('Scene changed during teaching; replan')
            return record['scene_hash']==initial_scene
        print('TEACH: '+action+'; base-frame TCP adjustment. One bounded action; no automatic continuation.',flush=True)
        if not request['execute']:print('TEACH PREVIEW ONLY. No motion sent.');return 0
        if not sys.stdin.isatty() or input('Pendant attended, inspect route. Type TEACH: ').strip()!='TEACH':return 0
        cli.execute(robot,compact=True,confirmation=consent)
        print('TEACH: action completed. Inspect measured alignment before the next action.');return 0
    finally:
        if robot is not None:robot.destroy_node()
        if initialized and rclpy.ok():rclpy.shutdown()
        for stream in locks:stream.close()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--request',required=True)
    args=parser.parse_args(argv)
    try:return run(checked_request(json.loads(args.request)))
    except (ValueError,RuntimeError,OSError,KeyError,KeyboardInterrupt) as error:
        print('TEACH STOPPED: '+(str(error) or type(error).__name__),file=sys.stderr,flush=True);return 2
