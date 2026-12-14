"""Separate-view collection and confirmed MoveIt recovery/full search; no grasping."""
from .active_calibration import active_candidate

import argparse
import fcntl
from collections import deque
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from .search_memory import SceneMemory, reference_from_memory, MARKER_TTL, BOTTLE_TTL

ROOT=Path.home()/'ros2_tp_ws'


def refresh_search_camera(node, spin_once, validate, *, timeout=.15, clock=time.monotonic):
    """Drain callbacks after blocking prompts/planning before checking freshness.

    Joint callbacks share this executor with RGB. One spin may only deliver a
    joint message, leaving last_pair from before the operator confirmation.
    Never return an invalid pair or extend the sensor timestamp age limit.
    """
    deadline=clock()+timeout
    while True:
        spin_once(node,timeout_sec=.001)
        if node.last_pair is not None:
            image,info,cal=node.last_pair
            try:
                validate(image,info,node.get_clock().now().nanoseconds,max_age=.5)
                return image,info,cal
            except ValueError:
                if clock()>=deadline:raise
        elif clock()>=deadline:
            raise RuntimeError('No fresh camera pair during search')


def fresh_stationary_observation(node, spin_once, validate, *, expected_calibration=None, timeout=.6, clock=time.monotonic):
    """Reacquire sensor evidence after CPU work; retain 120 ms/5 ms/stationary checks."""
    from .acquisition import stamp_ns
    deadline=clock()+timeout;reason='No camera pair'
    while True:
        spin_once(node,timeout_sec=.002)
        pair=node.last_pair
        if pair is not None:
            try:
                image,info,cal=pair
                validate(image,info,node.get_clock().now().nanoseconds,max_age=.12)
                if expected_calibration is not None and cal.to_dict()!=expected_calibration:raise RuntimeError('Camera intrinsics changed before move')
                node.measured_at(stamp_ns(image.header))
                return pair
            except ValueError as error:reason=str(error)
        if clock()>=deadline:
            raise RuntimeError('No fresh synchronized stationary observation before move: '+reason)


def main(argv=None):
    """Release search nodes/locks before entering the existing live-checked task."""
    handoff=argparse.ArgumentParser(add_help=False)
    handoff.add_argument('--pick-place',action='store_true')
    handoff.add_argument('--recipe',type=Path,default=ROOT/'tp_data/vision/kitting/recipe_horizontal.json')
    options,remaining=handoff.parse_known_args(sys.argv[1:] if argv is None else argv)
    if options.pick_place and '--marker-only' in remaining:
        handoff.error('--marker-only cannot enter pick/place')
    if options.pick_place and 'run' not in remaining:
        handoff.error('--pick-place requires run')
    result=search_main(remaining+(['--pick-place'] if options.pick_place else []))
    if result or not options.pick_place:return result
    if '--execute' not in remaining:
        print('Pick/place requested: preview only. Execution will require fresh bottle re-observation and the existing task MOVE confirmation.')
        return 0
    def value(flag,default):
        return remaining[remaining.index(flag)+1] if flag in remaining else str(default)
    if '--auto-posture' in remaining:
        report_path=Path(value('--output',ROOT/'tp_data/vision/search/memory.json'))
        report=json.loads(report_path.read_text())
        if report.get('bottle_posture') not in ('upright','lying'):
            print('SEARCH COLLECTION STOPPED: Automatic bottle posture missing or unknown; no task dispatched.',file=sys.stderr,flush=True)
            return 2
        if report.get('bottle_posture')=='lying':
            from . import lying_auto
            return lying_auto.prepare(report_path,execute=True)
    from . import kitting
    args=['--recipe',str(options.recipe)]
    for flag in ('--candidate','--calibration-file','--image-topic','--info-topic'):
        if flag in remaining:args.extend([flag,value(flag,'')])
    args.extend(['run','--horizontal-plane','--visual-align','--execute','--search-memory',
        value('--output',ROOT/'tp_data/vision/search/memory.json')])
    print('Search complete. Entering upright pick/place: bottle must still be visible for live re-observation. The existing task uses velocity control, without MoveIt collision avoidance.',flush=True)
    result=kitting.main(args)
    if result:return result
    print('Kitting completed. Returning the empty gripper to the search position through MoveIt.',flush=True)
    return search_main(remaining+['--return-only'])


def search_main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',type=Path,default=active_candidate(ROOT))
    parser.add_argument('--calibration-file',type=Path,default=ROOT/'tp_data/ur3e_calibration.yaml')
    parser.add_argument('--image-topic',default='/camera/camera/color/image_raw')
    parser.add_argument('--info-topic',default='/camera/camera/color/camera_info')
    sub=parser.add_subparsers(dest='command',required=True)
    observe=sub.add_parser('observe')
    duration_group=observe.add_mutually_exclusive_group()
    duration_group.add_argument('--seconds',type=float,help='Optional finite observation duration, 1..120 seconds')
    duration_group.add_argument('--until-found',action='store_true',help='No elapsed timeout (default); wait for both confirmed targets')
    observe.add_argument('--output',type=Path,default=ROOT/'tp_data/vision/search/memory.json')
    observe.add_argument('--view',action='store_true')
    observe.add_argument('--execute-search',action='store_true',help='Supervised +/-5 degree joint search; no grasp or recovery')
    observe.add_argument('--search-view',type=Path,help='Central observation pose; required for --execute-search')
    observe.add_argument('--sweep-deg',type=float,default=5.)
    observe.add_argument('--dwell-seconds',type=float,default=3.)
    observe.add_argument('--watch',action='store_true',help='Continue monitoring until cancelled or optional timeout; motion only with --execute-search')
    run=sub.add_parser('run',help='Recover to search centre, then rotate the base and remember separate target views')
    run.add_argument('--execute',action='store_true',help='Allow motion after one SEARCH confirmation; default is recovery preview')
    run.add_argument('--return-only',action='store_true',help='Return to the search centre after completed release/retreat; no sweep or gripper I/O')
    run.add_argument('--auto-posture',action='store_true',help='Automatically distinguish the known upright/lying bottle; lying route requires its separate grasp validation')
    run.add_argument('--marker-only',action='store_true',help='Stop after 20 consistent destination marker observations; no bottle detection or gripper I/O')
    run.add_argument('--search-mode',choices=['base','raster'],default='base',help='Base only after recovery (default); optional previous three-joint raster')
    run.add_argument('--pick-place',action='store_true',help='After successful executed search, enter existing upright task with live bottle re-observation and MOVE confirmation')
    run.add_argument('--recipe',type=Path,help='Recipe for optional pick/place handoff; default recipe_horizontal.json')
    run.add_argument('--search-view',type=Path,default=ROOT/'tp_data/vision/search/views/table_centre_pendant_20261130.json')
    run.add_argument('--scene-contract',type=Path,default=ROOT/'tp_data/vision/search/scene_contract.json')
    run.add_argument('--wrist3-reference',choices=['nearest','exact'],default='nearest',
                     help='Explicitly choose nearest equivalent centre revolution (printed before motion), or retain taught count')
    run.add_argument('--step-deg',type=float,default=15.)
    run.add_argument('--dwell-seconds',type=float,default=.8)
    run.add_argument('--speed-scale',type=float,default=.04,help='Joint velocity/acceleration scaling, .01 to .05; collision checks remain enabled')
    run.add_argument('--output',type=Path,default=ROOT/'tp_data/vision/search/memory.json')
    run.add_argument('--view',action='store_true',help='Display live camera during stationary observations')
    run.set_defaults(seconds=None,watch=False,until_found=True,execute_search=False)
    contract=sub.add_parser('scene-contract',help='Read-only, unverified collision-scene contract draft')
    contract.add_argument('--output',type=Path,default=ROOT/'tp_data/vision/search/scene_contract.json')
    scene=sub.add_parser('model-scene',help='Build conservative measured table/tool/D435 model; optional MoveIt scene update, no arm motion')
    scene.add_argument('--measurements',type=Path,default=ROOT/'tp_data/vision/search/workspace_measurements_20261126.json')
    scene.add_argument('--tcp-file',type=Path,default=ROOT/'src/ur_vision_tp/config/grasp_tcp.json')
    scene.add_argument('--camera-reference',type=Path,default=ROOT/'src/ur_vision_tp/config/d435_collision_reference.json')
    scene.add_argument('--output',type=Path,default=ROOT/'tp_data/vision/search/generated_scene.json')
    scene.add_argument('--scene-contract',type=Path,default=ROOT/'tp_data/vision/search/scene_contract.json')
    scene.add_argument('--search-view',type=Path,default=ROOT/'tp_data/vision/search/views/table_centre_pendant_20261130.json')
    scene.add_argument('--data-dir',type=Path,default=ROOT/'tp_data')
    scene.add_argument('--tabletop-z-m',type=float,default=0.,help='Mount-frame tabletop height; does not use rotating-joint height')
    scene.add_argument('--margin-mm',type=float,default=10.)
    scene.add_argument('--connector-margin-mm',type=float,default=25.)
    phase=scene.add_mutually_exclusive_group()
    phase.add_argument('--apply',action='store_true',help='Add table/tool to MoveIt and save an unapproved contract; no arm motion')
    phase.add_argument('--approve-reviewed',action='store_true',help='Explicitly attest the installed model was checked against hardware in RViz')
    scene.add_argument('--cleared-table',action='store_true',help='Confirm the entire recovery/search swept volume is clear and loose cables secured')
    teach=sub.add_parser('teach-view')
    teach.add_argument('--name',required=True)
    teach.add_argument('--output',type=Path)
    grid=sub.add_parser('plan-grid')
    grid.add_argument('--view',type=Path,required=True,help='Saved central observation pose')
    grid.add_argument('--base-range-deg',type=float,required=True)
    grid.add_argument('--wrist2-range-deg',type=float,required=True)
    grid.add_argument('--yaw-range-deg',type=float,required=True)
    grid.add_argument('--output',type=Path,default=ROOT/'tp_data/vision/search/grid_preview.json')
    raster=sub.add_parser('plan-raster',help='Offline wide Base/Wrist3 +/-90 and Wrist2 +/-22.5 degree serpentine specification')
    raster.add_argument('--view',type=Path,default=ROOT/'tp_data/vision/search/views/table_centre_pendant_20261130.json')
    raster.add_argument('--step-deg',type=float,default=5.)
    raster.add_argument('--output',type=Path,default=ROOT/'tp_data/vision/search/raster_preview.json')
    args=parser.parse_args(argv)
    if args.command=='model-scene':
        try:
            from .scene_setup import main as setup_scene
            return setup_scene(args)
        except (OSError,ValueError,KeyError,RuntimeError,KeyboardInterrupt) as error:
            print('SCENE SETUP STOPPED: '+(str(error) or type(error).__name__),file=sys.stderr)
            return 2
    if args.command=='scene-contract':
        from .search_execution import capture_scene_contract
        return capture_scene_contract(args)
    if args.command=='observe' and args.until_found and args.watch:
        parser.error('--until-found exits when both are found; use --watch alone for continuous monitoring')
    if args.command in ('plan-grid','plan-raster'):
        return plan_grid(args)
    import cv2
    marker_only=getattr(args,'marker_only',False)
    if marker_only and (args.return_only or args.pick_place):parser.error('--marker-only cannot use --return-only or --pick-place')
    import rclpy
    from cv_bridge import CvBridge
    from ur_velocity_tp.model import description
    from ur_velocity_tp.kinematics import Kinematics
    from .tracking import TrackingReader,checked_transform
    from .acquisition import validate_pair,stamp_ns
    from .markers import detect
    from .marker_plane import resolve_horizontal_marker,cached_horizontal_plane
    from .cap_selection import appearance_candidates,select_cap
    from .kitting_trials import write_json
    node=None;initialized=False;window=False;robot=None;motion=None;motion_lock=None;camera_executor=None
    motion_outcome='stopped';failure=None;detection_progress={}
    try:
        candidate=json.loads(args.candidate.read_text())
        if candidate['parent_frame']!='tool0' or candidate['child_frame']!='camera_color_optical_frame':
            raise ValueError('Unexpected hand-eye frames')
        text=description(str(args.calibration_file.expanduser().resolve()))
        model_hash=hashlib.sha256(text.encode()).hexdigest()
        candidate_hash=hashlib.sha256(args.candidate.read_bytes()).hexdigest()
        if model_hash!=candidate['model_sha256']:raise ValueError('Calibrated robot model changed')
        mount=checked_transform(candidate['T_tool0_camera']);model=Kinematics(text)
        duration=args.seconds if args.command in ('observe','run') else 10.
        if duration is not None and (not np.isfinite(duration) or not 1<=duration<=120):raise ValueError('Use observation duration 1..120 seconds')
        rclpy.init(args=[]);initialized=True
        node=TrackingReader(args.image_topic,args.info_topic,model.names)
        if args.command=='run':
            from .search_camera import SearchCameraExecutor
            camera_executor=SearchCameraExecutor(node)
        def spin_camera(reader,timeout_sec=0.):
            if camera_executor is not None:camera_executor.poll(reader,timeout_sec=timeout_sec)
            else:rclpy.spin_once(reader,timeout_sec=timeout_sec)
        bridge=CvBridge();memory=SceneMemory();pending=deque(maxlen=1200)
        from .search_policy import SearchPolicy,expected_visible,ConfirmationHold
        confirmation=ConfirmationHold()
        policy=SearchPolicy(memory,timeout_s=duration,
                            max_restarts=None if duration is None else 2,repeat_views=duration is None)
        reasons={};last=None;last_state=None;started=time.monotonic()
        full_search=args.command=='run'
        if full_search or (args.command=='observe' and args.execute_search):
            if args.search_view is None:raise ValueError('--execute-search requires --search-view')
            if not np.isfinite(args.dwell_seconds) or not .5<=args.dwell_seconds<=10:raise ValueError('Search dwell must be 0.5..10 seconds')
            view=json.loads(args.search_view.read_text())
            if view['candidate_sha256']!=candidate_hash or view['model_sha256']!=model_hash:
                raise ValueError('Search-centre calibration/model fingerprint changed')
            motion_lock=(ROOT/'tp_data/velocity.lock').open('a')
            fcntl.flock(motion_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            args.data_dir=str(ROOT/'tp_data')
            if full_search:
                from .search_execution import PlannedRaster
                displayed=[None]
                def pump_search_camera():
                    nonlocal window
                    if motion is not None and motion.active:
                        refresh_search_camera(node,spin_camera,validate_pair)
                    else:
                        spin_camera(node,timeout_sec=0.)
                    if node.last_pair is not None:
                        image,info,cal=node.last_pair
                        if motion is not None and motion.active:
                            validate_pair(image,info,node.get_clock().now().nanoseconds,max_age=.5)
                            if cal.to_dict()!=candidate['camera_calibration']:raise RuntimeError('Camera intrinsics changed')
                        if args.view and displayed[0]!=stamp_ns(image.header) and (motion is None or getattr(motion,'in_transition',True)):
                            preview=bridge.imgmsg_to_cv2(image,'bgr8').copy()
                            cv2.putText(preview,'Awaiting stationary detection',(8,24),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,220,255),1)
                            cv2.imshow('Search camera: Q cancels the search',preview)
                            displayed[0]=stamp_ns(image.header);window=True
                    if args.view and cv2.waitKey(1)&255 in (ord('q'),27):raise KeyboardInterrupt('Camera window cancelled search')
                motion=PlannedRaster(args,view,observe_callback=pump_search_camera)
                policy=SearchPolicy(memory,max_views=len(motion.targets),timeout_s=None,
                                    max_restarts=None,repeat_views=True)
                print(('RETURN ONLY: recover to the search pose; no sweep.' if args.return_only else ('BASE-ONLY SEARCH: recover to taught pose, then rotate Base +/-90 degrees; all other joints fixed.' if args.search_mode=='base' else 'RASTER SEARCH: Base +/-90, Wrist 2 +/-22.5, Wrist 3 +/-90 degrees.'))+' No gripper I/O.',flush=True)
                if not args.execute:
                    motion_outcome='preview_only'
                    print('PREVIEW ONLY: recovery plan displayed; no arm commands or gripper I/O. Add --execute to confirm a search session.')
                    return 0
            else:
                from .search_motion import SupervisedSearch
                from .tool_geometry import load_tcp
                from ur_velocity_tp.cli import Robot
                robot=Robot(args);robot.spin_for(2);robot.load_model();robot.readiness()
                q=robot.measured();p,r,_=robot.model.fk_jacobian(q);robot.check_initial_tf(p,r)
                _,tcp=load_tcp(ROOT/'src/ur_vision_tp/config/grasp_tcp.json')
                if not np.allclose(tcp[:3,:3],np.eye(3),atol=1e-8):raise ValueError('Search requires the verified zero-rotation grasp TCP')
                motion=SupervisedSearch(robot,view['joints'],mount,tcp[:3,3],args.sweep_deg,
                                        observe_callback=lambda:spin_camera(node,timeout_sec=0.))
                print('SUPERVISED JOINT SEARCH ONLY: Base, Wrist 2, Wrist 3. Other joints fixed. No grasp, no gripper I/O, no collision avoidance.',flush=True)
                print(f'Envelope +/-{args.sweep_deg:g} degrees; max joint speed 0.03 rad/s. Start already at centre; no automatic recovery.',flush=True)
            answer='RETURN' if full_search and args.return_only else 'SEARCH'
            if not sys.stdin.isatty() or input('Gripper empty, entire search envelope clear, attend pendant. Type '+answer+': ').strip()!=answer:
                motion_outcome='cancelled';return 0
            if full_search:
                deadline=time.monotonic()+5
                while True:
                    spin_camera(node,timeout_sec=.02)
                    if node.last_pair is not None:
                        image,info,cal=node.last_pair
                        try:
                            validate_pair(image,info,node.get_clock().now().nanoseconds,max_age=.12)
                            if cal.to_dict()!=candidate['camera_calibration']:raise RuntimeError('Camera intrinsics changed')
                            node.measured_at(stamp_ns(image.header))
                            break
                        except ValueError:pass
                    if time.monotonic()>deadline:raise RuntimeError('No fresh synchronized camera/joint observation before recovery')
                motion.start()
                if args.return_only:
                    motion_outcome='returned_to_search'
                    print('Returned to search position. No new sweep or gripper I/O.',flush=True)
                    return 0
            else:
                robot.wait_for_fresh_streams(time.monotonic());robot.readiness();motion.start()
            started=time.monotonic()
            policy.request_next_view(time.time()) # Current centre is the first observation.
        view_started=time.monotonic();last_camera_at=view_started;has_synchronized_view=False;last_sync_at=None
        last_diagnostic=0.;last_feedback=0.;candidate_at=None
        cap_view=None;return_started=None;expected_bottle=None

        print('Task perception: '+('AUTOMATIC upright/lying' if getattr(args,'auto_posture',False) else 'UPRIGHT cap only')+'. Destination marker ID 0.',flush=True)
        print('Observations require stationary joints. No gripper commands.',flush=True)
        if motion is None:print('READ ONLY: no arm commands or controller switch.',flush=True)
        if duration is None:
            print('No elapsed-time timeout. Ctrl+C or Q in the camera window cancels. Old target observations still expire.',flush=True)
        while duration is None or time.monotonic()-started<duration:
            confirmation_state=confirmation.update(False,False,memory.entries,time.monotonic())
            if confirmation_state=='READY' and not args.watch:
                if full_search and args.pick_place and return_started is None:
                    entry=memory.entries['bottle']
                    expected_bottle=np.array(entry['position_base_m'])
                    print('Both targets confirmed separately. Returning to the bottle observation pose for a fresh pickup check.',flush=True)
                    motion.return_to_observation(entry['samples'][-1]['evidence']['joints'])
                    memory.entries.pop('bottle');memory.rows['bottle'].clear();memory.last_stamp['bottle']=None
                    confirmation=ConfirmationHold();return_started=time.monotonic();last=None
                    view_started=return_started;last_camera_at=return_started
                    continue
                if expected_bottle is not None and np.linalg.norm(np.array(memory.entries['bottle']['position_base_m'])-expected_bottle)>.006:
                    if getattr(args,'auto_posture',False):
                        print('Bottle moved during return. Discarding old targets and resuming search before any grasp.',flush=True)
                        memory.invalidate('Bottle moved during pickup re-observation',time.time())
                        pending.clear();confirmation=ConfirmationHold();return_started=None;expected_bottle=None;cap_view=None
                        policy.update(time.time());view_started=time.monotonic();candidate_at=None
                        continue
                    raise RuntimeError('Bottle moved during return to pickup view; no grasp authorized')
                break
            if return_started is not None and time.monotonic()-return_started>8.:
                if getattr(args,'auto_posture',False):
                    print('Bottle not confirmed in its old view. Clearing the old scene and resuming search; no grasp.',flush=True)
                    memory.invalidate('Bottle absent or posture changed at old view',time.time())
                    pending.clear();confirmation=ConfirmationHold();return_started=None;expected_bottle=None;cap_view=None
                    policy.update(time.time());view_started=time.monotonic();candidate_at=None
                    continue
                raise RuntimeError('Bottle could not be confirmed at its remembered observation pose; no grasp authorized')
            if motion is not None:
                motion.hold()
                if time.monotonic()-last_camera_at>.5:
                    # Geometry fitting may take longer than the watchdog period.
                    # Check the continuously received stream, not when processing
                    # last finished. This does not authorize motion or a grasp.
                    latest=node.last_pair
                    try:
                        if latest is None:raise ValueError('No camera pair')
                        validate_pair(latest[0],latest[1],node.get_clock().now().nanoseconds,max_age=.12)
                    except ValueError as error:
                        raise RuntimeError('Search camera stream unavailable; search stopped') from error
                    last_camera_at=time.monotonic()
                # Give actual detections time to collect the unchanged 20-frame
                # stability evidence, instead of leaving halfway through it.
                collecting=candidate_at is not None and time.monotonic()-candidate_at<.3 and time.monotonic()-view_started<4.
                if time.monotonic()-view_started>=args.dwell_seconds and not collecting and confirmation_state=='SEARCH' and return_started is None:
                    index=policy.request_next_view(time.time())
                    if index is not None:
                        # Last processed-frame age includes marker fitting time.
                        # Reacquire current sensor evidence instead of treating
                        # slow processing as a dead stream or relaxing timestamps.
                        fresh_stationary_observation(node,spin_camera,validate_pair,expected_calibration=candidate['camera_calibration'])
                        has_synchronized_view=True;last_sync_at=time.monotonic()
                        print(f'Search observation {index+1}/{len(motion.targets)}',flush=True)
                        motion.move(index)
                        candidate_at=None
                        view_started=time.monotonic();last_camera_at=view_started;has_synchronized_view=False;last_sync_at=None
            spin_camera(node,timeout_sec=.02)
            if node.last_pair is None:continue
            image,info,cal=node.last_pair;stamp=stamp_ns(image.header)
            if stamp==last:continue
            try:
                validate_pair(image,info,node.get_clock().now().nanoseconds,max_age=.12)
                last_camera_at=time.monotonic()
                if cal.to_dict()!=candidate['camera_calibration']:raise RuntimeError('Camera intrinsics changed')
                q,_=node.measured_at(stamp);last=stamp;has_synchronized_view=True;last_sync_at=time.monotonic()
                p,r,_=model.fk_jacobian(q);a=np.eye(4);a[:3,:3]=r;a[:3,3]=p
                base_camera=a@mount;now=time.time()
                old_generation=memory.generation;policy.update(now)
                if old_generation!=memory.generation:
                    pending.clear();cap_view=None
                if args.command=='teach-view':
                    if base_camera[2,2] > -.5:
                        raise ValueError('Observation pose must point the camera toward the table, at least 30 degrees below horizontal')
                    if any(not model.limits[name][0] <= q[name] <= model.limits[name][1] for name in model.names):
                        raise ValueError('Observation pose outside model joint limits')
                    if not args.name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.name):
                        raise ValueError('Use letters, numbers, underscore or dash for view name')
                    path=args.output or ROOT/'tp_data/vision/search/views'/(args.name+'.json')
                    path.parent.mkdir(parents=True,exist_ok=True)
                    write_json(path,dict(schema=1,name=args.name,joints=q,T_base_tool0=a.tolist(),
                        T_base_camera=base_camera.tolist(),image_stamp_ns=stamp,
                        candidate_sha256=candidate_hash,model_sha256=model_hash,
                        robot_motion=False,validated_motion_path=False,
                        limitation='Observation target only. Does not validate any route to this pose.'))
                    print('Observation pose saved without motion: '+str(path));return 0
                frame=bridge.imgmsg_to_cv2(image,'bgr8')
                evidence=dict(joints=q,T_base_tool0=a.tolist())
                marker_seen=False;bottle_seen=False;frame_reason=None
                decoded=detect(frame,cal,'DICT_4X4_50',.079,target_ids={0})
                markers=[m for m in decoded if m['id']==0]
                if len(markers)==1 and markers[0]['pose_candidates']:
                    try:
                        fit=resolve_horizontal_marker(markers[0],cal,base_camera)
                        marker_seen=True
                        had_marker='marker' in memory.entries
                        memory.add('marker',fit['T_base_marker'][:3,3],stamp,now,
                            dict(evidence,corners_px=markers[0]['corners_px'],reprojection_rms_px=fit['reprojection_rms_px']))
                        if had_marker and 'marker' not in memory.entries:pending.clear()
                    except ValueError as error:reasons[str(error)]=reasons.get(str(error),0)+1;frame_reason=str(error)
                elif not markers:
                    reason='Marker 0 not decoded; visible IDs: '+str([m['id'] for m in decoded])
                    reasons[reason]=reasons.get(reason,0)+1
                if marker_only and 'marker' in memory.entries:
                    print('DESTINATION MARKER CONFIRMED: sweep stopped after 20 consistent observations. No gripper I/O.',flush=True)
                    break
                lying=[]
                if getattr(args,'auto_posture',False) and not marker_only:
                    from .lying_detection import candidates as lying_candidates
                    lying=lying_candidates(frame,-base_camera[2,2])
                posture_hint=None
                if getattr(args,'auto_posture',False) and not marker_only:
                    from .posture_monitor import appearance,expected_cap_pixels
                    posture_observation=appearance(frame,-base_camera[2,2],expected_cap_pixels(cal,base_camera),lying)
                    posture_hint=posture_observation['candidate']
                    if posture_hint=='unknown':frame_reason=posture_observation['reason']
                caps=[] if marker_only or lying or (posture_hint is not None and posture_hint!='upright') else appearance_candidates(frame)
                if posture_hint=='upright':
                    from .cap_selection import match_posture_cap
                    caps=match_posture_cap(caps,posture_observation)
                if len(lying)>1:
                    reasons['Multiple lying-bottle candidates']=reasons.get('Multiple lying-bottle candidates',0)+1
                if len(lying)==1 and posture_hint=='lying':
                    cap_view=dict(q)
                    candidate_at=time.monotonic()
                    pending.append(dict(lying=lying[0],base_camera=base_camera,stamp=stamp,now=now,
                        evidence=dict(evidence,T_base_camera=base_camera.tolist())))
                if caps:cap_view=dict(q)
                if not caps and not lying and not marker_only:
                    reason='No unambiguous upright/lying bottle candidate' if getattr(args,'auto_posture',False) else 'No cap appearance candidate'
                    reasons[reason]=reasons.get(reason,0)+1
                if caps:pending.append(dict(caps=caps,base_camera=base_camera,stamp=stamp,now=now,evidence=evidence))
                marker=memory.entries.get('marker')
                if marker is not None and now-marker['oldest_observed_at_unix_s']<=MARKER_TTL:
                    reference=dict(horizontal_plane_preview=True,marker_base_m=marker['position_base_m'])
                    # Prefer recent evidence and bound reconstruction work so
                    # cancellation and stream health are serviced between batches.
                    while len(pending)>20:pending.popleft()
                    for _ in range(min(4,len(pending))):
                        saved=pending.popleft()
                        if now-saved['now']>BOTTLE_TTL:continue
                        try:
                            if 'lying' in saved:
                                from .lying_detection import reconstruct as reconstruct_lying
                                scene=reconstruct_lying(saved['lying'],cal,saved['base_camera'],marker['position_base_m'])
                                geometry_evidence=dict(saved['evidence'],posture='lying',
                                    image_stamp_ns=saved['stamp'],calibration=cal.to_dict(),
                                    candidate_sha256=candidate_hash,marker_base_m=marker['position_base_m'],
                                    marker_reprojection_rms_px=marker['samples'][-1]['evidence']['reprojection_rms_px'],
                                    diagnostic_marker_fit=False)
                                scene['evidence']=geometry_evidence
                                scene['selected_endpoints_px']=[saved['lying']['cap_face_px'],saved['lying']['bottom_face_px']]
                                scene['detection']='automatic_known_bottle_silhouette'
                                generation=memory.generation
                                memory.add('bottle',scene['cap_face_centre_base_m'],saved['stamp'],saved['now'],
                                    dict(geometry_evidence,lying_scene=scene))
                                bottle_seen |= saved['stamp']==stamp
                                if generation!=memory.generation:pending.clear();break
                                continue
                            _,plane=cached_horizontal_plane(reference,saved['base_camera'])
                            selected,reconstruction=select_cap(saved['caps'],cal,plane)
                            camera_point=np.array(reconstruction['camera_centre_m'])
                            point=saved['base_camera'][:3,:3]@camera_point+saved['base_camera'][:3,3]
                            generation=memory.generation
                            memory.add('bottle',point,saved['stamp'],saved['now'],
                                dict(saved['evidence'],posture='upright',reconstructed_cap=reconstruction,
                                     segmentation_profile=selected['segmentation_profile']))
                            bottle_seen |= saved['stamp']==stamp
                            if generation!=memory.generation:
                                pending.clear();break
                        except ValueError as error:reasons[str(error)]=reasons.get(str(error),0)+1;frame_reason=str(error)
                if (marker_seen and 'marker' not in memory.entries) or (bottle_seen and 'bottle' not in memory.entries):
                    candidate_at=time.monotonic()
                for role,seen in [('marker',marker_seen),('bottle',bottle_seen)]:
                    # A decoded marker with an unusable pose is not evidence of
                    # absence. Keep its existing reference until TTL expires;
                    # never add/refresh a position from that failed fit.
                    if not seen and role in memory.entries:
                        visible=expected_visible(memory.entries[role]['position_base_m'],role,cal,base_camera)
                        generation=memory.generation
                        memory.missing(role,stamp,now,expected_visible=visible,
                                       appearance_present=role=='marker' and bool(markers))
                        if generation!=memory.generation:pending.clear()
                policy.update(now)
                if full_search and 'marker' in memory.entries and 'bottle' not in memory.entries and cap_view is not None and return_started is None:
                    print('Marker confirmed; returning to the previously seen cap view to locate the bottle on its measured plane.',flush=True)
                    motion.return_to_observation(cap_view)
                    pending.clear();confirmation=ConfirmationHold();return_started=time.monotonic();last=None
                    view_started=return_started;last_camera_at=return_started
                    continue
                if time.monotonic()-last_feedback>=.15:
                    from .perception_feedback import publish
                    publish(args.output,frame,stamp,q,decoded,lying,caps,memory,posture_hint,
                            frame_reason)
                    last_feedback=time.monotonic()
                old_confirmation=confirmation_state
                confirmation_state=confirmation.update(marker_seen,bottle_seen,memory.entries,time.monotonic())
                detection_progress=dict(confirmation=confirmation_state,
                    confirmed_roles=list(memory.entries),sample_counts={r:len(rows) for r,rows in memory.rows.items()},
                    marker_seen=marker_seen,bottle_seen=bottle_seen,rejection_counts=dict(reasons))
                if old_confirmation=='SEARCH' and confirmation_state=='CONFIRMING':
                    print('BOTH TARGETS OBSERVED: sweep stopped. Holding this view for stable pose confirmation; no further search moves.',flush=True)
                state='marker='+str('marker' in memory.entries)+' bottle='+str('bottle' in memory.entries)+' policy='+policy.state
                if state!=last_state:print(state,flush=True);last_state=state
                if args.view:
                    for marker_detection in markers:
                        polygon=np.asarray(marker_detection['corners_px'],dtype=np.int32).reshape(-1,2)
                        cv2.polylines(frame,[polygon],True,(255,160,0),2)
                    for cap in caps:
                        x,y,w,h=map(int,cap['bbox_xywh'])
                        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,220,255),2)
                    label='Marker %s (%d/20)  Bottle %s (%d/20)'%(
                        'CONFIRMED' if 'marker' in memory.entries else 'seeking',len(memory.rows['marker']),
                        'CONFIRMED' if 'bottle' in memory.entries else 'seeking',len(memory.rows['bottle']))
                    cv2.putText(frame,label,(8,22),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,255,0),1)
                    if confirmation_state!='SEARCH':
                        cv2.putText(frame,'SWEEP STOPPED: '+confirmation_state,(8,85),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,0),2)
                    cv2.putText(frame,'Blue: decoded marker | Yellow: cap candidate',(8,43),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1)
                    if reasons:
                        reason=max(reasons,key=reasons.get)
                        cv2.putText(frame,reason[:85],(8,64),cv2.FONT_HERSHEY_SIMPLEX,.35,(0,180,255),1)
                    title='Search camera: Q cancels the search' if full_search else ('Search camera: Q closes; arm may move between observations' if motion is not None else 'Separate-view collection: Q closes; no robot commands')
                    cv2.imshow(title,frame);window=True
                    if cv2.waitKey(1)&255 in (ord('q'),27):break
                if time.monotonic()-last_diagnostic>2.:
                    args.output.parent.mkdir(parents=True,exist_ok=True)
                    cv2.imwrite(str(args.output.with_suffix('.latest.png')),bridge.imgmsg_to_cv2(image,'bgr8'))
                    print('Detection progress: marker %d/20, bottle %d/20; posture=%s lying proposals=%d upright caps=%d; recent rejection counts: %s'%(
                        len(memory.rows['marker']),len(memory.rows['bottle']),str(posture_hint),len(lying),len(caps),str(reasons)),flush=True)
                    last_diagnostic=time.monotonic()
                if set(memory.entries)=={'marker','bottle'} and not args.watch:continue
                if policy.state in ('STOP','STOP_HOLDING'):break
            except ValueError as error:
                reasons[str(error)]=reasons.get(str(error),0)+1
        if args.command=='teach-view':raise ValueError('No stationary synchronized camera/joint observation available')
        if motion is not None:motion.close()
        report=memory.report(candidate_hash,model_hash,candidate['camera_calibration'])
        report['robot_motion']=motion is not None
        if motion is not None:
            report['limitations'][0]=('MoveIt recovery/full sweep against the operator-verified static scene; no grasp or detection of unmodeled/dynamic obstacles.' if full_search else 'Supervised +/-5 degree search; no collision avoidance, arbitrary-start recovery or gripper I/O.')
        report['skipped_reasons']=reasons
        report['search_policy']=dict(state=policy.state,reason=policy.reason,restarts=policy.restarts,robot_motion=motion is not None)
        args.output.parent.mkdir(parents=True,exist_ok=True);write_json(args.output,report)
        if policy.state in ('STOP','STOP_HOLDING'):
            raise ValueError(policy.reason or 'Search policy stopped')
        if marker_only:
            if 'marker' not in memory.entries:raise ValueError('Destination marker was not confirmed')
            report['kind']='destination_marker_memory_v1'
            write_json(args.output,report)
            motion_outcome='destination_marker_remembered'
            print('Marker-only search finished; destination saved: '+str(args.output),flush=True)
            return 0
        reference=reference_from_memory(report,args.candidate,candidate)
        report['bottle_posture']=memory.entries['bottle']['samples'][-1]['evidence'].get('posture','upright')
        write_json(args.output,report)
        print('Both targets remembered in base_link from independent observations: '+str(args.output))
        print(json.dumps(reference,indent=2))
        motion_outcome='targets_remembered'
        print('Search finished; no grasp. Pickup still requires live bottle re-observation.')
        return 0
    except (OSError,ValueError,KeyError,RuntimeError,KeyboardInterrupt) as error:
        failure=str(error) or type(error).__name__
        print('SEARCH COLLECTION STOPPED: '+failure,file=sys.stderr);return 2
    finally:
        try:
            if motion is not None:motion.close()
        finally:
            if motion is not None:
                path=ROOT/'tp_data/vision/search'/('execution_'+str(time.time_ns())+'.json')
                path.parent.mkdir(parents=True,exist_ok=True)
                write_json(path,dict(outcome=motion_outcome,failure=failure,events=list(motion.events),
                    detection_progress=detection_progress,
                    total_visits=getattr(motion,'event_count',len(motion.events)),
                    dropped_oldest_events=max(0,getattr(motion,'event_count',len(motion.events))-len(motion.events)),
                    gripper_io_sent=False,search_only=True,
                    scene_validation=getattr(motion,'validation',None),
                    raster=getattr(motion,'spec',None),
                    configured_scene_collision_checks=hasattr(motion,'validation'),
                    execution_backend='moveit' if hasattr(motion,'validation') else 'velocity'))
                print('Search execution log: '+str(path))
                if hasattr(motion,'destroy'):motion.destroy()
            if window:cv2.destroyAllWindows()
            if robot is not None:robot.destroy_node()
            if camera_executor is not None:camera_executor.close()
            if node is not None:node.destroy_node()
            if motion_lock is not None:motion_lock.close()
            if initialized and rclpy.ok():rclpy.shutdown()


def plan_grid(args):
    """Compute joint targets only, no ROS init or actuation imports."""
    from ur_velocity_tp.model import description
    from ur_velocity_tp.kinematics import Kinematics
    from .tracking import checked_transform
    from .search_policy import search_grid,raster_spec,raster_targets,SEARCH_JOINTS
    from .kitting_trials import write_json
    try:
        view=json.loads(args.view.read_text())
        candidate=json.loads(args.candidate.read_text())
        text=description(str(args.calibration_file.expanduser().resolve()));model=Kinematics(text)
        if view['candidate_sha256']!=hashlib.sha256(args.candidate.read_bytes()).hexdigest() or view['model_sha256']!=hashlib.sha256(text.encode()).hexdigest() or candidate['model_sha256']!=view['model_sha256']:
            raise ValueError('Observation pose/model/calibration fingerprint mismatch')
        if args.command=='plan-raster':
            report=raster_spec(view['joints'],model.limits,args.step_deg)
            report.update(centre_view=str(args.view.resolve()),candidate_sha256=view['candidate_sha256'],model_sha256=view['model_sha256'])
            sample=next(raster_targets(report))
            report['first_target_joints_rad']=sample
            args.output.parent.mkdir(parents=True,exist_ok=True);write_json(args.output,report)
            print('OFFLINE RASTER ONLY. No robot commands or collision-checked trajectories.')
            for name,values in report['axes_rad'].items():
                print(f'{name}: {np.degrees(values[0]):.1f} to {np.degrees(values[-1]):.1f} degrees; {len(values)} levels')
            print(f"{report['target_count']} possible observations; stop early when fresh targets are found.")
            print('Saved compact raster: '+str(args.output));return 0
        half_ranges=dict(zip(SEARCH_JOINTS,[args.base_range_deg,args.wrist2_range_deg,args.yaw_range_deg]))
        report=search_grid(view['joints'],model.limits,half_ranges)
        mount=checked_transform(candidate['T_tool0_camera'])
        for q in report['targets']:
            # Endpoint geometry is useful evidence, never a path-clearance claim.
            p,r,_=model.fk_jacobian(q);a=np.eye(4);a[:3,:3]=r;a[:3,3]=p
            report.setdefault('endpoint_geometry',[]).append(dict(tool_position_m=p.tolist(),
                camera_optical_axis_base=(a@mount)[:3,2].tolist(),camera_points_down=bool((a@mount)[2,2]<=-.5)))
        report.update(centre_view=str(args.view.resolve()),half_ranges_deg=half_ranges,
            candidate_sha256=view['candidate_sha256'],model_sha256=view['model_sha256'])
        args.output.parent.mkdir(parents=True,exist_ok=True);write_json(args.output,report)
        print(f"OFFLINE ONLY: {len(report['targets'])} three-joint targets, {len(report['rejected_joint_limits'])} limit rejections. No validated trajectories.")
        print('Saved: '+str(args.output));return 0
    except (OSError,ValueError,KeyError,RuntimeError) as error:
        print('SEARCH GRID STOPPED: '+str(error),file=sys.stderr);return 2
