"""Supervised vision-initialized bottle transfer. No continuous visual servoing."""
from .active_calibration import active_candidate

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path.home()/'ros2_tp_ws'
GEOMETRY_METHOD = 'marker_plane_cap_ray_128mm_bottle_6mm_support_v1'


def cap_from_marker_plane(candidate, cal, camera_marker, height_m=.122):
    """Intersect cap-centre ray with known-height plane; assumes upright bottle."""
    import cv2
    from .tracking import checked_transform
    plane = checked_transform(camera_marker)
    if not np.isfinite(height_m) or not 0 < height_m < .3:
        raise ValueError('Invalid cap height above marker')
    uv = np.asarray(candidate['centre_px'], dtype=float).reshape(1, 1, 2)
    if not np.isfinite(uv).all():
        raise ValueError('Invalid cap centre')
    ray = np.r_[cv2.undistortPoints(uv, cal.k, cal.d).reshape(2), 1.]
    normal = plane[:3, 2]
    denominator = float(normal @ ray)
    if abs(denominator)/np.linalg.norm(ray) < .5:
        raise ValueError('Cap ray too oblique to marker plane')
    depth = float(normal @ (plane[:3, 3]+height_m*normal))/denominator
    if not .1 <= depth <= 1.5:
        raise ValueError('Plane-derived cap depth outside 0.1..1.5 m')
    return ray*depth


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def load(path):
    return json.loads(Path(path).read_text())


def check_scene_spread(rows, reasons, directory):
    """Preserve rejected observations; never convert a noisy scan to a target."""
    cap = np.array([r['cap_base_m'] for r in rows])
    marker = np.array([r['marker_base_m'] for r in rows])
    spread = dict(cap_peak_to_peak_mm=(np.ptp(cap, axis=0)*1000).tolist(),
                  marker_peak_to_peak_mm=(np.ptp(marker, axis=0)*1000).tolist())
    if max(spread['cap_peak_to_peak_mm']+spread['marker_peak_to_peak_mm']) > 6:
        path = Path(directory)/('rejected_scan_'+str(time.time_ns())+'.json')
        save(path, dict(robot_motion=False, usable_for_teaching=False,
                        samples=rows, skipped_reasons=reasons, **spread))
        raise RuntimeError('Scene estimates vary by more than 6 mm; '+
                           json.dumps(spread)+'; diagnostics: '+str(path))
    return cap, marker, spread


def targets(scan, recipe):
    """Offsets are taught in base_link; bottle and marker must remain upright/flat."""
    from .tracking import checked_transform
    from ur_velocity_tp.cli import WORKSPACE_MIN, WORKSPACE_MAX
    rotation = checked_transform(recipe['T_base_tool_orientation'])[:3, :3]
    pick_offset = np.asarray(recipe['pick_offset_m'], dtype=float)
    place_offset = np.asarray(recipe['place_offset_m'], dtype=float)
    if any(v.shape != (3,) or not np.isfinite(v).all() or np.linalg.norm(v) > .4
           for v in (pick_offset, place_offset)):
        raise ValueError('Invalid taught contact offset')
    pick = np.asarray(scan['cap_base_m']) + pick_offset
    place = np.asarray(scan['marker_base_m']) + place_offset
    if pick.shape != (3,) or place.shape != (3,) or not np.isfinite([pick, place]).all():
        raise ValueError('Invalid taught target')
    clearance = float(recipe['clearance_m'])
    if not .03 <= clearance <= .15:
        raise ValueError('Clearance must be 30..150 mm')
    high = max(pick[2], place[2]) + clearance
    pp = np.r_[pick[:2], high]; dp = np.r_[place[:2], high]
    points = [('above_pick', pp), ('pick', pick), ('lift', pp),
              ('above_place', dp), ('place', place), ('retreat', dp)]
    for _, point in points:
        if not np.all((point >= WORKSPACE_MIN) & (point <= WORKSPACE_MAX)):
            raise ValueError('Taught route exceeds workspace')
    if np.linalg.norm(pick-place) > .3:
        raise ValueError('First bottle routine limits transfer to 300 mm')
    return points, rotation


def scan_scene(args, candidate, model, monitor=None, fixed_plane=None):
    import cv2
    import rclpy
    from cv_bridge import CvBridge
    from .tracking import TrackingReader, checked_transform
    from .acquisition import stamp_ns, validate_pair
    from .cap_selection import appearance_candidates, select_cap
    from .bottle_localization import approximate_cap_centre
    from .markers import detect
    if candidate['parent_frame'] != 'tool0' or candidate['child_frame'] != 'camera_color_optical_frame':
        raise ValueError('Hand-eye frames differ')
    mount = checked_transform(candidate['T_tool0_camera'])
    node = TrackingReader(args.image_topic, args.info_topic, model.names, 'reliable')
    rows = []; reasons = {}; rejected = []; last_image = None
    last = None; bridge = CvBridge(); start = time.monotonic()
    try:
        while time.monotonic()-start < 10:
            if monitor is not None:
                monitor()
            rclpy.spin_once(node, timeout_sec=.02)
            if node.last_pair is None:
                continue
            image, info, cal = node.last_pair; stamp = stamp_ns(image.header)
            if stamp == last:
                continue
            diagnostic = dict(image_stamp_ns=stamp)
            try:
                validate_pair(image, info, node.get_clock().now().nanoseconds, max_age=.12)
                if cal.to_dict() != candidate['camera_calibration']:
                    raise RuntimeError('Camera intrinsics changed')
                q, _ = node.measured_at(stamp); last = stamp
                p, r, _ = model.fk_jacobian(q); a = np.eye(4); a[:3, :3] = r; a[:3, 3] = p
                im = bridge.imgmsg_to_cv2(image, 'bgr8'); caps = appearance_candidates(im)
                last_image = im
                diagnostic.update(joints=q, T_base_tool0=a.tolist(),
                                  camera_calibration=cal.to_dict(), cap_count=len(caps))
                if not caps:
                    raise ValueError('No cap appearance candidate')
                diagnostic['cap_candidates'] = caps
                cap = None
                if fixed_plane is not None:
                    if not getattr(args, 'horizontal_plane', False):
                        raise ValueError('A cached marker plane requires horizontal-table mode')
                    from .marker_plane import cached_horizontal_plane
                    b, camera_marker = cached_horizontal_plane(fixed_plane, a@mount)
                    markers = []; poses = []
                    diagnostic.update(marker_position_source='preflight_fixed_plane',
                                      T_base_marker=b.tolist(), size_only_cap=cap)
                else:
                    markers = [m for m in detect(im, cal, 'DICT_4X4_50', .079,target_ids={0}) if m['id'] == 0]
                    diagnostic.update(markers=markers, size_only_cap=cap)
                    if len(markers) != 1 or not markers[0]['pose_candidates']:
                        raise ValueError('Need marker 0 and cap visible together')
                    poses = markers[0]['pose_candidates']; best = poses[0]
                    if best['reprojection_point_rms_px'] > 1.5:
                        raise ValueError('Marker reprojection error exceeds 1.5 px')
                    b = a @ mount @ checked_transform(best['T_camera_marker'])
                    diagnostic.update(T_base_marker=b.tolist(),
                                      marker_normal_base=b[:3, 2].tolist(),
                                      marker_tilt_deg=float(np.degrees(np.arccos(np.clip(b[2, 2], -1, 1)))))
                    if b[2, 2] < .95:
                        raise ValueError('Destination marker must lie flat, face up')
                    if len(poses) > 1 and poses[1]['reprojection_point_rms_px']-best['reprojection_point_rms_px'] < .5:
                        raise ValueError('Marker pose branches ambiguous')
                    camera_marker = best['T_camera_marker']
                    if getattr(args, 'horizontal_plane', False):
                        from .marker_plane import horizontal_marker
                        fitted = horizontal_marker(markers[0]['corners_px'], cal, a@mount, camera_marker)
                        b = fitted['T_base_marker']; camera_marker = fitted['T_camera_marker']
                        diagnostic['horizontal_plane_rms_px'] = fitted['reprojection_rms_px']
                selected_cap, reconstructed = select_cap(caps, cal, camera_marker)
                diagnostic['selected_cap_profile'] = selected_cap['segmentation_profile']
                try:
                    cap = approximate_cap_centre(selected_cap, cal, .026, a, mount)
                except ValueError as error:
                    diagnostic['size_only_unavailable'] = str(error)
                camera_cap = np.array(reconstructed['camera_centre_m'])
                base_camera = a @ mount
                plane_cap = base_camera[:3, :3] @ camera_cap + base_camera[:3, 3]
                diagnostic.update(plane_cap_base_m=plane_cap.tolist(), reconstructed_cap=reconstructed)
                if cap is not None:
                    diagnostic['size_plane_disagreement_mm'] = float(np.linalg.norm(plane_cap-np.array(cap['base_centre_m']))*1000)
                rows.append(dict(cap_base_m=plane_cap.tolist(), marker_base_m=b[:3, 3].tolist(),
                                 size_only_cap_base_m=cap['base_centre_m'] if cap is not None else None,
                                 reconstructed_cap=reconstructed,
                                 image_stamp_ns=stamp, joints=q,
                                 cap_segmentation_profile=selected_cap['segmentation_profile'],
                                 cap_ellipse_axes_px=selected_cap['ellipse_axes_px'],
                                 cap_axis_ratio=min(selected_cap['ellipse_axes_px'])/max(selected_cap['ellipse_axes_px']),
                                 marker_corners_px=markers[0]['corners_px'] if markers else [],
                                 marker_position_source='preflight_fixed_plane' if fixed_plane is not None else 'live_marker',
                                 marker_pose_candidates=poses))
                if len(rows) >= 30:
                    break
            except ValueError as error:
                reason = str(error); reasons[reason] = reasons.get(reason, 0)+1
                diagnostic['reason'] = reason
                rejected.append(diagnostic)
        if len(rows) < 20:
            path = ROOT/'tp_data/vision/kitting'/('failed_scene_'+str(time.time_ns())+'.json')
            save(path, dict(robot_motion=False, usable_for_teaching=False,
                            skipped_reasons=reasons, accepted_samples=rows,
                            rejected_samples=rejected, T_tool0_camera=mount.tolist(),
                            candidate_sha256=sha(args.candidate)))
            if last_image is not None:
                cv2.imwrite(str(path.with_suffix('.png')), last_image)
            raise RuntimeError('Scene scan failed: '+str(reasons)+'; diagnostics: '+str(path))
        cap, marker, spread = check_scene_spread(rows, reasons, ROOT/'tp_data/vision/kitting')
        return dict(schema=1, geometry_method=GEOMETRY_METHOD,
                    horizontal_plane_preview=getattr(args, 'horizontal_plane', False),
                    marker_position_source='preflight_fixed_plane' if fixed_plane is not None else 'live_marker',
                    cap_estimator='plane_contour_ransac_v1',
                    cap_base_m=np.median(cap, axis=0).tolist(),
                    marker_base_m=np.median(marker, axis=0).tolist(), samples=rows,
                    created_unix=time.time(), skipped_reasons=reasons,
                    candidate_sha256=sha(args.candidate), tcp_sha256=sha(args.tcp_file),
                    model_sha256=candidate['model_sha256'], **spread)
    finally:
        node.destroy_node()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidate', type=Path, default=active_candidate(ROOT))
    p.add_argument('--calibration-file', type=Path, default=ROOT/'tp_data/ur3e_calibration.yaml')
    p.add_argument('--tcp-file', type=Path, default=ROOT/'src/ur_vision_tp/config/grasp_tcp.json')
    p.add_argument('--recipe', type=Path, default=ROOT/'tp_data/vision/kitting/recipe.json')
    p.add_argument('--image-topic', default='/camera/camera/color/image_raw')
    p.add_argument('--info-topic', default='/camera/camera/color/camera_info')
    sub = p.add_subparsers(dest='command', required=True)
    s = sub.add_parser('scan'); s.add_argument('--output', type=Path, required=True)
    s.add_argument('--horizontal-plane', action='store_true')
    s = sub.add_parser('teach'); s.add_argument('role', choices=['pick', 'place']); s.add_argument('--scan', type=Path, required=True)
    s = sub.add_parser('run'); s.add_argument('--execute', action='store_true')
    s.add_argument('--trial-report', type=Path, help='Save this invocation outcome, including pre-motion failures')
    s.add_argument('--search-memory', type=Path, help='Fresh separate-view scene memory; bottle must be currently visible')
    s.add_argument('--visual-align', action='store_true',
                   help='Experimental bounded stop-observe-correct XY alignment above pickup')
    s.add_argument('--horizontal-plane', action='store_true',
                   help='Marker normal constrained to base +Z; full execution requires matching contact teaching')
    s.add_argument('--approach-only', action='store_true',
                   help='Stop at above-pick with empty open fingers; no descent or grip')
    args = p.parse_args(argv)
    import rclpy
    from ur_velocity_tp.model import description
    from ur_velocity_tp.kinematics import Kinematics
    robot = None; initialized = False; lock = None
    events = []; outcome = 'stopped'
    started_at = time.time(); started_monotonic = time.monotonic()
    sequence_start = None; sequence_elapsed = None; failure = None
    scene = None; fresh = None; points = []
    try:
        folder = ROOT/'tp_data/vision/kitting'; folder.mkdir(parents=True, exist_ok=True)
        lock = (ROOT/'tp_data/velocity.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        candidate = load(args.candidate); text = description(str(args.calibration_file.resolve()))
        if hashlib.sha256(text.encode()).hexdigest() != candidate['model_sha256']:
            raise ValueError('Calibrated model differs from hand-eye model')
        from .tool_geometry import load_tcp
        _, tcp = load_tcp(args.tcp_file)
        model = Kinematics(text); rclpy.init(args=[]); initialized = True
        if args.command == 'scan':
            result = scan_scene(args, candidate, model); save(args.output, result)
            print('Read-only scene saved:', args.output); return 0
        from ur_velocity_tp.cli import Robot
        args.data_dir = str(ROOT/'tp_data'); args.calibration_file = str(args.calibration_file)
        robot = Robot(args); robot.spin_for(2); robot.load_model(); robot.readiness()
        q = robot.measured(); pos, rot, _ = robot.model.fk_jacobian(q)
        robot.check_initial_tf(pos, rot)
        fingerprints = dict(candidate_sha256=sha(args.candidate), tcp_sha256=sha(args.tcp_file),
                            model_sha256=candidate['model_sha256'], geometry_method=GEOMETRY_METHOD)
        if args.command == 'teach':
            scene = load(args.scan)
            if any(scene[k] != v for k, v in fingerprints.items()):
                raise ValueError('Teaching scan calibration mismatch')
            if not sys.stdin.isatty() or input('Object/marker unchanged since scan; arm at successful '+args.role+' contact pose, stationary. Type TEACH: ').strip() != 'TEACH':
                return 0
            robot.spin_for(.3); q2 = robot.measured()
            if any(abs(q[n]-q2[n]) > .001 for n in q):
                raise RuntimeError('Robot moved during teaching')
            pos, rot, _ = model.fk_jacobian(q2)
            recipe = load(args.recipe) if args.recipe.exists() else dict(schema=1, clearance_m=.06, **fingerprints)
            if any(recipe[k] != v for k, v in fingerprints.items()):
                raise ValueError('Existing recipe calibration mismatch')
            plane_mode = bool(scene.get('horizontal_plane_preview', False))
            if ('pick_offset_m' in recipe or 'place_offset_m' in recipe) and bool(recipe.get('horizontal_plane', False)) != plane_mode:
                raise ValueError('Plane model differs; use a separate --recipe file for new teaching')
            recipe['horizontal_plane'] = plane_mode
            a = np.eye(4); a[:3, :3] = rot
            if 'T_base_tool_orientation' in recipe and not np.allclose(np.array(recipe['T_base_tool_orientation'])[:3, :3], rot, atol=.01):
                raise ValueError('Pick and place must use the same orientation')
            recipe['T_base_tool_orientation'] = a.tolist()
            ref = scene['cap_base_m'] if args.role == 'pick' else scene['marker_base_m']
            recipe[args.role+'_offset_m'] = (pos-np.array(ref)).tolist()
            recipe[args.role+'_reference_scan'] = str(args.scan.resolve())
            temp = args.recipe.with_suffix('.tmp'); temp.write_text(json.dumps(recipe, indent=2, allow_nan=False)+'\n'); temp.replace(args.recipe)
            print('Taught without motion or I/O:', args.recipe); return 0
        recipe = load(args.recipe)
        search_reference = None
        if args.search_memory is not None:
            if not args.horizontal_plane:
                raise ValueError('Separate-view memory requires horizontal-plane mode')
            from .search_memory import reference_from_memory
            search_reference = reference_from_memory(load(args.search_memory), args.candidate, candidate)
            print('Separate-view marker memory: keep destination fixed. Bottle is re-observed now; no blind startup/search motion.', flush=True)
        if any(recipe[k] != v for k, v in fingerprints.items()):
            raise ValueError('Recipe calibration changed; reteach')
        if args.execute and not args.approach_only and bool(recipe.get('horizontal_plane', False)) != args.horizontal_plane:
            raise ValueError('Full execution requires contact teaching for the selected plane model; approach-only is available')
        scene = scan_scene(args, candidate, model, fixed_plane=search_reference)
        if search_reference is not None and np.linalg.norm(np.array(scene['cap_base_m'])-search_reference['cap_base_m']) > .006:
            raise ValueError('Bottle re-observation differs from search memory by over 6 mm; collect scene again')
        points, rotation = targets(scene, recipe)
        if args.approach_only:
            points = points[:1]
        save(folder/('planning_input_'+str(time.time_ns())+'.json'),
             dict(scene=scene, recipe=recipe, seed_joints=q))
        from .wrist_constraint import constrained_route
        framing = None
        if args.visual_align and not args.approach_only:
            from .camera_framing import framed_route
            points, solved, framing = framed_route(model,q,points,rotation,tcp[:3,3],scene,candidate,require_marker=not args.horizontal_plane)
        else:
            solved = constrained_route(model, q, points, rotation, tcp[:3, 3])
        robot.wait_for_fresh_streams(time.monotonic()); robot.readiness()
        method = 'STOP-OBSERVE-CORRECT PICKUP' if args.visual_align else 'VISION-INITIALIZED, OPEN-LOOP object task'
        print(method+'. No collision avoidance or grasp sensor.\n'+
              '26 mm cap, 79 mm marker, original fingers/TCP, unchanged support heights required.')
        if args.visual_align:
            print('Visual alignment ENABLED above pickup: <=3 corrections, <=5 mm each, 2 mm XY tolerance.\n'
                  'This is stop-observe-correct feedback.')
            if args.horizontal_plane:
                print('Hover observes the cap using the preflight table plane. Keep the marker fixed throughout the run.')
            else:
                print('Both cap and marker must remain visible at the hover.')
            if framing is not None:
                print('Predicted hover camera coverage:', json.dumps(framing), flush=True)
        if args.approach_only:
            print('APPROACH ONLY: open empty gripper, reach above-pick, stop; no descent, grip or transfer.')
        print(json.dumps({name: point.tolist() for name, point in points}, indent=2))
        print('Wrist 2 target: -90 degrees; gripper actuation tolerance: +/-0.5 degrees.')
        print('IK acceptance: grasp TCP error <=0.5 mm; fingers <=5 degrees from vertically down; yaw free.')
        print(json.dumps({name: dict(tool_position_m=s['tool_position'].tolist(),
                                    tcp_error_mm=s['tcp_error_mm'],
                                    tilt_error_deg=s['tilt_error_deg'],
                                    planned_joints_rad=s['joints']) for name, s in solved.items()}, indent=2))
        if not args.execute:
            save(folder/('preview_'+str(time.time_ns())+'.json'), dict(scene=scene, recipe=recipe,
                 wrist2_target_deg=-90., visual_align=args.visual_align,
                 predicted_hover_coverage=framing,
                 planned_joints={n: s['joints'] for n, s in solved.items()}))
            outcome = 'preview_only'
            print('PREVIEW ONLY. No arm commands or gripper I/O sent.'); return 0
        action = 'open empty gripper and move above pickup ONLY' if args.approach_only else 'automatic open/grip/lift/place/release'
        if not sys.stdin.isatty() or input('Start empty, clear entire route, attend pendant; '+action+'. Type MOVE: ').strip() != 'MOVE':
            outcome = 'cancelled'
            return 0
        robot.wait_for_fresh_streams(time.monotonic()); robot.readiness()
        current = robot.measured()
        if any(abs(current[n]-q[n]) > .002 for n in q):
            raise RuntimeError('Robot moved during scan/confirmation')
        if args.search_memory is not None:
            search_reference = reference_from_memory(load(args.search_memory), args.candidate, candidate)
        fresh = scan_scene(args, candidate, model, fixed_plane=search_reference)
        if any(np.linalg.norm(np.array(fresh[k])-scene[k]) > .003 for k in ('cap_base_m', 'marker_base_m')):
            raise RuntimeError('Scene changed during confirmation')
        points, rotation = targets(fresh, recipe)
        if args.approach_only:
            points = points[:1]
        if args.visual_align and not args.approach_only:
            points, solved, fresh_framing = framed_route(model,q,points,rotation,tcp[:3,3],fresh,candidate,require_marker=not args.horizontal_plane)
            if any(fresh_framing[key] != framing[key] for key in ('extra_hover_mm','view_seed_yaw_change_deg')):
                raise RuntimeError('Required hover height/yaw changed after confirmation; preview again')
        else:
            solved = constrained_route(model, q, points, rotation, tcp[:3, 3])
        robot.wait_for_fresh_streams(time.monotonic()); robot.readiness()
        current = robot.measured()
        if any(abs(current[n]-q[n]) > .002 for n in q):
            raise RuntimeError('Robot moved during final scene scan')
        align_callback = None
        if args.visual_align:
            from .pick_alignment import align_pick
            def align_callback(active_robot, move, active_solved, active_events):
                align_pick(args, candidate, model, fresh, points, rotation, tcp[:3, 3],
                           active_robot, move, active_solved, active_events)
        if args.approach_only:
            reference_path = folder/('horizontal_teaching_scene_'+str(time.time_ns())+'.json')
            save(reference_path, fresh)
            print('Contact teaching reference (keep bottle and marker fixed):', reference_path, flush=True)
        sequence_start = time.monotonic()
        try:
            execute_route(robot, points, rotation, events, solved=solved, align_callback=align_callback,
                          approach_only=args.approach_only)
        finally:
            sequence_elapsed = time.monotonic()-sequence_start
        if args.approach_only:
            outcome = 'approach_only_completed'
            print('Above-pick reached. No descent or grip. Contact teaching is next.')
            return 0
        outcome = 'completed_unverified_grasp'; print('Sequence completed; inspect bottle placement. No grasp sensor verification.')
        return 0
    except (OSError, ValueError, KeyError, RuntimeError, KeyboardInterrupt) as error:
        failure = str(error) or type(error).__name__
        print('KITTING STOPPED: '+failure, file=sys.stderr); return 2
    finally:
        if robot is not None:
            robot.destroy_node()
        if initialized and rclpy.ok():
            rclpy.shutdown()
        if lock is not None:
            lock.close()
        if events:
            save(ROOT/'tp_data/vision/kitting'/('execution_'+str(time.time_ns())+'.json'), dict(outcome=outcome, events=events))
        if getattr(args, 'trial_report', None) is not None:
            save(args.trial_report, dict(schema=1, outcome=outcome, failure=failure,
                 started_at_unix_s=started_at, elapsed_s=time.monotonic()-started_monotonic,
                 sequence_elapsed_s=sequence_elapsed, execute_requested=args.execute,
                 visual_align=args.visual_align, horizontal_plane=args.horizontal_plane,
                 search_memory=str(args.search_memory.resolve()) if args.search_memory is not None else None,
                 recipe=str(args.recipe.resolve()), recipe_sha256=sha(args.recipe) if args.recipe.exists() else None,
                 scene=fresh if fresh is not None else scene,
                 planned_tool_targets_m={name: point.tolist() for name, point in points},
                 events=events, physical_success_verified=False))


def stage_speed_options(name):
    return {'max_joint_speed':.095,'max_linear_speed':.0125} if name=='above_place' else {}


def execute_route(robot, points, rotation, events, solved=None, align_callback=None, approach_only=False):
    """Never auto-release or resume on error. Restore arm controller on every exit."""
    import rclpy
    from ur_msgs.srv import SetIO
    from rcl_interfaces.srv import GetParameters
    from ur_velocity_tp.cli import drive_stage, VELOCITY, TRAJECTORY
    from ur_velocity_tp.motion_profile import stage_time_limit, stall_time_limit
    from ur_velocity_tp.kinematics import orientation_error
    switched = False
    from .wrist_constraint import require_wrist, DOWN, APPROACH_TOLERANCE
    def check_contact():
        joints = robot.measured()
        require_wrist(joints)
        _, measured_rotation, _ = robot.model.fk_jacobian(joints)
        angle = float(np.arccos(np.clip(measured_rotation[:, 2]@DOWN, -1., 1.)))
        if angle > APPROACH_TOLERANCE:
            raise RuntimeError(f'Gripper tilt exceeds 5 degrees from down: {np.degrees(angle):.2f}')
    def io(closed, contact=False):
        robot.check_signals()
        if contact:
            check_contact()
        request = SetIO.Request(); request.fun = 1; request.pin = 1; request.state = float(closed)
        if not robot.call(SetIO, '/io_and_status_controller/set_io', request).success:
            raise RuntimeError('Gripper I/O failed; no lift/release continuation')
        events.append(dict(action='grip' if closed else 'release', time=time.time(), verified=False))
        deadline = time.monotonic()+3
        while time.monotonic() < deadline:
            robot.spin_for(.02); robot.check_signals(); robot.measured()
            if contact:
                check_contact()
    def move(name, point, goal_rotation=None):
        goal_rotation = rotation if goal_rotation is None else goal_rotation
        q = robot.measured(); p, _, _ = robot.model.fk_jacobian(q)
        extent = float(np.linalg.norm(point-p)); limit = stage_time_limit(extent)
        speed_options=stage_speed_options(name)
        if speed_options:print('Bottle transfer: 12.5 mm/s Cartesian cap, 0.095 rad/s joint cap; acceleration and jerk limits unchanged.',flush=True)
        reason = drive_stage(robot, robot.model, point, goal_rotation, time.monotonic()+300, limit, stall_time_limit(extent),**speed_options)
        if reason:
            raise RuntimeError(name+': '+reason)
        q = robot.measured(); p, r, _ = robot.model.fk_jacobian(q)
        if np.linalg.norm(point-p) > .0025 or np.linalg.norm(orientation_error(goal_rotation, r)) > .015:
            raise RuntimeError(name+': settled target mismatch')
        events.append(dict(action=name, measured_tool_m=p.tolist(), time=time.time()))
    try:
        req = GetParameters.Request(); req.names = ['joints']
        response = robot.call(GetParameters, '/'+VELOCITY+'/get_parameters', req)
        if len(response.values) != 1 or list(response.values[0].string_array_value) != robot.model.names:
            raise RuntimeError('Controller joint order mismatch')
        if any(name=='above_place' for name,_ in points):
            speed_request=GetParameters.Request();speed_request.names=['max_velocity']
            speed_response=robot.call(GetParameters,'/'+VELOCITY+'/get_parameters',speed_request)
            if len(speed_response.values)!=1 or getattr(speed_response.values[0],'double_value',0.)<.095:
                raise RuntimeError('Watchdog max_velocity is below the 0.095 rad/s transfer cap; no motion authorized')
        # Open only following the explicit empty-start confirmation.
        io(False)
        switched = True; robot.switch(VELOCITY, TRAJECTORY)
        robot.wait_for_fresh_streams(time.monotonic()); robot.readiness(velocity_active=True)
        q = robot.measured(); p, _, _ = robot.model.fk_jacobian(q)
        first = points[0][1]; raised = p.copy(); raised[2] = max(p[2], first[2])
        # Raise using the current orientation before any route reorientation.
        _, start_rotation, _ = robot.model.fk_jacobian(q)
        move('initial_vertical_clearance', raised, start_rotation)
        for name, point in points:
            target_rotation = rotation
            if solved is not None:
                point = solved[name]['tool_position']
                target_rotation = solved[name]['rotation']
            move(name, point, target_rotation)
            if name == 'above_pick' and approach_only:
                return
            if name == 'above_pick' and align_callback is not None:
                align_callback(robot, move, solved, events)
            if name == 'pick':
                io(True, contact=solved is not None)
            elif name == 'place':
                io(False, contact=solved is not None)
    finally:
        if switched:
            try:
                for _ in range(8):
                    robot.zero(); rclpy.spin_once(robot, timeout_sec=.025)
            finally:
                try:
                    robot.restore_trajectory()
                except Exception as error:
                    raise RuntimeError('Use pendant Stop: controller restoration failed: '+str(error)) from error
