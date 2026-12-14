"""Separate, subscription-only lying-bottle geometry prototype; never a motion recipe."""
from .active_calibration import active_candidate

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from .tracking import checked_transform

ROOT = Path.home() / 'ros2_tp_ws'


def validate_endpoints(pixels,cal):
    uv=np.asarray(pixels,float)
    if uv.shape!=(2,2) or not np.isfinite(uv).all():raise ValueError('Select cap centre and bottom centre')
    if np.any(uv<0) or np.any(uv[:,0]>=cal.width) or np.any(uv[:,1]>=cal.height):
        raise ValueError('Selected endpoint is outside the image')
    if np.linalg.norm(uv[0]-uv[1])<25:raise ValueError('Bottle axis too foreshortened or too small: need 25 pixels')
    return uv


def save_failed_capture(directory, frame, reasons, decoded_ids, evidence=None):
    """Keep the actual failed view; never create geometry from a missing marker."""
    directory.mkdir(parents=True, exist_ok=False)
    if frame is not None and not cv2.imwrite(str(directory/'image.png'), frame):
        raise OSError('Failed to save capture diagnostic image')
    path=directory/'diagnostics.json'
    path.write_text(json.dumps(dict(robot_motion=False, grasp_authorized=False,
        rejection_counts=reasons, last_decoded_ids=decoded_ids,
        image_file='image.png' if frame is not None else None,
        evidence=evidence),indent=2,allow_nan=False))
    return path


def reconstruct_axis(pixels, cal, base_camera, marker_z, diameter_mm,
                     length_mm=128., marker_support_mm=6.):
    """Intersect selected end-face centres with a horizontal cylinder-axis plane.

    This assumes a cylindrical body resting level on the same table as the marker.
    The two points must be cap outer-face centre FIRST, bottom-face centre SECOND.
    Bottle roll about its axis is unobservable and is deliberately not estimated.
    """
    camera = checked_transform(base_camera)
    values = np.array([marker_z, diameter_mm, length_mm, marker_support_mm], float)
    if not np.isfinite(values).all() or not 20 <= diameter_mm <= 70:
        raise ValueError('Measured body diameter must be 20..70 mm')
    if not 80 <= length_mm <= 200 or not 0 <= marker_support_mm <= 20:
        raise ValueError('Invalid bottle length or marker support height')
    uv = validate_endpoints(pixels,cal)
    z = marker_z - marker_support_mm/1000 + diameter_mm/2000
    rays = np.c_[cv2.undistortPoints(uv.reshape(-1, 1, 2), cal.k, cal.d).reshape(-1, 2), np.ones(2)]
    directions = rays @ camera[:3, :3].T
    if np.any(abs(directions[:, 2])/np.linalg.norm(directions, axis=1) < .25):
        raise ValueError('Bottle axis plane viewed too obliquely')
    depths = (z-camera[2, 3])/directions[:, 2]
    if not np.all((depths >= .1) & (depths <= 1.5)):
        raise ValueError('Axis intersections outside camera depth 0.1..1.5 m')
    ends = camera[:3, 3] + depths[:, None]*directions
    axis = ends[0]-ends[1]
    length = float(np.linalg.norm(axis))
    if abs(length-length_mm/1000) > .015:
        raise ValueError(f'Reconstructed length {length*1000:.1f} mm disagrees with measured {length_mm:g} mm by over 15 mm')
    axis /= length
    # Axis-angle rotation maps bottom-to-cap axis onto base +Z. NOT a tool target.
    up = np.array([0., 0., 1.])
    turn_axis = np.cross(axis, up)
    turn_axis /= np.linalg.norm(turn_axis)
    angle = float(np.arccos(np.clip(axis @ up, -1., 1.)))
    return dict(schema=1, workflow='lying_bottle_to_upright_geometry_v1',
                robot_motion=False, grasp_authorized=False, frame='base_link',
                detection='manual endpoints on synchronized RGB',
                cap_face_centre_base_m=ends[0].tolist(),
                bottom_face_centre_base_m=ends[1].tolist(),
                axis_midpoint_base_m=ends.mean(axis=0).tolist(),
                bottom_to_cap_axis_base=axis.tolist(), reconstructed_length_mm=length*1000,
                measured_body_diameter_mm=float(diameter_mm),
                measured_length_mm=float(length_mm), marker_support_mm=float(marker_support_mm),
                upright_object_rotation_axis_base=turn_axis.tolist(),
                upright_object_rotation_angle_deg=float(np.degrees(angle)),
                final_object_axis_base=[0., 0., 1.],
                limitations=['Assumes level cylindrical body on unchanged horizontal table.',
                             'Manual endpoint selection; no automatic lying-bottle detector.',
                             'Roll around bottle axis is unobserved; this is not a full 6D pose.',
                             'Object rotation is not a wrist command or collision-checked path.',
                             'No grasp point, gripper clearance, IK or upright placement validated.'])


def capture(args):
    """Freeze RGB with image-time joints and a fitted horizontal marker plane."""
    import rclpy
    from cv_bridge import CvBridge
    from ur_velocity_tp.model import description
    from ur_velocity_tp.kinematics import Kinematics
    from .tracking import TrackingReader
    from .acquisition import stamp_ns, validate_pair
    from .markers import detect
    from .marker_plane import resolve_horizontal_marker
    candidate = json.loads(args.candidate.read_text())
    if candidate['parent_frame'] != 'tool0' or candidate['child_frame'] != 'camera_color_optical_frame':
        raise ValueError('Unexpected hand-eye frames')
    model_text = description(str(args.calibration_file))
    if hashlib.sha256(model_text.encode()).hexdigest() != candidate['model_sha256']:
        raise ValueError('Calibrated robot model changed')
    model = Kinematics(model_text)
    mount = checked_transform(candidate['T_tool0_camera'])
    rclpy.init()
    node = None
    try:
        node = TrackingReader(args.image_topic, args.info_topic, model.names)
        deadline = time.monotonic()+10
        reason = 'Waiting for camera'
        frame=None;decoded_ids=[];reasons={};last_stamp=None;failure_evidence=None
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.02)
            if node.last_pair is None:
                continue
            try:
                image, info, cal = node.last_pair
                stamp=stamp_ns(image.header)
                if stamp==last_stamp:continue
                last_stamp=stamp
                validate_pair(image, info, node.get_clock().now().nanoseconds, max_age=.12)
                if cal.to_dict() != candidate['camera_calibration']:
                    raise ValueError('Camera intrinsics changed')
                joints, _ = node.measured_at(stamp_ns(image.header))
                p, r, _ = model.fk_jacobian(joints)
                base_tool = np.eye(4); base_tool[:3, :3] = r; base_tool[:3, 3] = p
                base_camera = base_tool @ mount
                frame = CvBridge().imgmsg_to_cv2(image, 'bgr8')
                decoded=detect(frame, cal, 'DICT_4X4_50', .079,target_ids={0})
                decoded_ids=[m['id'] for m in decoded]
                failure_evidence=dict(image_stamp_ns=stamp,joints=joints,
                    calibration=cal.to_dict(),T_base_camera=base_camera.tolist(),markers=decoded)
                markers = [m for m in decoded if m['id'] == 0]
                fit_limit=2.5 if getattr(args,'diagnostic_marker_fit',False) else 1.5
                fitted=None;marker_error=None
                try:
                    if len(markers)!=1 or not markers[0]['pose_candidates']:
                        raise ValueError('Need exactly one destination marker 0 with pose; decoded IDs: '+str(decoded_ids))
                    fitted=resolve_horizontal_marker(markers[0],cal,base_camera,max_error_px=fit_limit)
                except ValueError as error:
                    if not getattr(args,'bottle_first',False):raise
                    marker_error=str(error)
                evidence = dict(image_stamp_ns=stamp_ns(image.header), joints=joints,
                                calibration=cal.to_dict(), T_base_camera=base_camera.tolist(),
                                marker_base_m=fitted['T_base_marker'][:3, 3].tolist() if fitted else None,
                                marker_reprojection_rms_px=fitted['reprojection_rms_px'] if fitted else None,
                                marker_pending=fitted is None,marker_error=marker_error,
                                marker_fit_limit_px=fit_limit,
                                diagnostic_marker_fit=fit_limit>1.5,
                                candidate_sha256=hashlib.sha256(args.candidate.read_bytes()).hexdigest())
                return frame, cal, base_camera, evidence
            except ValueError as error:
                reason = str(error)
                reasons[reason]=reasons.get(reason,0)+1
        failure_directory=(args.web_capture/'failure' if getattr(args,'web_capture',None) else
                           ROOT/'tp_data/vision/lying_bottle'/('failed_'+str(time.time_ns())))
        path=save_failed_capture(failure_directory,
                                 frame,reasons,decoded_ids,failure_evidence)
        raise ValueError('Read-only capture failed: '+reason+'; diagnostics: '+str(path))
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def select_endpoints(frame):
    title = 'Lying bottle: click CAP face centre, then BOTTOM face centre; Enter confirms; Esc cancels'
    points = []
    def click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            points.append([x, y])
        elif event == cv2.EVENT_RBUTTONDOWN:
            points.clear()
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, click)
    try:
        while True:
            display = frame.copy()
            for index, point in enumerate(points):
                cv2.circle(display, tuple(point), 5, (0, 255, 0), 2)
                cv2.putText(display, ['CAP', 'BOTTOM'][index], tuple(point),
                            cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 0), 1)
            if len(points) == 2:
                cv2.line(display, tuple(points[0]), tuple(points[1]), (0, 255, 0), 2)
            cv2.imshow(title, display)
            key = cv2.waitKey(30) & 255
            if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) == 0:
                raise ValueError('Selection cancelled')
            if key in (10, 13) and len(points) == 2:
                return points, display
    finally:
        cv2.destroyWindow(title)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--body-diameter-mm', type=float, required=True)
    parser.add_argument('--length-mm', type=float, default=128.)
    parser.add_argument('--marker-support-mm', type=float, default=6.)
    parser.add_argument('--diagnostic-marker-fit', action='store_true',
                        help='Read-only geometry study with up to 2.5 px marker fit; never a grasp authorization')
    parser.add_argument('--web-capture',type=Path,help='Save synchronized frozen image/evidence for browser endpoint selection; no GUI or motion')
    parser.add_argument('--bottle-first',action='store_true',help='Browser capture may save bottle evidence before a valid marker is available')
    parser.add_argument('--candidate', type=Path, default=active_candidate(ROOT))
    parser.add_argument('--calibration-file', type=Path, default=ROOT/'tp_data/ur3e_calibration.yaml')
    parser.add_argument('--image-topic', default='/camera/camera/color/image_raw')
    parser.add_argument('--info-topic', default='/camera/camera/color/camera_info')
    args = parser.parse_args(argv)
    if args.bottle_first and args.web_capture is None:parser.error('--bottle-first requires --web-capture')
    print('READ ONLY lying-bottle prototype. Keep robot, bottle and flat marker stationary. No motion or gripper I/O.')
    if args.diagnostic_marker_fit:
        print('DIAGNOSTIC GEOMETRY: marker fit limit 2.5 px; accuracy not validated for grasping.')
    try:
        frame, cal, camera, evidence = capture(args)
        if args.web_capture is not None:
            args.web_capture.mkdir(parents=True,exist_ok=True)
            if not cv2.imwrite(str(args.web_capture/'image.jpg'),frame):raise OSError('Cannot save browser image')
            payload=dict(schema=1,robot_motion=False,grasp_authorized=False,evidence=evidence,
                         body_diameter_mm=args.body_diameter_mm,length_mm=args.length_mm,
                         marker_support_mm=args.marker_support_mm)
            temporary=args.web_capture/'capture.tmp'
            temporary.write_text(json.dumps(payload,indent=2,allow_nan=False))
            temporary.replace(args.web_capture/'capture.json')
            print('Browser capture ready: '+str(args.web_capture/'capture.json'))
            return 0
        points, annotated = select_endpoints(frame)
        report = reconstruct_axis(points, cal, camera, evidence['marker_base_m'][2],
                                  args.body_diameter_mm, args.length_mm, args.marker_support_mm)
        directory = ROOT/'tp_data/vision/lying_bottle'/str(time.time_ns())
        directory.mkdir(parents=True, exist_ok=False)
        report.update(evidence=evidence, selected_endpoints_px=points)
        if args.diagnostic_marker_fit:
            report['limitations'].append('Diagnostic marker fit up to 2.5 px; metric geometry requires verification before any motion planning.')
        for name, image in [('image.png', frame), ('annotated.png', annotated)]:
            if not cv2.imwrite(str(directory/name), image):
                raise OSError('Failed to save '+name)
        (directory/'geometry.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        print(json.dumps(report, indent=2, allow_nan=False))
        print('Saved geometry and camera images: '+str(directory))
        return 0
    except (OSError, ValueError, KeyError, RuntimeError, cv2.error, KeyboardInterrupt) as error:
        print('LYING-BOTTLE STOPPED: '+str(error), file=sys.stderr)
        return 2
