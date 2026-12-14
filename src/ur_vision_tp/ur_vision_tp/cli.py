"""RGB-only vision tools. return-view explicitly enables guarded robot movement."""
from .active_calibration import active_candidate

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import uuid

import cv2
import numpy as np

from .calibration import Calibration
from .markers import detect, marker_image

DATA = Path.home()/'ros2_tp_ws/tp_data/vision'


def write_json(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def write_png(path, image):
    ok, encoded = cv2.imencode('.png', image)
    if not ok:
        raise RuntimeError('PNG encoding failed')
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('xb') as stream:
        stream.write(encoded.tobytes())


def new_directory(parent, label):
    name = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+label+'_'+uuid.uuid4().hex[:8]
    result = Path(parent).expanduser()/name
    result.mkdir(parents=True, exist_ok=False)
    return result


def doctor():
    result = {'schema': 1, 'robot_motion': False, 'depth_used': False, 'dependencies': {}}
    for name in ('numpy', 'cv2', 'rclpy', 'cv_bridge'):
        try:
            module = importlib.import_module(name)
            result['dependencies'][name] = getattr(module, '__version__', 'available')
        except ImportError as error:
            result['dependencies'][name] = 'MISSING: '+str(error)
    from ament_index_python.packages import get_package_share_directory
    try:
        result['realsense2_camera'] = get_package_share_directory('realsense2_camera')
    except LookupError:
        result['realsense2_camera'] = 'MISSING'
    result['aruco_available'] = hasattr(cv2, 'aruco')
    result['aruco_api'] = 'modern' if hasattr(getattr(cv2, 'aruco', None), 'ArucoDetector') else 'legacy'
    result['live_camera_verified'] = False
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('doctor')
    sp = sub.add_parser('view', help='Live RGB cap/marker overlay; no robot commands')
    sp.add_argument('--image-topic', default='/camera/camera/color/image_raw')
    sp.add_argument('--info-topic', default='/camera/camera/color/camera_info')
    sp.add_argument('--camera-qos', choices=('reliable', 'best_effort'), default='reliable')
    for name in ('check', 'snapshot', 'transport-check'):
        sp = sub.add_parser(name)
        sp.add_argument('--image-topic', default='/camera/camera/color/image_raw')
        sp.add_argument('--info-topic', default='/camera/camera/color/camera_info')
        sp.add_argument('--timeout', type=float, default=15.0)
        sp.add_argument('--camera-qos', choices=('reliable','best_effort'), default='reliable')
        if name == 'check':
            sp.add_argument('--duration', type=float, default=3.0)
        else:
            sp.add_argument('--output-dir', type=Path, default=DATA/'captures')
    sp = sub.add_parser('bottle-detect', help='Offline white circular cap candidates; no robot motion')
    sp.add_argument('capture',type=Path)
    sp = sub.add_parser('cube-detect', help='Offline OpenCV white-square candidate baseline; no robot motion')
    sp.add_argument('capture',type=Path)
    sp = sub.add_parser('marker')
    sp.add_argument('--dictionary', default='DICT_4X4_50')
    sp.add_argument('--id', type=int, default=0)
    sp.add_argument('--pixels', type=int, default=600)
    sp.add_argument('--output', type=Path, default=DATA/'marker_0.png')
    sp = sub.add_parser('detect')
    sp.add_argument('capture', type=Path, help='Snapshot directory containing image.png and metadata.json')
    sp.add_argument('--dictionary', default='DICT_4X4_50')
    sp.add_argument('--marker-size-mm', type=float,
                    help='Measured black-square side, excluding the surrounding white margin')
    for command in ('track', 'preview', 'return-view', 'check-feedback', 'ibvs-preview', 'ibvs-return', 'reacquire-check', 'bottle-localize'):
        sp = sub.add_parser(command, help=('REAL ROBOT: return toward saved view after MOVE confirmation'
                                           if command in ('return-view','ibvs-return') else
                                           'Read-only stationary vision test; no robot motion'))
        sp.add_argument('--seconds', type=float, default=10.)
        if command=='bottle-localize':sp.add_argument('--cap-diameter-mm',type=float,default=26.)
        sp.add_argument('--camera-qos', choices=('reliable','best_effort'), default='reliable')
        sp.add_argument('--candidate', type=Path, default=active_candidate(DATA.parents[1]))
        sp.add_argument('--validation', type=Path, default=DATA/'handeye/validation_20261020T143149.json')
        sp.add_argument('--calibration-file', type=Path, default=DATA.parent/'ur3e_calibration.yaml')
        sp.add_argument('--image-topic', default='/camera/camera/color/image_raw')
        sp.add_argument('--info-topic', default='/camera/camera/color/camera_info')
        sp.add_argument('--output-dir', type=Path, default=DATA/'tracking')
        if command in ('preview', 'return-view', 'check-feedback', 'ibvs-preview', 'ibvs-return', 'reacquire-check', 'bottle-localize'):
            sp.add_argument('--desired-view', type=Path, default=DATA/'desired_views/20261023T092431_stationary.json')
    return p


def acquire(args):
    import rclpy
    from cv_bridge import CvBridge
    from .acquisition import RGBReader, stamp_ns
    duration = getattr(args, 'duration', 0.0)
    if (not math.isfinite(duration) or duration < 0 or duration > 30 or
            not math.isfinite(args.timeout) or args.timeout <= duration or args.timeout > 120):
        raise ValueError('Use duration 0..30 s and a finite timeout above duration and at most 120 s')
    node = None
    rclpy.init(args=[])
    try:
        node = RGBReader(args.image_topic, args.info_topic, args.camera_qos)
        image, info, calibration = node.acquire(duration=duration, timeout=args.timeout)
        result = {'schema': 1, 'robot_motion': False, 'depth_used': False,
                  'camera_info_origin': 'driver_published_not_independently_validated',
                  'image_topic': args.image_topic, 'info_topic': args.info_topic,
                  'calibration': calibration.to_dict(), 'stream': node.stream_report()}
        if args.command == 'snapshot':
            bgr = CvBridge().imgmsg_to_cv2(image, desired_encoding='bgr8')
            calibration.check_image(bgr)
            folder = new_directory(args.output_dir, 'capture')
            write_png(folder/'image.png', bgr)
            result.update({'captured_utc': datetime.now(timezone.utc).isoformat(),
                           'image_file': 'image.png', 'stored_encoding': 'bgr8',
                           'sensor_encoding': image.encoding, 'image_stamp_ns': stamp_ns(image.header),
                           'info_stamp_ns': stamp_ns(info.header),
                           'image_sha256': hashlib.sha256((folder/'image.png').read_bytes()).hexdigest(),
                           'robot_camera_extrinsics': None})
            write_json(folder/'metadata.json', result)
            result = dict(result, capture_directory=str(folder))
        return result
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def detect_capture(args):
    folder = args.capture.expanduser()
    metadata = json.loads((folder/'metadata.json').read_text())
    if metadata.get('schema') != 1 or metadata.get('image_file') != 'image.png':
        raise ValueError('Unknown snapshot metadata schema')
    image_path = folder/'image.png'
    digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
    if digest != metadata.get('image_sha256'):
        raise ValueError('Snapshot image changed after capture')
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Cannot decode snapshot image')
    calibration = Calibration.from_dict(metadata['calibration'])
    side_m = None if args.marker_size_mm is None else args.marker_size_mm/1000
    measurements = detect(image, calibration, args.dictionary, side_m)
    result = {'schema': 1, 'robot_motion': False, 'depth_used': False,
              'capture_directory': str(folder), 'image_sha256': digest,
              'camera_frame': calibration.frame_id, 'dictionary': args.dictionary,
              'marker_black_square_side_m': side_m, 'markers': measurements,
              'pose_convention': 'T_camera_marker maps marker coordinates into RGB optical coordinates',
              'pose_warning': 'Planar pose candidates are ambiguous; reprojection alone is not validation. '
                              'No hand-eye transform or robot target is computed.'}
    annotated = image.copy()
    for measurement in measurements:
        polygon = np.rint(measurement['corners_px']).astype(np.int32)
        cv2.polylines(annotated, [polygon], True, (0, 255, 0), 2)
        cv2.putText(annotated, str(measurement['id']), tuple(polygon[0]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    output = new_directory(folder, 'detection')
    write_png(output/'annotated.png', annotated)
    write_json(output/'detections.json', result)
    return dict(result, detection_directory=str(output))


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == 'view':
            from .camera_view import run
            result = run(args)
        elif args.command == 'bottle-localize':
            from .bottle_localization import run
            result = run(args)
        elif args.command == 'bottle-detect':
            from .bottle_detection import run_capture
            result = run_capture(args)
        elif args.command == 'cube-detect':
            from .cube_detection import run_capture
            result = run_capture(args)
        elif args.command == 'reacquire-check':
            from .reacquisition import run_check
            result = run_check(args)
        elif args.command == 'ibvs-preview':
            from .ibvs import run_preview
            result = run_preview(args)
        elif args.command == 'transport-check':
            from .transport import run_transport_check
            result = run_transport_check(args)
        elif args.command == 'doctor':
            result = doctor()
        elif args.command == 'marker':
            write_png(args.output.expanduser(), marker_image(args.dictionary, args.id, args.pixels))
            result = {'marker_file': str(args.output.expanduser()), 'id': args.id,
                      'dictionary': args.dictionary,
                      'instruction': 'Print on a flat matte surface. Measure the black square side; '
                                     'PNG pixels do not establish physical size.'}
        elif args.command in ('return-view', 'check-feedback', 'preview', 'ibvs-return'):
            from .execute import run_return
            result = run_return(args)
        elif args.command in ('track', 'preview'):
            from .tracking import run_tracking
            result = run_tracking(args)
        elif args.command == 'detect':
            result = detect_capture(args)
        else:
            result = acquire(args)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, KeyError, RuntimeError, cv2.error, KeyboardInterrupt) as error:
        print('VISION CHECK FAILED: '+str(error), file=sys.stderr)
        return 2
