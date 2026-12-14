"""Live RGB detection overlay. Subscriptions only; no robot command interfaces."""
import os
import time
import cv2
import numpy as np


def annotate(image, cal):
    from .bottle_detection import candidates
    from .markers import detect
    caps, _ = candidates(image, min_axis_ratio=.35)
    markers = detect(image, cal, side_m=.079)
    out = image.copy()
    for i, cap in enumerate(caps):
        contour = np.array(cap['outline_px'], np.int32)
        cv2.polylines(out, [contour], True, (0, 255, 0), 2)
        u, v = map(int, cap['centre_px'])
        cv2.drawMarker(out, (u, v), (0, 255, 0), cv2.MARKER_CROSS, 14, 1)
        cv2.putText(out, f'cap {i}', (u+8, max(15, v-8)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 0), 1)
    for marker in markers:
        poly = np.array(marker['corners_px'], np.int32)
        cv2.polylines(out, [poly], True, (255, 200, 0), 2)
        u, v = poly[0]; cv2.putText(out, f'ID {marker["id"]}', (u, max(35, v-8)), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 200, 0), 1)
    valid = len(caps) == 1 and sum(m['id'] == 0 for m in markers) == 1
    line = f'READ ONLY | cap candidates: {len(caps)} | marker 0: {sum(m["id"] == 0 for m in markers)}'
    cv2.rectangle(out, (0, 0), (image.shape[1], 27), (0, 0, 0), -1)
    cv2.putText(out, line, (7, 19), cv2.FONT_HERSHEY_SIMPLEX, .48,
                (0, 255, 0) if valid else (0, 180, 255), 1)
    return out


def run(args):
    if not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        raise RuntimeError('Open the viewer from a terminal in your graphical desktop session')
    import rclpy
    from cv_bridge import CvBridge
    from .acquisition import RGBReader, stamp_ns, validate_pair
    node = None; last = None; bridge = CvBridge(); window = 'Kitting RGB - read only - Q/Esc to close'
    rclpy.init(args=[])
    try:
        node = RGBReader(args.image_topic, args.info_topic, args.camera_qos)
        cv2.namedWindow(window, cv2.WINDOW_NORMAL); cv2.resizeWindow(window, 960, 720)
        start = received = time.monotonic(); frames = 0; window_seen = False
        cv2.imshow(window, np.zeros((480, 640, 3), dtype=np.uint8))
        print('READ ONLY camera window. Green: cap candidate; blue: decoded marker. Q or Esc closes. No arm/gripper commands.', flush=True)
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=.01)
            if node.last_pair is not None:
                image, info, cal = node.last_pair; stamp = stamp_ns(image.header)
                if stamp != last:
                    validate_pair(image, info, node.get_clock().now().nanoseconds)
                    last = stamp; received = time.monotonic()
                    out = annotate(bridge.imgmsg_to_cv2(image, 'bgr8'), cal)
                    cv2.imshow(window, out); frames += 1
            if time.monotonic()-(received if frames else start) > 5:
                raise RuntimeError('Camera stream unavailable for 5 seconds; viewer stopped')
            key = cv2.waitKey(1) & 255
            if key in (27, ord('q')):
                break
            # Some GUI backends report 0/-1 while the window is mapping or
            # when visibility querying is unsupported. Only infer a close
            # after it has actually been observed visible.
            visibility = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE)
            if visibility >= 1:
                window_seen = True
            elif window_seen and visibility == 0:
                break
        return dict(robot_motion=False, frames_displayed=frames)
    finally:
        cv2.destroyAllWindows()
        if node is not None: node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()
