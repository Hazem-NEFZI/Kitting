"""Bounded, subscription-only acquisition of timestamp-matched raw RGB/CameraInfo."""
from collections import OrderedDict
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CameraInfo, Image

from .calibration import Calibration


def stamp_ns(header):
    stamp = header.stamp
    if not 0 <= stamp.nanosec < 1_000_000_000:
        raise ValueError('Invalid sensor nanosecond timestamp')
    value = stamp.sec*1_000_000_000+stamp.nanosec
    if value <= 0:
        raise ValueError('Zero or negative sensor timestamp')
    return value


def validate_pair(image, info, now_ns, max_age=0.5):
    image_time, info_time = stamp_ns(image.header), stamp_ns(info.header)
    if abs(image_time-info_time) > 5_000_000:
        raise ValueError('Image and CameraInfo differ by more than 5 ms')
    for sensor_time in (image_time, info_time):
        age = (now_ns-sensor_time)/1e9
        if not -0.1 <= age <= max_age:
            raise ValueError(f'Image or CameraInfo timestamp is stale or in the future (age {age*1000:.1f} ms; allowed -100..{max_age*1000:g} ms)')
    calibration = Calibration.from_dict({
        'width': info.width, 'height': info.height, 'frame_id': info.header.frame_id,
        'distortion_model': info.distortion_model, 'k': list(info.k), 'd': list(info.d)})
    if image.header.frame_id != calibration.frame_id:
        raise ValueError('Image and CameraInfo optical frames do not match')
    if (image.width, image.height) != (calibration.width, calibration.height):
        raise ValueError('Image and CameraInfo dimensions do not match')
    if image.encoding not in ('rgb8', 'bgr8'):
        raise ValueError('Expected raw RGB8/BGR8 image, received '+image.encoding)
    if image.step < image.width*3 or len(image.data) != image.step*image.height:
        raise ValueError('RGB payload length/row stride is invalid')
    if info.binning_x not in (0, 1) or info.binning_y not in (0, 1):
        raise ValueError('Binned CameraInfo requires an explicit intrinsic adjustment')
    roi = info.roi
    if roi.x_offset or roi.y_offset or roi.width not in (0, info.width) or roi.height not in (0, info.height):
        raise ValueError('Cropped CameraInfo requires an explicit intrinsic adjustment')
    return calibration


def camera_qos(mode='reliable'):
    """Bounded volatile queues; reliable delivery still obeys image-age checks."""
    if mode not in ('reliable', 'best_effort'):
        raise ValueError('Unknown camera QoS mode')
    return QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=5,
                      reliability=(ReliabilityPolicy.RELIABLE if mode=='reliable'
                                   else ReliabilityPolicy.BEST_EFFORT),
                      durability=DurabilityPolicy.VOLATILE)


class RGBReader(Node):
    def __init__(self, image_topic, info_topic, qos_mode='reliable'):
        super().__init__('ur_vision_rgb_reader')
        self._images, self._infos = OrderedDict(), OrderedDict()
        self.samples = []
        self.last_pair = None
        self.last_error = 'No image/CameraInfo pair received'
        self.create_subscription(Image, image_topic, self.on_image, camera_qos(qos_mode))
        self.create_subscription(CameraInfo, info_topic, self.on_info, camera_qos(qos_mode))

    def on_image(self, message):
        self._store(self._images, message)

    def on_info(self, message):
        self._store(self._infos, message)

    def _store(self, buffer, message):
        try:
            timestamp = stamp_ns(message.header)
            buffer[timestamp] = message
            while len(buffer) > 16:
                buffer.popitem(last=False)
            self._match()
        except ValueError as error:
            self.last_error = str(error)

    def _match(self):
        if not self._images or not self._infos:
            return
        for image_time in list(self._images):
            info_time = min(self._infos, key=lambda t: abs(t-image_time))
            if abs(info_time-image_time) > 5_000_000:
                continue
            image, info = self._images.pop(image_time), self._infos[info_time]
            if self.samples and image_time <= self.samples[-1]:
                continue
            calibration = validate_pair(image, info, self.get_clock().now().nanoseconds)
            if self.last_pair is not None and calibration.to_dict() != self.last_pair[2].to_dict():
                raise RuntimeError('Camera profile/intrinsics changed during acquisition; restart the check')
            self.samples.append(image_time)
            self.last_pair = (image, info, calibration)
            if len(self.samples) > 3000:
                raise ValueError('Acquisition sample limit reached')

    def acquire(self, duration=0.0, timeout=15.0):
        started = time.monotonic()
        first = None
        minimum = 1 if duration == 0 else 10
        while time.monotonic()-started < timeout:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.last_pair is None:
                continue
            if first is None:
                first = time.monotonic()
            if len(self.samples) >= minimum and time.monotonic()-first >= duration:
                image, info, calibration = self.last_pair
                # Recheck freshness at return, even if a stream stopped meanwhile.
                validate_pair(image, info, self.get_clock().now().nanoseconds)
                return image, info, calibration
        raise RuntimeError('RGB acquisition timed out: '+self.last_error)

    def stream_report(self):
        times = (np.asarray(self.samples, dtype=np.int64)-self.samples[0])/1e9
        intervals = np.diff(times)
        return {'matched_frames': len(times),
                'observed_fps': float(1/np.median(intervals)) if len(intervals) else None,
                'effective_fps': float((len(times)-1)/times[-1]) if len(times)>1 and times[-1]>0 else None,
                'max_interframe_gap_s': float(max(intervals)) if len(intervals) else None,
                'stamp_first_ns': int(self.samples[0]), 'stamp_last_ns': int(self.samples[-1])}
