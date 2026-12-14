"""Validate the raw-image intrinsics supplied by sensor_msgs/CameraInfo."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Calibration:
    width: int
    height: int
    frame_id: str
    distortion_model: str
    k: np.ndarray
    d: np.ndarray

    @classmethod
    def from_dict(cls, value):
        width, height = int(value['width']), int(value['height'])
        frame = str(value['frame_id'])
        k = np.asarray(value['k'], dtype=float).reshape(3, 3)
        d = np.asarray(value['d'], dtype=float).reshape(-1)
        model = str(value['distortion_model'])
        if width <= 0 or height <= 0 or not frame.strip():
            raise ValueError('Camera dimensions and optical frame must be present')
        if not np.isfinite(k).all() or not np.isfinite(d).all():
            raise ValueError('Camera calibration contains nonfinite values')
        if k[0, 0] <= 0 or k[1, 1] <= 0 or not np.allclose(k[2], [0, 0, 1]):
            raise ValueError('Camera is uncalibrated or has an invalid intrinsic matrix')
        if abs(k[0, 1]) > 1e-8 or abs(k[1, 0]) > 1e-8:
            raise ValueError('Skewed intrinsics are not supported by this measurement pipeline')
        if model not in ('plumb_bob', 'rational_polynomial'):
            raise ValueError('Unsupported raw-image distortion model: '+model)
        allowed = (0, 4, 5) if model == 'plumb_bob' else (8, 12, 14)
        if len(d) not in allowed:
            raise ValueError('Distortion coefficients do not match the declared model')
        return cls(width, height, frame, model, k, d)

    def to_dict(self):
        return {'width': self.width, 'height': self.height, 'frame_id': self.frame_id,
                'distortion_model': self.distortion_model,
                'k': self.k.reshape(-1).tolist(), 'd': self.d.tolist()}

    def check_image(self, image):
        if image.shape[:2] != (self.height, self.width):
            raise ValueError('Image resolution differs from CameraInfo; do not reuse scaled intrinsics')
