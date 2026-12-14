"""Measured body/cap collision primitives; no ROS or physical commands.

The cap is narrower than the body. Keep the unmeasured shoulder inside a
full-diameter body cylinder: there is deliberately no guessed shoulder taper.
All dimensions and offsets include the existing 2 mm construction allowance.
This proposal does not authorize replacing an installed collision object.
"""
import math
import numpy as np
from scipy.spatial.transform import Rotation


def components(geometry, measurements):
    """Return tool-frame body/cap cylinders from a supported calibration.

    Calibration's local Z points bottom-to-cap; its origin is the padded body
    centre, not the cap or TCP. Retain that measured axis and centre exactly.
    """
    from .lying_teach import geometry_parameters
    centre, quaternion, height, radius = geometry_parameters(geometry, None, None)
    if geometry.get('source') != 'observed_axis_and_recorded_supported_grasp':
        raise ValueError('Body/cap profile requires an observed supported calibration')
    values = np.asarray([measurements[k] for k in (
        'length_mm', 'body_diameter_mm', 'cap_length_mm', 'cap_diameter_mm')], float)/1000
    if not np.isfinite(values).all():
        raise ValueError('Bottle measurements must be finite')
    length, diameter, cap_length, cap_diameter = values
    # This project has taught only this measured bottle. Different bottles need
    # a new calibration and review; no generic proportions are inferred.
    if not np.allclose(values, [.128, .040, .025, .026], rtol=0, atol=1e-9):
        raise ValueError('Profile is for the measured 128/40/25/26 mm bottle only')
    padding = (height-length)/2
    if (not math.isclose(padding, .002, abs_tol=1e-9)
            or not math.isclose(radius, diameter/2+padding, abs_tol=1e-9)
            or not math.isclose(float(geometry['nominal_radius_m']), diameter/2, abs_tol=1e-9)):
        raise ValueError('Profile and supported calibration margins disagree')
    rotation = Rotation.from_quat(quaternion).as_matrix()
    result = []
    for name, axial_centre, axial_length, part_radius in (
        ('bottle_body_and_unmeasured_shoulder', -cap_length/2, length-cap_length, diameter/2),
        ('measured_cap', (length-cap_length)/2, cap_length, cap_diameter/2),
    ):
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = centre+rotation[:, 2]*axial_centre
        result.append(dict(name=name, primitive='cylinder',
            dimensions_m=[float(axial_length+2*padding), float(part_radius+padding)],
            T_tool0_shape=transform.tolist()))
    return result
