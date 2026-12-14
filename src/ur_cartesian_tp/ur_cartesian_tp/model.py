"""Generate installed UR geometry with the actual extracted factory calibration."""
from pathlib import Path
import xml.etree.ElementTree as ET


def description(ur_type, calibration_file=''):
    import xacro
    from ament_index_python.packages import get_package_share_directory
    root = Path(get_package_share_directory('ur_description'))
    calibration_file = calibration_file or str(root/'config'/ur_type/'default_kinematics.yaml')
    if not Path(calibration_file).is_file():
        raise RuntimeError('Calibration file does not exist: '+calibration_file)
    mappings = {
        'name': 'ur', 'ur_type': ur_type, 'prefix': '', 'robot_ip': '192.168.1.102',
        'joint_limit_params': str(root/'config'/ur_type/'joint_limits.yaml'),
        'kinematics_params': str(calibration_file),
        'physical_params': str(root/'config'/ur_type/'physical_parameters.yaml'),
        'visual_params': str(root/'config'/ur_type/'visual_parameters.yaml'),
        'safety_limits': 'true', 'safety_pos_margin': '0.15', 'safety_k_position': '20',
    }
    return xacro.process_file(str(root/'urdf'/'ur.urdf.xacro'), mappings=mappings).toxml()


def joint_origins(xml):
    result = {}
    for joint in ET.fromstring(xml).findall('joint'):
        if joint.attrib['type'] not in ('revolute', 'continuous'):
            continue
        origin = joint.find('origin')
        result[joint.attrib['name']] = tuple(float(v) for key in ('xyz', 'rpy')
            for v in (origin.attrib.get(key, '0 0 0') if origin is not None else '0 0 0').split())
    return result
