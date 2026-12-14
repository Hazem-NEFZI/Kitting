"""Build the UR3e description using the measured factory calibration."""
from pathlib import Path
import xml.etree.ElementTree as ET
import xacro
from ament_index_python.packages import get_package_share_directory
from ament_index_python.search_paths import get_search_paths


def description(calibration_file):
    package = Path(get_package_share_directory('ur_description'))
    calibration = Path(calibration_file)
    if not calibration.is_file():
        raise RuntimeError('Calibration file is missing: '+str(calibration))
    current = _description_at(package, calibration)
    # xacro embeds its input filename in generated XML comments. A newly built
    # overlay can therefore break saved raw hashes without changing any robot
    # element. Prefer a stable underlay representation ONLY when the complete
    # parsed XML is identical. Real geometry/limits/control changes remain visible.
    for prefix in reversed(get_search_paths()):
        underlay = Path(prefix)/'share/ur_description'
        if underlay == package:
            break
        if not (underlay/'urdf/ur.urdf.xacro').is_file():
            continue
        try:
            reference = _description_at(underlay, calibration)
        except (xacro.XacroException, OSError):
            continue
        return stable_equivalent_xml(current, reference)
    return current


def stable_equivalent_xml(current, reference):
    """Drop XML comments for comparison, never robot attributes/elements/text."""
    return (reference if ET.tostring(ET.fromstring(current)) ==
            ET.tostring(ET.fromstring(reference)) else current)


def _description_at(package, calibration):
    mappings = {
        'name': 'ur', 'ur_type': 'ur3e', 'prefix': '', 'robot_ip': '192.168.1.102',
        'joint_limit_params': str(package/'config/ur3e/joint_limits.yaml'),
        'kinematics_params': str(calibration),
        'physical_params': str(package/'config/ur3e/physical_parameters.yaml'),
        'visual_params': str(package/'config/ur3e/visual_parameters.yaml'),
        'safety_limits': 'true', 'safety_pos_margin': '0.15', 'safety_k_position': '20',
    }
    return xacro.process_file(str(package/'urdf/ur.urdf.xacro'), mappings=mappings).toxml()


def joint_origins(xml):
    values = {}
    for joint in ET.fromstring(xml).findall('joint'):
        if joint.attrib['type'] not in ('revolute', 'continuous'):
            continue
        origin = joint.find('origin')
        values[joint.attrib['name']] = tuple(float(v) for key in ('xyz', 'rpy')
            for v in (origin.attrib.get(key, '0 0 0') if origin is not None else '0 0 0').split())
    return values
