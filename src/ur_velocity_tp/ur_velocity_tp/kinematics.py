"""URDF forward kinematics and geometric Jacobian; no MoveIt dependency."""
from dataclasses import dataclass
import math
import xml.etree.ElementTree as ET
import numpy as np


def rpy_matrix(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                     [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                     [-sp, cp*sr, cp*cr]], dtype=float)


def axis_rotation(axis, angle):
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3)*c + (1-c)*np.outer(axis, axis) + s*K


def orientation_error(target, current):
    delta = target @ current.T
    cosine = float(np.clip((np.trace(delta)-1)/2, -1, 1))
    angle = math.acos(cosine)
    skew = np.array([delta[2, 1]-delta[1, 2],
                     delta[0, 2]-delta[2, 0], delta[1, 0]-delta[0, 1]])
    if angle < 1e-5:
        return skew/2
    if angle >= math.radians(120):
        raise ValueError('Orientation change must be less than 120 degrees per move')
    return angle*skew/(2*math.sin(angle))


def capped(vector, limit):
    norm = float(np.linalg.norm(vector))
    return vector*min(1.0, limit/norm) if norm else vector


@dataclass(frozen=True)
class Joint:
    name: str
    kind: str
    origin: np.ndarray
    rotation: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float
    max_velocity: float


class Kinematics:
    def __init__(self, urdf, base='base_link', tip='tool0'):
        root = ET.fromstring(urdf)
        by_child = {}
        for joint in root.findall('joint'):
            child = joint.find('child').attrib['link']
            if child in by_child:
                raise ValueError('Multiple URDF parents for '+child)
            by_child[child] = joint
        chain = []
        link = tip
        while link != base:
            joint = by_child.get(link)
            if joint is None or len(chain) > 30:
                raise ValueError('No URDF chain from '+base+' to '+tip)
            chain.append(joint)
            link = joint.find('parent').attrib['link']
        self.chain = []
        self.names = []
        self.limits = {}
        for element in reversed(chain):
            name, kind = element.attrib['name'], element.attrib['type']
            if kind not in ('fixed', 'revolute', 'continuous'):
                raise ValueError('Unsupported URDF joint type: '+kind)
            origin = element.find('origin')
            xyz = np.array([float(v) for v in origin.attrib.get('xyz', '0 0 0').split()]) if origin is not None else np.zeros(3)
            rpy = [float(v) for v in origin.attrib.get('rpy', '0 0 0').split()] if origin is not None else [0., 0., 0.]
            if xyz.shape != (3,) or len(rpy) != 3 or not np.isfinite(xyz).all() or not np.isfinite(rpy).all():
                raise ValueError('Invalid URDF joint origin')
            axis_node = element.find('axis')
            axis = np.array([float(v) for v in axis_node.attrib['xyz'].split()]) if axis_node is not None else np.array([1., 0., 0.])
            if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-9:
                raise ValueError('Invalid URDF axis')
            axis = axis/np.linalg.norm(axis)
            lower, upper, velocity = -math.inf, math.inf, 0.0
            if kind != 'fixed':
                limit = element.find('limit')
                if limit is None:
                    raise ValueError('Missing limit on '+name)
                lower, upper = float(limit.attrib.get('lower', '-inf')), float(limit.attrib.get('upper', 'inf'))
                velocity = float(limit.attrib['velocity'])
                safety = element.find('safety_controller')
                if safety is not None:
                    lower = max(lower, float(safety.attrib.get('soft_lower_limit', '-inf')))
                    upper = min(upper, float(safety.attrib.get('soft_upper_limit', 'inf')))
                if lower >= upper or not math.isfinite(velocity) or velocity <= 0:
                    raise ValueError('Invalid joint limits on '+name)
                self.names.append(name)
                self.limits[name] = (lower, upper, velocity)
            self.chain.append(Joint(name, kind, xyz, rpy_matrix(*rpy), axis, lower, upper, velocity))
        if len(self.names) != 6:
            raise ValueError('Expected six movable UR joints')

    def fk_jacobian(self, positions):
        if set(positions) != set(self.names) or not all(math.isfinite(positions[n]) for n in self.names):
            raise ValueError('Need six finite measured joint angles')
        rotation = np.eye(3)
        position = np.zeros(3)
        axes, origins = [], []
        for joint in self.chain:
            position = position + rotation @ joint.origin
            rotation = rotation @ joint.rotation
            if joint.kind != 'fixed':
                axes.append(rotation @ joint.axis)
                origins.append(position.copy())
                rotation = rotation @ axis_rotation(joint.axis, positions[joint.name])
        jacobian = np.zeros((6, 6))
        for i, (axis, origin) in enumerate(zip(axes, origins)):
            jacobian[:3, i] = np.cross(axis, position-origin)
            jacobian[3:, i] = axis
        return position, rotation, jacobian


def feedback_velocity(jacobian, position_error, rotation_error, max_joint_velocity=0.08, max_linear_velocity=0.010):
    linear = capped(0.7*np.asarray(position_error, dtype=float), max_linear_velocity)
    angular = capped(0.7*np.asarray(rotation_error, dtype=float), 0.050)
    if not np.isfinite(jacobian).all() or not np.isfinite(linear).all() or not np.isfinite(angular).all():
        raise ValueError('Nonfinite feedback input')
    desired = np.r_[linear, angular]
    sigma_min = float(np.linalg.svd(jacobian, compute_uv=False)[-1])
    # Vary damping continuously: a hard threshold makes joint commands jump
    # whenever measurements cross it, even for an almost unchanged Jacobian.
    blend = float(np.clip((sigma_min-0.025)/0.05, 0.0, 1.0))
    blend = blend*blend*(3.0-2.0*blend)
    damping = 0.04-0.02*blend
    velocity = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping**2*np.eye(6), desired)
    return capped(velocity, max_joint_velocity)
