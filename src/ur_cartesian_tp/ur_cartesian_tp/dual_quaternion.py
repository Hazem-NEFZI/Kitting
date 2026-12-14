"""Rigid transforms: Hamilton quaternions (x,y,z,w), metres, active rotations.

Q = r + epsilon*d, d = 0.5 * (tx,ty,tz,0) * r. Composition A*B
applies B first. Both parts change sign together. Interpolation uses linear
translation and shortest-arc SLERP reconstructed as a unit dual quaternion;
it is deliberately not screw-linear interpolation (ScLERP).
"""
from dataclasses import dataclass
import math


def mul(a, b):
    x, y, z, w = a
    X, Y, Z, W = b
    return (w*X+x*W+y*Z-z*Y, w*Y-x*Z+y*W+z*X,
            w*Z+x*Y-y*X+z*W, w*W-x*X-y*Y-z*Z)


def conjugate(q):
    return (-q[0], -q[1], -q[2], q[3])


def unit(q, strict=False):
    q = tuple(float(v) for v in q)
    if len(q) != 4 or not all(math.isfinite(v) for v in q):
        raise ValueError('Quaternion must contain four finite values')
    n = math.sqrt(sum(v*v for v in q))
    if n < 1e-12 or (strict and abs(n-1) > 1e-3):
        raise ValueError('Orientation must be a unit quaternion (norm tolerance 0.001)')
    return tuple(v/n for v in q)


@dataclass(frozen=True)
class DualQuaternion:
    real: tuple
    dual: tuple

    def __post_init__(self):
        if len(self.real) != 4 or len(self.dual) != 4:
            raise ValueError('Dual quaternion requires two four-component parts')
        if not all(math.isfinite(v) for v in self.real + self.dual):
            raise ValueError('Nonfinite dual quaternion')
        if abs(sum(v*v for v in self.real)-1) > 1e-8:
            raise ValueError('Real part must be unit length')
        if abs(sum(a*b for a, b in zip(self.real, self.dual))) > 1e-8:
            raise ValueError('Dual quaternion violates the Study condition')

    @classmethod
    def from_pose(cls, translation, quaternion):
        t = tuple(float(v) for v in translation)
        if len(t) != 3 or not all(math.isfinite(v) for v in t):
            raise ValueError('Translation must contain three finite values')
        r = unit(quaternion)
        # Canonicalize by the first nonzero component in w,z,y,x order.
        sign = next((1 if v > 0 else -1 for v in reversed(r) if abs(v) > 1e-12), 1)
        r = tuple(sign*v for v in r)
        return cls(r, tuple(0.5*v for v in mul(t+(0.0,), r)))

    def to_pose(self):
        t = mul(self.dual, conjugate(self.real))
        return tuple(2*v for v in t[:3]), self.real

    def __mul__(self, other):
        r = mul(self.real, other.real)
        a, b = mul(self.real, other.dual), mul(self.dual, other.real)
        result = DualQuaternion(r, tuple(x+y for x, y in zip(a, b)))
        return DualQuaternion.from_pose(*result.to_pose())

    def inverse(self):
        r = conjugate(self.real)
        d = mul(mul(r, self.dual), r)
        return DualQuaternion(r, tuple(-v for v in d))

    def interpolate(self, target, fraction):
        if not math.isfinite(fraction) or not 0 <= fraction <= 1:
            raise ValueError('Interpolation fraction must be in [0,1]')
        t0, q0 = self.to_pose()
        t1, q1 = target.to_pose()
        dot = sum(a*b for a, b in zip(q0, q1))
        if dot < 0:
            # Flip BOTH parts when changing a dual quaternion's sign.
            target = DualQuaternion(tuple(-v for v in target.real),
                                    tuple(-v for v in target.dual))
            t1, q1 = target.to_pose()
            dot = -dot
        dot = min(1.0, max(-1.0, dot))
        if dot > 0.9995:
            q = unit(tuple(a+fraction*(b-a) for a, b in zip(q0, q1)))
        else:
            angle = math.acos(dot)
            a = math.sin((1-fraction)*angle)/math.sin(angle)
            b = math.sin(fraction*angle)/math.sin(angle)
            q = tuple(a*x+b*y for x, y in zip(q0, q1))
        return DualQuaternion.from_pose(tuple(a+fraction*(b-a) for a, b in zip(t0, t1)), q)


def pose_error(a, b):
    ta, qa = a.to_pose()
    tb, qb = b.to_pose()
    distance = math.sqrt(sum((x-y)**2 for x, y in zip(ta, tb)))
    angle = 2*math.acos(min(1.0, abs(sum(x*y for x, y in zip(qa, qb)))))
    return distance, angle
