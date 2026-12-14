import math
import pytest
from ur_cartesian_tp.dual_quaternion import DualQuaternion as DQ, pose_error, unit


def assert_pose(a, b):
    assert pose_error(a, b) == pytest.approx((0, 0), abs=5e-8)


def test_round_trip():
    q = unit((0.2, -0.1, 0.3, 0.9))
    pose = DQ.from_pose((0.1, -0.2, 0.3), q)
    t, actual = pose.to_pose()
    assert t == pytest.approx((0.1, -0.2, 0.3))
    assert actual == pytest.approx(q)
    assert sum(a*b for a, b in zip(pose.real, pose.dual)) == pytest.approx(0)


def test_composition_rotates_translation():
    a = DQ.from_pose((1, 0, 0), (0, 0, math.sqrt(0.5), math.sqrt(0.5)))
    b = DQ.from_pose((1, 0, 0), (0, 0, 0, 1))
    t, _ = (a*b).to_pose()
    assert t == pytest.approx((1, 1, 0))
    assert (b*a).to_pose()[0] == pytest.approx((2, 0, 0))


def test_inverse_both_orders():
    a = DQ.from_pose((0.3, -0.8, 0.1), (0.1, 0.2, 0.4, 0.8))
    identity = DQ.from_pose((0, 0, 0), (0, 0, 0, 1))
    assert_pose(a*a.inverse(), identity)
    assert_pose(a.inverse()*a, identity)


def test_interpolation_endpoints_and_midpoint():
    a = DQ.from_pose((0, 0, 0), (0, 0, 0, 1))
    b = DQ.from_pose((1, 2, 3), (0, 0, 1, 0))
    assert_pose(a.interpolate(b, 0), a)
    assert_pose(a.interpolate(b, 1), b)
    t, q = a.interpolate(b, 0.5).to_pose()
    assert t == pytest.approx((0.5, 1, 1.5))
    assert q == pytest.approx((0, 0, math.sqrt(0.5), math.sqrt(0.5)))


def test_antipodal_signs_and_shortest_arc():
    a = DQ.from_pose((0.1, 0.2, 0.3), (0.1, 0.2, 0.3, 0.9))
    neg = DQ(tuple(-v for v in a.real), tuple(-v for v in a.dual))
    assert_pose(a.interpolate(neg, 0.5), a)
    qa = (0, 0, math.sin(math.radians(85)), math.cos(math.radians(85)))
    qb = (0, 0, math.sin(math.radians(-85)), math.cos(math.radians(-85)))
    midpoint = DQ.from_pose((0, 0, 0), qa).interpolate(DQ.from_pose((0, 0, 0), qb), 0.5)
    assert abs(midpoint.real[2]) == pytest.approx(1)


@pytest.mark.parametrize('q', [(0, 0, 0, 0), (0, 0, 0, 2), (0, 0, float('nan'), 1)])
def test_invalid_orientation(q):
    with pytest.raises(ValueError):
        unit(q, strict=True)


def test_invalid_translation_and_interpolation():
    with pytest.raises(ValueError):
        DQ.from_pose((0, 0, float('inf')), (0, 0, 0, 1))
    a = DQ.from_pose((0, 0, 0), (0, 0, 0, 1))
    with pytest.raises(ValueError):
        a.interpolate(a, 1.1)
