import numpy as np
from ur_vision_tp.preview import preview_velocity
from ur_vision_tp.cli import parser


def transform(x=0,y=0,z=0):
    t=np.eye(4);t[:3,3]=[x,y,z];return t


def preview(a,x,b,desired,j=None):
    return preview_velocity(a,x,b,desired,np.eye(6) if j is None else j,np.zeros((4,2)),np.zeros((4,2)))


def test_same_view_has_zero_error_and_velocity():
    a=transform(.3,.2,.4);x=transform(.06,0,.03);b=transform(.1,0,.3)
    r=preview(a,x,b,b)
    assert r['position_error_mm']<1e-8
    assert np.allclose(r['proposed_joint_velocity_rad_s'],0)
    assert r['within_tolerance']


def test_positive_camera_displacement_requests_negative_correction():
    # Fixed marker: camera moved +10 mm in x from the desired view.
    r=preview(transform(.01),np.eye(4),transform(-.01,0,.3),transform(0,0,.3))
    assert np.allclose(r['position_error_base_m'],[-.01,0,0])
    assert r['proposed_joint_velocity_rad_s'][0]<0
    assert np.linalg.norm(r['proposed_joint_velocity_rad_s'])<=.02


def test_camera_offset_and_rotated_mount_produce_correct_tool_target():
    import cv2
    x=transform(.06,.02,.03);x[:3,:3]=cv2.Rodrigues(np.array([0.,0.,1.]))[0]
    actual=transform(.3,.2,.4)
    wanted=transform(.3,.2,.4);wanted[:3,:3]=cv2.Rodrigues(np.array([0.,.03,0.]))[0]
    marker=transform(.2,.1,.0)
    b=np.linalg.inv(actual@x)@marker;desired=np.linalg.inv(wanted@x)@marker
    r=preview(actual,x,b,desired)
    assert np.linalg.norm(r['position_error_base_m'])<1e-8
    assert abs(r['orientation_error_deg']-np.degrees(.03))<1e-7


def test_large_error_returns_zero_proposal():
    r=preview(np.eye(4),np.eye(4),transform(-.1,0,.3),transform(0,0,.3))
    assert not r['inside_preview_envelope']
    assert np.allclose(r['proposed_joint_velocity_rad_s'],0)
    assert r['blocked_reason']


def test_preview_command_defaults():
    a=parser().parse_args(['preview'])
    assert a.seconds==10
    assert a.desired_view==parser().parse_args(['return-view']).desired_view
    assert a.desired_view.name=='20261023T092431_stationary.json'
