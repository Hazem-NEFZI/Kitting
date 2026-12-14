import numpy as np
import pytest
from ur_vision_tp.tracking import checked_transform, world_candidates
from ur_vision_tp.cli import parser


def test_composes_camera_to_tool_to_base_in_correct_order():
    a=np.eye(4);a[:3,3]=[1,2,3]
    x=np.eye(4);x[:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]];x[:3,3]=[.1,0,0]
    b=np.eye(4);b[:3,3]=[.2,0,.5]
    expected=a@x@b
    other=b.copy();other[0,3]=.25
    markers=[dict(id=0,pose_candidates=[dict(T_camera_marker=b.tolist(),reprojection_point_rms_px=.2),
                                       dict(T_camera_marker=other.tolist(),reprojection_point_rms_px=.5)])]
    result=world_candidates(a,x,expected,markers,0)
    assert len(result)==2
    assert np.allclose(result[0]['translation_m'],[1.1,2.2,3.5])
    assert result[0]['difference_from_fixed_reference_mm']==pytest.approx(0)
    assert result[1]['difference_from_fixed_reference_mm']==pytest.approx(50)


def test_reference_does_not_replace_measured_position():
    ref=np.eye(4);ref[0,3]=10
    r=world_candidates(np.eye(4),np.eye(4),ref,[dict(id=0,pose_candidates=[dict(
        T_camera_marker=np.eye(4).tolist(),reprojection_point_rms_px=1)])],0)
    assert r[0]['translation_m']==[0,0,0]
    assert r[0]['difference_from_fixed_reference_mm']==10000


def test_duplicate_or_missing_marker_refused():
    with pytest.raises(ValueError,match='exactly one'):
        world_candidates(np.eye(4),np.eye(4),np.eye(4),[dict(id=0),dict(id=0)],0)
    with pytest.raises(ValueError,match='exactly one'):
        world_candidates(np.eye(4),np.eye(4),np.eye(4),[],0)


def test_invalid_transform_refused():
    t=np.eye(4);t[0,0]=2
    with pytest.raises(ValueError,match='Invalid calibration'):
        checked_transform(t)


def test_simple_tracking_command_available():
    args=parser().parse_args(['track'])
    assert args.seconds==10
    assert args.candidate.name=='candidate.json'
