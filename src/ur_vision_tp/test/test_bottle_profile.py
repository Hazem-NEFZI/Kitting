"""Physical dimensions and conservative extents, without ROS requests."""
import copy
import json
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from ur_vision_tp.bottle_profile import components
from ur_vision_tp.lying_teach import supported_geometry

ROOT=Path(__file__).resolve().parents[3]


def inputs():
    f=json.loads((ROOT/'src/ur_vision_tp/test/fixtures/measured_support_20261214.json').read_text())
    scene=copy.deepcopy(f['scene'])
    scene['evidence']['marker_base_m'][2]=.006
    g=supported_geometry(scene,f['grasp_pose'],np.array([0,0,.15272]),'y',0.)
    config=json.loads((ROOT/'src/ur_vision_tp/config/lying_bottle_task.json').read_text())
    return g,config


def test_body_and_cap_cover_measured_extents_and_keep_unknown_shoulder_full_width():
    geometry,config=inputs();before=copy.deepcopy(geometry)
    body,cap=components(geometry,config)
    assert geometry==before
    assert np.allclose(body['dimensions_m'],[.107,.022])
    assert np.allclose(cap['dimensions_m'],[.029,.015])
    rotation=Rotation.from_quat(geometry['quaternion_tool_xyzw']).as_matrix()
    centre=np.array(geometry['centre_tool_m'])
    for part,expected in ((body,-.0125),(cap,.0515)):
        pose=np.array(part['T_tool0_shape'])
        assert np.allclose(pose[:3,:3],rotation)
        assert np.allclose(rotation.T@(pose[:3,3]-centre),[0,0,expected])
    # No axial gaps: body/cap overlap 4 mm at their padded boundary.
    assert np.isclose(-.0125+.107/2-(.0515-.029/2),.004)
    assert np.isclose(-.0125-.107/2,-.066)
    assert np.isclose(.0515+.029/2,.066)


@pytest.mark.parametrize('key,value',[('cap_length_mm',0),('length_mm',130),
                                    ('body_diameter_mm',float('nan')),('cap_diameter_mm',40)])
def test_changed_or_invalid_bottle_measurements_reject(key,value):
    geometry,config=inputs();config[key]=value
    with pytest.raises(ValueError):components(geometry,config)


def test_profile_requires_supported_axis_and_original_construction_margin():
    geometry,config=inputs()
    for changes in ({'source':'guessed'},{'height_m':.134},{'nominal_radius_m':.021}):
        with pytest.raises(ValueError):components(dict(geometry,**changes),config)
