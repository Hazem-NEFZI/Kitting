import copy
import json
from pathlib import Path
import numpy as np
import pytest
from ur_vision_tp.gripper_candidate import build,build_measured

ROOT=Path(__file__).resolve().parents[3]


def inputs():
    return (json.loads((ROOT/'tp_data/vision/search/generated_scene.json').read_text()),
            json.loads((ROOT/'src/ur_vision_tp/config/grasp_tcp.json').read_text()))


def test_finger_candidate_is_separate_unverified_and_retains_camera_and_bridge():
    model,tcp=inputs();original=copy.deepcopy(model);candidate=build(model,tcp)
    assert model==original and not candidate['environment_verified'] and not candidate['applied_to_moveit']
    assert candidate['candidate_only'] and candidate['gripper_candidate']['physical_review_required']
    before=model['attached'][0]['components'];after=candidate['attached'][0]['components']
    for name in ('d435_with_local_connector_reserve','mount_bridge_proxy'):
        assert next(c for c in before if c['name']==name)==next(c for c in after if c['name']==name)
    assert len(after)==7
    assert not any(c['name']=='gripper_all_yaw_envelope' for c in after)
    assert np.allclose(tcp['translation_m'],[0,0,.15272])


@pytest.mark.parametrize('opening,padding',[(100,.002),(float('nan'),.002),(37,0),(37,.02)])
def test_invalid_candidate_dimensions_fail_closed(opening,padding):
    with pytest.raises(ValueError):build(*inputs(),opening_mm=opening,padding_m=padding)


def test_reported_finger_dimensions_and_real_gap_are_preserved_with_padding():
    model,tcp=inputs();original=copy.deepcopy(model)
    result=build_measured(model,tcp)
    assert model==original and not result['applied_to_moveit']
    assert not result['environment_verified'] and result['candidate_only']
    parts=result['attached'][0]['components']
    right=next(p for p in parts if p['name']=='right_measured_finger')
    left=next(p for p in parts if p['name']=='left_measured_finger')
    assert np.allclose(right['dimensions_m'],[.039,.015,.049])
    inner_right=np.array(right['T_tool0_shape'])[1,3]-right['dimensions_m'][1]/2
    inner_left=np.array(left['T_tool0_shape'])[1,3]+left['dimensions_m'][1]/2
    assert np.isclose(inner_right-inner_left,.033)
    assert np.isclose(np.array(right['T_tool0_shape'])[2,3]+.045/2,.15272)
    for name in ('d435_with_local_connector_reserve','mount_bridge_proxy'):
        assert next(p for p in parts if p['name']==name)==next(p for p in model['attached'][0]['components'] if p['name']==name)
