"""Bounded real target shifts preserve bottle placement and original teaching."""
import copy
import json
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ur_vision_tp.bottle_profile import components
from ur_vision_tp.gripper_candidate import build_measured
from ur_vision_tp.grasp_clearance import propose,shift_pose,corrected_targets,correct_trial
from ur_vision_tp.lying_recipe import pose_matrix

ROOT=Path(__file__).resolve().parents[3]


def inputs():
    load=lambda p:json.loads((ROOT/p).read_text())
    memory=load('tp_data/vision/lying_bottle/teaching.json')
    config=load('src/ur_vision_tp/config/lying_bottle_task.json')
    gripper=build_measured(load('tp_data/vision/search/generated_scene.json'),load('src/ur_vision_tp/config/grasp_tcp.json'))
    return memory,config,gripper


def test_correction_separates_full_padded_fingers_from_unchanged_shoulder():
    memory,config,gripper=inputs();original=copy.deepcopy(memory)
    correction=propose(memory['carry_geometry'],config,gripper)
    assert correction['shift_m']==.006
    assert correction['minimum_nominal_cap_overlap_m']>.010
    assert correction['robot_motion'] is False and correction['sequence_execution_enabled'] is False
    assert memory==original
    body,_=components(correction['carry_geometry'],config)
    axis=Rotation.from_quat(memory['carry_geometry']['quaternion_tool_xyzw']).apply([0,0,1.])
    boundary=np.array(body['T_tool0_shape'])[:3,3]@axis+body['dimensions_m'][0]/2
    for finger in gripper['attached'][0]['components']:
        if finger['name'] not in ('right_measured_finger','left_measured_finger'):continue
        t=np.array(finger['T_tool0_shape']);d=np.array(finger['dimensions_m'])
        nearest=t[:3,3]@axis-np.abs(t[:3,:3].T@axis)@(d/2)
        assert nearest-boundary>=.001


@pytest.mark.parametrize('euler',[(0,0,0),(.1,.2,.3),(0,np.pi/2,1.2),(np.pi,0,-.8)])
def test_changed_tool_pose_and_carry_offset_leave_world_bottle_exactly_fixed(euler):
    memory,config,gripper=inputs();g=memory['carry_geometry'];c=propose(g,config,gripper)
    pose=dict(translation_m=[.2,.3,.25],quaternion_xyzw=Rotation.from_euler('xyz',euler).as_quat().tolist())
    old_parts=components(g,config);new_parts=components(c['carry_geometry'],config)
    for old,new in zip(old_parts,new_parts):
        assert old['dimensions_m']==new['dimensions_m']
        assert np.allclose(pose_matrix(pose)@np.array(old['T_tool0_shape']),
                           pose_matrix(shift_pose(pose,c['delta_tool_m']))@np.array(new['T_tool0_shape']))


def test_corrected_targets_keep_home_and_preserve_original_points():
    memory,config,gripper=inputs();c=propose(memory['carry_geometry'],config,gripper)
    targets={k:v['tool_pose'] for k,v in memory['points'].items()};before=copy.deepcopy(targets)
    adjusted=corrected_targets(targets,c)
    assert targets==before and adjusted['home']==targets['home']
    assert np.isclose(np.linalg.norm(np.array(adjusted['grasp']['translation_m'])-targets['grasp']['translation_m']),.006)


def test_excessive_or_wrong_geometry_correction_rejects():
    memory,config,gripper=inputs();g=memory['carry_geometry']
    bad=copy.deepcopy(g);bad['centre_tool_m'][0]-=.020
    with pytest.raises(ValueError,match='exceeds'):propose(bad,config,gripper)
    for clearance in (0,float('nan'),.004):
        with pytest.raises(ValueError):propose(g,config,gripper,clearance_m=clearance)
    with pytest.raises(ValueError):propose(g,config,dict(gripper,kind='coarse'))
    with pytest.raises(ValueError):shift_pose(memory['points']['grasp']['tool_pose'],[.020,0,0])


def test_trial_correction_binds_model_and_cannot_double_apply_or_enable_execution():
    memory,config,_=inputs()
    load=lambda p:json.loads((ROOT/p).read_text())
    recipe={'carry_geometry':memory['carry_geometry']}
    trial=dict(targets={k:v['tool_pose'] for k,v in memory['points'].items()},
               robot_motion=False,sequence_execution_enabled=False,pending=[])
    model=load('tp_data/vision/search/generated_scene.json');tcp=load('src/ur_vision_tp/config/grasp_tcp.json')
    result=correct_trial(trial,recipe,config,model,tcp)
    assert len(result['clearance_correction']['proposed_tool_model_sha256'])==64
    assert not result['robot_motion'] and not result['sequence_execution_enabled']
    assert 'clearance_correction' not in trial
    with pytest.raises(ValueError,match='already'):correct_trial(result,recipe,config,model,tcp)
    with pytest.raises(ValueError,match='non-executable'):
        correct_trial(dict(trial,sequence_execution_enabled=True),recipe,config,model,tcp)
