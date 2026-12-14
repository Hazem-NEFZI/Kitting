"""Changed layouts must move object-relative targets, never the saved Home."""
import copy
import math
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from ur_vision_tp.lying_recipe import freeze,adapt,pose_matrix,marker_frame


def baseline():
    def pose(p):return dict(translation_m=p,quaternion_xyzw=[1.,0.,0.,0.])
    positions=dict(hover=[.2875,.2,.28272],grasp=[.2875,.2,.17272],lift=[.2875,.2,.28272],
                   preplace=[.4,.35,.28272],place=[.4,.35,.21872],retreat=[.4,.35,.30],home=[-.1,.03,.515])
    points={s:dict(tool_pose=pose(p),model_hash='model',joints_rad={'joint':0.}) for s,p in positions.items()}
    geometry=dict(source='observed_axis_and_recorded_supported_grasp',support_z_base_m=0.,
                  calibration_tool_pose=pose(positions['grasp']))
    teaching=dict(points=points,carry_geometry=geometry,fingerprint='teaching')
    scene=dict(bottom_to_cap_axis_base=[1.,0.,0.],cap_face_centre_base_m=[.3,.2,.02],
               measured_length_mm=128,measured_body_diameter_mm=40)
    marker=np.eye(4);marker[:3,3]=[.4,.4,.006]
    return teaching,scene,marker


@pytest.mark.parametrize('angle',[-179,-90,-30,0,45,90,179])
def test_pickup_follows_directed_bottle_frame_and_preserves_cap_offset(angle):
    teaching,scene,marker=baseline();original=copy.deepcopy(teaching)
    recipe=freeze(teaching,scene,marker,'camera','config')
    moved=copy.deepcopy(scene);r=Rotation.from_euler('z',angle,degrees=True)
    moved['bottom_to_cap_axis_base']=r.apply([1.,0.,0.]).tolist()
    moved['cap_face_centre_base_m']=[.2,.3,.02]
    trial=adapt(recipe,moved,marker,'camera','config','model')
    for stage in ('hover','grasp','lift'):
        old=pose_matrix(teaching['points'][stage]['tool_pose']);new=pose_matrix(trial['targets'][stage])
        expected=np.array(moved['cap_face_centre_base_m'])+r.apply(old[:3,3]-scene['cap_face_centre_base_m'])
        assert np.allclose(new[:3,3],expected)
        assert np.allclose(new[:3,:3],r.as_matrix()@old[:3,:3])
    assert trial['targets']['home']==teaching['points']['home']['tool_pose']
    assert trial['home_joints_rad']==teaching['points']['home']['joints_rad']
    assert teaching==original and not trial['sequence_execution_enabled']
    assert trial['targets']['pregrasp']['translation_m'][2]==pytest.approx(.20272)


def test_placement_follows_marker_translation_and_yaw_independently_of_pickup():
    teaching,scene,marker=baseline();recipe=freeze(teaching,scene,marker,'camera','config')
    moved=marker.copy();moved[:3,:3]=Rotation.from_euler('z',90,degrees=True).as_matrix();moved[:2,3]=[.3,.3]
    trial=adapt(recipe,scene,moved,'camera','config','model')
    delta=moved@np.linalg.inv(marker)
    for stage in ('preplace','place','retreat'):
        assert np.allclose(pose_matrix(trial['targets'][stage]),delta@pose_matrix(teaching['points'][stage]['tool_pose']))
    assert np.allclose(pose_matrix(trial['targets']['grasp']),pose_matrix(teaching['points']['grasp']['tool_pose']))


@pytest.mark.parametrize('fault',['tampered','candidate','model','config','raised_marker','tilted_marker','axis','dimensions','raised_bottle','bounds'])
def test_invalid_or_changed_geometry_fails_closed(fault):
    teaching,scene,marker=baseline();recipe=freeze(teaching,scene,marker,'camera','config')
    candidate,config,model='camera','config','model'
    if fault=='tampered':recipe['home']['joints_rad']['joint']=2.
    elif fault=='candidate':candidate='other'
    elif fault=='model':model='other'
    elif fault=='config':config='other'
    elif fault=='raised_marker':marker[2,3]+=.01
    elif fault=='tilted_marker':marker[:3,:3]=Rotation.from_euler('x',5,degrees=True).as_matrix()
    elif fault=='axis':scene['bottom_to_cap_axis_base']=[0,0,1.]
    elif fault=='dimensions':scene['measured_length_mm']=140
    elif fault=='raised_bottle':scene['cap_face_centre_base_m'][2]+=.1
    elif fault=='bounds':scene['cap_face_centre_base_m'][0]=2.
    with pytest.raises(ValueError):adapt(recipe,scene,marker,candidate,config,model)


def test_real_recorded_marker_corners_validate_yaw_on_measured_plane():
    import json
    from pathlib import Path
    fixture=json.loads((Path(__file__).parent/'fixtures/measured_support_20261214.json').read_text())
    marker,evidence=marker_frame(fixture['report'],fixture['candidate'],0.)
    assert marker[2,3]==pytest.approx(.006)
    assert evidence['observations']==20 and evidence['max_reprojection_rms_px']<1.5


def test_kinematic_and_planner_fingerprints_are_distinct_and_both_preserved():
    teaching,scene,marker=baseline()
    recipe=freeze(teaching,scene,marker,'camera','config',model_description_hash='urdf')
    assert recipe['planner_model_sha256']=='model' and recipe['model_sha256']=='urdf'
    trial=adapt(recipe,scene,marker,'camera','config','urdf')
    assert trial['planner_model_sha256']=='model'
    with pytest.raises(ValueError):adapt(recipe,scene,marker,'camera','config','model')


def test_automatic_handoff_prepares_adapted_targets_but_never_enables_unvalidated_replay(tmp_path,monkeypatch):
    import hashlib,json
    from pathlib import Path
    from ur_vision_tp import lying_auto,lying_plan,lying_recipe
    repo=Path(__file__).resolve().parents[3]
    teaching=json.loads((repo/'tp_data/vision/lying_bottle/teaching.json').read_text())
    scene=json.loads((repo/'src/ur_vision_tp/test/fixtures/measured_support_20261214.json').read_text())['scene']
    _,_,marker=baseline();root=tmp_path
    config=root/'src/ur_vision_tp/config';config.mkdir(parents=True)
    for filename in ('lying_bottle_task.json','grasp_tcp.json'):
        (config/filename).write_bytes((repo/'src/ur_vision_tp/config'/filename).read_bytes())
    config_hash=hashlib.sha256((config/'lying_bottle_task.json').read_bytes()+(config/'grasp_tcp.json').read_bytes()).hexdigest()
    candidate=root/'candidate.json';candidate.write_text(json.dumps({'model_sha256':'model'}))
    sha=hashlib.sha256(candidate.read_bytes()).hexdigest()
    recipe=freeze(teaching,scene,marker,sha,config_hash,model_description_hash='model')
    directory=root/'tp_data/vision/lying_bottle';directory.mkdir(parents=True)
    (directory/'recipe_candidate.json').write_text(json.dumps(recipe))
    search=root/'tp_data/vision/search';search.mkdir(parents=True)
    (search/'generated_scene.json').write_bytes((repo/'tp_data/vision/search/generated_scene.json').read_bytes())
    memory=search/'memory.json';memory.write_text('{}')
    monkeypatch.setattr(lying_auto,'ROOT',root)
    monkeypatch.setattr(lying_auto,'active_candidate',lambda *a:candidate)
    monkeypatch.setattr(lying_auto,'validated_scene',lambda *a,**k:scene)
    monkeypatch.setattr(lying_recipe,'marker_frame',lambda *a:(marker,{'observations':20}))
    def offline_preview(args):
        output=args[args.index('--output')+1]
        from pathlib import Path
        Path(output).write_text(json.dumps({'alternatives':[{'intermediate_path':{'all_samples_feasible':True}}]}))
        return 0
    monkeypatch.setattr(lying_plan,'main',offline_preview)
    assert lying_auto.prepare(memory,execute=True)==3
    trial=json.loads((search/'adapted_lying_trial.json').read_text())
    assert not trial['robot_motion'] and not trial['sequence_execution_enabled']
    assert trial['pending'] and trial['home_joints_rad']==teaching['points']['home']['joints_rad']
    assert trial['clearance_correction']['shift_m']==.006
    assert trial['targets']['grasp']!=trial['uncorrected_targets']['grasp']
