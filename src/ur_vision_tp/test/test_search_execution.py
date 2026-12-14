"""Full-search coverage, scene authorization and hardware-free orchestration."""
import copy
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from ur_vision_tp.search_execution import (
    PlannedRaster, choose_search_centre, raster_schedule, scene_contract_draft,
    sweep_bounds, validate_scene_contract,
)
from ur_vision_tp.search_policy import SEARCH_JOINTS, raster_spec, SearchPolicy
from ur_vision_tp.search_memory import SceneMemory


def scene():
    return dict(world=dict(collision_objects=[dict(id='table', primitives=[dict(type=1, dimensions=[1., 1., .05])])]),
        robot_state=dict(attached_collision_objects=[dict(link_name='tool0', touch_links=['tool0', 'wrist_3_link'],
            object=dict(id='gripper_camera', primitives=[dict(type=1, dimensions=[.15, .15, .2])]))]),
        allowed_collision_matrix=dict(entry_names=[], entry_values=[], default_entry_values=[]))


def verified(data):
    contract=scene_contract_draft(data)
    contract.update(environment_verified=True, measurement_notes='Test fixture only, not physical measurements.')
    return contract


def joints():
    names=['shoulder_pan_joint','shoulder_lift_joint','elbow_joint','wrist_1_joint','wrist_2_joint','wrist_3_joint']
    q=dict(zip(names,np.radians([90,-90,90,-90,-90,360])))
    limits={n:(-2*math.pi,2*math.pi,1.) for n in names}
    limits['wrist_3_joint']=(-math.inf,math.inf,1.)
    return q,limits


def test_scene_contract_requires_real_scene_and_explicit_verification():
    data=scene();contract=scene_contract_draft(data)
    assert not contract['environment_verified']
    with pytest.raises(ValueError,match='not verified'):validate_scene_contract(data,contract)
    contract=verified(data)
    assert validate_scene_contract(data,contract)['table_object_ids']==['table']
    empty=copy.deepcopy(data);empty['world']['collision_objects']=[]
    with pytest.raises(ValueError,match='Missing world'):validate_scene_contract(empty,contract)
    missing=copy.deepcopy(contract);missing['tool_attachment_ids']=[]
    with pytest.raises(ValueError,match='requires modeled table'):validate_scene_contract(data,missing)


def test_geometry_edits_and_disabled_collision_checks_rejected():
    data=scene();contract=verified(data)
    changed=copy.deepcopy(data);changed['world']['collision_objects'][0]['primitives'][0]['dimensions'][0]=2.
    with pytest.raises(ValueError,match='geometry changed'):validate_scene_contract(changed,contract)
    changed=copy.deepcopy(data);changed['allowed_collision_matrix']['default_entry_values']=[True]
    with pytest.raises(ValueError,match='default-allowed'):validate_scene_contract(changed,contract)
    changed=copy.deepcopy(data)
    changed['allowed_collision_matrix'].update(entry_names=['table','elbow_joint'],
        entry_values=[dict(enabled=[False,True]),dict(enabled=[True,False])])
    with pytest.raises(ValueError,match='checking disabled'):validate_scene_contract(changed,contract)
    changed=copy.deepcopy(data)
    changed['robot_state']['attached_collision_objects'][0]['touch_links'].append('upper_arm_link')
    with pytest.raises(ValueError,match='touch links'):validate_scene_contract(changed,verified(changed))


def test_wrist_reference_is_explicit_and_nearest_avoids_extra_full_turn():
    q,_=joints();measured=dict(q);measured['wrist_3_joint']=.2
    nearest=choose_search_centre(q,measured,'nearest')
    exact=choose_search_centre(q,measured,'exact')
    assert nearest['wrist_3_joint']==0.
    assert exact['wrist_3_joint']==2*math.pi
    assert q['wrist_3_joint']==2*math.pi
    measured['wrist_3_joint']=4*math.pi+.1
    assert choose_search_centre(q,measured,'nearest')['wrist_3_joint']==4*math.pi


def test_raster_cycle_covers_full_ranges_without_restart_jump():
    q,limits=joints();spec=raster_spec(q,limits,15.)
    visits=raster_schedule(spec)
    assert visits[0]==q
    for previous,current in zip(visits,visits[1:]+visits[:1]):
        changed=[n for n in q if abs(previous[n]-current[n])>1e-9]
        assert len(changed)<=1
        if changed:
            assert changed[0] in SEARCH_JOINTS
            assert abs(previous[changed[0]]-current[changed[0]])<=np.radians(15)+1e-9
        assert all(current[n]==q[n] for n in q if n not in SEARCH_JOINTS)
    for n,extent in zip(SEARCH_JOINTS,[90.,22.5,90.]):
        assert min(v[n] for v in visits)==pytest.approx(q[n]-np.radians(extent))
        assert max(v[n] for v in visits)==pytest.approx(q[n]+np.radians(extent))
    policy=SearchPolicy(SceneMemory(),max_views=len(visits),timeout_s=None,max_restarts=None,repeat_views=True)
    assert [policy.request_next_view(i*100.) for i in range(len(visits)+2)][-2:]==[0,1]


def test_segment_bounds_keep_fixed_joints_and_reject_shoulder_goal():
    q,_=joints();goal=dict(q);goal['wrist_3_joint']+=.05
    bounds=sweep_bounds(q,goal,q)
    assert bounds['shoulder_lift_joint']==pytest.approx((q['shoulder_lift_joint']-.001,q['shoulder_lift_joint']+.001))
    goal['shoulder_lift_joint']+=.01
    with pytest.raises(ValueError,match='cannot command'):sweep_bounds(q,goal,q)


def fake_session(tmp_path):
    q,_=joints();contract_path=tmp_path/'contract.json';contract_path.write_text(json.dumps(verified(scene())))
    backend=object.__new__(PlannedRaster)
    backend.contract_path=contract_path;backend.contract_bytes=contract_path.read_bytes()
    backend.contract=json.loads(backend.contract_bytes);backend.centre=q;backend.active=False;backend.events=[];backend.base_only=False
    backend.robot=SimpleNamespace(scene_snapshot=scene,stationary=lambda:(None,None,dict(q)),measured=lambda:(None,None,dict(q)))
    backend.scene_hash=backend.validate(backend.robot)['scene_hash']
    return backend,q


def test_session_needs_confirmation_and_stops_on_contract_change(tmp_path):
    backend,q=fake_session(tmp_path)
    record=dict(joint_execution_validation=dict(scene_hash=backend.scene_hash))
    assert backend.consent(record) is False
    backend.active=True
    assert backend.consent(record) is True
    backend.contract_path.write_text('{}')
    with pytest.raises(RuntimeError,match='changed during search'):backend.consent(record)


def test_recovery_failure_does_not_start_sweep_or_keep_session_active(tmp_path):
    backend,_=fake_session(tmp_path);backend.recovery_needed=True
    def fail(*args,**kwargs):raise RuntimeError('injected execution failure')
    backend.cli=SimpleNamespace(execute=fail)
    with pytest.raises(RuntimeError,match='injected'):backend.start()
    assert not backend.active and not backend.events


def test_fixed_joint_drift_blocks_sweep_before_planning(tmp_path):
    backend,q=fake_session(tmp_path);backend.active=True;backend.targets=[q]
    drifted=dict(q);drifted['elbow_joint']+=.01
    backend.robot.stationary=lambda:(None,None,drifted)
    with pytest.raises(RuntimeError,match='fixed sweep joint drifted'):backend.move(0)
    assert not backend.events


def test_base_only_schedule_never_changes_other_five_joints():
    from ur_vision_tp.search_policy import base_only_spec
    q,limits=joints();spec=base_only_spec(q,limits,15.)
    assert spec['target_count']==13
    visits=raster_schedule(spec)
    for target in visits:
        assert all(target[n]==q[n] for n in q if n!='shoulder_pan_joint')
    assert min(t['shoulder_pan_joint'] for t in visits)==pytest.approx(q['shoulder_pan_joint']-math.pi/2)
    assert max(t['shoulder_pan_joint'] for t in visits)==pytest.approx(q['shoulder_pan_joint']+math.pi/2)


def test_base_only_wrist_drift_blocks_move(tmp_path):
    backend,q=fake_session(tmp_path);backend.active=True;backend.base_only=True;backend.targets=[q]
    drifted=dict(q);drifted['wrist_2_joint']+=.01
    backend.robot.stationary=lambda:(None,None,drifted)
    with pytest.raises(RuntimeError,match='fixed sweep joint drifted'):backend.move(0)


def test_return_to_same_observation_does_not_execute_old_plan(tmp_path):
    backend,q=fake_session(tmp_path);backend.active=True;backend.base_only=True
    backend.cli=SimpleNamespace(execute=lambda *a,**k:pytest.fail('Unexpected execution'))
    backend.return_to_observation(q)


def test_return_rejects_other_joint_changes_in_base_only_mode(tmp_path):
    backend,q=fake_session(tmp_path);backend.active=True;backend.base_only=True
    goal=dict(q);goal['wrist_3_joint']+=.1
    with pytest.raises(RuntimeError,match='fixed search joint'):backend.return_to_observation(goal)


def test_return_to_bottle_view_uses_planner_and_session_confirmation(tmp_path):
    backend,q=fake_session(tmp_path);backend.active=True;backend.base_only=True
    goal=dict(q);goal['shoulder_pan_joint']+=.2
    calls=[]
    backend.plan=lambda target:calls.append(('plan',target))
    def execute(robot,compact,confirmation):
        assert confirmation==backend.consent
        calls.append(('execute',None))
    backend.cli=SimpleNamespace(execute=execute)
    backend.return_to_observation(goal)
    assert calls==[('plan',goal),('execute',None)]
    assert backend.in_transition is False
