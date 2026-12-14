"""Geometry containment and fail-closed scene setup; never commands hardware."""
import copy
import itertools
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ur_vision_tp.scene_geometry import build_scene_model,box_corners,TABLE_ID,TOOL_ID
from ur_vision_tp.scene_setup import scene_diff,validate_model_in_scene
from ur_vision_tp.search_execution import scene_contract_draft,validate_scene_contract

ROOT=Path(__file__).resolve().parents[3]


@pytest.fixture
def inputs():
    paths=['tp_data/vision/search/workspace_measurements_20261126.json',
        'tp_data/vision/handeye/calibration_20261020T142658/candidate.json',
        'src/ur_vision_tp/config/grasp_tcp.json','src/ur_vision_tp/config/d435_collision_reference.json']
    return [json.loads((ROOT/p).read_text()) for p in paths]


def test_table_encloses_all_rotations_and_uses_mount_plane_not_motor_height(inputs):
    model=build_scene_model(*inputs)
    table=model['world'][0];height,radius=table['dimensions_m']
    assert height==.05 and radius>=math.hypot(.61,.35)+.01
    for yaw in np.linspace(-math.pi,math.pi,101):
        rotation=np.array([[math.cos(yaw),-math.sin(yaw)],[math.sin(yaw),math.cos(yaw)]])
        for corner in itertools.product([-.09,.61],[-.35,.35]):
            assert np.linalg.norm(rotation@corner)<radius
    assert table['T_frame_shape'][2][3]+height/2==0.
    assert not model['environment_verified'] and not model['robot_motion']


def test_any_yaw_of_measured_gripper_fits_proxy_and_tcp_is_unchanged(inputs):
    original=copy.deepcopy(inputs)
    model=build_scene_model(*inputs)
    height,radius=model['attached'][0]['components'][0]['dimensions_m']
    assert height>=max(.15,.15272)+.01-1e-10
    for yaw in np.linspace(0,2*math.pi,91):
        rotation=np.array([[math.cos(yaw),-math.sin(yaw)],[math.sin(yaw),math.cos(yaw)]])
        for corner in itertools.product([-.045,.045],[-.03,.03]):
            assert np.linalg.norm(rotation@corner)<radius
    assert inputs==original


def test_camera_body_is_in_calibrated_optical_frame_not_assumed_centred(inputs):
    model=build_scene_model(*inputs)
    camera=model['attached'][0]['components'][1]
    reference=inputs[3]
    tool_camera=np.array(inputs[1]['T_tool0_camera'])
    expected_link=tool_camera@np.linalg.inv(reference['T_camera_link_color_optical'])
    body_centre=expected_link[:3,:3]@reference['body_centre_camera_link_m']+expected_link[:3,3]
    actual=np.array(camera['T_tool0_shape'])
    assert np.allclose(actual[:3,3],body_centre)
    assert np.linalg.norm(actual[:3,3]-tool_camera[:3,3])>.03
    # Every nominal body corner is inside the padded camera box.
    nominal=box_corners(reference['body_dimensions_camera_link_m'],actual)
    local=(nominal-actual[:3,3])@actual[:3,:3]
    assert np.all(np.abs(local)<np.array(camera['dimensions_m'])/2)


@pytest.mark.parametrize('change',[('thickness_mm',None),('thickness_mm',-5),('width_mm',float('nan'))])
def test_bad_measurements_rejected(inputs,change):
    inputs[0]['table'][change[0]]=change[1]
    with pytest.raises((ValueError,TypeError)):build_scene_model(*inputs)


def test_mismatched_tcp_and_invalid_calibration_rejected(inputs):
    inputs[2]['translation_m'][2]=.3
    with pytest.raises(ValueError,match='TCP do not agree'):build_scene_model(*inputs)
    inputs[2]['translation_m'][2]=.15272
    inputs[1]['T_tool0_camera'][0][0]=2
    with pytest.raises(ValueError,match='calibration transform'):build_scene_model(*inputs)


def test_scene_update_preserves_existing_collision_rules_and_has_no_broad_exclusions(inputs):
    from moveit_msgs.msg import AllowedCollisionMatrix,AllowedCollisionEntry
    from shape_msgs.msg import SolidPrimitive
    matrix=AllowedCollisionMatrix();matrix.entry_names=['arm_link','wrist_3_link']
    for row in ([False,True],[True,False]):
        entry=AllowedCollisionEntry();entry.enabled=row;matrix.entry_values.append(entry)
    update=scene_diff(build_scene_model(*inputs),matrix)
    assert update.is_diff and update.robot_state.is_diff
    assert update.world.collision_objects[0].primitives[0].type==SolidPrimitive.CYLINDER
    attached=update.robot_state.attached_collision_objects[0]
    assert attached.link_name=='tool0' and len(attached.object.primitives)==3
    assert set(attached.touch_links)=={'tool0','flange','wrist_3_link'}
    assert matrix.entry_names==['arm_link','wrist_3_link']
    result=update.allowed_collision_matrix
    table=result.entry_names.index(TABLE_ID)
    for index,name in enumerate(result.entry_names):
        assert result.entry_values[table].enabled[index]==(name in ('base_link','base_link_inertia'))
    assert result.entry_values[0].enabled[1]


def test_installed_geometry_checks_composed_poses_and_rejects_shape_changes(inputs):
    from moveit_msgs.msg import AllowedCollisionMatrix
    model=build_scene_model(*inputs);live=scene_diff(model,AllowedCollisionMatrix())
    robot=SimpleNamespace(call=lambda *args:SimpleNamespace(scene=live))
    validate_model_in_scene(robot,model)
    # Equivalent quaternion sign and moving a translation to the object pose
    # must not be confused with a changed physical shape.
    obj=live.world.collision_objects[0]
    obj.pose.position.z=obj.primitive_poses[0].position.z
    obj.primitive_poses[0].position.z=0.
    obj.primitive_poses[0].orientation.w=-1.
    validate_model_in_scene(robot,model)
    live.robot_state.attached_collision_objects[0].object.primitives[0].dimensions[1]+=.01
    with pytest.raises(ValueError,match='mounted-tool geometry'):validate_model_in_scene(robot,model)


def test_generated_contract_requires_clearing_and_unchanged_inputs(tmp_path):
    live=dict(world=dict(collision_objects=[dict(id=TABLE_ID,primitives=[dict(type=3,dimensions=[.05,.72])])]),
        robot_state=dict(attached_collision_objects=[dict(link_name='tool0',touch_links=['tool0'],object=dict(id=TOOL_ID,primitives=[dict(type=3,dimensions=[.16,.064])]))]),
        allowed_collision_matrix=dict(entry_names=[],entry_values=[],default_entry_values=[]))
    contract=scene_contract_draft(live)
    contract.update(environment_verified=True,measurement_notes='Unit test fixture only',workspace_policy='cleared_table_and_recovery_swept_volume_only')
    with pytest.raises(ValueError,match='cleared recovery'):validate_scene_contract(live,contract)
    contract['workspace_cleared']=True
    import hashlib
    source=tmp_path/'dimensions.json';source.write_text('original')
    contract['input_files_sha256']={str(source):hashlib.sha256(source.read_bytes()).hexdigest()}
    validate_scene_contract(live,contract)
    source.write_text('changed')
    with pytest.raises(ValueError,match='source changed'):validate_scene_contract(live,contract)


def test_offline_export_cannot_initialize_ros(inputs,tmp_path,monkeypatch):
    import rclpy
    from ur_vision_tp.scene_setup import main
    def forbidden(*args,**kwargs):raise AssertionError('Offline model export must not initialize ROS')
    monkeypatch.setattr(rclpy,'init',forbidden)
    paths=[]
    for index,value in enumerate(inputs):
        path=tmp_path/(str(index)+'.json');path.write_text(json.dumps(value));paths.append(path)
    args=SimpleNamespace(apply=False,approve_reviewed=False,cleared_table=False,
        measurements=paths[0],candidate=paths[1],tcp_file=paths[2],camera_reference=paths[3],
        tabletop_z_m=0.,margin_mm=10.,connector_margin_mm=25.,output=tmp_path/'scene.json')
    assert main(args)==0
    assert not json.loads(args.output.read_text())['environment_verified']
    args.output=paths[1]
    before=paths[1].read_bytes()
    with pytest.raises(ValueError,match='cannot overwrite'):main(args)
    assert paths[1].read_bytes()==before


def test_saved_review_reused_only_for_identical_verified_live_geometry(tmp_path):
    import hashlib
    from ur_vision_tp.scene_setup import reusable_review
    from ur_vision_tp.search_execution import geometry_hash
    live=dict(world=dict(collision_objects=[dict(id=TABLE_ID,primitives=[dict(type=3,dimensions=[.05,.72])])]),
        robot_state=dict(attached_collision_objects=[dict(link_name='tool0',touch_links=['tool0'],object=dict(id=TOOL_ID,primitives=[dict(type=3,dimensions=[.16,.064])]))]),
        allowed_collision_matrix=dict(entry_names=[],entry_values=[],default_entry_values=[]))
    model={'fixture':'measured'};contract=scene_contract_draft(live)
    contract.update(environment_verified=True,workspace_cleared=True,measurement_notes='Operator confirmation fixture',
                    generated_model_sha256=geometry_hash(model))
    source=tmp_path/'calibration.json';source.write_text('original')
    contract['input_files_sha256']={str(source):hashlib.sha256(source.read_bytes()).hexdigest()}
    assert reusable_review(model,contract,live)
    assert not reusable_review(dict(model,changed=True),contract,live)
    assert not reusable_review(model,dict(contract,environment_verified=False),live)
    moved=copy.deepcopy(live);moved['world']['collision_objects'][0]['primitives'][0]['dimensions'][1]+=.01
    assert not reusable_review(model,contract,moved)
    added=copy.deepcopy(live);added['world']['collision_objects'].append(dict(id='new_fixture',primitives=[{}]))
    assert not reusable_review(model,contract,added)
    source.write_text('changed')
    assert not reusable_review(model,contract,live)


def test_changed_geometry_requires_explicit_new_review():
    from ur_vision_tp.scene_setup import reviewed_geometry
    import pytest
    old=dict(environment_verified=True,measurement_notes='prior review',
             world_geometry_sha256={'table':'old'},attached_geometry_sha256={'tool':'same'})
    new=dict(world_geometry_sha256={'table':'old','box':'new'},
             attached_geometry_sha256={'tool':'same'},table_object_ids=['table'],
             fixture_object_ids=['box'],tool_attachment_ids=['tool'])
    with pytest.raises(ValueError,match='changed since review'):
        reviewed_geometry(old,new)
    updated=reviewed_geometry(old,new,explicit_review=True)
    assert updated['fixture_object_ids']==['box']
    assert updated['world_geometry_sha256']==new['world_geometry_sha256']
    assert updated['environment_verified'] is False
    assert old['environment_verified'] is True
    assert 'box' not in old['world_geometry_sha256']
