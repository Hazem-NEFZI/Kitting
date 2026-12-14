import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from ur_vision_tp.lying_plan import cap_route


def scene():
    return dict(workflow='lying_bottle_to_upright_geometry_v1',
        bottom_to_cap_axis_base=[0., -1., 0.], cap_face_centre_base_m=[.13,.24,.02],
        measured_length_mm=128., measured_body_diameter_mm=40., marker_support_mm=6.,
        evidence=dict(marker_base_m=[.02,.3,.006]))


@pytest.mark.parametrize('jaw', ['x', 'y', 'x_reversed', 'y_reversed'])
def test_cap_grasp_rigid_turn_and_supported_upright_placement(jaw):
    s=scene(); route=cap_route(s,25.,jaw)
    rows={r['name']:r for r in route['stages']}
    grasp=np.array(rows['pick']['grasp_position_m'])
    axis=np.array(s['bottom_to_cap_axis_base'])
    assert np.allclose(grasp,np.array(s['cap_face_centre_base_m'])-.0125*axis)
    r0=np.array(rows['pick']['tool_rotation'])
    r1=np.array(rows['turn_90']['tool_rotation'])
    assert np.allclose(r1@r0.T@axis,[0,0,1])
    for row in route['stages']:
        r=np.array(row['tool_rotation'])
        assert np.allclose(r.T@r,np.eye(3))
        assert np.isclose(np.linalg.det(r),1)
    # Bottom face rests exactly on marker plane after rigid reorientation.
    bottom=np.array(rows['place']['grasp_position_m'])-np.array([0,0,.128-.0125])
    assert np.allclose(bottom,s['evidence']['marker_base_m'])
    assert route['minimum_turning_bottle_table_clearance_mm'] >= 30-1e-8
    # The entire cylindrical envelope stays above table throughout turn.
    for degrees in range(91):
        rotation=Rotation.from_euler('x',-degrees,degrees=True).as_matrix()
        for along in np.linspace(-(.128-.0125),.0125,10):
            for angle in np.linspace(0,2*np.pi,20):
                vector=axis*along+np.array([.02*np.cos(angle),0,.02*np.sin(angle)])
                point=np.array(rows['lift']['grasp_position_m'])+rotation@vector
                assert point[2] >= .03-1e-8


def test_invalid_dimensions_and_upright_scene_rejected():
    with pytest.raises(ValueError): cap_route(scene(),float('nan'))
    with pytest.raises(ValueError): cap_route(dict(scene(),workflow='upright'),25.)
    with pytest.raises(ValueError): cap_route(dict(scene(),bottom_to_cap_axis_base=[0,0,1]),25.)


@pytest.mark.parametrize('yaw', [0., .8, 2.4])
def test_supported_tip_preserves_grasp_and_cylinder_table_tangency(yaw):
    from ur_vision_tp.lying_plan import table_supported_route
    s=scene(); axis=np.array([np.cos(yaw),np.sin(yaw),0.])
    s['bottom_to_cap_axis_base']=axis.tolist()
    route=table_supported_route(s,25.)
    rows={r['name']:r for r in route['stages']}
    initial_rotation=np.array(rows['pick']['tool_rotation'])
    pivot=np.array(route['assumed_pivot_base_m'])
    initial_bottom=np.array(rows['pick']['grasp_position_m'])-.1155*axis
    assert np.isclose(pivot[2],0)
    assert route['contact_model_validated'] is False
    for degrees in range(5,91,5):
        row=rows[f'tip_{degrees}']
        turn=np.array(row['tool_rotation'])@initial_rotation.T
        bottom=np.array(row['bottom_face_centre_base_m'])
        direction=np.array(row['bottle_axis_base'])
        assert np.allclose(turn@axis,direction)
        assert np.allclose(bottom+.1155*direction,row['grasp_position_m'])
        assert np.allclose(pivot+turn@(initial_bottom-pivot),bottom)
        # Analytic support of full cylindrical envelope on the horizontal plane.
        radial_vertical_extent=.02*np.sqrt(max(0.,1-direction[2]**2))
        assert np.isclose(bottom[2]-radial_vertical_extent,0,atol=1e-9)
        assert np.allclose(row['assumed_contact_point_base_m'],pivot)
    assert np.allclose(rows['tip_90']['bottle_axis_base'],[0,0,1])
    assert np.allclose(np.array(rows['tip_90']['grasp_position_m'])[:2],
                       (initial_bottom-.02*axis)[:2])
    assert np.isclose(rows['lift_upright']['grasp_position_m'][2]-.1155,.06)
    assert np.allclose(np.array(rows['place']['grasp_position_m'])-[0,0,.1155],
                       s['evidence']['marker_base_m'])
    assert 'minimum_turning_bottle_table_clearance_mm' not in route


def test_supported_tip_rejects_inconsistent_axis_height():
    from ur_vision_tp.lying_plan import table_supported_route
    s=scene();s['cap_face_centre_base_m'][2]=.04
    with pytest.raises(ValueError,match='axis height'):
        table_supported_route(s,25.)


@pytest.mark.parametrize('yaw',[0.,.8,2.4])
def test_horizontal_transfer_keeps_axis_and_uses_measured_support_height(yaw):
    from ur_vision_tp.lying_plan import horizontal_route
    s=scene();s['bottom_to_cap_axis_base']=[np.cos(yaw),np.sin(yaw),0.]
    route=horizontal_route(s,25.,46.)
    rows={r['name']:r for r in route['stages']}
    assert list(rows)==['above_pick','pick','lift','above_place','place','retreat']
    r0=np.array(rows['pick']['tool_rotation'])
    assert all(np.allclose(r['tool_rotation'],r0) for r in rows.values())
    axis=np.array(s['bottom_to_cap_axis_base'])
    midpoint=np.array(rows['place']['grasp_position_m'])-.0515*axis
    assert np.allclose(midpoint[:2],s['evidence']['marker_base_m'][:2])
    assert np.isclose(midpoint[2]-.02,.046)
    assert np.allclose(rows['lift']['grasp_position_m'],rows['above_pick']['grasp_position_m'])
    assert rows['lift']['grasp_position_m'][2]>=rows['place']['grasp_position_m'][2]+.06-1e-9
    assert not route['support_validated'] and not route['finger_clearance_validated']


@pytest.mark.parametrize('height',[float('nan'),-1.,301.])
def test_horizontal_invalid_support_rejected(height):
    from ur_vision_tp.lying_plan import horizontal_route
    with pytest.raises(ValueError,match='support height'):
        horizontal_route(scene(),25.,height)


def test_intermediate_path_catches_joint_branch_jump(monkeypatch):
    import ur_vision_tp.lying_plan as module
    route=module.horizontal_route(scene(),25.,46.)
    class Model:
        names=['wrist_2_joint','elbow_joint']
    q={'wrist_2_joint':-np.pi/2,'elbow_joint':0.}
    check={'all_sampled_targets_feasible':True,'stages':[{'joints_rad':q}]}
    def solve(model,prior,point,rotation,tcp,fixed_wrist,wrist_bounds):
        assert np.allclose(wrist_bounds,np.radians([-95,-85]))
        return dict(valid=True,joints_rad=dict(q,elbow_joint=.2),tool_position_m=[0,.3,.3])
    monkeypatch.setattr(module,'solve_pose',solve)
    result=module.sample_horizontal_path(Model(),route,check,np.zeros(3))
    assert not result['all_samples_feasible']
    assert 'continuity' in result['failure']
    assert not result['executable']


def test_intermediate_path_checks_every_small_cartesian_step(monkeypatch):
    import ur_vision_tp.lying_plan as module
    route=module.horizontal_route(scene(),25.,46.)
    class Model:
        names=['wrist_2_joint']
    q={'wrist_2_joint':-np.pi/2}
    check={'all_sampled_targets_feasible':True,'stages':[{'joints_rad':q}]}
    def solve(model,prior,point,rotation,tcp,fixed_wrist,wrist_bounds):
        return dict(valid=True,joints_rad=q,tool_position_m=[0,.3,.3])
    monkeypatch.setattr(module,'solve_pose',solve)
    result=module.sample_horizontal_path(Model(),route,check,np.zeros(3))
    assert result['all_samples_feasible']
    points=[np.array(route['stages'][0]['grasp_position_m'])]
    points.extend(np.array(r['grasp_position_m']) for r in result['samples'][1:])
    assert max(np.linalg.norm(b-a) for a,b in zip(points,points[1:]))<=.003+1e-10
    assert not result['live_start_checked'] and not result['collisions_checked']


def test_runtime_fast_preview_skips_diagnostics_and_stops_after_first_feasible_route(monkeypatch,tmp_path):
    import hashlib,json
    from ur_vision_tp import lying_plan
    from ur_velocity_tp import model,kinematics
    directory=tmp_path/'tp_data/vision/handeye/calibration_20261020T142658';directory.mkdir(parents=True)
    candidate=directory/'candidate.json';candidate.write_text(json.dumps({'model_sha256':hashlib.sha256(b'fixture').hexdigest()}))
    data=scene();data['evidence'].update(candidate_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),joints={'joint':0})
    path=tmp_path/'scene.json';path.write_text(json.dumps(data))
    tcp=tmp_path/'tcp.json';tcp.write_text(json.dumps(dict(parent_frame='tool0',child_frame='grasp_tcp',rotation_vector_rad=[0,0,0],translation_m=[0,0,.15272])))
    monkeypatch.setattr(lying_plan,'ROOT',tmp_path)
    monkeypatch.setattr(model,'description',lambda *a:'fixture')
    from types import SimpleNamespace
    monkeypatch.setattr(kinematics,'Kinematics',lambda *a:SimpleNamespace(fk_jacobian=lambda q:(None,np.eye(3),None)))
    calls=[]
    def assess(*args,**kwargs):
        calls.append((args[4],kwargs.get('wrist_bounds')))
        return dict(all_sampled_targets_feasible=True,stages=[])
    monkeypatch.setattr(lying_plan,'assess',assess)
    monkeypatch.setattr(lying_plan,'sample_horizontal_path',lambda *a:dict(all_samples_feasible=True,samples=[{}]))
    output=tmp_path/'preview.json'
    assert lying_plan.main(['--scene',str(path),'--tcp-file',str(tcp),'--cap-length-mm','25',
        '--placement','horizontal','--placement-support-height-mm','46','--wrist-mode','adaptive',
        '--fast-preview','--output',str(output)])==0
    assert len(calls)==1 and calls[0][0] is False and calls[0][1] is not None
    result=json.loads(output.read_text())
    assert len(result['alternatives'])==1 and not result['grasp_authorized']
    assert 'free_wrist_diagnostic_ik' not in result['alternatives'][0]
