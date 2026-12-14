"""Offline cap-grasp feasibility study. No ROS or robot command interfaces."""
from .active_calibration import active_candidate

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .tracking import checked_transform

ROOT = Path.home()/'ros2_tp_ws'
WRIST = 'wrist_2_joint'


def cap_route(scene, cap_length_mm, jaw_axis='x'):
    """Rigidly rotate a held bottle about its cap grasp; not a collision plan.

    Evaluate both possible tool jaw-axis conventions until measured on hardware.
    A conservative sphere about the grasp bounds the bottle throughout turning.
    """
    if scene.get('workflow') != 'lying_bottle_to_upright_geometry_v1':
        raise ValueError('Need a separate lying-bottle geometry report')
    if jaw_axis not in ('x', 'y', 'x_reversed', 'y_reversed') or not np.isfinite(cap_length_mm) or not 10 <= cap_length_mm <= 40:
        raise ValueError('Invalid cap length or jaw-axis convention')
    axis = np.asarray(scene['bottom_to_cap_axis_base'], float)
    cap = np.asarray(scene['cap_face_centre_base_m'], float)
    marker = np.asarray(scene['evidence']['marker_base_m'], float)
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in (axis, cap, marker)):
        raise ValueError('Invalid scene geometry')
    if abs(np.linalg.norm(axis)-1) > 1e-6 or abs(axis[2]) > .02:
        raise ValueError('Expected a horizontal unit bottle axis')
    length = float(scene['measured_length_mm'])/1000
    radius = float(scene['measured_body_diameter_mm'])/2000
    support = float(scene['marker_support_mm'])/1000
    if not np.isfinite([length, radius, support]).all() or not .08 <= length <= .2 or not .01 <= radius <= .035 or not 0 <= support <= .02:
        raise ValueError('Invalid measured bottle dimensions')
    table_z = marker[2]-support
    grasp = cap-axis*cap_length_mm/2000
    z = np.array([0., 0., -1.])
    jaw = np.cross(axis, z); jaw /= np.linalg.norm(jaw)
    if jaw_axis.endswith('_reversed'):
        jaw = -jaw
    if jaw_axis.startswith('x'):
        initial_rotation = np.column_stack((jaw, np.cross(z, jaw), z))
    else:
        initial_rotation = np.column_stack((np.cross(jaw, z), jaw, z))
    turn_axis = np.cross(axis, [0., 0., 1.]); turn_axis /= np.linalg.norm(turn_axis)
    # Conservative sphere contains the entire simplified cylindrical bottle.
    bound = float(np.hypot(length-cap_length_mm/2000, radius))
    raised = grasp.copy(); raised[2] = max(grasp[2]+.06, table_z+bound+.03)
    rows = [('above_pick', grasp+np.array([0., 0., .06]), initial_rotation),
            ('pick', grasp, initial_rotation), ('lift', raised, initial_rotation)]
    for degrees in range(15, 91, 15):
        turn = Rotation.from_rotvec(turn_axis*np.radians(degrees)).as_matrix()
        rows.append((f'turn_{degrees}', raised.copy(), turn@initial_rotation))
    upright_rotation = rows[-1][2]
    place = marker.copy(); place[2] += length-cap_length_mm/2000
    above = place.copy(); above[2] = max(place[2]+.06, raised[2])
    rows.extend([('above_place', above, upright_rotation), ('place', place, upright_rotation)])
    return dict(jaw_axis_assumption=jaw_axis, required_opening_mm=30., cap_diameter_mm=26.,
                cap_length_mm=float(cap_length_mm), table_z_m=float(table_z),
                cap_surface_table_gap_mm=float((grasp[2]-table_z-.013)*1000),
                turning_bottle_envelope_radius_m=bound,
                minimum_turning_bottle_table_clearance_mm=float((raised[2]-bound-table_z)*1000),
                stages=[dict(name=n, grasp_position_m=p.tolist(), tool_rotation=r.tolist()) for n,p,r in rows])



def horizontal_route(scene, cap_length_mm, support_height_mm, jaw_axis='x'):
    """Offline constant-orientation transfer; marker XY locates bottle midpoint.

    Support height is measured from the table, independently of marker height.
    This defines targets only, never proves rim support or finger clearance.
    """
    if not np.isfinite(support_height_mm) or not 0 <= support_height_mm <= 300:
        raise ValueError('Placement support height must be 0..300 mm above table')
    base=cap_route(scene,cap_length_mm,jaw_axis)
    axis=np.asarray(scene['bottom_to_cap_axis_base'],float)
    if abs(axis[2])>1e-6:
        raise ValueError('Horizontal placement requires a level bottle axis')
    length=scene['measured_length_mm']/1000
    radius=scene['measured_body_diameter_mm']/2000
    marker=np.asarray(scene['evidence']['marker_base_m'],float)
    grasp=np.asarray(base['stages'][1]['grasp_position_m'])
    rotation=base['stages'][1]['tool_rotation']
    midpoint=marker.copy()
    midpoint[2]=base['table_z_m']+support_height_mm/1000+radius
    place=midpoint+axis*(length/2-cap_length_mm/2000)
    hover_z=max(grasp[2],place[2])+.06
    above_pick=grasp.copy();above_pick[2]=hover_z
    above_place=place.copy();above_place[2]=hover_z
    base.pop('turning_bottle_envelope_radius_m')
    base.pop('minimum_turning_bottle_table_clearance_mm')
    base.update(motion_model='horizontal_cap_transfer_v1',
        placement_support_height_above_table_mm=float(support_height_mm),
        placement_axis_midpoint_base_m=midpoint.tolist(),
        final_object_axis_base=axis.tolist(),orientation_preserved=True,
        support_validated=False,finger_clearance_validated=False,
        diagnostic_scene=bool(scene.get('evidence',{}).get('diagnostic_marker_fit',False)),
        stages=[dict(name=n,grasp_position_m=p.tolist(),tool_rotation=rotation)
            for n,p in [('above_pick',above_pick),('pick',grasp),('lift',above_pick),
                        ('above_place',above_place),('place',place),('retreat',above_place)]])
    return base


def table_supported_route(scene, cap_length_mm, jaw_axis='x'):
    """Ideal no-slip pivot on the lower bottle-bottom rim, not a contact controller.

    The cylindrical envelope remains tangent to the table throughout 0..90 deg.
    Real rim rolling, slip, taper, grip compliance and friction are unmodelled.
    """
    route = cap_route(scene, cap_length_mm, jaw_axis)
    axis = np.array(scene['bottom_to_cap_axis_base'], float)
    if abs(axis[2]) > 1e-6:
        raise ValueError('Supported tipping requires a horizontal reconstructed axis')
    radius = float(scene['measured_body_diameter_mm'])/2000
    length = float(scene['measured_length_mm'])/1000
    d = length-cap_length_mm/2000
    up = np.array([0., 0., 1.])
    grasp = np.array(route['stages'][1]['grasp_position_m'])
    if abs(grasp[2]-route['table_z_m']-radius) > .003:
        raise ValueError('Selected bottle axis height differs from cylinder support model by over 3 mm')
    bottom = grasp-d*axis
    # Preserve the observed grasp point; rim/table mismatch is reported, not hidden.
    pivot = bottom-radius*up
    turn_axis = np.cross(axis, up); turn_axis /= np.linalg.norm(turn_axis)
    initial_rotation = np.array(route['stages'][1]['tool_rotation'])
    stages = route['stages'][:2]
    for degrees in range(5, 91, 5):
        turn = Rotation.from_rotvec(turn_axis*np.radians(degrees)).as_matrix()
        bottom_now = pivot+turn@(radius*up)
        grasp_now = bottom_now+d*(turn@axis)
        stages.append(dict(name=f'tip_{degrees}', grasp_position_m=grasp_now.tolist(),
                           tool_rotation=(turn@initial_rotation).tolist(),
                           bottle_axis_base=(turn@axis).tolist(),
                           bottom_face_centre_base_m=bottom_now.tolist(),
                           assumed_contact_point_base_m=pivot.tolist()))
    upright = stages[-1]
    lift = np.array(upright['grasp_position_m'])+up*.06
    place = np.array(scene['evidence']['marker_base_m'], float)+d*up
    above = place.copy(); above[2] = max(place[2]+.06, lift[2])
    stages.extend([dict(name=n, grasp_position_m=p.tolist(), tool_rotation=upright['tool_rotation'])
                   for n,p in [('lift_upright',lift), ('above_place',above), ('place',place)]])
    route.pop('turning_bottle_envelope_radius_m')
    route.pop('minimum_turning_bottle_table_clearance_mm')
    route.update(motion_model='table_supported_fixed_bottom_rim_pivot_v1', stages=stages,
                 assumed_pivot_base_m=pivot.tolist(),
                 pivot_height_error_mm=float((pivot[2]-route['table_z_m'])*1000),
                 contact_model_validated=False,
                 assumptions=['Simplified cylindrical body, rigid cap grasp and fixed no-slip bottom-rim pivot.',
                              'Actual contact may roll or slide; camera tracking and contact monitoring not implemented.',
                              'Sampled geometric tangency does not establish stable or safe contact forces.'])
    return route


def solve_pose(model, seed, grasp, rotation, tcp, fixed_wrist, wrist_bounds=None, joint_window_rad=np.pi/2):
    """Full orientation IK; never treat position-only IK as a rigid-object turn."""
    if not np.isfinite(joint_window_rad) or not 0<joint_window_rad<=np.pi:
        raise ValueError('Invalid IK search window')
    free = [n for n in model.names if not (fixed_wrist and n == WRIST)]
    initial = np.array([seed[n] for n in free])
    lo = np.array([max(model.limits[n][0], seed[n]-joint_window_rad) for n in free])
    hi = np.array([min(model.limits[n][1], seed[n]+joint_window_rad) for n in free])
    if wrist_bounds is not None:
        bounds=np.asarray(wrist_bounds,float)
        if fixed_wrist or bounds.shape!=(2,) or not np.isfinite(bounds).all() or bounds[0]>=bounds[1]:
            raise ValueError('Invalid adaptive wrist bounds')
        i=free.index(WRIST);lo[i]=max(lo[i],bounds[0]);hi[i]=min(hi[i],bounds[1])
        if lo[i]>=hi[i]:raise ValueError('Adaptive wrist bounds do not intersect local/model limits')
        initial=np.clip(initial,lo+1e-10,hi-1e-10)
    def joints(v):
        q = dict(zip(free, v))
        if fixed_wrist:
            q[WRIST] = -np.pi/2
        return q
    def residual(v):
        p, r, _ = model.fk_jacobian(joints(v))
        return np.r_[p+r@tcp-grasp, .15*Rotation.from_matrix(rotation@r.T).as_rotvec()]
    best = None
    rng = np.random.default_rng(0)
    for attempt in range(4):
        start = initial if attempt == 0 else rng.uniform(lo, hi)
        fitted = least_squares(residual, start, bounds=(lo, hi), max_nfev=250)
        q = joints(fitted.x); p,r,_ = model.fk_jacobian(q)
        position_error = float(np.linalg.norm(p+r@tcp-grasp)*1000)
        orientation_error = float(np.degrees(Rotation.from_matrix(rotation@r.T).magnitude()))
        row = dict(valid=position_error <= .5 and orientation_error <= .5,
                   tcp_error_mm=position_error, orientation_error_deg=orientation_error,
                   joints_rad={n:float(v) for n,v in q.items()}, tool_position_m=p.tolist())
        score = position_error+orientation_error
        if best is None or score < best[0]:
            best = score, row
        if row['valid']:
            return row
    return best[1]


def assess(model, seed, route, tcp, fixed_wrist, wrist_bounds=None):
    from ur_velocity_tp.cli import WORKSPACE_MIN, WORKSPACE_MAX
    prior = dict(seed); rows = []
    for stage in route['stages']:
        rotation = np.array(stage['tool_rotation']); grasp = np.array(stage['grasp_position_m'])
        result = solve_pose(model, prior, grasp, rotation, tcp, fixed_wrist,wrist_bounds=wrist_bounds)
        tool = np.array(result['tool_position_m'])
        result['tool_within_configured_workspace'] = bool(np.all((tool >= WORKSPACE_MIN) & (tool <= WORKSPACE_MAX)))
        rows.append(dict(name=stage['name'], **result))
        if not result['valid'] or not result['tool_within_configured_workspace']:
            break
        prior = result['joints_rad']
    complete = len(rows) == len(route['stages']) and all(r['valid'] and r['tool_within_configured_workspace'] for r in rows)
    return dict(wrist_2_fixed_minus_90=fixed_wrist, all_sampled_targets_feasible=complete,
                wrist_2_bounds_rad=None if wrist_bounds is None else list(wrist_bounds),
                stages=rows, note='Target IK only; no joint interpolation, collision or live-start validation.')


def sample_horizontal_path(model, route, endpoint_check, tcp, step_m=.003):
    """Resolve intermediate Cartesian targets, never interpolate endpoint joints.

    This is offline geometry, not a timed trajectory or executable plan. Recovery
    from the live robot and collisions of the carried bottle remain unchecked.
    """
    if route.get('motion_model')!='horizontal_cap_transfer_v1':
        raise ValueError('Intermediate path study requires horizontal transfer')
    if not np.isfinite(step_m) or not .001<=step_m<=.005:
        raise ValueError('Path sampling step must be 1..5 mm')
    if not endpoint_check['all_sampled_targets_feasible']:
        raise ValueError('Endpoint feasibility is required before path sampling')
    from ur_velocity_tp.cli import WORKSPACE_MIN, WORKSPACE_MAX
    stages=route['stages'];prior=dict(endpoint_check['stages'][0]['joints_rad'])
    samples=[dict(stage=stages[0]['name'],**endpoint_check['stages'][0])]
    failure=None
    rotation=np.array(stages[0]['tool_rotation'])
    for previous,stage in zip(stages,stages[1:]):
        if not np.allclose(stage['tool_rotation'],rotation,atol=1e-10):
            raise ValueError('Horizontal path must preserve tool orientation')
        start=np.array(previous['grasp_position_m']);goal=np.array(stage['grasp_position_m'])
        count=max(1,int(np.ceil(np.linalg.norm(goal-start)/step_m)))
        for fraction in np.linspace(0.,1.,count+1)[1:]:
            point=start+fraction*(goal-start)
            row=solve_pose(model,prior,point,rotation,tcp,False,
                           wrist_bounds=np.radians([-95.,-85.]))
            delta=max(abs(row['joints_rad'][n]-prior[n]) for n in model.names)
            workspace=bool(np.all((np.array(row['tool_position_m'])>=WORKSPACE_MIN)&
                                  (np.array(row['tool_position_m'])<=WORKSPACE_MAX)))
            row.update(stage=stage['name'],grasp_position_m=point.tolist(),
                       max_joint_step_deg=float(np.degrees(delta)),workspace_valid=workspace)
            samples.append(row)
            if not row['valid'] or not workspace or delta>np.radians(5.):
                failure='Intermediate IK, workspace or 5-degree continuity check failed at '+stage['name']
                break
            prior=row['joints_rad']
        if failure:break
    return dict(all_samples_feasible=failure is None,failure=failure,samples=samples,
                max_cartesian_step_m=step_m,live_start_checked=False,
                collisions_checked=False,carried_bottle_checked=False,executable=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--cap-length-mm', type=float, required=True)
    parser.add_argument('--output',type=Path,help='Optional offline report location')
    parser.add_argument('--fast-preview',action='store_true',help='Horizontal adaptive mode: skip unused diagnostic solves and stop at first feasible sampled route')
    parser.add_argument('--placement', choices=['upright','horizontal'],default='upright')
    parser.add_argument('--wrist-mode',choices=['fixed','adaptive'],default='fixed',
                        help='Horizontal task only: adaptive allows Wrist 2 between -95 and -85 degrees')
    parser.add_argument('--placement-support-height-mm',type=float,
                        help='Horizontal placement support surface height above table; required for horizontal mode')
    parser.add_argument('--table-supported', action='store_true',
                        help='Study ideal bottom-rim-supported tipping instead of airborne turning')
    parser.add_argument('--calibration-file', type=Path, default=ROOT/'tp_data/ur3e_calibration.yaml')
    parser.add_argument('--tcp-file', type=Path, default=ROOT/'src/ur_vision_tp/config/grasp_tcp.json')
    args = parser.parse_args(argv)
    try:
        if args.placement=='horizontal' and (args.table_supported or args.placement_support_height_mm is None):
            raise ValueError('Horizontal mode needs --placement-support-height-mm and cannot use --table-supported')
        if args.fast_preview and (args.placement!='horizontal' or args.wrist_mode!='adaptive'):
            raise ValueError('Fast preview requires horizontal placement and adaptive wrist mode')
        if args.wrist_mode=='adaptive' and args.placement!='horizontal':
            raise ValueError('Adaptive wrist is enabled only for horizontal placement')
        from ur_velocity_tp.model import description
        from ur_velocity_tp.kinematics import Kinematics
        scene = json.loads(args.scene.read_text())
        text = description(str(args.calibration_file))
        candidate = json.loads((active_candidate(ROOT)).read_text())
        if scene['evidence']['candidate_sha256'] != hashlib.sha256((active_candidate(ROOT)).read_bytes()).hexdigest() or hashlib.sha256(text.encode()).hexdigest() != candidate['model_sha256']:
            raise ValueError('Scene/model hand-eye fingerprint changed')
        model = Kinematics(text)
        seed = scene['evidence']['joints']
        tcp_config = json.loads(args.tcp_file.read_text())
        if tcp_config['parent_frame'] != 'tool0' or tcp_config['child_frame'] != 'grasp_tcp' or not np.allclose(tcp_config['rotation_vector_rad'], 0):
            raise ValueError('Expected tool0 grasp TCP with zero rotational offset')
        tcp = np.array(tcp_config['translation_m'], float)
        if tcp.shape != (3,) or not np.isfinite(tcp).all():
            raise ValueError('Invalid grasp TCP')
        result = dict(schema=1, robot_motion=False, grasp_authorized=False,
            motion_model='horizontal' if args.placement=='horizontal' else ('table_supported' if args.table_supported else 'airborne'),
            requested_wrist_mode=args.wrist_mode,
            scene=str(args.scene.resolve()), scene_sha256=hashlib.sha256(args.scene.read_bytes()).hexdigest(),
            tcp_sha256=hashlib.sha256(args.tcp_file.read_bytes()).hexdigest(),
            limitations=['Cap grasp is hypothetical, not taught or physically validated.',
                         'Tool jaw axis x/y and finger-to-TCP geometry must be measured.',
                         '37 mm release opening presumed from prior recipe, not measured here.',
                         'Bottle-only geometry excludes robot, fingers, cables and obstacles.',
                         'Table support is an ideal contact hypothesis, not force or slip control.',
                         'Saved scene and joint seed are offline evidence, never live authorization.',
                         'Free-wrist results are diagnostic; do not override the requested wrist constraint.'],
            alternatives=[])
        jaws=['x','y','x_reversed','y_reversed']
        if args.fast_preview:
            _,current_rotation,_=model.fk_jacobian(seed)
            jaws.sort(key=lambda jaw:Rotation.from_matrix(np.array(horizontal_route(scene,args.cap_length_mm,args.placement_support_height_mm,jaw)['stages'][0]['tool_rotation'])@current_rotation.T).magnitude())
        for jaw_axis in jaws:
            if args.placement=='horizontal':
                route=horizontal_route(scene,args.cap_length_mm,args.placement_support_height_mm,jaw_axis)
            else:
                route_builder = table_supported_route if args.table_supported else cap_route
                route = route_builder(scene, args.cap_length_mm, jaw_axis)
            print('Evaluating jaw-axis '+jaw_axis+('; adaptive route only...' if args.fast_preview else '; fixed Wrist 2 and diagnostic free-wrist IK...'), flush=True)
            if not args.fast_preview:
                route['fixed_wrist_ik'] = assess(model, seed, route, tcp, True)
                route['free_wrist_diagnostic_ik'] = assess(model, seed, route, tcp, False)
            if args.wrist_mode=='adaptive':
                route['adaptive_wrist_ik']=assess(model,seed,route,tcp,False,
                                                 wrist_bounds=np.radians([-95.,-85.]))
                if route['adaptive_wrist_ik']['all_sampled_targets_feasible']:
                    route['intermediate_path']=sample_horizontal_path(model,route,route['adaptive_wrist_ik'],tcp)
            result['alternatives'].append(route)
            if args.fast_preview and route.get('intermediate_path',{}).get('all_samples_feasible'):break
        directory = ROOT/'tp_data/vision/lying_bottle'/('plan_'+str(time.time_ns()))
        directory.mkdir(parents=True, exist_ok=False)
        path = directory/'preview.json'
        path.write_text(json.dumps(result, indent=2, allow_nan=False))
        if args.output is not None:
            args.output.parent.mkdir(parents=True,exist_ok=True)
            temporary=args.output.with_suffix('.tmp')
            temporary.write_text(json.dumps(result,indent=2,allow_nan=False));temporary.replace(args.output)
        for route in result['alternatives']:
            print(f"Jaw axis {route['jaw_axis_assumption']}: cap/table gap {route['cap_surface_table_gap_mm']:.1f} mm")
            if args.placement=='horizontal':
                print('  Constant bottle orientation; destination midpoint over marker XY; support height '+str(args.placement_support_height_mm)+' mm. Support/finger clearance unvalidated.')
            elif args.table_supported:
                print(f"  Ideal fixed bottom-rim support; pivot/table mismatch {route['pivot_height_error_mm']:.2f} mm")
            else:
                print(f"  Turn bottle/table clearance >= {route['minimum_turning_bottle_table_clearance_mm']:.1f} mm")
            for key in ('fixed_wrist_ik', 'free_wrist_diagnostic_ik','adaptive_wrist_ik'):
                if key not in route:continue
                check = route[key]
                print(f"  {key}: {'sampled targets feasible' if check['all_sampled_targets_feasible'] else 'no accepted local solution at '+check['stages'][-1]['name']}")
            if 'intermediate_path' in route:
                path_check=route['intermediate_path']
                print('  Intermediate Cartesian study: '+str(len(path_check['samples']))+' samples; '+
                      ('feasible' if path_check['all_samples_feasible'] else str(path_check['failure']))+
                      '; no live-start, collision or carried-bottle validation')
        print('OFFLINE PREVIEW ONLY. No executable recipe. Report: '+str(path))
        return 0
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print('LYING PLAN STOPPED: '+str(error), file=sys.stderr)
        return 2
