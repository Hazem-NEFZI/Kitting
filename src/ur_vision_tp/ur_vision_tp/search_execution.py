"""MoveIt recovery and repeated full three-joint raster; no gripper commands.

An operator-verified scene contract is mandatory. This module does not invent
table dimensions, attach guessed tool geometry, or disable collision checks.
"""
import hashlib
import copy
import fcntl
from collections import deque
import json
import math
from pathlib import Path
import time

import numpy as np

from .search_policy import SEARCH_JOINTS, raster_spec, raster_targets, base_only_spec


from ur_cartesian_tp.performance import check_collision_window


def geometry_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def scene_contract_draft(scene):
    world = scene['world']['collision_objects']
    attached = scene['robot_state']['attached_collision_objects']
    return dict(schema=1, environment_verified=False, measurement_notes='',
        table_object_ids=[o['id'] for o in world if 'table' in o['id'].lower()],
        fixture_object_ids=[o['id'] for o in world if 'table' not in o['id'].lower()],
        tool_attachment_ids=[o['object']['id'] for o in attached],
        world_geometry_sha256={o['id']: geometry_hash(o) for o in world},
        attached_geometry_sha256={o['object']['id']: geometry_hash(o) for o in attached},
        instruction='Inspect measured table/fixture and complete mounted gripper/camera collision geometry in MoveIt. Only then set environment_verified true and document verification in measurement_notes.')


def validate_scene_contract(scene, contract):
    """Bind explicit operator verification to exact live collision geometry."""
    if contract.get('schema') != 1 or contract.get('environment_verified') is not True:
        raise ValueError('Full search needs an operator-verified collision scene; the scene contract is not verified')
    if not isinstance(contract.get('measurement_notes'), str) or not contract['measurement_notes'].strip():
        raise ValueError('Scene contract requires measurement/verification notes')
    if contract.get('workspace_policy')=='cleared_table_and_recovery_swept_volume_only' and contract.get('workspace_cleared') is not True:
        raise ValueError('Generated model requires confirmation of the cleared recovery/search workspace')
    sources=contract.get('input_files_sha256',{})
    if not isinstance(sources,dict) or len(sources)>16:
        raise ValueError('Invalid collision-model source fingerprints')
    for filename,expected in sources.items():
        path=Path(filename)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError('Collision model source changed; rebuild and review: '+filename)
    tables = contract.get('table_object_ids', [])
    fixtures = contract.get('fixture_object_ids', [])
    tools = contract.get('tool_attachment_ids', [])
    if not tables or not tools:
        raise ValueError('Full search requires modeled table and attached gripper/camera geometry')
    lists = (tables, fixtures, tools)
    if any(not isinstance(items, list) or any(not isinstance(v, str) or not v for v in items)
           or len(items) != len(set(items)) for items in lists):
        raise ValueError('Invalid scene object ID lists')
    if set(tables) & set(fixtures):
        raise ValueError('Table and fixture object IDs overlap')
    world = {o['id']: o for o in scene['world']['collision_objects']}
    attached = {o['object']['id']: o for o in scene['robot_state']['attached_collision_objects']}
    for name in tables+fixtures:
        obj = world.get(name)
        if obj is None or not (obj.get('primitives') or obj.get('meshes') or obj.get('planes')):
            raise ValueError('Missing world collision geometry: '+name)
        if geometry_hash(obj) != contract.get('world_geometry_sha256', {}).get(name):
            raise ValueError('World collision geometry changed: '+name)
    for name in tools:
        attachment = attached.get(name)
        if attachment is None or attachment['link_name'] not in ('tool0', 'flange', 'wrist_3_link'):
            raise ValueError('Missing tool-mounted collision attachment: '+name)
        obj = attachment['object']
        if not (obj.get('primitives') or obj.get('meshes')):
            raise ValueError('Tool attachment needs solid collision geometry: '+name)
        if geometry_hash(attachment) != contract.get('attached_geometry_sha256', {}).get(name):
            raise ValueError('Mounted-tool collision geometry changed: '+name)
        if any(link not in ('tool0', 'flange', 'wrist_3_link') for link in attachment.get('touch_links', [])):
            raise ValueError('Tool touch links disable arm collision checking: '+name)
    matrix = scene['allowed_collision_matrix']
    if any(matrix.get('default_entry_values', [])):
        raise ValueError('Full search forbids default-allowed collision entries')
    names = matrix.get('entry_names', [])
    entries = matrix.get('entry_values', [])
    if len(entries) != len(names) or any(len(row['enabled']) != len(names) for row in entries):
        raise ValueError('Malformed allowed collision matrix')
    environment = set(tables+fixtures)
    for i, name in enumerate(names):
        for j, allowed in enumerate(entries[i]['enabled']):
            other = names[j]
            if allowed and (name in environment or other in environment):
                # Mounting contact with the stationary robot base is expected.
                pair = {name, other}
                if not (pair & set(tables) and pair & {'base_link', 'base_link_inertia'}):
                    raise ValueError('Environment collision checking disabled: '+name+' / '+other)
    return dict(scene_hash=geometry_hash(scene), scene_contract_schema=1,
                table_object_ids=tables, tool_attachment_ids=tools)


def choose_search_centre(taught, measured, wrist3_reference):
    centre = dict(taught)
    if wrist3_reference == 'nearest':
        name = SEARCH_JOINTS[2]
        centre[name] += 2*math.pi*round((measured[name]-centre[name])/(2*math.pi))
    elif wrist3_reference != 'exact':
        raise ValueError('Unknown Wrist 3 revolution reference')
    return centre


def raster_schedule(spec):
    """Centre, one-joint lead-in, snake raster, then retrace to the centre.

    A cycle never jumps across the envelope when it restarts. All sweep joints
    retain their explicit unwrapped revolution counts.
    """
    centre = dict(spec['centre_joints_rad'])
    first = next(raster_targets(spec))
    forward = [centre]
    current = dict(centre)
    for name in SEARCH_JOINTS:
        count = max(1, int(np.ceil(abs(first[name]-current[name])/np.radians(spec['step_deg']))))
        for value in np.linspace(current[name], first[name], count+1)[1:]:
            target = dict(current);target[name] = float(value)
            forward.append(target);current = target
    forward.extend(list(raster_targets(spec))[1:])
    return forward + list(reversed(forward[1:-1]))


def sweep_bounds(start, goal, centre, margin=.001):
    """Constrain the planned segment, not only its requested endpoints."""
    if set(start) != set(goal) or set(start) != set(centre):
        raise ValueError('Incomplete search joint map')
    if any(not math.isfinite(v) for values in (start, goal, centre) for v in values.values()):
        raise ValueError('Nonfinite search joint value')
    if any(abs(goal[n]-centre[n]) > 1e-9 for n in goal if n not in SEARCH_JOINTS):
        raise ValueError('Sweep cannot command shoulder, elbow or Wrist 1')
    return {n: (min(start[n], goal[n])-margin, max(start[n], goal[n])+margin)
            if n in SEARCH_JOINTS else (centre[n]-margin, centre[n]+margin)
            for n in goal}


class PlannedRaster:
    """One confirmed search session; MoveIt validates every actual transition."""
    def __init__(self, args, view, observe_callback=lambda: None):
        from ur_cartesian_tp import cli
        self.cli = cli
        self.contract_path = args.scene_contract.expanduser().resolve()
        if not self.contract_path.is_file():
            raise ValueError('Missing collision-scene contract: '+str(self.contract_path)+
                             '. Run kitting-search scene-contract after modeling the environment/tool in MoveIt.')
        self.contract_bytes = self.contract_path.read_bytes()
        self.contract = json.loads(self.contract_bytes)
        self.execute_enabled = args.execute
        data = Path(args.data_dir)/'search_moveit'
        data.mkdir(parents=True, exist_ok=True)
        self.locks=[]
        try:
            # Exclude the normal Cartesian CLI as well as this session's plans.
            for folder in (Path(args.data_dir),data):
                lock=(folder/'motion.lock').open('a')
                self.locks.append(lock)
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BaseException:
            for lock in self.locks:lock.close()
            raise
        speed=getattr(args,'speed_scale',.04)
        if not math.isfinite(speed) or not .01<=speed<=.05:
            for lock in self.locks:lock.close()
            raise ValueError('Search speed scale must be .01 to .05')
        print(f'Search speed scaling: {speed:g}; joint acceleration cap {5*speed:g} rad/s². Every segment remains collision checked.',flush=True)
        options = cli.parser().parse_args(['--data-dir', str(data), '--calibration-file', str(args.calibration_file),
            '--velocity', str(speed), '--acceleration', str(speed), '--joint-acceleration-limit', str(5*speed),
            '--validation-samples', '100000', '--plan-age', '300',
            'plan-joints', '90', '-90', '90', '-90', '-90', '360'])
        options.mode = 'pose'
        class SearchRobot(cli.Robot):
            def __init__(inner, options):
                inner.sensor_executor=None
                super().__init__(options)

            def spin_for(inner, seconds):
                end = time.monotonic()+seconds
                while time.monotonic() < end:
                    interval=max(0.,min(.01,end-time.monotonic()))
                    if inner.sensor_executor is None:super(SearchRobot, inner).spin_for(interval)
                    else:inner.sensor_executor.poll(timeout_sec=interval)
                    if not getattr(inner,'observation_failed',False):
                        try:
                            observe_callback()
                        except KeyboardInterrupt:
                            inner.observation_failed=True
                            raise
                        except Exception as error:
                            inner.observation_failed=True
                            raise RuntimeError('Search observation stream failed: '+str(error)) from error

            def wait(inner, future, timeout=15):
                end = time.monotonic()+timeout
                try:
                    while not future.done():
                        if time.monotonic() > end:
                            raise RuntimeError('ROS request timed out')
                        inner.spin_for(.001 if inner.sensor_executor is not None else .02)
                    if future.exception():
                        raise RuntimeError(str(future.exception()))
                    return future.result()
                except BaseException:
                    future.cancel();raise

            def destroy_node(inner):
                if inner.sensor_executor is not None:
                    inner.sensor_executor.close();inner.sensor_executor=None
                return super().destroy_node()
        try:
            self.robot = SearchRobot(options)
        except BaseException:
            for lock in self.locks:lock.close()
            raise
        self.observe_callback = observe_callback
        self.last_motion_finished = time.monotonic()
        self.active = False;self.in_transition=True;self.events = deque(maxlen=10000);self.event_count = 0;self.destroyed = False
        try:
            self.robot.spin_for(2)
            self.robot.discover_model();self.robot.readiness()
            from .search_camera import SearchCameraExecutor
            self.robot.sensor_executor=SearchCameraExecutor(self.robot)
            self.validation = self.validate(self.robot)
            self.scene_hash = self.validation['scene_hash']
            _, _, measured = self.robot.stationary()
            self.centre = choose_search_centre(view['joints'], measured, args.wrist3_reference)
            print('Search centre joints (degrees): '+str({n: round(math.degrees(v), 3) for n, v in self.centre.items()}), flush=True)
            print('Wrist 3 reference: '+args.wrist3_reference+'; angles above are the actual revolution counts used.', flush=True)
            self.base_only=getattr(args,'search_mode','base')=='base'
            self.spec = (base_only_spec if self.base_only else raster_spec)(self.centre, self.robot.limits, args.step_deg)
            self.targets = raster_schedule(self.spec)
            self.recovery_needed = any(abs(measured[n]-self.centre[n]) > .0005 for n in measured)
            if self.recovery_needed:
                self.plan(self.centre, recovery=True)
            print(f"Search coverage: {self.spec['target_count']} grid views, {len(self.targets)} visits per reversible cycle; stop early when both targets are fresh.", flush=True)
        except BaseException:
            self.destroy();raise

    def validate(self, robot):
        if self.contract_path.read_bytes() != self.contract_bytes:
            raise RuntimeError('Scene contract changed during search')
        evidence = validate_scene_contract(robot.scene_snapshot(), self.contract)
        if hasattr(self, 'scene_hash') and evidence['scene_hash'] != self.scene_hash:
            raise RuntimeError('Collision scene changed during search; stopped for replanning')
        evidence['scene_contract_sha256'] = hashlib.sha256(self.contract_bytes).hexdigest()
        return evidence

    def plan(self, goal, recovery=False):
        self.validate(self.robot)
        _, _, measured = self.robot.stationary()
        bounds = None if recovery else sweep_bounds(measured, goal, self.centre)
        if bounds is not None and self.base_only:
            for name in self.centre:
                if name!='shoulder_pan_joint':bounds[name]=(self.centre[name]-.001,self.centre[name]+.001)
        self.cli.plan(self.robot, None, compact=True, joint_goal=goal,
                      joint_path_bounds=bounds, execution_validator=self.validate if self.execute_enabled else None,
                      unwrap_continuous=True)

    def consent(self, record):
        if not self.active:
            return False
        self.validate(self.robot)
        return record.get('joint_execution_validation', {}).get('scene_hash') == self.scene_hash

    def start(self):
        self.active = True
        try:
            if self.recovery_needed:
                print('Recovering to the search centre through the reviewed MoveIt path.', flush=True)
                self.cli.execute(self.robot, compact=True, confirmation=self.consent)
                self.event_count += 1
                self.events.append(dict(phase='recovery', time_unix_s=time.time(), joints=self.robot.measured()[2],
                                        timings_s=copy.deepcopy(getattr(self.robot,'timing_history',[]))))
            self.hold()
            self.in_transition=False
            self.last_motion_finished = time.monotonic()
        except BaseException:
            self.close();raise

    def hold(self):
        self.robot.spin_for(.01)
        self.observe_callback()
        from ur_dashboard_msgs.msg import RobotMode, SafetyMode
        now = time.monotonic()
        if self.robot.joints is None or now-self.robot.received > self.robot.args.state_age or now-self.robot.io_received > self.robot.args.state_age:
            raise RuntimeError('Measured state or UR heartbeat lost during search')
        signals = self.robot.signals
        if not all(k in signals for k in ('program', 'robot_mode', 'safety_mode')) or not signals['program'][0].data or signals['robot_mode'][0].mode != RobotMode.RUNNING or signals['safety_mode'][0].mode not in (SafetyMode.NORMAL, SafetyMode.REDUCED):
            raise RuntimeError('UR readiness lost during search')

    def move(self, index):
        if not self.active:
            raise RuntimeError('Search session is not confirmed')
        observation_seconds = time.monotonic()-getattr(self, 'last_motion_finished', time.monotonic())
        observation_seconds = max(0., observation_seconds)
        goal = self.targets[index]
        _, _, measured = self.robot.stationary()
        moving_joints=('shoulder_pan_joint',) if self.base_only else SEARCH_JOINTS
        if any(abs(measured[n]-self.centre[n]) > .001 for n in measured if n not in moving_joints):
            raise RuntimeError('A fixed sweep joint drifted; stopped')
        if any(abs(measured[n]-goal[n]) > .0005 for n in measured):
            self.in_transition=True
            try:
                self.plan(goal)
                self.cli.execute(self.robot, compact=True, confirmation=self.consent)
            finally:
                self.in_transition=False
        self.event_count += 1
        self.events.append(dict(phase='sweep', view_index=index, time_unix_s=time.time(), joints=self.robot.measured()[2],
                                observation_between_moves_s=observation_seconds,
                                timings_s=copy.deepcopy(getattr(self.robot,'timing_history',[]))))
        self.last_motion_finished = time.monotonic()

    def return_to_observation(self, joints):
        if not self.active:raise RuntimeError('Search session is not confirmed')
        _,_,measured=self.robot.stationary()
        if all(abs(measured[n]-joints[n])<=.0005 for n in measured):return
        if self.base_only and any(abs(joints[n]-self.centre[n])>.001 for n in self.centre if n!='shoulder_pan_joint'):
            raise RuntimeError('Remembered observation changes a fixed search joint')
        self.in_transition=True
        try:
            self.plan(joints)
            self.cli.execute(self.robot,compact=True,confirmation=self.consent)
        finally:self.in_transition=False

    def close(self):
        # ExecuteTrajectory owns cancellation/stop-on-fault while a goal is active.
        # No asynchronous action is left running by a returned execute() call.
        self.active = False

    def destroy(self):
        if not self.destroyed:
            try:
                self.close();self.robot.destroy_node()
            finally:
                self.destroyed = True
                for lock in self.locks:lock.close()


def capture_scene_contract(args):
    """Read-only draft from MoveIt. Never asserts physical verification."""
    import rclpy
    from ur_cartesian_tp import cli
    from .kitting_trials import write_json
    options = cli.parser().parse_args(['status'])
    robot = None
    try:
        rclpy.init(args=[])
        robot = cli.Robot(options)
        draft = scene_contract_draft(robot.scene_snapshot())
        if args.output.exists():
            raise ValueError('Refusing to overwrite an existing scene contract: '+str(args.output))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, draft)
        print('Read-only scene contract draft: '+str(args.output))
        print('Physical verification is false. World/table and mounted tool geometry must be present and verified before execution.')
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        print('SCENE CONTRACT STOPPED: '+str(error));return 2
    finally:
        if robot is not None:robot.destroy_node()
        if rclpy.ok():rclpy.shutdown()
