"""Bounded stop-observe-correct pickup alignment; no continuous image servo."""
import numpy as np
import time
from concurrent.futures import ThreadPoolExecutor

MAX_SCENE_SHIFT = .015
MAX_STEP = .005
ALIGN_TOLERANCE = .002


def plan_while_stationary(robot, calculate, timeout=30.):
    """Keep ROS callbacks and zero commands active during pure IK computation."""
    initial = dict(robot.measured())
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='kitting_ik')
    future = executor.submit(calculate)
    deadline = time.monotonic()+timeout
    def check_state():
        robot.check_signals()
        q = robot.measured()
        if any(abs(q[n]-initial[n]) > .002 for n in initial):
            raise RuntimeError('Robot moved during stationary alignment planning')
    try:
        while not future.done():
            robot.zero()
            robot.spin_for(.01)
            # Numeric work may delay this thread long enough that one queued
            # joint callback leaves the I/O cache old. Require genuinely new
            # samples before testing heartbeat age; do not extend its limit.
            robot.wait_for_fresh_streams(time.monotonic())
            check_state()
            if time.monotonic() > deadline:
                raise RuntimeError('Alignment planning exceeded 30 seconds')
        result = future.result()
        robot.wait_for_fresh_streams(time.monotonic())
        robot.readiness(velocity_active=True)
        check_state()
        return result
    finally:
        future.cancel()
        # The worker only computes numeric IK; it never accesses ROS/actuation.
        executor.shutdown(wait=False, cancel_futures=True)


def alignment_proposal(reference, observed, points, rotation, tcp, actual_grasp):
    """Correct XY only; freeze contact heights and destination from preflight."""
    cap0 = np.asarray(reference['cap_base_m'], dtype=float)
    cap = np.asarray(observed['cap_base_m'], dtype=float)
    marker0 = np.asarray(reference['marker_base_m'], dtype=float)
    marker = np.asarray(observed['marker_base_m'], dtype=float)
    actual = np.asarray(actual_grasp, dtype=float)
    if any(x.shape != (3,) or not np.isfinite(x).all() for x in (cap0, cap, marker0, marker, actual)):
        raise ValueError('Invalid alignment observation')
    if abs(cap[2]-cap0[2]) > .003:
        raise RuntimeError('Alignment cap height changed by over 3 mm')
    if np.linalg.norm(marker-marker0) > .003:
        raise RuntimeError('Alignment destination changed by over 3 mm')
    shift = cap-cap0; shift[2] = 0.
    if np.linalg.norm(shift) > MAX_SCENE_SHIFT:
        raise RuntimeError('Alignment cap shifted by over 15 mm')
    revised = [(name, np.asarray(p).copy()) for name, p in points]
    for name, p in revised:
        if name in ('above_pick', 'pick', 'lift'):
            p[:2] += shift[:2]
    hover = dict(revised)['above_pick']+rotation@tcp
    if abs(actual[2]-hover[2]) > .003:
        raise RuntimeError('Alignment requires the settled above-pick height')
    error = hover-actual; error[2] = 0.
    distance = float(np.linalg.norm(error))
    if distance > MAX_SCENE_SHIFT:
        raise RuntimeError('Alignment correction exceeds 15 mm')
    step = error * min(1., MAX_STEP/max(distance, 1e-12))
    return dict(points=revised, error_m=distance, aligned=distance <= ALIGN_TOLERANCE,
                correction_grasp=actual+step, scene_shift_m=shift.tolist())


def align_pick(args, candidate, model, reference, points, rotation, tcp,
               robot, move, solved, events):
    from .kitting import scan_scene
    from .wrist_constraint import solve_contact, constrained_route, DOWN
    reference = dict(reference)
    for attempt in range(4):
        robot.zero(); robot.spin_for(.25)
        def monitor():
            robot.spin_for(.002); robot.check_signals(); robot.measured()
        observed = scan_scene(args, candidate, model, monitor=monitor,
                              fixed_plane=reference if getattr(args,'horizontal_plane',False) else None)
        robot.wait_for_fresh_streams(time.monotonic())
        robot.readiness(velocity_active=True)
        q = robot.measured(); p, r, _ = model.fk_jacobian(q)
        proposal = alignment_proposal(reference, observed, points, rotation, tcp, p+r@tcp)
        events.append(dict(action='visual_alignment', attempt=attempt,
                           error_mm=proposal['error_m']*1000,
                           scene=observed, scene_shift_m=proposal['scene_shift_m'],
                           aligned=proposal['aligned']))
        print(f'Visual alignment: {proposal["error_m"]*1000:.2f} mm XY error; observation {attempt+1}/4', flush=True)
        if proposal['aligned']:
            # Certify all updated targets before authorizing any descent.
            revised = plan_while_stationary(robot,
                lambda: constrained_route(model, q, proposal['points'], rotation, tcp))
            solved.update(revised)
            return
        if attempt == 3:
            break
        correction = plan_while_stationary(robot,
            lambda: solve_contact(model, q, proposal['correction_grasp'], DOWN, tcp))
        move('visual_alignment_correction', correction['tool_position'], correction['rotation'])
    raise RuntimeError('Visual alignment did not converge within three corrections; no descent or grip')
