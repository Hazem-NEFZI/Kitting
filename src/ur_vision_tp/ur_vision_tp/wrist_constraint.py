"""Offline wrist-constrained grasp TCP inverse kinematics; no ROS commands."""
import numpy as np
import copy
from scipy.optimize import least_squares

WRIST = 'wrist_2_joint'
ANGLE = -np.pi/2
TOLERANCE = np.radians(.5)
APPROACH_TOLERANCE = np.radians(5.)
DOWN = np.array([0., 0., -1.])


def require_wrist(joints):
    value = float(joints[WRIST])
    if not np.isfinite(value) or abs(value-ANGLE) > TOLERANCE:
        raise RuntimeError(f'Wrist 2 must be -90 +/- 0.5 degrees before gripper actuation; measured {np.degrees(value):.3f}')
    return value


def solve_contact(model, seed, grasp_position, approach_axis, tcp_translation):
    """Fix Wrist 2; TCP error <=0.5 mm, approach error <=5 degrees, free yaw."""
    goal = np.asarray(grasp_position, dtype=float)
    axis = np.asarray(approach_axis, dtype=float)
    tcp = np.asarray(tcp_translation, dtype=float)
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in (goal, axis, tcp)):
        raise ValueError('Invalid constrained IK geometry')
    if not np.isclose(np.linalg.norm(axis), 1., atol=1e-6):
        raise ValueError('Approach axis must be unit length')
    free = [n for n in model.names if n != WRIST]
    if WRIST not in model.names or not model.limits[WRIST][0] <= ANGLE <= model.limits[WRIST][1]:
        raise ValueError('Wrist constraint outside robot model limits')
    lower = np.array([max(model.limits[n][0], seed[n]-np.pi/2) for n in free])
    upper = np.array([min(model.limits[n][1], seed[n]+np.pi/2) for n in free])
    initial = np.array([seed[n] for n in free])
    def unpack(values):
        return dict(zip(free, values), **{WRIST: ANGLE})
    def residual(values):
        p, r, _ = model.fk_jacobian(unpack(values))
        return np.r_[(p+r@tcp-goal), .15*(r[:, 2]-axis)]
    def attempt(start):
        fitted = least_squares(residual, start, bounds=(lower, upper),
                               max_nfev=400, ftol=1e-8, xtol=1e-8, gtol=1e-8)
        q = unpack(fitted.x); p, r, _ = model.fk_jacobian(q)
        error = float(np.linalg.norm(p+r@tcp-goal))
        angle = float(np.arccos(np.clip(r[:, 2]@axis, -1., 1.)))
        valid = fitted.status >= 0 and np.isfinite(fitted.x).all() and error <= .0005 and angle <= APPROACH_TOLERANCE
        return valid, fitted, q, p, r, error, angle
    selected = attempt(initial); attempts = 1
    if not selected[0]:
        # Constrained IK can converge to the wrong elbow/shoulder branch from a
        # straight starting posture. Retry only inside the SAME local bounds.
        rng = np.random.default_rng(0); alternatives = []
        for _ in range(6):
            start = rng.uniform(lower, upper)
            if 'wrist_3_joint' in free:
                i = free.index('wrist_3_joint'); start[i] = initial[i]
            candidate = attempt(start); attempts += 1
            if candidate[0]:
                alternatives.append(candidate)
        if alternatives:
            selected = min(alternatives, key=lambda item: np.linalg.norm(item[1].x-initial))
    valid, fitted, q, p, r, error, angle = selected
    # Free yaw can leave a flat optimization direction. Independently certify
    # the bounded solution using FK even if the iteration budget was exhausted.
    if not valid:
        raise RuntimeError(f'No local Wrist-2-constrained target: TCP error {error*1000:.2f} mm, tilt error {np.degrees(angle):.2f} degrees')
    return dict(tool_position=p, rotation=r, joints=q, grasp_position=goal,
                tcp_error_mm=error*1000, tilt_error_deg=float(np.degrees(angle)),
                solver_attempts=attempts)


def constrained_route(model, seed, points, taught_rotation, tcp_translation):
    """Keep taught grasp-point positions despite orientation/yaw changes."""
    from ur_velocity_tp.cli import WORKSPACE_MIN, WORKSPACE_MAX
    result = {}; prior = dict(seed);cache={}
    for name, tool_point in points:
        grasp = np.asarray(tool_point)+taught_rotation@tcp_translation
        # The bottle is upright: seek vertical fingers, not the old taught tilt.
        # Use taught rotation only to recover the original physical grasp point.
        try:
            key=tuple(grasp)
            cached=cache.get(key)
            if cached is not None and all(abs(cached['joints'][n]-prior[n])<=np.pi/2 for n in model.names):
                # Exact repeated hover/lift/retreat target, already certified by
                # this invocation. Preserve the solver's local seed bounds.
                solved=copy.deepcopy(cached)
            else:
                solved = solve_contact(model, prior, grasp, DOWN, tcp_translation)
                cache[key]=copy.deepcopy(solved)
        except RuntimeError as error:
            raise RuntimeError(name+': '+str(error)) from error
        if not np.all((solved['tool_position'] >= WORKSPACE_MIN) &
                      (solved['tool_position'] <= WORKSPACE_MAX)):
            raise RuntimeError(name+': constrained tool target outside workspace')
        result[name] = solved; prior = solved['joints']
    return result
