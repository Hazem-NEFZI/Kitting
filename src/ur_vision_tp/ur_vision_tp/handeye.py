"""Offline eye-in-hand fit in image space; never commands or publishes to a robot.

T_base_marker = T_base_tool0 @ T_tool0_camera @ T_camera_marker.
The square side and intrinsics are fixed measured inputs, never fitted.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .markers import square_points


def pack(t):
    return np.r_[Rotation.from_matrix(t[:3, :3]).as_rotvec(), t[:3, 3]]


def unpack(v):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_rotvec(v[:3]).as_matrix()
    t[:3, 3] = v[3:6]
    return t


def inverse(t):
    out = np.eye(4)
    out[:3, :3] = t[:3, :3].T
    out[:3, 3] = -t[:3, :3].T @ t[:3, 3]
    return out


def project(v, observation, side_m):
    t = inverse(unpack(v[:6])) @ inverse(np.asarray(observation['A'])) @ unpack(v[6:])
    points = square_points(side_m)
    depths = (points @ t[:3, :3].T + t[:3, 3])[:, 2]
    uv, _ = cv2.projectPoints(points, Rotation.from_matrix(t[:3, :3]).as_rotvec(),
                             t[:3, 3], np.asarray(observation['k']), np.asarray(observation['d']))
    return uv.reshape(4, 2), depths


def residual(v, observations, side_m):
    values = []
    for o in observations:
        uv, depth = project(v, o, side_m)
        values.extend((uv - o['corners']).ravel())
        # Keep the target in front of the camera, including during optimization.
        values.extend(np.maximum(0., .001-depth)*1e5)
    return np.asarray(values)


def fit(observations, side_m, start):
    result = least_squares(residual, start, args=(observations, side_m),
                           loss='soft_l1', f_scale=1., max_nfev=250)
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError('Image-space hand-eye optimization did not converge')
    return result.x


def errors(v, observations, side_m):
    out = []
    for o in observations:
        uv, depths = project(v, o, side_m)
        out.append(float(np.sqrt(np.mean(np.sum((uv-o['corners'])**2, axis=1))))
                   if np.all(depths > 0) else float('inf'))
    return np.asarray(out)


def initial_guesses(observations):
    """Use both planar IPPE branches as initializations; score final fits in pixels."""
    for branch in (0, 1):
        bs = [np.asarray(o['candidates'][min(branch, len(o['candidates'])-1)]['T_camera_marker'])
              for o in observations]
        aa = [np.asarray(o['A']) for o in observations]
        for method in (cv2.CALIB_HAND_EYE_PARK, cv2.CALIB_HAND_EYE_TSAI):
            try:
                r, t = cv2.calibrateHandEye([a[:3, :3] for a in aa], [a[:3, 3] for a in aa],
                                           [b[:3, :3] for b in bs], [b[:3, 3] for b in bs], method=method)
                x = np.eye(4); x[:3, :3] = r; x[:3, 3] = t.ravel()
                if np.isfinite(x).all() and abs(np.linalg.det(r)-1) < .001:
                    yield np.r_[pack(x), pack(aa[0] @ x @ bs[0])]
            except (ValueError, cv2.error):
                continue


def solve(observations, side_m, trials=32, threshold_px=5.):
    if len(observations) < 8 or not np.isfinite(side_m) or side_m <= 0:
        raise ValueError('Need at least eight distinct poses and a positive measured marker side')
    for o in observations:
        if not np.isfinite(np.asarray(o['A'])).all() or not np.isfinite(o['corners']).all():
            raise ValueError('Nonfinite observation')
    relative = [Rotation.from_matrix(np.asarray(observations[0]['A'])[:3,:3].T @
                                     np.asarray(o['A'])[:3,:3]).as_rotvec() for o in observations[1:]]
    singular = np.linalg.svd(np.asarray(relative), compute_uv=False)
    if singular[1] < .05:
        raise ValueError('Need rotations about at least two different axes')
    seeds = []
    for v in initial_guesses(observations):
        try:
            v = fit(observations, side_m, v)
            seeds.append(v)
        except ValueError:
            pass
    if not seeds:
        raise ValueError('No converged hand-eye initialization')
    best = min(seeds, key=lambda v: np.median(errors(v, observations, side_m)))
    rng = np.random.default_rng(20261020)
    def score(v):
        e = errors(v, observations, side_m)
        return (int(np.sum(e <= threshold_px)), -float(np.median(e)))
    # RANSAC units are entire robot poses: frames at one pose are not independent trials.
    for _ in range(trials):
        subset = [observations[j] for j in rng.choice(len(observations), 6, replace=False)]
        try:
            candidate = fit(subset, side_m, best)
            if score(candidate) > score(best):
                best = candidate
        except ValueError:
            pass
    keep = errors(best, observations, side_m) <= threshold_px
    if sum(keep) < 8:
        raise ValueError('Fewer than eight consistent poses after RANSAC')
    accepted = [o for o, yes in zip(observations, keep) if yes]
    best = fit(accepted, side_m, best)
    e = errors(best, observations, side_m)
    loo = []
    for j, held in enumerate(observations):
        # Start from training-only initializations to avoid leaking held-out data.
        train = observations[:j] + observations[j+1:]
        candidates = []
        for seed in initial_guesses(train):
            try:
                v = fit(train, side_m, seed)
                candidates.append(v)
            except ValueError:
                pass
        if not candidates:
            raise ValueError('Leave-one-pose-out fit failed for '+held['name'])
        v = min(candidates, key=lambda z: np.median(errors(z, train, side_m)))
        loo.append(dict(pose=held['name'],point_rms_px=float(errors(v, [held], side_m)[0]),
                        extrinsic_translation_change_mm=float(np.linalg.norm(v[3:6]-best[3:6])*1000),
                        extrinsic_rotation_change_deg=float(np.linalg.norm(Rotation.from_matrix(
                            unpack(v[:6])[:3,:3].T @ unpack(best[:6])[:3,:3]).as_rotvec())*180/np.pi)))
    chosen = []
    for o in observations:
        predicted = inverse(unpack(best[:6])) @ inverse(np.asarray(o['A'])) @ unpack(best[6:])
        angles = [float(np.linalg.norm(Rotation.from_matrix(predicted[:3,:3].T @
                     np.asarray(c['T_camera_marker'])[:3,:3]).as_rotvec())*180/np.pi) for c in o['candidates']]
        chosen.append(dict(pose=o['name'],nearest_ippe_branch=int(np.argmin(angles)),
                           orientation_disagreement_deg=min(angles)))
    return dict(schema=1,robot_motion=False,approved_for_robot_motion=False,
                status='offline_candidate_requires_independent_validation',marker_side_m=side_m,
                convention='T_base_marker = T_base_tool0 @ T_tool0_camera @ T_camera_marker',
                parent_frame='tool0',child_frame='camera_color_optical_frame',
                T_tool0_camera=unpack(best[:6]).tolist(),T_base_marker=unpack(best[6:]).tolist(),
                method='pose-level RANSAC and robust image-space refinement; fixed K, D, marker size',
                ransac=dict(seed=20261020,trials=trials,threshold_px=threshold_px),
                training=[dict(pose=o['name'],point_rms_px=float(err),used_in_final_fit=bool(yes))
                          for o,err,yes in zip(observations,e,keep)],
                leave_one_pose_out=loo,ippe_comparison=chosen,
                offline_pixel_screen_passed=bool(max(x['point_rms_px'] for x in loo)<=threshold_px),
                limitations=['Factory intrinsics not independently validated',
                             'Pixel residuals are not measured robot positioning accuracy',
                             'Requires an independent stationary validation pose before use'])
