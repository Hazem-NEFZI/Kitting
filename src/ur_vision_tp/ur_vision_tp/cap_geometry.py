"""Known-height cap contour reconstruction from RGB and a measured marker plane."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from .tracking import checked_transform


def reconstruct_cap(candidate, cal, camera_marker, height_m=.122):
    """Back-project outline to cap plane, then robustly fit its circular boundary."""
    t = checked_transform(camera_marker)
    if not np.isfinite(height_m) or not 0 < height_m < .3:
        raise ValueError('Invalid cap plane height')
    pixels = np.asarray(candidate['outline_px'], dtype=float).reshape(-1, 1, 2)
    if len(pixels) < 10 or not np.isfinite(pixels).all():
        raise ValueError('Insufficient finite cap outline')
    rays = np.c_[cv2.undistortPoints(pixels, cal.k, cal.d).reshape(-1, 2), np.ones(len(pixels))]
    normal = t[:3, 2]; origin = t[:3, 3]+height_m*normal
    denominator = rays@normal
    if np.min(abs(denominator)/np.linalg.norm(rays, axis=1)) < .25:
        raise ValueError('Cap plane is almost edge-on')
    depths = (normal@origin)/denominator
    if not np.all((depths >= .1) & (depths <= 1.5)):
        raise ValueError('Reconstructed cap depth outside 0.1..1.5 m')
    cloud = rays*depths[:, None]
    xy = (cloud-origin)@t[:3, :2]
    rng = np.random.default_rng(0); best = None; score = (-1, -np.inf)
    for _ in range(48):
        subset = xy[rng.choice(len(xy), 3, replace=False)]
        matrix = 2*(subset[1:]-subset[0])
        if abs(np.linalg.det(matrix)) < 1e-9:
            continue
        centre = np.linalg.solve(matrix, (subset[1:]**2).sum(1)-(subset[0]**2).sum())
        radius = np.linalg.norm(subset[0]-centre)
        if not .011 <= radius <= .015:
            continue
        residual = abs(np.linalg.norm(xy-centre, axis=1)-radius)
        keep = residual <= .0015
        quality = (int(keep.sum()), -float(np.median(residual)))
        if quality > score:
            best = (centre, radius, keep); score = quality
    if best is None or score[0] < max(10, int(np.ceil(len(xy)*2/3))):
        raise ValueError('Cap contour does not support a 26 mm circle on the known-height plane')
    centre, radius, keep = best
    fitted = least_squares(lambda v: np.linalg.norm(xy[keep]-v[:2], axis=1)-v[2],
                           np.r_[centre, radius], loss='soft_l1', f_scale=.0005)
    centre = fitted.x[:2]; radius = float(fitted.x[2])
    residual = abs(np.linalg.norm(xy-centre, axis=1)-radius)
    final_keep = residual <= .0015
    if int(final_keep.sum()) < max(10, int(np.ceil(len(xy)*2/3))):
        raise ValueError('Refined cap circle lost two-thirds outline consensus')
    angles = np.sort(np.arctan2((xy[final_keep]-centre)[:,1], (xy[final_keep]-centre)[:,0]))
    maximum_gap = float(np.max(np.diff(np.r_[angles, angles[0]+2*np.pi])))
    p90 = float(np.percentile(residual[final_keep], 90))
    if not fitted.success or not np.isfinite(fitted.x).all() or not .011 <= radius <= .015 or p90 > .002 or maximum_gap > np.pi/2:
        raise ValueError('Reconstructed cap circle failed diameter/residual validation')
    camera = origin+t[:3, :2]@centre
    return dict(camera_centre_m=camera.tolist(), reconstructed_diameter_mm=radius*2000,
                radial_error_p90_mm=p90*1000,
                all_outline_radial_error_p90_mm=float(np.percentile(residual,90))*1000,
                maximum_inlier_angular_gap_deg=float(np.degrees(maximum_gap)),
                ransac_inliers=int(final_keep.sum()),
                outline_points=len(xy), method='known-height plane + contour circle RANSAC',
                assumed_height_above_marker_m=height_m)
