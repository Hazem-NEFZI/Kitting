"""Select unique metric-valid cap across conservative white-region profiles."""
import numpy as np
from .bottle_detection import candidates
from .cap_geometry import reconstruct_cap


def appearance_candidates(image):
    found = []
    for profile, threshold in [('standard',190), ('bright_top',245)]:
        # Small distant tops are proposals only: metric diameter, residual,
        # uniqueness and temporal stability still decide acceptance.
        detections, _ = candidates(image, min_axis_ratio=.35, min_value=threshold, min_area=80)
        for detection in detections:
            found.append(dict(detection, segmentation_profile=profile))
    return found


def select_cap(found, cal, camera_marker):
    """Reject invalid metric circles before uniqueness, never choose by size alone.

    Multiple masks of the same cap must agree within 3 mm in camera coordinates.
    Distinct or inconsistent reconstructed caps are rejected, not ranked away.
    Preserve the original profile when it passes all metric gates.
    """
    valid = []; rejected = {}
    for candidate in found:
        try:
            reconstruction = reconstruct_cap(candidate, cal, camera_marker)
        except ValueError as error:
            reason=str(error)
            rejected[reason]=rejected.get(reason,0)+1
            continue
        valid.append((candidate, reconstruction))
    if not valid:
        raise ValueError('No cap contour supports a 26 mm circle on the known-height plane: '+str(rejected))
    centres = np.array([r['camera_centre_m'] for _,r in valid])
    if np.max(np.linalg.norm(centres[:,None]-centres[None,:],axis=2)) > .003:
        raise ValueError('Multiple metric-valid caps or segmentation centres disagree by over 3 mm')
    return next((pair for pair in valid if pair[0]['segmentation_profile']=='standard'), valid[0])


def match_posture_cap(found, observation):
    """Keep metric proposals on the cap actually identified by posture analysis."""
    if observation.get('candidate')!='upright' or observation.get('bbox') is None:return []
    x,y,w,h=np.asarray(observation['bbox'],float)
    if not np.isfinite([x,y,w,h]).all() or min(w,h)<=0:raise ValueError('Invalid upright posture bounds')
    matched=[]
    for candidate in found:
        cx,cy,cw,ch=np.asarray(candidate['bbox_xywh'],float)
        centre=np.array([cx+cw/2,cy+ch/2]);expected=np.array([x+w/2,y+h/2])
        if (np.isfinite([cx,cy,cw,ch]).all() and .5<=cw/w<=1.5 and .5<=ch/h<=1.5
            and np.linalg.norm((centre-expected)/np.array([w,h]))<=.25):
            matched.append(candidate)
    return matched
