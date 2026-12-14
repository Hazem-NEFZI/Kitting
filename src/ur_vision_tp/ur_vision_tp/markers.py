"""OpenCV 4.5+ ArUco detection and RGB-only, known-size planar pose candidates."""
import math
import cv2
import numpy as np


def dictionary(name):
    if not hasattr(cv2, 'aruco'):
        raise RuntimeError('OpenCV ArUco support is missing')
    if not name.startswith('DICT_') or not hasattr(cv2.aruco, name):
        raise ValueError('Unknown ArUco dictionary: '+name)
    try:
        return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))
    except (TypeError, cv2.error) as error:
        raise ValueError('Invalid ArUco dictionary: '+name) from error


def marker_image(name, marker_id, pixels=600):
    table = dictionary(name)
    if not 0 <= marker_id < len(table.bytesList) or not 100 <= pixels <= 4096:
        raise ValueError('Marker ID outside dictionary or image outside 100..4096 pixels')
    if hasattr(cv2.aruco, 'generateImageMarker'):
        marker = cv2.aruco.generateImageMarker(table, marker_id, pixels)
    else:
        marker = cv2.aruco.drawMarker(table, marker_id, pixels)
    border = max(20, pixels//10)
    return cv2.copyMakeBorder(marker, border, border, border, border,
                              cv2.BORDER_CONSTANT, value=255)


def square_points(side_m):
    if not math.isfinite(side_m) or side_m <= 0:
        raise ValueError('Measure the marker black-square side; size must be positive metres')
    h = side_m/2
    # Required IPPE_SQUARE order, corresponding to ArUco's TL,TR,BR,BL corners.
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=float)


def pose_candidates(corners, calibration, side_m):
    points = square_points(side_m)
    image_points = np.asarray(corners, dtype=float).reshape(4, 2)
    if not np.isfinite(image_points).all() or abs(cv2.contourArea(image_points.astype(np.float32))) < 4:
        raise ValueError('Degenerate or nonfinite marker corners')
    solved, rotations, translations, *_ = cv2.solvePnPGeneric(
        points, image_points, calibration.k, calibration.d, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    candidates = []
    if solved:
        for rvec, tvec in zip(rotations, translations):
            R, _ = cv2.Rodrigues(rvec)
            t = tvec.reshape(3)
            camera_points = (R @ points.T).T+t
            if not np.isfinite(camera_points).all() or np.any(camera_points[:, 2] <= 0):
                continue
            projected, _ = cv2.projectPoints(points, rvec, tvec, calibration.k, calibration.d)
            rms = float(np.sqrt(np.mean(np.sum(
                (projected.reshape(4, 2)-image_points)**2, axis=1))))
            if not math.isfinite(rms):
                continue
            transform = np.eye(4)
            transform[:3, :3], transform[:3, 3] = R, t
            candidates.append({'translation_m': t.tolist(), 'rvec_rad': rvec.reshape(3).tolist(),
                               'T_camera_marker': transform.tolist(),
                               'reprojection_point_rms_px': rms})
    return sorted(candidates, key=lambda x: x['reprojection_point_rms_px'])


def detect(image, calibration, name='DICT_4X4_50', side_m=None, *, target_ids=None):
    """Decode real dictionary IDs; other IDs must not hide a requested target.

    Photometric and scale fallbacks never change the dictionary or relax code
    correction. Corners are returned in original sensor pixels for metric fits.
    """
    calibration.check_image(image)
    if side_m is not None:square_points(side_m)
    grey=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY) if image.ndim==3 else image
    table=dictionary(name)
    targets=None if target_ids is None else set(target_ids)
    if targets is not None and (not targets or any(type(i) is not int or not 0<=i<len(table.bytesList) for i in targets)):
        raise ValueError('Invalid requested marker IDs')
    profiles=[('standard',7,.03,23),('frame_shadow',15,.05,23),
              ('frame_shadow_wide',15,.05,35),('uneven_light_large_window',15,.03,91)]
    attempts=[(profile,constant,accuracy,window,1.,False) for profile,constant,accuracy,window in profiles]
    if targets is not None:
        attempts.extend([('contrast_shadow',15,.05,91,1.,True),('distant_2x',7,.03,91,2.,False)])
    found=[]
    for profile,constant,accuracy,window,scale,contrast in attempts:
        source=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(grey) if contrast else grey
        if scale!=1:source=cv2.resize(source,None,fx=scale,fy=scale,interpolation=cv2.INTER_LINEAR)
        parameters=(cv2.aruco.DetectorParameters() if hasattr(cv2.aruco,'DetectorParameters')
                    else cv2.aruco.DetectorParameters_create())
        parameters.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX
        parameters.adaptiveThreshConstant=constant
        parameters.adaptiveThreshWinSizeMax=window
        parameters.polygonalApproxAccuracyRate=accuracy
        if hasattr(cv2.aruco,'ArucoDetector'):
            corners,ids,_=cv2.aruco.ArucoDetector(table,parameters).detectMarkers(source)
        else:corners,ids,_=cv2.aruco.detectMarkers(source,table,parameters=parameters)
        if ids is None:continue
        for marker_id,corner in zip(ids.reshape(-1),corners):
            points=corner.reshape(4,2).astype(np.float32)/scale
            if scale!=1:
                points=cv2.cornerSubPix(grey,points.reshape(-1,1,2),(3,3),(-1,-1),
                    (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_MAX_ITER,30,.01)).reshape(4,2)
            if any(row[0]==int(marker_id) and np.max(np.linalg.norm(row[1]-points,axis=1))<5 for row in found):continue
            found.append((int(marker_id),points,profile))
        if targets is None or targets <= {row[0] for row in found}:break
    results=[]
    for marker_id,points,profile in found:
        poses=[] if side_m is None else pose_candidates(points,calibration,side_m)
        results.append(dict(id=marker_id,detector_profile=profile,corners_px=points.tolist(),
            pose_candidates=poses,pose_status=('size_not_supplied' if side_m is None else
                'positive_depth_candidates' if poses else 'no_valid_pose')))
    return results
