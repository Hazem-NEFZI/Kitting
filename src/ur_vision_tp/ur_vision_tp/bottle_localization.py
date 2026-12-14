"""Read-only approximate monocular cap centre. Never an execution target."""
import cv2
import numpy as np
from .tracking import checked_transform


def approximate_cap_centre(candidate,cal,diameter_m,base_tool,tool_camera):
    if not np.isfinite(diameter_m) or not .005<=diameter_m<=.1:raise ValueError('Invalid physical cap diameter')
    outline=np.asarray(candidate['outline_px'],dtype=float).reshape(-1,1,2)
    if len(outline)<5 or not np.isfinite(outline).all():raise ValueError('Invalid cap outline')
    normalized=cv2.undistortPoints(outline,cal.k,cal.d).reshape(-1,2)
    ellipse=cv2.fitEllipse(normalized.astype(np.float32))
    major=max(ellipse[1]);minor=min(ellipse[1])
    if major<=0 or minor/major<.8:raise ValueError('Cap too oblique for preliminary apparent-size approximation')
    # Weak-perspective circular-cap model. Orientation is not recovered.
    z=diameter_m/major
    if not .1<=z<=1.5:raise ValueError('Approximate depth outside 0.1..1.5 m')
    camera=np.r_[np.array(ellipse[0])*z,z]
    b=checked_transform(base_tool)@checked_transform(tool_camera)
    point=b[:3,:3]@camera+b[:3,3]
    return dict(camera_centre_m=camera.tolist(),base_centre_m=point.tolist(),approximate_optical_depth_m=float(z),
                normalized_axis_ratio=float(minor/major))


def run(args):
    import json,time,hashlib
    from pathlib import Path
    import rclpy
    from cv_bridge import CvBridge
    from .tracking import TrackingReader
    from .acquisition import stamp_ns,validate_pair
    from .bottle_detection import candidates
    from .cli import new_directory,write_json
    from ur_velocity_tp.model import description
    from ur_velocity_tp.kinematics import Kinematics
    if not np.isfinite(args.seconds) or not 1<=args.seconds<=30:raise ValueError('Use seconds between 1 and 30')
    if not np.isfinite(args.cap_diameter_mm) or not 5<=args.cap_diameter_mm<=100:raise ValueError('Invalid cap diameter')
    cpath=Path(args.candidate).expanduser().resolve();c=json.loads(cpath.read_text())
    if c['parent_frame']!='tool0' or c['child_frame']!='camera_color_optical_frame':raise ValueError('Hand-eye frame mismatch')
    text=description(str(Path(args.calibration_file).expanduser().resolve()))
    if hashlib.sha256(text.encode()).hexdigest()!=c['model_sha256']:raise ValueError('Robot model differs from calibration')
    model=Kinematics(text);x=checked_transform(c['T_tool0_camera']);node=None;records=[];reasons={}
    rclpy.init(args=[])
    try:
        node=TrackingReader(args.image_topic,args.info_topic,model.names,args.camera_qos)
        started=time.monotonic();last=None;printed=0;bridge=CvBridge()
        print('READ ONLY: preliminary 26 mm circular-cap size model. Keep robot and bottle stationary. No grasp target or motion.',flush=True)
        while time.monotonic()-started<args.seconds:
            rclpy.spin_once(node,timeout_sec=.02)
            if node.last_pair is None:continue
            image,info,cal=node.last_pair;t=stamp_ns(image.header)
            if t==last:continue
            try:
                validate_pair(image,info,node.get_clock().now().nanoseconds,max_age=.12)
                if cal.to_dict()!=c['camera_calibration']:raise RuntimeError('Camera intrinsics changed')
                q,delta=node.measured_at(t)
                last=t;found,_=candidates(bridge.imgmsg_to_cv2(image,'bgr8'))
                if len(found)!=1:raise ValueError('Need exactly one cap appearance candidate')
                p,r,_=model.fk_jacobian(q);a=np.eye(4);a[:3,:3]=r;a[:3,3]=p
                result=approximate_cap_centre(found[0],cal,args.cap_diameter_mm/1000,a,x)
                records.append(dict(image_stamp_ns=t,joint_delta_ms=delta,T_base_tool0=a.tolist(),detection=found[0],**result))
                if time.monotonic()-printed>=1:
                    print('Approximate cap centre in base_link (m): '+str(np.round(result['base_centre_m'],4).tolist()),flush=True);printed=time.monotonic()
            except ValueError as error:
                key=str(error);reasons[key]=reasons.get(key,0)+1
        if len(records)<10:raise RuntimeError('Insufficient synchronized cap observations: '+str(reasons))
        points=np.array([v['base_centre_m'] for v in records]);report=dict(schema=1,robot_motion=False,grasp_authorized=False,
            object_role='preliminary test object; not final project object',frame='base_link',point='approximate cap top centre',
            candidate=str(cpath),candidate_sha256=hashlib.sha256(cpath.read_bytes()).hexdigest(),cap_diameter_mm=args.cap_diameter_mm,
            calibration=c['camera_calibration'],method='undistorted ellipse major-axis apparent size under weak perspective',
            median_base_centre_m=np.median(points,axis=0).tolist(),position_peak_to_peak_mm=(np.ptp(points,axis=0)*1000).tolist(),
            skipped_reasons=reasons,samples=records,
            limitations=['Diameter must match the segmented white cap boundary.','Weak-perspective/front-facing circular-cap approximation; systematic depth bias is unmeasured.','Repeatability is not physical accuracy.','No yaw or 6D object pose; no cap contact height, approach or collision clearance verified.','No RealSense depth data used.'])
        folder=new_directory(args.output_dir,'bottle_localization');write_json(folder/'localization.json',report)
        return {k:v for k,v in dict(report,report=str(folder/'localization.json')).items() if k not in ('samples','calibration')}
    finally:
        if node is not None:node.destroy_node()
        rclpy.shutdown()
