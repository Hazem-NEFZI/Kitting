"""Image-based velocity proposal. This module sends no robot commands."""
import cv2
import numpy as np


def skew(v):
    x,y,z=v
    return np.array([[0,-z,y],[z,0,-x],[-y,x,0.]])


def velocity(corners,target,cal,depth,base_tool,tool_camera,jacobian):
    if not np.isfinite(depth) or not .1<=depth<=1.5:raise ValueError('IBVS depth outside 0.1..1.5 m')
    uv=np.asarray(corners,dtype=float).reshape(4,2);goal=np.asarray(target,dtype=float).reshape(4,2)
    if not np.isfinite(uv).all() or not np.isfinite(goal).all():raise ValueError('Invalid image corners')
    points=cv2.undistortPoints(uv.reshape(-1,1,2),cal.k,cal.d).reshape(4,2)
    desired=cv2.undistortPoints(goal.reshape(-1,1,2),cal.k,cal.d).reshape(4,2)
    L=[]
    for x,y in points:
        L.extend([[-1/depth,0,x/depth,x*y,-(1+x*x),y],
                  [0,-1/depth,y/depth,1+y*y,-x*y,-x]])
    a=np.asarray(base_tool);mount=np.asarray(tool_camera);j=np.asarray(jacobian)
    if a.shape!=(4,4) or mount.shape!=(4,4) or j.shape!=(6,6):raise ValueError('Invalid IBVS geometry')
    rotation=(a[:3,:3]@mount[:3,:3]).T
    offset=a[:3,:3]@mount[:3,3]
    C=np.zeros((6,6));C[:3,:3]=rotation;C[:3,3:]=-rotation@skew(offset);C[3:,3:]=rotation
    H=np.array(L)@C@j
    error=(points-desired).ravel()
    # Damped image-Jacobian inverse, with conservative joint norm cap.
    q=-.4*H.T@np.linalg.solve(H@H.T+.02**2*np.eye(8),error)
    rms=float(np.sqrt(np.mean(np.sum((uv-goal)**2,axis=1))))
    if rms<=2.:q[:]=0
    norm=np.linalg.norm(q)
    if norm>.02:q*=.02/norm
    if not np.isfinite(q).all():raise ValueError('Nonfinite IBVS command')
    return q,H,rms


def run_preview(args):
    import json,time
    from pathlib import Path
    import rclpy
    from cv_bridge import CvBridge
    from .tracking import TrackingReader
    from .markers import detect
    from ur_velocity_tp.model import description
    from ur_velocity_tp.kinematics import Kinematics
    from .acquisition import stamp_ns,validate_pair
    from .cli import new_directory,write_json
    candidate=json.loads(Path(args.candidate).read_text());desired=json.loads(Path(args.desired_view).read_text())
    import hashlib
    if hashlib.sha256(Path(args.candidate).read_bytes()).hexdigest()!=desired['candidate_sha256']:raise ValueError('Desired-view calibration mismatch')
    model=Kinematics(description(str(Path(args.calibration_file).resolve())))
    node=None;records=[];rclpy.init(args=[])
    try:
        node=TrackingReader(args.image_topic,args.info_topic,model.names,args.camera_qos)
        bridge=CvBridge();started=time.monotonic();last=None;printed=0
        print('READ ONLY: IBVS pixel-error velocity proposals. No robot command publisher.',flush=True)
        while time.monotonic()-started<args.seconds:
            rclpy.spin_once(node,timeout_sec=.02)
            if node.last_pair is None:continue
            image,info,cal=node.last_pair;t=stamp_ns(image.header)
            if t==last:continue
            try:
                validate_pair(image,info,node.get_clock().now().nanoseconds,max_age=.12)
                if cal.to_dict()!=candidate['camera_calibration']:raise RuntimeError('Camera intrinsics changed')
                q,_=node.measured_at(t)
            except ValueError:continue
            last=t;p,r,j=model.fk_jacobian(q);a=np.eye(4);a[:3,:3]=r;a[:3,3]=p
            markers=[m for m in detect(bridge.imgmsg_to_cv2(image,'bgr8'),cal,desired['dictionary'],desired['marker_side_m']) if m['id']==desired['marker_id']]
            if len(markers)!=1 or not markers[0]['pose_candidates']:continue
            m=markers[0];depth=float(np.median([p['translation_m'][2] for p in m['pose_candidates']]))
            speed,H,rms=velocity(m['corners_px'],desired['corners_px'],cal,depth,a,np.array(candidate['T_tool0_camera']),j)
            records.append(dict(image_stamp_ns=t,corner_rms_px=rms,depth_m=depth,proposed_joint_velocity_rad_s=speed.tolist(),within_image_tolerance=rms<=2.,corners_px=m['corners_px'],T_base_tool0=a.tolist(),jacobian=j.tolist()))
            if time.monotonic()-printed>=1:
                print(f'IBVS image error: {rms:.2f} px | proposed qdot: {np.round(speed,5).tolist()} rad/s',flush=True);printed=time.monotonic()
        if len(records)<10:raise RuntimeError('Insufficient fresh stationary IBVS observations')
        folder=new_directory(args.output_dir,'ibvs_preview');write_json(folder/'preview.json',dict(robot_motion=False,samples=records))
        return dict(robot_motion=False,samples=len(records),report=str(folder/'preview.json'))
    finally:
        if node is not None:node.destroy_node()
        rclpy.shutdown()
