"""Subscription-only marker tracking in base_link; no robot command interfaces."""
from collections import deque
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
from .markers import detect, pose_candidates
from .acquisition import RGBReader, stamp_ns


def checked_transform(value):
    t=np.asarray(value,dtype=float)
    if (t.shape!=(4,4) or not np.isfinite(t).all() or
        not np.allclose(t[3],[0,0,0,1],atol=1e-8) or
        not np.allclose(t[:3,:3].T@t[:3,:3],np.eye(3),atol=1e-6) or
        not np.isclose(np.linalg.det(t[:3,:3]),1,atol=1e-6)):
        raise ValueError('Invalid calibration transform')
    return t


def world_candidates(a, x, reference, markers, marker_id):
    chosen=[m for m in markers if m['id']==marker_id]
    if len(chosen)!=1:
        raise ValueError('Need exactly one visible target marker; found '+str(len(chosen)))
    a,x,reference=map(checked_transform,(a,x,reference))
    results=[]
    for candidate in chosen[0]['pose_candidates']:
        b=a@x@checked_transform(candidate['T_camera_marker'])
        results.append(dict(translation_m=b[:3,3].tolist(),T_base_marker=b.tolist(),
                            reprojection_point_rms_px=candidate['reprojection_point_rms_px'],
                            difference_from_fixed_reference_mm=float(np.linalg.norm(b[:3,3]-reference[:3,3])*1000)))
    if not results:
        raise ValueError('Marker has no positive-depth pose estimate')
    return results  # Preserve the detector's reprojection ranking and both planar alternatives.


class TrackingReader(RGBReader):
    def __init__(self,image_topic,info_topic,names,qos_mode='reliable'):
        super().__init__(image_topic,info_topic,qos_mode)
        from sensor_msgs.msg import JointState
        from rclpy.qos import qos_profile_sensor_data
        self.joint_samples=deque(maxlen=1000);self.names=names
        self.create_subscription(JointState,'/joint_states',self.on_joint,qos_profile_sensor_data)

    def on_joint(self,m):
        if len(m.name)!=len(m.position) or len(set(m.name))!=len(m.name):return
        q=dict(zip(m.name,m.position))
        if not set(self.names)<=q.keys():return
        values=np.array([q[n] for n in self.names])
        if not np.isfinite(values).all():return
        try:t=stamp_ns(m.header)
        except ValueError:return
        self.joint_samples.append((t,values))

    def measured_at(self,t):
        if len(self.joint_samples)<2:raise ValueError('Waiting for measured joints')
        samples=sorted(list(self.joint_samples),key=lambda s:s[0]);times=np.array([s[0] for s in samples],dtype=np.int64)
        if not times[0]<=t<=times[-1]:raise ValueError('Waiting for joints covering the image timestamp')
        index=int(np.argmin(abs(times-t)));delta=abs(int(times[index])-t)/1e6
        if delta>5:raise ValueError('Image/joint timing differs by more than 5 ms')
        age=(self.get_clock().now().nanoseconds-int(times[index]))/1e9
        if not -.1<=age<=.5:raise ValueError('Measured joints are stale')
        nearby=[q for stamp,q in samples if abs(stamp-t)<=250_000_000]
        if len(nearby)<3 or np.ptp(nearby,axis=0).max()>.002:
            raise ValueError('This first tracking test requires the robot to remain stationary')
        return dict(zip(self.names,samples[index][1])),delta


def run_tracking(args):
    import rclpy
    from cv_bridge import CvBridge
    from ur_velocity_tp.model import description
    from ur_velocity_tp.kinematics import Kinematics
    from .acquisition import validate_pair
    candidate_path=Path(args.candidate).expanduser().resolve()
    candidate=json.loads(candidate_path.read_text())
    if candidate.get('parent_frame')!='tool0' or candidate.get('child_frame')!='camera_color_optical_frame':
        raise ValueError('Calibration must map camera_color_optical_frame into tool0')
    if candidate.get('status')!='offline_candidate_requires_independent_validation':
        raise ValueError('Unknown calibration status')
    validation_path=Path(args.validation).expanduser()
    validation=json.loads(validation_path.read_text())
    if (Path(validation.get('candidate','')).resolve()!=candidate_path or
        validation.get('transforms_refitted') is not False or
        validation.get('pixel_screen_passed') is not True):
        raise ValueError('Need a passing independent validation of this calibration')
    x=checked_transform(candidate['T_tool0_camera']);reference=checked_transform(candidate['T_base_marker'])
    text=description(str(Path(args.calibration_file).expanduser()))
    if hashlib.sha256(text.encode()).hexdigest()!=candidate['model_sha256']:
        raise ValueError('Robot model differs from the calibrated model')
    model=Kinematics(text);target=candidate['target']
    if not math.isfinite(args.seconds) or not 1<=args.seconds<=60:
        raise ValueError('Use --seconds between 1 and 60')
    desired=None
    if args.command == 'preview':
        desired=json.loads(Path(args.desired_view).expanduser().read_text())
        if (desired['candidate_sha256']!=hashlib.sha256(candidate_path.read_bytes()).hexdigest() or
            desired['calibration']!=candidate['camera_calibration'] or
            desired['marker_side_m']!=target['black_square_side_m'] or
            desired['marker_id']!=target['marker_id']):
            raise ValueError('Desired view does not match the camera calibration/target')
        desired_marker=checked_transform(desired['pose_candidates'][desired['selected_branch']]['T_camera_marker'])
    node=None;rclpy.init(args=[])
    try:
        node=TrackingReader(args.image_topic,args.info_topic,model.names,args.camera_qos)
        bridge=CvBridge();start=time.monotonic();last_print=0.;last_stamp=None;records=[];reason='No synchronized images and joints'
        from .stationary_filter import StationaryCorners
        corner_filter=StationaryCorners();last_processed=None;last_detection=0.
        print('READ ONLY: keep the robot and marker stationary. Coordinates are in base_link.',flush=True)
        while time.monotonic()-start<args.seconds:
            rclpy.spin_once(node,timeout_sec=.02)
            if node.last_pair is None:continue
            if desired is None and time.monotonic()-last_print<1:continue
            if desired is not None and time.monotonic()-last_detection<.04:continue
            image,info,cal=node.last_pair;t=stamp_ns(image.header)
            if t==(last_processed if desired is not None else last_stamp):continue
            try:
                validate_pair(image,info,node.get_clock().now().nanoseconds)
                if cal.to_dict()!=candidate['camera_calibration']:raise ValueError('Camera intrinsics differ from calibration')
                q,delta=node.measured_at(t);p,r,jacobian=model.fk_jacobian(q);a=np.eye(4);a[:3,:3]=r;a[:3,3]=p
                markers=detect(bridge.imgmsg_to_cv2(image,desired_encoding='bgr8'),cal,target['dictionary'],target['black_square_side_m'])
                aggregation=None
                raw_marker=None
                if desired is not None:
                    targets=[m for m in markers if m['id']==target['marker_id']]
                    if len(targets)!=1:
                        raise ValueError('Need exactly one visible target marker for preview')
                    last_detection=time.monotonic();last_processed=t
                    raw_marker=targets[0]
                    aggregation=corner_filter.update(t,raw_marker['corners_px'])
                    if aggregation is None or time.monotonic()-last_print<1:continue
                    aggregated=dict(raw_marker)
                    aggregated['corners_px']=aggregation['corners_px']
                    aggregated['pose_candidates']=pose_candidates(aggregation['corners_px'],cal,target['black_square_side_m'])
                    if not aggregated['pose_candidates']:raise ValueError('No pose from aggregated corners')
                    markers=[aggregated]
                choices=world_candidates(a,x,reference,markers,target['marker_id'])
                record=dict(image_stamp_ns=t,joint_delta_ms=delta,candidates=choices,
                            T_base_tool0=a.tolist(),measured_joints_rad={n:float(v) for n,v in q.items()})
                if desired is not None:
                    from .preview import preview_velocity
                    record['corner_aggregation']=aggregation
                    record['raw_marker']=raw_marker
                    if raw_marker['pose_candidates']:
                        record['raw_preview']=preview_velocity(a,x,raw_marker['pose_candidates'][0]['T_camera_marker'],
                                                              desired_marker,jacobian,raw_marker['corners_px'],desired['corners_px'])
                    measured=next(m for m in markers if m['id']==target['marker_id'])
                    poses=measured['pose_candidates']
                    record['preview']=preview_velocity(a,x,poses[0]['T_camera_marker'],desired_marker,
                                                       jacobian,measured['corners_px'],desired['corners_px'])
                    ambiguous=(len(poses)>1 and poses[1]['reprojection_point_rms_px']-poses[0]['reprojection_point_rms_px']<.5)
                    record['preview']['planar_ambiguity_detected']=ambiguous
                    record['measured_corners_px']=measured['corners_px']
                    if poses[0]['reprojection_point_rms_px']>2.5:
                        record['preview']['proposed_joint_velocity_rad_s']=[0.]*6
                        record['preview']['blocked_reason']='Aggregated marker reprojection error exceeds 2.5 px'
                    if ambiguous:
                        record['preview']['proposed_joint_velocity_rad_s']=[0.]*6
                        record['preview']['blocked_reason']='Planar pose alternatives have similar reprojection errors'
                    pv=record['preview']
                    speeds=', '.join(f'{v:.4f}' for v in pv['proposed_joint_velocity_rad_s'])
                    print(f'PREVIEW error: {pv["position_error_mm"]:.2f} mm, {pv["orientation_error_deg"]:.2f} deg | proposed qdot: [{speeds}] rad/s',flush=True)
                    if pv['blocked_reason']:print('PREVIEW BLOCKED: '+pv['blocked_reason'],flush=True)
                records.append(record)
                xyz=', '.join(f'{v:.4f}' for v in choices[0]['translation_m'])
                if desired is None:print(f'Marker {target["marker_id"]} xyz (m): [{xyz}] | fixed-reference difference: {choices[0]["difference_from_fixed_reference_mm"]:.1f} mm | {len(choices)} planar candidates',flush=True)
                last_print=time.monotonic();last_stamp=t
            except ValueError as error:
                reason=str(error)
                if desired is not None and any(term in reason for term in ('remain stationary', 'visible target', 'stale', 'intrinsics differ')):
                    corner_filter.clear()
        if len(records)<3:raise RuntimeError('Fewer than three valid tracking samples: '+reason)
        xyz=np.array([r['candidates'][0]['translation_m'] for r in records])
        report=dict(schema=1,robot_motion=False,depth_used=False,frame='base_link',
                    candidate=str(candidate_path),validation=str(validation_path.resolve()),
                    pose_selection='Lowest reprojection RMS; all planar candidates preserved; no reference-based snapping',
                    samples=records,position_peak_to_peak_mm=(np.ptp(xyz,axis=0)*1000).tolist(),
                    limitation='Image-based estimate; planar orientation ambiguity and physical accuracy remain unverified')
        from .cli import new_directory,write_json
        if desired is not None:
            report['desired_view']=str(Path(args.desired_view).expanduser().resolve())
            report['joint_order']=model.names
            report['motion_enabled']=False
            report['estimator']='Stationary-only median of nine recent RGB corner observations; raw measurements retained'
        folder=new_directory(args.output_dir,'preview' if desired is not None else 'tracking');write_json(folder/'tracking.json',report)
        return dict(robot_motion=False,samples=len(records),frame='base_link',
                    position_peak_to_peak_mm=report['position_peak_to_peak_mm'],report=str(folder/'tracking.json'))
    finally:
        if node is not None:node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
