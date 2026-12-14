#!/usr/bin/env python3
"""Read stationary rosbag2 SQLite recordings and save an offline calibration candidate.
Run with ROS/workspace sourced and PYTHONNOUSERSITE=1 for Ubuntu NumPy/SciPy.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import numpy as np
from cv_bridge import CvBridge
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image, CameraInfo, JointState
from ur_vision_tp.calibration import Calibration
from ur_vision_tp.markers import detect, pose_candidates
from ur_vision_tp.handeye import solve, pack, errors
from ur_velocity_tp.model import description
from ur_velocity_tp.kinematics import Kinematics


def stamp(m):
    return m.header.stamp.sec*10**9+m.header.stamp.nanosec


def extract(bag, model, target, samples=21):
    paths = sorted(bag.glob('*.db3'))
    if len(paths) != 1:
        raise ValueError('Expected one SQLite segment in '+str(bag))
    c = sqlite3.connect(paths[0].resolve().as_uri()+'?mode=ro', uri=True)
    topics = {name: i for i, name in c.execute('select id,name from topics')}
    def messages(topic, cls):
        for blob, in c.execute('select data from messages where topic_id=? order by timestamp', (topics[topic],)):
            yield deserialize_message(blob, cls)
    joints = sorted(messages('/joint_states', JointState), key=stamp)
    if len(joints) < 2:
        raise ValueError('Missing joint coverage')
    times = np.array([stamp(m) for m in joints], dtype=np.int64)
    q = np.array([[dict(zip(m.name,m.position))[n] for n in model.names] for m in joints])
    span = float(np.ptp(q,axis=0).max())
    if not np.isfinite(q).all() or span > .002:
        raise ValueError('Robot was not stationary in '+bag.name)
    infos = {stamp(m):m for m in messages('/camera/camera/color/camera_info', CameraInfo)}
    # Two passes avoid keeping hundreds of raw images in memory.
    usable = [stamp(m) for m in messages('/camera/camera/color/image_raw', Image)
              if stamp(m) in infos and times[0] <= stamp(m) <= times[-1]]
    if not usable:
        raise ValueError('No synchronized image/info/joints in '+bag.name)
    selected = set(np.array(usable)[np.linspace(0,len(usable)-1,min(samples,len(usable)),dtype=int)].tolist())
    corners=[];positions=[];rotations=[];deltas=[];reference=None;used=[];bridge=CvBridge()
    for m in messages('/camera/camera/color/image_raw', Image):
        t=stamp(m)
        if t not in selected:continue
        i=infos[t]
        if m.header.frame_id != i.header.frame_id:
            raise ValueError('Image/CameraInfo frame mismatch')
        cal=Calibration.from_dict(dict(width=i.width,height=i.height,frame_id=i.header.frame_id,
                                      distortion_model=i.distortion_model,k=list(i.k),d=list(i.d)))
        if reference is not None and cal.to_dict()!=reference.to_dict():
            raise ValueError('Intrinsics changed within '+bag.name)
        reference=cal
        nearest=int(np.argmin(abs(times-t)));dt=abs(int(times[nearest])-t)/1e6
        if dt>5:continue
        r=[r for r in detect(bridge.imgmsg_to_cv2(m,desired_encoding='bgr8'),cal,
                             name=target['dictionary']) if r['id']==target['marker_id']]
        if len(r)!=1:continue
        corners.append(r[0]['corners_px']);positions.append(dict(zip(model.names,q[nearest])));deltas.append(dt);used.append(t)
    c.close()
    if len(corners)<3:
        raise ValueError('Fewer than three unambiguous sampled detections in '+bag.name)
    # All samples are stationary; aggregate corners and measured joints by medians.
    qq={n:float(np.median([p[n] for p in positions])) for n in model.names}
    p,r,_=model.fk_jacobian(qq);a=np.eye(4);a[:3,:3]=r;a[:3,3]=p
    median=np.median(corners,axis=0)
    return dict(name=bag.name,A=a.tolist(),corners=median.tolist(),k=reference.k.tolist(),d=reference.d.tolist(),
                calibration=reference.to_dict(),candidates=pose_candidates(median,reference,target['black_square_side_m']),
                matched_frames=len(usable),sampled_frames=len(selected),detected_samples=len(corners),
                max_joint_peak_to_peak_rad=span,max_joint_delta_ms=max(deltas),stamps_ns=used,
                source_bag=str(bag.resolve()),bag_file_size_bytes=paths[0].stat().st_size)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.home()/'ros2_tp_ws')
    p.add_argument('--trials',type=int,default=32)
    p.add_argument('--validate-bag',type=Path)
    p.add_argument('--candidate',type=Path)
    args=p.parse_args();root=args.root.resolve();data=root/'tp_data/vision';target=json.loads((data/'target.json').read_text())
    model_text=description(str(root/'tp_data/ur3e_calibration.yaml'));model=Kinematics(model_text)
    if args.validate_bag is not None:
        if args.candidate is None:
            raise ValueError('--candidate is required with --validate-bag')
        candidate=json.loads(args.candidate.read_text())
        if candidate['model_sha256'] != hashlib.sha256(model_text.encode()).hexdigest():
            raise ValueError('Robot model differs from calibration')
        if candidate['marker_side_m'] != target['black_square_side_m']:
            raise ValueError('Marker size differs from calibration')
        training=json.loads((args.candidate.parent/'observations.json').read_text())
        if str(args.validate_bag.resolve()) in [o['source_bag'] for o in training]:
            raise ValueError('Independent validation must use a new recording')
        o=extract(args.validate_bag,model,target)
        if o['calibration'] != candidate['camera_calibration']:
            raise ValueError('Camera intrinsics differ from calibration')
        v=np.r_[pack(np.asarray(candidate['T_tool0_camera'])),pack(np.asarray(candidate['T_base_marker']))]
        error=float(errors(v,[o],target['black_square_side_m'])[0])
        result=dict(schema=1,robot_motion=False,approved_for_robot_motion=False,
                    candidate=str(args.candidate.resolve()),observation=o,
                    independent_point_rms_px=error,threshold_px=5.,pixel_screen_passed=error<=5.,
                    transforms_refitted=False)
        out=data/'handeye'/datetime.now(timezone.utc).strftime('validation_%Y%m%dT%H%M%S.json')
        with out.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False)
        print('Independent frozen-transform RMS (px):',error)
        print('Saved:',out)
        return
    names=[f'pose_{i:02d}'+('_retry' if i in (3,7) else '') for i in range(1,16)]
    obs=[]
    for name in names:
        o=extract(data/'handeye'/name,model,target);obs.append(o)
        print(name, str(o['detected_samples'])+'/'+str(o['sampled_frames'])+' detections',flush=True)
    if any(o['calibration']!=obs[0]['calibration'] for o in obs):
        raise ValueError('Camera intrinsics changed between recordings')
    out=data/'handeye'/datetime.now(timezone.utc).strftime('calibration_%Y%m%dT%H%M%S')
    out.mkdir(exist_ok=False)
    (out/'observations.json').write_text(json.dumps(obs,indent=2,allow_nan=False)+'\n')
    result=solve(obs,target['black_square_side_m'],trials=args.trials)
    result['target']=target;result['model_sha256']=hashlib.sha256(model_text.encode()).hexdigest()
    result['camera_calibration']=obs[0]['calibration']
    (out/'candidate.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    e=[r['point_rms_px'] for r in result['leave_one_pose_out']]
    print('Held-out pixel RMS median/max:',float(np.median(e)),max(e))
    print('Saved offline candidate:',out/'candidate.json')
    print('Robot motion approval: false. Independent validation still required.')


if __name__=='__main__':main()
