#!/usr/bin/env python3
"""Offline consistency screen with frozen hand-eye X; never fits X or commands ROS."""
import importlib.util,json,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from ur_velocity_tp.model import description
from ur_velocity_tp.kinematics import Kinematics
from ur_vision_tp.handeye import pack,unpack,residual,errors

root=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('bag_reader',root/'tools/calibrate_handeye.py')
reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
candidate_path=root/'tp_data/vision/handeye/calibration_20261020T142658/candidate.json'
c=json.loads(candidate_path.read_text());x=np.array(c['T_tool0_camera']);target=json.loads((root/'tp_data/vision/target.json').read_text());side=target['black_square_side_m']
text=description(str(root/'tp_data/ur3e_calibration.yaml'));assert hashlib.sha256(text.encode()).hexdigest()==c['model_sha256']
model=Kinematics(text);obs=[]
for n in (1,2):
    bag=root/f'tp_data/vision/handeye/check_20261106_pose{n:02d}'
    o=reader.extract(bag,model,target)
    assert o['calibration']==c['camera_calibration']
    (bag/'observation.json').write_text(json.dumps(o,indent=2)+'\n');obs.append(o)
seeds=[np.array(o['A'])@x@np.array(p['T_camera_marker']) for o in obs for p in o['candidates']]
def fit_board(selected):
    results=[]
    for seed in seeds:
        f=least_squares(lambda b:residual(np.r_[pack(x),b],selected,side),pack(seed),loss='soft_l1',f_scale=1.,max_nfev=150)
        e=errors(np.r_[pack(x),f.x],obs,side)
        if f.success and np.isfinite(e).all():results.append((f,e))
    if not results:raise ValueError('No positive-depth converged board fit')
    return min(results,key=lambda fe:np.mean(errors(np.r_[pack(x),fe[0].x],selected,side)**2))
f,e=fit_board(obs)
a,b=map(lambda o:np.array(o['A']),obs)
pairs=[]
for i,p in enumerate(obs[0]['candidates']):
    b0=a@x@np.array(p['T_camera_marker'])
    for j,q in enumerate(obs[1]['candidates']):
        b1=b@x@np.array(q['T_camera_marker'])
        pairs.append(dict(branches=[i,j],position_difference_mm=float(np.linalg.norm(b1[:3,3]-b0[:3,3])*1000),orientation_difference_deg=float(np.degrees(Rotation.from_matrix(b1[:3,:3]@b0[:3,:3].T).magnitude()))))
held=[]
for i in range(2):
    _,ee=fit_board([obs[i]])
    held.append(dict(fit_pose=i+1,held_out_pose=2-i,held_out_rms_px=float(ee[1-i])))
r=dict(robot_motion=False,handeye_refitted=False,board_refitted_for_consistency_only=True,candidate=str(candidate_path),pose_count=2,
       measured_tool_translation_difference_mm=float(np.linalg.norm(a[:3,3]-b[:3,3])*1000),measured_tool_rotation_difference_deg=float(np.degrees(Rotation.from_matrix(b[:3,:3]@a[:3,:3].T).magnitude())),
       joint_board_fit_rms_px=e.tolist(),single_pose_cross_predictions=held,branch_pairs=pairs,
       observations=[dict(name=o['name'],detected_samples=o['detected_samples'],max_joint_delta_ms=o['max_joint_delta_ms']) for o in obs],
       limitation='Two nearby poses cannot validate full hand-eye accuracy or uniquely identify mounting changes; board pose alone is fitted and X is frozen. Cross-predictions from one planar view remain ambiguous.')
out=root/'tp_data/vision/handeye/check_20261106_consistency.json';out.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print(json.dumps(r,indent=2));print('Saved:',out)
