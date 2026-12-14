#!/usr/bin/env python3
"""Replay newly recorded observations offline. No ROS nodes or publishers."""
import argparse,json
from pathlib import Path
import numpy as np
from ur_vision_tp.calibration import Calibration
from ur_vision_tp.reprojection_tracker import ReprojectionTracker,refine_reference
from ur_vision_tp.pbvs_control import tool_target,pose_error


def replay(path):
    report=json.loads(Path(path).read_text())
    candidate=json.loads(Path(report['candidate']).read_text())
    desired=json.loads(Path(report['desired_view']).read_text())
    cal=Calibration.from_dict(desired['calibration']);side=desired['marker_side_m']
    x=np.array(candidate['T_tool0_camera'])
    target=refine_reference(desired['corners_px'],cal,side,np.array(desired['pose_candidates'][desired['selected_branch']]['T_camera_marker']))
    tracker=ReprojectionTracker();rows=[]
    for sample in report['samples']:
        obs=sample.get('observation')
        if obs is None:raise ValueError('This historical report lacks raw observations; it cannot be replayed faithfully')
        a=np.array(obs['T_base_tool0'])
        b=tracker.update(obs['image_stamp_ns'],a,x,obs['corners_px'],cal,side,obs['pose_candidates'])
        if b is None:continue
        e,w=pose_error(tool_target(b,target,x),a)
        rows.append(dict(image_stamp_ns=obs['image_stamp_ns'],position_error_mm=float(np.linalg.norm(e)*1000),orientation_error_deg=float(np.degrees(np.linalg.norm(w)))))
    return dict(robot_motion=False,source=str(Path(path).resolve()),replayed_updates=len(rows),samples=rows,
                limitation='Execution logs start after preflight; the replay rebuilds its own initial window.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('report',type=Path);args=parser.parse_args()
    print(json.dumps(replay(args.report),indent=2,allow_nan=False))
