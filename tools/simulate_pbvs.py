"""Offline UR3e kinematic check; no nodes, publishers, services or hardware connection."""
import json,numpy as np
from pathlib import Path
from ur_velocity_tp.model import description
from ur_velocity_tp.kinematics import Kinematics,feedback_velocity
from ur_velocity_tp.motion_profile import JointVelocityProfile
from ur_vision_tp.pbvs_control import BoardEstimator,tool_target,pose_error,guard_error
m=Kinematics(description(str(Path('tp_data/ur3e_calibration.yaml').resolve())))
qgoal=np.array([.277249,-1.214492,.365781,-.813574,-1.765037,.355406]);q=qgoal.copy();q[2]-=np.radians(5)
x=np.array(json.load(open('tp_data/vision/handeye/calibration_20261020T142658/candidate.json'))['T_tool0_camera'])
def fk(q):
 p,r,j=m.fk_jacobian(dict(zip(m.names,q)));a=np.eye(4);a[:3,:3]=r;a[:3,3]=p;return a,j
a0,_=fk(qgoal);board=np.eye(4);board[:3,3]=[.266,.179,.013];desired=np.linalg.inv(a0@x)@board
f=BoardEstimator();profile=JointVelocityProfile(6,.02,.08,.4);start=None
for step in range(4500):
 a,j=fk(q);b=np.linalg.inv(a@x)@board;estimate=f.update(1_000_000_000+step*20_000_000,a,x,b)
 if estimate is None:continue
 goal=tool_target(estimate,desired,x);e,w=pose_error(goal,a);guard_error(e,w)
 if start is None:start=[float(np.linalg.norm(e)*1000),float(np.degrees(np.linalg.norm(w)))];print('Simulated start error mm, deg:',start)
 within=np.linalg.norm(e)<=.0015 and np.linalg.norm(w)<=np.radians(.5)
 v=profile.step(np.zeros(6) if within else feedback_velocity(j,e,w,.02),.02);q+=v*.02
 if within and max(abs(v))<.001:
  print('Simulated convergence seconds, mm, deg:',step*.02,np.linalg.norm(e)*1000,np.degrees(np.linalg.norm(w)));break
else:raise RuntimeError('Simulation failed to converge')
