from pathlib import Path
import numpy as np
from ur_vision_tp.tool_geometry import load_tcp,grasp_pose,tool_target_for_grasp,grasp_jacobian
from ur_velocity_tp.kinematics import Kinematics
from ur_velocity_tp.model import description


def test_confirmed_tcp_and_target_roundtrip():
    root=Path(__file__).resolve().parents[3]
    data,g=load_tcp(root/'src/ur_vision_tp/config/grasp_tcp.json')
    assert data['name']=='Pince_OnRobot'
    assert np.allclose(g[:3,3],[0,0,.15272])
    a=np.eye(4);a[:3,:3]=np.array([[0,0,1],[0,1,0],[-1,0,0]])
    b=grasp_pose(a,g)
    assert np.allclose(b[:3,3],[.15272,0,0])
    assert np.allclose(tool_target_for_grasp(b,g),a)


def test_grasp_jacobian_matches_calibrated_ur3e_finite_difference():
    root=Path(__file__).resolve().parents[3]
    _,g=load_tcp(root/'src/ur_vision_tp/config/grasp_tcp.json')
    model=Kinematics(description(str(root/'tp_data/ur3e_calibration.yaml')))
    q=dict(zip(model.names,[.3,-1.4,.6,-1.,-1.5,.2]))
    p,r,j=model.fk_jacobian(q);a=np.eye(4);a[:3,:3]=r;a[:3,3]=p
    shifted=grasp_jacobian(a,g,j);base=grasp_pose(a,g)[:3,3]
    for i,n in enumerate(model.names):
        qq=dict(q);qq[n]+=1e-7;p2,r2,_=model.fk_jacobian(qq)
        b=np.eye(4);b[:3,:3]=r2;b[:3,3]=p2
        numeric=(grasp_pose(b,g)[:3,3]-base)/1e-7
        assert np.allclose(shifted[:3,i],numeric,atol=1e-6)
    assert np.allclose(shifted[3:,:],j[3:,:])
