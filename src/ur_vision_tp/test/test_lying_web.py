"""Frozen browser selection and fixed read-only commands; no ROS or motion."""
import json
import threading
from pathlib import Path
import numpy as np
import pytest
from ur_vision_tp.lying_web import LyingWeb,number


class Workflow:
    def __init__(self):self.lock=threading.RLock();self.reader_done=True;self.active=False;self.commands=[]
    def snapshot(self):return {'active':self.active}
    def start_readonly(self,command):self.commands.append(command)


def prepared(tmp_path):
    w=Workflow();s=LyingWeb(tmp_path,w);s.capture({'diagnostic':True})
    s.directory.mkdir(parents=True,exist_ok=True)
    camera=np.eye(4);camera[:3,:3]=np.diag([1.,-1.,-1.]);camera[2,3]=.5
    cal=dict(width=640,height=480,frame_id='camera_color_optical_frame',distortion_model='plumb_bob',k=[600,0,320,0,600,240,0,0,1],d=[0]*5)
    evidence=dict(calibration=cal,T_base_camera=camera.tolist(),marker_base_m=[0,0,.006],marker_reprojection_rms_px=1.8,diagnostic_marker_fit=True,joints={f'j{i}':0. for i in range(6)},candidate_sha256='test-calibration',image_stamp_ns=__import__('time').time_ns())
    (s.directory/'capture.json').write_text(json.dumps(dict(evidence=evidence,body_diameter_mm=40,length_mm=128,marker_support_mm=6)))
    return s,w


def test_capture_is_fixed_read_only_and_does_not_accept_shell(tmp_path):
    w=Workflow();s=LyingWeb(tmp_path,w)
    s.capture({'command':'anything','path':'/etc/passwd','diagnostic':True})
    c=w.commands[0]
    assert c[:4]==['ros2','run','ur_vision_tp','lying-bottle']
    assert '--web-capture' in c and '--diagnostic-marker-fit' in c
    assert '--execute' not in c and '/etc/passwd' not in c
    assert c[c.index('--marker-support-mm')+1]=='6.0'


@pytest.mark.parametrize('value',[True,float('nan'),-1,'40; command'])
def test_untrusted_dimensions_rejected(value,tmp_path):
    w=Workflow();s=LyingWeb(tmp_path,w)
    with pytest.raises(ValueError):s.capture({'diameter_mm':value})
    assert not w.commands


def test_scaled_image_endpoints_reconstruct_and_preview_uses_server_path(tmp_path):
    s,w=prepared(tmp_path)
    result=s.reconstruct(dict(capture_id=s.directory.name,points=[[400,240],[240,240]]))
    assert result['geometry']['length_mm']==pytest.approx(128.0)
    assert not result['grasp_authorized']
    s.preview(dict(capture_id=s.directory.name,placement_support_mm=46,cap_length_mm=25,scene='/etc/passwd',execute=True))
    c=w.commands[-1]
    assert c[:4]==['ros2','run','ur_vision_tp','lying-plan']
    assert c[c.index('--scene')+1]==str(s.directory/'geometry.json')
    assert '--execute' not in c and '--wrist-mode' in c
    assert c[c.index('--placement')+1]=='horizontal'


def test_changed_capture_and_running_workflow_block_reconstruction(tmp_path):
    s,w=prepared(tmp_path)
    with pytest.raises(ValueError,match='Capture changed'):s.reconstruct(dict(capture_id='old',points=[]))
    w.active=True
    with pytest.raises(ValueError,match='Finish or stop'):s.capture({})
    with pytest.raises(ValueError,match='Finish or stop'):s.preview({})


def test_reselection_invalidates_previous_preview(tmp_path):
    s,w=prepared(tmp_path)
    (s.directory/'preview_manifest.json').write_text('{}')
    (s.directory/'preview.json').write_text('{}')
    s.reconstruct(dict(capture_id=s.directory.name,points=[[400,240],[240,240]]))
    assert not (s.directory/'preview.json').exists()
    assert s.snapshot()['preview'] is None


def test_missing_capture_cannot_preview(tmp_path):
    s=LyingWeb(tmp_path,Workflow())
    with pytest.raises(ValueError,match='Capture'):s.preview({})


def test_failed_image_is_explicitly_diagnostic_and_not_selectable(tmp_path):
    w=Workflow();s=LyingWeb(tmp_path,w);s.capture({})
    failure=s.directory/'failure';failure.mkdir()
    (failure/'diagnostics.json').write_text(json.dumps(dict(rejection_counts={'marker 0 not decoded':20},last_decoded_ids=[])))
    (failure/'image.png').write_bytes(b'failure image')
    state=s.snapshot()
    assert state['capture_state']=='failed' and state['has_image']
    assert not state['capture_ready'] and state['capture_error']=='marker 0 not decoded'
    assert not state['grasp_authorized']


def test_monitored_change_revokes_study_and_keeps_historical_evidence(tmp_path):
    s,w=prepared(tmp_path)
    session=s.directory/'session.json';d=json.loads(session.read_text());d['posture_generation']=2;session.write_text(json.dumps(d))
    s.reconstruct(dict(capture_id=s.directory.name,points=[[400,240],[240,240]]))
    s.sync_posture({'generation':3,'posture':'upright','joints_rad':[0]*6})
    state=s.snapshot()
    assert state['capture_state']=='invalidated' and not state['capture_ready']
    assert state['geometry'] is None and state['preview'] is None
    assert (s.directory/'geometry.json').exists()
    with pytest.raises(ValueError,match='invalidated'):
        s.preview(dict(capture_id=s.directory.name))


def test_bottle_points_saved_before_marker_and_later_view_reconstructs(tmp_path):
    s,w=prepared(tmp_path)
    path=s.directory/'capture.json';capture=json.loads(path.read_text())
    marker=dict(capture['evidence'])
    capture['evidence']['marker_base_m']=None
    capture['evidence']['marker_reprojection_rms_px']=None
    path.write_text(json.dumps(capture))
    state=s.reconstruct(dict(capture_id=s.directory.name,points=[[400,240],[240,240]]))
    assert state['capture_ready'] and not state['marker_ready'] and state['geometry'] is None
    assert state['selected_points']==[[400.,240.],[240.,240.]]
    assert '--bottle-first' in w.commands[0]
    s.marker({'capture_id':s.directory.name})
    assert '--bottle-first' not in w.commands[-1] and '--execute' not in w.commands[-1]
    target=s.directory/json.loads((s.directory/'marker_manifest.json').read_text())['directory']
    target.mkdir();marker['image_stamp_ns']+=1_000_000_000
    (target/'capture.json').write_text(json.dumps({'evidence':marker}))
    state=s.snapshot()
    assert state['geometry']['length_mm']==pytest.approx(128.)
    assert state['marker_ready'] and not state['grasp_authorized']
    geometry=json.loads((s.directory/'geometry.json').read_text())
    assert geometry['evidence']['marker_position_source']=='separate_view'
    assert geometry['evidence']['T_base_camera']==capture['evidence']['T_base_camera']


def test_moving_camera_to_marker_does_not_invalidate_bottle_observation(tmp_path):
    s,w=prepared(tmp_path)
    s.sync_posture({'generation':99,'posture':'upright','joints_rad':[1]*6})
    assert s.snapshot()['capture_ready']


def test_marker_search_preserves_bottle_selection_and_uses_fixed_output(tmp_path):
    s,w=prepared(tmp_path)
    requests=[]
    w.start_marker_search=lambda output,execute=False:requests.append((output,execute))
    selection={'points':[[400,240],[240,240]]}
    (s.directory/'selection.json').write_text(json.dumps(selection))
    s.search_marker({'capture_id':s.directory.name,'authorize_motion':True,'output':'/etc/passwd'})
    output,execute=requests[-1]
    assert execute is True and output.parent.parent==s.directory
    assert output.name=='memory.json'
    assert json.loads((s.directory/'selection.json').read_text())==selection
    assert (s.directory/'capture.json').exists()


def test_marker_search_does_not_infer_motion_authorization(tmp_path):
    s,w=prepared(tmp_path);requests=[]
    w.start_marker_search=lambda output,execute=False:requests.append(execute)
    s.search_marker({'capture_id':s.directory.name})
    assert requests==[False]
    with pytest.raises(ValueError):s.search_marker({'capture_id':s.directory.name,'authorize_motion':'yes'})
