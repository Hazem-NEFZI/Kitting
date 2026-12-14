"""Dashboard authorization and process supervision, without robot commands."""
import io
import json
import threading
import time
from types import SimpleNamespace
import pytest
from ur_vision_tp.dashboard import Workflow,Sensors,make_handler


def fake_sensors(ready=True):
    return SimpleNamespace(snapshot=lambda:dict(ready=ready),lock=threading.Lock(),jpeg=None,camera_at=0.)


def request(handler,path,body=None,origin='http://127.0.0.1:8080',token=None,host='127.0.0.1:8080'):
    instance=object.__new__(handler);responses=[]
    payload=json.dumps(body or {}).encode();instance.path=path
    instance.headers={'Host':host,'Origin':origin,'Content-Length':str(len(payload)),'X-Dashboard-Token':token or ''}
    instance.rfile=io.BytesIO(payload)
    instance.reply=lambda code,data,*args:responses.append((code,data))
    if body is None:instance.do_GET()
    else:instance.do_POST()
    return responses[-1]


def session(ready=True):
    workflow=Workflow();actions=[]
    workflow.start=lambda execute:actions.append(('start',execute))
    workflow.stop=lambda:actions.append(('stop',None))
    handler=make_handler(workflow,fake_sensors(ready),8080)
    code,data=request(handler,'/api/state');assert code==200
    return handler,data['token'],actions


def test_remote_origin_cannot_command_robot():
    handler,token,actions=session()
    code,_=request(handler,'/api/start',{'authorize_motion':True},origin='https://evil.example',token=token)
    assert code==403 and not actions


def test_rebinding_host_and_bad_token_rejected():
    handler,token,actions=session()
    assert request(handler,'/api/start',{'authorize_motion':True},host='evil.example:8080',token=token)[0]==403
    assert request(handler,'/api/start',{'authorize_motion':True},token='incorrect')[0]==403
    assert not actions


def test_start_needs_explicit_authorization_and_fresh_sensors():
    handler,token,actions=session()
    assert request(handler,'/api/start',{},token=token)[0]==409
    assert not actions
    handler,token,actions=session(False)
    assert request(handler,'/api/start',{'authorize_motion':True},token=token)[0]==409
    assert not actions


def test_fixed_actions_preview_start_and_stop():
    handler,token,actions=session()
    assert request(handler,'/api/preview',{},token=token)[0]==200
    assert request(handler,'/api/start',{'authorize_motion':True},token=token)[0]==200
    assert request(handler,'/api/stop',{},token=token)[0]==200
    assert actions==[('start',False),('start',True),('stop',None)]
    assert request(handler,'/api/shell',{'cmd':'anything'},token=token)[0]==404


def test_static_assets_and_no_path_traversal():
    handler,_,_=session()
    assert request(handler,'/')[0]==200
    assert request(handler,'/../../etc/passwd')[0]==404
    assert request(handler,'/api/camera.jpg')[0]==503


def test_prompt_answers_only_for_authorized_session(monkeypatch):
    workflow=Workflow();writes=[]
    monkeypatch.setattr('os.write',lambda fd,value:writes.append(value))
    workflow._consume('Type SEARCH:',1);assert not writes
    workflow.authorized=True;workflow.tail=''
    workflow._consume('Type SEA',1);workflow._consume('RCH:',1)
    workflow._consume('Type SEARCH: Type MOVE:',1)
    workflow._consume('Type MOVE: Type DELETE:',1)
    assert writes==[b'SEARCH\n',b'MOVE\n']


def test_overlapping_run_is_rejected_before_launch():
    workflow=Workflow();workflow.process=SimpleNamespace(poll=lambda:None)
    with pytest.raises(ValueError,match='already running'):workflow.start(True)


def test_stop_revokes_prompt_authorization_and_signals_group(monkeypatch):
    workflow=Workflow();workflow.authorized=True;workflow.process=SimpleNamespace(pid=123,poll=lambda:None)
    calls=[];monkeypatch.setattr('os.killpg',lambda *args:calls.append(args))
    workflow.stop()
    assert not workflow.authorized and workflow.phase=='Cancellation requested'
    assert calls[0][0]==123


def test_stale_heartbeat_disables_start_even_with_latched_states():
    sensors=object.__new__(Sensors);sensors.lock=threading.Lock()
    sensors.camera_at=sensors.joints_at=time.monotonic();sensors.io_at=0.
    sensors.signals={k:(v,0.) for k,v in dict(program=True,robot_mode=7,safety_mode=1).items()}
    sensors.joints={};sensors.points=[];sensors.error=None;sensors.owner=SimpleNamespace(failure=None)
    assert not sensors.snapshot()['ready']
    sensors.io_at=time.monotonic();assert sensors.snapshot()['ready']
    sensors.camera_at=0.;assert not sensors.snapshot()['ready']


def test_real_pty_drives_only_fixed_workflow_prompts(monkeypatch,tmp_path):
    import subprocess
    import sys
    from ur_vision_tp import dashboard
    original=subprocess.Popen;commands=[]
    code="import sys; assert sys.stdin.isatty(); print('Type SEARCH:',flush=True); assert input()=='SEARCH'; print('Type MOVE:',flush=True); assert input()=='MOVE'; print('SYNTHETIC FINISHED',flush=True)"
    def launch(command,**kwargs):
        commands.append(command)
        return original([sys.executable,'-u','-c',code],**kwargs)
    monkeypatch.setattr(dashboard,'ROOT',tmp_path)
    monkeypatch.setattr(dashboard.subprocess,'Popen',launch)
    workflow=Workflow();workflow.start(True)
    deadline=time.monotonic()+5
    while not workflow.reader_done and time.monotonic()<deadline:time.sleep(.02)
    if not workflow.reader_done:workflow.stop()
    assert workflow.reader_done
    assert workflow.code==0
    assert workflow.sent=={'SEARCH','MOVE'}
    assert commands==[['ros2','run','ur_vision_tp','kitting-search','run','--search-mode','base','--pick-place','--dwell-seconds','.8','--execute']]
    assert 'SYNTHETIC FINISHED' in workflow.snapshot()['log']


def test_http_body_cannot_override_workflow_command():
    handler,token,actions=session()
    assert request(handler,'/api/start',{'authorize_motion':True,'command':'rm -rf /'},token=token)[0]==200
    assert actions==[('start',True)]


def test_report_recovers_latest_saved_error_after_restart(monkeypatch,tmp_path):
    from ur_vision_tp import dashboard
    directory=tmp_path/'tp_data/dashboard';directory.mkdir(parents=True)
    (directory/'20261130T113445_test.log').write_text('Visual alignment: 1.33 mm\nKITTING STOPPED: UR I/O heartbeat is stale\n')
    monkeypatch.setattr(dashboard,'ROOT',tmp_path)
    workflow=Workflow();report=workflow.report()
    assert report['error']=='STOPPED: UR I/O heartbeat is stale'
    assert 'Visual alignment' in report['log']
    assert not report['active']


def test_report_endpoint_does_not_expose_session_token():
    handler,token,_=session()
    code,report=request(handler,'/api/report')
    assert code==200
    assert token not in json.dumps(report)
    assert 'workflow' in report and 'sensors' in report
    assert 'motion_timings' in report


def test_motion_timings_handles_partial_and_oversized_files(monkeypatch,tmp_path):
    from ur_vision_tp import dashboard
    monkeypatch.setattr(dashboard,'ROOT',tmp_path)
    directory=tmp_path/'tp_data/lying_teach_moveit';directory.mkdir(parents=True)
    (directory/'plan_timing.json').write_text(json.dumps({'operation':'plan','seconds':.25}))
    (directory/'execute_timing.json').write_text('{partial')
    report=dashboard.motion_timings()
    assert report['lying_teach_moveit/plan']['report']['seconds']==.25
    assert 'lying_teach_moveit/execute' not in report
    (directory/'plan_timing.json').write_text(' '*256001)
    assert dashboard.motion_timings()=={}


def test_speed_profiles_are_allowlisted():
    handler,token,actions=session()
    assert request(handler,'/api/start',{'authorize_motion':True,'profile':'unlimited'},token=token)[0]==409
    assert not actions


def test_ui_controls_have_unique_matching_elements():
    from html.parser import HTMLParser
    from pathlib import Path
    import re
    from ur_vision_tp import dashboard
    class Elements(HTMLParser):
        def __init__(self):super().__init__();self.ids=[]
        def handle_starttag(self,tag,attrs):
            self.ids.extend(value for key,value in attrs if key=='id')
    root=Path(dashboard.__file__).with_name('web');parser=Elements();parser.feed((root/'index.html').read_text())
    assert len(parser.ids)==len(set(parser.ids))
    required=set(re.findall(r"\$\('([^']+)'\)",(root/'app.js').read_text()))
    assert required<=set(parser.ids)


def test_efficient_profile_is_forwarded_as_bounded_setting():
    workflow=Workflow();calls=[]
    workflow.start=lambda execute,profile='balanced':calls.append((execute,profile))
    handler=make_handler(workflow,fake_sensors(),8080)
    token=request(handler,'/api/state')[1]['token']
    assert request(handler,'/api/start',{'authorize_motion':True,'profile':'efficient'},token=token)[0]==200
    assert calls==[(True,'efficient')]


def test_authorized_run_answers_final_return_prompt(monkeypatch):
    workflow=Workflow();workflow.tail='';workflow.authorized=True;writes=[]
    monkeypatch.setattr('os.write',lambda fd,data:writes.append(data))
    workflow._consume('Type RETURN:',1)
    workflow._consume('Type RETURN:',1)
    assert writes==[b'RETURN\n']
    workflow._consume('Recovering to the search centre',1)
    assert workflow.phase=='Returning to search pose'


def test_lying_capture_uses_session_auth_and_fixed_readonly_job(monkeypatch,tmp_path):
    from ur_vision_tp import dashboard
    monkeypatch.setattr(dashboard,'ROOT',tmp_path)
    w=Workflow();jobs=[];w.start_readonly=lambda command:jobs.append(command)
    h=make_handler(w,fake_sensors(True),8080);_,s=request(h,'/api/state');token=s['token']
    assert request(h,'/api/lying/capture',{'diagnostic':True},origin='https://evil.example',token=token)[0]==403
    assert not jobs
    assert request(h,'/api/lying/capture',{'diagnostic':True,'execute':True,'command':'anything'},token=token)[0]==200
    assert len(jobs)==1 and jobs[0][:4]==['ros2','run','ur_vision_tp','lying-bottle']
    assert '--execute' not in jobs[0]
    assert request(h,'/lying.js')[0]==200


def test_lying_capture_requires_ready_feedback_and_no_active_mission(monkeypatch,tmp_path):
    from ur_vision_tp import dashboard
    monkeypatch.setattr(dashboard,'ROOT',tmp_path)
    w=Workflow();jobs=[];w.start_readonly=lambda command:jobs.append(command)
    h=make_handler(w,fake_sensors(False),8080);_,s=request(h,'/api/state')
    assert request(h,'/api/lying/capture',{},token=s['token'])[0]==409
    h=make_handler(w,fake_sensors(True),8080);_,s=request(h,'/api/state')
    w.reader_done=False
    assert request(h,'/api/lying/capture',{},token=s['token'])[0]==409
    assert not jobs


def test_readonly_launcher_cannot_accept_execution_or_unrelated_commands():
    w=Workflow()
    with pytest.raises(ValueError):w.start_readonly(['sh','-c','anything'])
    with pytest.raises(ValueError):w.start_readonly(['ros2','run','ur_vision_tp','lying-plan','--execute'])


def test_destination_search_launcher_never_adds_pick_place():
    from ur_vision_tp.dashboard import Workflow
    w=Workflow();jobs=[]
    w._launch=lambda command,execute,profile:jobs.append((command,execute,profile))
    w.start_marker_search('/tmp/fixed/memory.json')
    assert '--execute' not in jobs[-1][0] and jobs[-1][1] is False
    w.start_marker_search('/tmp/fixed/memory.json',execute=True)
    assert '--execute' in jobs[-1][0] and jobs[-1][1] is True
    assert all('--marker-only' in c and '--pick-place' not in c for c,_,_ in jobs)


def test_automatic_start_is_fixed_and_requires_existing_motion_authorization():
    w=Workflow();jobs=[];w._launch=lambda command,execute,profile:jobs.append((command,execute,profile))
    w.start_auto(False)
    assert '--auto-posture' in jobs[-1][0] and '--execute' not in jobs[-1][0]
    w.start_auto(True,'efficient')
    assert '--auto-posture' in jobs[-1][0] and '--execute' in jobs[-1][0]
    assert jobs[-1][1] is True
    actions=[];w.start_auto=lambda execute,profile:actions.append((execute,profile))
    handler=make_handler(w,fake_sensors(),8080)
    _,state=request(handler,'/api/state')
    assert request(handler,'/api/start',{'task_mode':'auto'},token=state['token'])[0]==409
    assert not actions
    assert request(handler,'/api/start',{'task_mode':'auto','authorize_motion':True},token=state['token'])[0]==200
    assert actions==[(True,'balanced')]


def test_hover_is_explicitly_authorized_and_never_combined_with_grasp():
    w=Workflow();jobs=[];w._launch=lambda command,execute,profile:jobs.append((command,execute,profile))
    w.start_lying_hover(False);w.start_lying_hover(True)
    assert jobs[0][0]==['ros2','run','ur_vision_tp','lying-hover']
    assert jobs[1][0]==['ros2','run','ur_vision_tp','lying-hover','--execute']
    calls=[];w.start_lying_hover=lambda execute:calls.append(execute)
    handler=make_handler(w,fake_sensors(),8080);_,state=request(handler,'/api/state')
    assert request(handler,'/api/lying/hover',{},token=state['token'])[0]==409
    assert not calls
    assert request(handler,'/api/lying/hover',{'authorize_motion':True},token=state['token'])[0]==200
    assert calls==[True]


def test_scene_review_requires_both_explicit_operator_statements():
    w=Workflow();jobs=[];w.approve_scene=lambda:jobs.append(True)
    handler=make_handler(w,fake_sensors(),8080);_,state=request(handler,'/api/state')
    for data in ({},{'reviewed_scene':True},{'workspace_clear':True},{'reviewed_scene':'yes','workspace_clear':True}):
        assert request(handler,'/api/scene/review',data,token=state['token'])[0]==409
    assert not jobs
    assert request(handler,'/api/scene/review',{'reviewed_scene':True,'workspace_clear':True},token=state['token'])[0]==200
    assert jobs==[True]


def test_search_profiles_shorten_empty_views_without_increasing_motion_caps():
    w=Workflow();jobs=[];w._launch=lambda command,execute,profile:jobs.append(command)
    for profile,dwell in [('careful',1.2),('balanced',.8),('efficient',.6)]:
        w.start_auto(False,profile)
        command=jobs[-1]
        assert float(command[command.index('--dwell-seconds')+1])==dwell
        if '--speed-scale' in command:assert float(command[command.index('--speed-scale')+1])<=.05


def test_scene_review_status_never_claims_live_collision_verification(monkeypatch,tmp_path):
    from ur_vision_tp import dashboard
    monkeypatch.setattr(dashboard,'ROOT',tmp_path)
    assert dashboard.scene_review_status()['saved'] is False
    p=tmp_path/'tp_data/vision/search/scene_contract.json';p.parent.mkdir(parents=True)
    p.write_text(json.dumps({'environment_verified':True,'workspace_cleared':True}))
    status=dashboard.scene_review_status()
    assert status['saved'] is True and status['live_geometry_checked_on_start'] is True
    p.write_text(json.dumps({'environment_verified':False,'workspace_cleared':True}))
    assert dashboard.scene_review_status()['saved'] is False


def test_teaching_endpoint_requires_local_auth_ready_robot_and_validated_action():
    workflow=Workflow();calls=[];workflow._launch=lambda *args:calls.append(args)
    handler=make_handler(workflow,fake_sensors(),8080)
    _,state=request(handler,'/api/state');token=state['token']
    body=dict(action='jog',axis='z',step=-1,execute=True,authorize_motion=True)
    assert request(handler,'/api/teaching',body,token='wrong')[0]==403
    assert request(handler,'/api/teaching',dict(body,authorize_motion=False),token=token)[0]==409
    assert request(handler,'/api/teaching',dict(body,step=-50),token=token)[0]==409
    assert not calls
    assert request(handler,'/api/teaching',body,token=token)[0]==200
    assert len(calls)==1
    assert request(handler,'/teaching.js')[0]==200
    unavailable=make_handler(workflow,fake_sensors(False),8080)
    _,state=request(unavailable,'/api/state')
    assert request(unavailable,'/api/teaching',body,token=state['token'])[0]==409
