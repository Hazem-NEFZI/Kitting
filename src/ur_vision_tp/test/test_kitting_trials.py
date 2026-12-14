import json
import pytest
from ur_vision_tp.kitting_trials import observation, write_json, export_summary, main


def trial(root,name,outcome,execute=True,seen=None):
    path=root/name;path.mkdir()
    write_json(path/'attempt.json',dict(item='bottle',method='visual-align',execute_requested=execute))
    if outcome is not None:
        write_json(path/'run.json',dict(outcome=outcome,events=[],sequence_elapsed_s=12.))
    if seen is not None:write_json(path/'observation.json',seen)
    return path


def test_completion_does_not_count_as_physical_success(tmp_path):
    trial(tmp_path,'unverified','completed_unverified_grasp')
    result=export_summary(tmp_path)['methods']['visual-align']
    assert result['controller_completed']==1
    assert result['human_reported_successes']==0
    assert result['physical_results_reported']==0


def test_failure_unknown_and_preview_denominators(tmp_path):
    trial(tmp_path,'good','completed_unverified_grasp',seen=observation('yes','yes',2.))
    trial(tmp_path,'drop','completed_unverified_grasp',seen=observation('no','no'))
    trial(tmp_path,'scan_failed','stopped')
    trial(tmp_path,'cancelled','cancelled')
    trial(tmp_path,'preview','preview_only',False)
    trial(tmp_path,'interrupted',None)
    result=export_summary(tmp_path)['methods']['visual-align']
    assert result['attempts']==4
    assert result['human_reported_successes']==1
    assert result['human_reported_success_fraction_of_attempts']==.25
    assert result['missing_run_reports']==1
    assert (tmp_path/'trials.csv').exists()


@pytest.mark.parametrize('distance',[-1.,float('nan'),float('inf')])
def test_invalid_placement_measurement_rejected(distance):
    with pytest.raises(ValueError):observation('yes','yes',distance)


def test_trial_wrapper_defaults_to_single_preview_and_preserves_execute_flag(tmp_path,monkeypatch):
    import ur_vision_tp.kitting as module
    commands=[]
    def fake(argv):
        commands.append(argv)
        path=argv[argv.index('--trial-report')+1]
        write_json(path,dict(outcome='preview_only',events=[]))
        return 0
    monkeypatch.setattr(module,'main',fake)
    assert main(['--session',str(tmp_path),'run'])==0
    assert len(commands)==1 and '--execute' not in commands[0]
    assert main(['--session',str(tmp_path),'run','--execute','--method','open-loop'])==0
    assert len(commands)==2 and '--execute' in commands[1]
    assert '--visual-align' not in commands[1]


def test_pre_motion_failure_is_saved_without_ros_initialization(tmp_path,monkeypatch):
    import ur_vision_tp.kitting as module
    import ur_velocity_tp.model as model
    monkeypatch.setattr(module,'ROOT',tmp_path)
    def fail(*args):raise RuntimeError('injected model failure')
    monkeypatch.setattr(model,'description',fail)
    candidate=tmp_path/'candidate.json';write_json(candidate,{})
    report=tmp_path/'trial.json'
    result=module.main(['--candidate',str(candidate),'run','--execute','--trial-report',str(report)])
    saved=json.loads(report.read_text())
    assert result==2 and saved['failure']=='injected model failure'
    assert saved['outcome']=='stopped' and saved['events']==[]
    assert saved['sequence_elapsed_s'] is None
    assert saved['physical_success_verified'] is False
