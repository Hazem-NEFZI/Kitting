import copy
import hashlib
import numpy as np
import pytest
from ur_vision_tp.search_memory import SceneMemory, reference_from_memory


def candidate(tmp_path):
    path=tmp_path/'candidate.json';path.write_text('calibration fixture')
    return path,dict(model_sha256='model',camera_calibration={'fixture':True})


def fill(memory,role,point,start=100.,stamp=1):
    for i in range(20):memory.add(role,point,stamp+i,start+i*.03,{'synthetic':True})


def report(tmp_path):
    path,c=candidate(tmp_path);memory=SceneMemory()
    # Marker and bottle observations are made at different times and viewpoints.
    fill(memory,'marker',[.1,.2,.006],start=100,stamp=1)
    fill(memory,'bottle',[.2,.3,.128],start=110,stamp=101)
    return path,c,memory.report(hashlib.sha256(path.read_bytes()).hexdigest(),c['model_sha256'],c['camera_calibration'],now=111)


def test_separate_views_generate_reference_without_co_visibility(tmp_path):
    path,c,r=report(tmp_path)
    reference=reference_from_memory(r,path,c,now=112)
    assert reference['marker_base_m']==pytest.approx([.1,.2,.006])
    assert reference['cap_base_m']==pytest.approx([.2,.3,.128])
    assert r['robot_motion'] is False


@pytest.mark.parametrize('now',[99,141,221,float('nan')])
def test_expired_or_future_dated_memory_cannot_authorize_preview(tmp_path,now):
    path,c,r=report(tmp_path)
    with pytest.raises(ValueError,match='expired|future'):
        reference_from_memory(r,path,c,now=now)


def test_calibration_change_and_missing_observation_rejected(tmp_path):
    path,c,r=report(tmp_path)
    with pytest.raises(ValueError,match='fingerprint'):
        reference_from_memory(r,path,dict(c,model_sha256='different'),now=112)
    del r['entries']['bottle']
    with pytest.raises(ValueError,match='missing bottle'):
        reference_from_memory(r,path,c,now=112)


def test_duplicate_images_and_spread_never_become_confirmed_entries():
    memory=SceneMemory()
    for i in range(30):memory.add('marker',[0,0,.006],1,100,{} )
    assert not memory.entries
    for i in range(2,30):memory.add('bottle',[i*.01,0,.128],i,100+i*.03,{})
    assert 'bottle' not in memory.entries


def test_marker_motion_revokes_bottle_memory_and_requires_fresh_confirmation():
    memory=SceneMemory();fill(memory,'marker',[0,0,.006]);fill(memory,'bottle',[.2,.3,.128],stamp=101)
    assert len(memory.entries)==2
    memory.add('marker',[.02,0,.006],200,102,{})
    assert not memory.entries
    fill(memory,'marker',[.02,0,.006],start=103,stamp=201)
    assert 'marker' in memory.entries and 'bottle' not in memory.entries


def test_corrupt_summary_or_duplicate_evidence_rejected(tmp_path):
    path,c,r=report(tmp_path);wrong=copy.deepcopy(r)
    wrong['entries']['bottle']['position_base_m'][0]+=.01
    with pytest.raises(ValueError,match='differs'):
        reference_from_memory(wrong,path,c,now=112)
    wrong=copy.deepcopy(r)
    wrong['entries']['bottle']['samples'][1]['image_stamp_ns']=wrong['entries']['bottle']['samples'][0]['image_stamp_ns']
    with pytest.raises(ValueError,match='distinct'):
        reference_from_memory(wrong,path,c,now=112)


def test_bottle_jump_invalidates_previous_complete_pair():
    memory=SceneMemory();fill(memory,'marker',[0,0,.006]);fill(memory,'bottle',[.1,.2,.128],stamp=101)
    memory.add('bottle',[.12,.2,.128],121,102,{})
    assert not memory.entries and memory.generation==1
    assert 'bottle moved' in memory.invalidations[-1]['reason']


def test_expected_missing_requires_distinct_frames_and_offscreen_does_not_erase():
    memory=SceneMemory();fill(memory,'marker',[0,0,.006])
    for i in range(21,30):memory.missing('marker',i,101,expected_visible=False)
    assert 'marker' in memory.entries
    for i in range(30,34):memory.missing('marker',i,102,expected_visible=True)
    for _ in range(10):memory.missing('marker',33,102,expected_visible=True)
    assert 'marker' in memory.entries
    memory.missing('marker',34,102,expected_visible=True)
    assert not memory.entries


def test_duplicate_or_older_frame_cannot_invalidate_current_memory():
    memory=SceneMemory();fill(memory,'marker',[0,0,.006])
    memory.add('marker',[1,1,.006],19,101,{})
    assert 'marker' in memory.entries and memory.generation==0


def test_stopped_watch_report_cannot_be_used_as_scene_reference(tmp_path):
    path,c,r=report(tmp_path);r['search_policy']={'state':'STOP'}
    with pytest.raises(ValueError,match='policy stopped'):
        reference_from_memory(r,path,c,now=112)


def test_decoded_marker_fit_failure_does_not_erase_or_refresh_reference():
    memory=SceneMemory()
    for i in range(20):
        memory.add('marker',[0,0,0],i+1,100+i*.03,{})
    original=memory.entries['marker']['observed_at_unix_s']
    for i in range(30):
        memory.missing('marker',30+i,102+i*.03,expected_visible=True,appearance_present=True)
    assert memory.entries['marker']['observed_at_unix_s']==original
    memory.expire(222)
    assert not memory.entries


def test_marker_only_memory_does_not_require_or_supply_bottle(tmp_path):
    path,c,r=report(tmp_path)
    r['kind']='destination_marker_memory_v1'
    del r['entries']['bottle']
    result=reference_from_memory(r,path,c,now=112,marker_only=True)
    assert result['marker_base_m']==pytest.approx([.1,.2,.006])
    assert 'cap_base_m' not in result
    with pytest.raises(ValueError):reference_from_memory(r,path,c,now=112)


def test_marker_only_still_rejects_inconsistent_and_expired_observations(tmp_path):
    path,c,r=report(tmp_path);r['kind']='destination_marker_memory_v1'
    with pytest.raises(ValueError,match='expired'):
        reference_from_memory(r,path,c,now=222,marker_only=True)
    r['entries']['marker']['samples'][1]['image_stamp_ns']=1
    with pytest.raises(ValueError,match='distinct'):
        reference_from_memory(r,path,c,now=112,marker_only=True)


def test_posture_change_revokes_both_roles_before_collecting_new_bottle():
    memory=SceneMemory();fill(memory,'marker',[0,0,.006])
    for i in range(20):memory.add('bottle',[.1,.2,.02],100+i,101+i*.03,{'posture':'lying'})
    memory.add('bottle',[.1,.2,.02],200,102,{'posture':'upright'})
    assert not memory.entries
    assert len(memory.rows['bottle'])==1
    assert memory.invalidations[-1]['reason']=='Bottle posture changed'


def test_historical_memory_survives_review_delay_but_is_not_live(tmp_path):
    path,c,r=report(tmp_path)
    with pytest.raises(ValueError,match='expired'):
        reference_from_memory(r,path,c,now=10000)
    saved=reference_from_memory(r,path,c,now=10000,historical=True)
    assert saved['historical_only'] and saved['requires_live_revalidation']
    assert saved['marker_base_m']==r['entries']['marker']['position_base_m']
    with pytest.raises(ValueError,match='future-dated'):
        reference_from_memory(r,path,c,now=0,historical=True)
    with pytest.raises(ValueError,match='fingerprint'):
        reference_from_memory(r,path,dict(c,model_sha256='changed'),now=10000,historical=True)
