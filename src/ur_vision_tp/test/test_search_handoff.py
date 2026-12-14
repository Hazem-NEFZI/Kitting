"""A failed/cancelled/preview search must never enter the physical task."""
import pytest
from ur_vision_tp import kitting_search, kitting

@pytest.mark.parametrize('result,execute,expected',[(2,True,False),(0,False,False),(0,True,True)])
def test_handoff_is_explicit_and_only_after_success(monkeypatch,result,execute,expected):
    calls=[]
    monkeypatch.setattr(kitting_search,'search_main',lambda args:result)
    monkeypatch.setattr(kitting,'main',lambda args:calls.append(args) or 0)
    args=['run','--pick-place','--recipe','/tmp/taught.json','--output','/tmp/memory.json']
    if execute:args.append('--execute')
    assert kitting_search.main(args)==result
    assert bool(calls)==expected
    if calls:
        assert calls[0]==['--recipe','/tmp/taught.json','run','--horizontal-plane','--visual-align','--execute','--search-memory','/tmp/memory.json']


def test_plain_search_never_actuates_gripper(monkeypatch):
    monkeypatch.setattr(kitting_search,'search_main',lambda args:0)
    monkeypatch.setattr(kitting,'main',lambda args:pytest.fail('Unexpected task'))
    assert kitting_search.main(['run','--execute'])==0


def test_pick_place_flag_reaches_search_for_bottle_view_return(monkeypatch):
    seen=[]
    monkeypatch.setattr(kitting_search,'search_main',lambda args:seen.extend(args) or 2)
    assert kitting_search.main(['run','--pick-place','--execute'])==2
    assert '--pick-place' in seen


@pytest.mark.parametrize('kitting_result,expected_searches',[(0,2),(2,1)])
def test_return_to_search_only_after_successful_kitting(monkeypatch,kitting_result,expected_searches):
    searches=[]
    monkeypatch.setattr(kitting_search,'search_main',lambda args:searches.append(args) or 0)
    monkeypatch.setattr(kitting,'main',lambda args:kitting_result)
    assert kitting_search.main(['run','--execute','--pick-place'])==kitting_result
    assert len(searches)==expected_searches
    if kitting_result==0:
        assert '--return-only' in searches[-1]
        assert '--pick-place' not in searches[-1]


def test_marker_only_cannot_enter_upright_pick_place(monkeypatch):
    monkeypatch.setattr(kitting_search,'search_main',lambda args:pytest.fail('Search must not start'))
    monkeypatch.setattr(kitting,'main',lambda args:pytest.fail('Unexpected grasp'))
    with pytest.raises(SystemExit):
        kitting_search.main(['run','--execute','--marker-only','--pick-place'])


def test_automatic_lying_handoff_never_calls_upright_gripper(monkeypatch,tmp_path):
    import json
    from ur_vision_tp import lying_auto
    memory=tmp_path/'memory.json';memory.write_text(json.dumps({'bottle_posture':'lying'}))
    monkeypatch.setattr(kitting_search,'search_main',lambda args:0)
    monkeypatch.setattr(kitting,'main',lambda args:pytest.fail('Lying bottle entered upright execution'))
    calls=[]
    monkeypatch.setattr(lying_auto,'prepare',lambda path,execute:calls.append((path,execute)) or 2)
    assert kitting_search.main(['run','--execute','--auto-posture','--pick-place','--output',str(memory)])==2
    assert calls==[(memory,True)]


def test_automatic_upright_uses_existing_taught_recipe(monkeypatch,tmp_path):
    import json
    memory=tmp_path/'memory.json';memory.write_text(json.dumps({'bottle_posture':'upright'}))
    monkeypatch.setattr(kitting_search,'search_main',lambda args:0)
    calls=[]
    monkeypatch.setattr(kitting,'main',lambda args:calls.append(args) or 0)
    assert kitting_search.main(['run','--execute','--auto-posture','--pick-place','--output',str(memory)])==0
    assert len(calls)==1 and '--search-memory' in calls[0]


def test_automatic_unknown_posture_never_defaults_to_upright(monkeypatch,tmp_path):
    import json
    memory=tmp_path/'memory.json';memory.write_text(json.dumps({'bottle_posture':'unknown'}))
    monkeypatch.setattr(kitting_search,'search_main',lambda args:0)
    monkeypatch.setattr(kitting,'main',lambda args:pytest.fail('Unknown posture entered upright execution'))
    assert kitting_search.main(['run','--execute','--auto-posture','--pick-place','--output',str(memory)])==2
