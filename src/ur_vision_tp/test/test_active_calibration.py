import hashlib
import json

import pytest
from ur_vision_tp.active_calibration import active_candidate


def test_legacy_selection_is_preserved_when_no_active_file(tmp_path):
    assert active_candidate(tmp_path) == tmp_path/'tp_data/vision/handeye/calibration_20261020T142658/candidate.json'


def selection(root):
    directory=root/'tp_data/vision/handeye';candidate=directory/'new/candidate.json'
    candidate.parent.mkdir(parents=True);candidate.write_text('{"fixture":true}')
    record=dict(schema=1,candidate='new/candidate.json',candidate_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest())
    path=directory/'active_candidate.json';path.write_text(json.dumps(record))
    return candidate,path,record


def test_selected_calibration_and_content_change(tmp_path):
    candidate,_,_=selection(tmp_path)
    assert active_candidate(tmp_path)==candidate
    candidate.write_text('{"changed":true}')
    with pytest.raises(ValueError,match='changed'):active_candidate(tmp_path)


@pytest.mark.parametrize('name',['../outside.json','/tmp/outside.json','new/nested/candidate.json'])
def test_selection_rejects_paths_outside_expected_directory(tmp_path,name):
    _,path,record=selection(tmp_path);record['candidate']=name;path.write_text(json.dumps(record))
    with pytest.raises(ValueError):active_candidate(tmp_path)
