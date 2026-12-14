import copy
import hashlib
import json
import pytest
from ur_vision_tp.search_memory import SceneMemory
from ur_vision_tp.lying_auto import validated_scene


def fixture(tmp_path):
    candidate={'model_sha256':'model','camera_calibration':{'fixture':True}}
    path=tmp_path/'candidate.json';path.write_text(json.dumps(candidate))
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    memory=SceneMemory()
    for i in range(20):
        memory.add('marker',[0,0,.006],i+1,100+i*.03,{'reprojection_rms_px':.5})
        scene=dict(detection='automatic_known_bottle_silhouette',bottom_to_cap_axis_base=[0,-1,0],
            bottom_face_centre_base_m=[.1,.328,.02],reconstructed_length_mm=128,
            evidence={'candidate_sha256':sha})
        memory.add('bottle',[.1,.2,.02],i+100,101+i*.03,{'posture':'lying','lying_scene':scene})
    report=memory.report(sha,'model',candidate['camera_calibration'],now=102)
    report['bottle_posture']='lying'
    return path,report


def test_valid_separate_views_prepare_lying_geometry_without_grasp_authorization(tmp_path):
    path,report=fixture(tmp_path)
    scene=validated_scene(report,path,now=102)
    assert scene['evidence']['marker_base_m']==[0,0,.006]
    assert scene['automatic_stability']['distinct_frames']==20
    assert scene['grasp_authorized'] is False


@pytest.mark.parametrize('change',['posture','axis','bottom','length','fingerprint'])
def test_changed_bottle_or_calibration_cannot_prepare_grasp(tmp_path,change):
    path,report=fixture(tmp_path)
    sample=report['entries']['bottle']['samples'][0]['evidence']
    if change=='posture':sample['posture']='upright'
    elif change=='axis':sample['lying_scene']['bottom_to_cap_axis_base']=[0,1,0]
    elif change=='bottom':sample['lying_scene']['bottom_face_centre_base_m'][0]+=.02
    elif change=='length':sample['lying_scene']['reconstructed_length_mm']+=10
    elif change=='fingerprint':sample['lying_scene']['evidence']['candidate_sha256']='changed'
    with pytest.raises(ValueError):validated_scene(report,path,now=102)


def test_expired_automatic_lying_scene_rejected(tmp_path):
    path,report=fixture(tmp_path)
    with pytest.raises(ValueError,match='expired'):validated_scene(report,path,now=150)
