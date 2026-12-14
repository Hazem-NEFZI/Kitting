"""Only source-path comments may be normalized across package overlays."""
import hashlib
import json
from pathlib import Path

import pytest

from ur_velocity_tp.model import description,stable_equivalent_xml


def test_source_path_comments_do_not_change_the_accepted_model_representation():
    old='<!-- source /opt/ros/humble/robot.xacro --><robot name="ur"><joint name="j" type="revolute"><origin xyz="0 0 .15"/></joint></robot>'
    new=old.replace('/opt/ros/humble/robot.xacro','/workspace/install/robot.xacro')
    assert stable_equivalent_xml(new,old)==old


@pytest.mark.parametrize('before,after',[
    ('xyz="0 0 .15"','xyz="0 0 .16"'),
    ('upper="3.14"','upper="6.28"'),
    ('radius=".04"','radius=".01"'),
    ('value="driver_a"','value="driver_b"')])
def test_changed_geometry_limits_collision_or_driver_metadata_are_not_hidden(before,after):
    original='<robot><origin xyz="0 0 .15"/><limit upper="3.14"/><cylinder radius=".04"/><param value="driver_a"/></robot>'
    changed=original.replace(before,after)
    assert stable_equivalent_xml(changed,original)==changed


def test_installed_equivalent_overlay_matches_saved_handeye_fingerprint():
    root=Path(__file__).resolve().parents[3]
    candidate=json.loads((root/'tp_data/vision/handeye/calibration_20261020T142658/candidate.json').read_text())
    text=description(str(root/'tp_data/ur3e_calibration.yaml'))
    assert hashlib.sha256(text.encode()).hexdigest()==candidate['model_sha256']
