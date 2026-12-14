"""Resolve the selected hand-eye candidate without overwriting old evidence."""
import hashlib
import json
from pathlib import Path


def active_candidate(root=None):
    root = Path(root) if root is not None else Path.home()/'ros2_tp_ws'
    directory = root/'tp_data/vision/handeye'
    selection = directory/'active_candidate.json'
    if not selection.exists():
        return directory/'calibration_20261020T142658/candidate.json'
    record = json.loads(selection.read_text())
    if record.get('schema') != 1:
        raise ValueError('Invalid active hand-eye selection')
    relative = Path(record['candidate'])
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Active hand-eye path must stay inside the handeye directory')
    candidate = directory/relative
    if candidate.resolve().parent.parent != directory.resolve():
        raise ValueError('Invalid hand-eye candidate directory')
    if hashlib.sha256(candidate.read_bytes()).hexdigest() != record['candidate_sha256']:
        raise ValueError('Active hand-eye candidate changed; revalidate before use')
    return candidate
