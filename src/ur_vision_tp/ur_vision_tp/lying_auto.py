"""Automatic lying scene validation and offline grasp preparation.

Deliberately does not reuse upright gripper I/O for an unvalidated lying grasp.
"""
from .active_calibration import active_candidate

import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from .search_memory import reference_from_memory

ROOT=Path.home()/'ros2_tp_ws'
CANDIDATE=active_candidate(ROOT)


def validated_scene(report,candidate_path=CANDIDATE,now=None):
    candidate=json.loads(candidate_path.read_text())
    reference=reference_from_memory(report,candidate_path,candidate,now=now)
    if report.get('bottle_posture')!='lying':raise ValueError('Automatic scene is not a confirmed lying bottle')
    rows=report['entries']['bottle']['samples']
    scenes=[]
    for row in rows:
        evidence=row['evidence']
        if evidence.get('posture')!='lying' or 'lying_scene' not in evidence:
            raise ValueError('Mixed or missing lying-bottle evidence')
        scene=evidence['lying_scene']
        if scene.get('detection')!='automatic_known_bottle_silhouette':raise ValueError('Need automatic cap-end evidence')
        if scene['evidence']['candidate_sha256']!=report['candidate_sha256']:
            raise ValueError('Lying geometry calibration changed')
        scenes.append(scene)
    axes=np.array([s['bottom_to_cap_axis_base'] for s in scenes],float)
    bottoms=np.array([s['bottom_face_centre_base_m'] for s in scenes],float)
    lengths=np.array([s['reconstructed_length_mm'] for s in scenes],float)
    if axes.shape!=(20,3) or bottoms.shape!=(20,3) or not np.isfinite(axes).all() or not np.isfinite(bottoms).all() or not np.isfinite(lengths).all():
        raise ValueError('Invalid lying-axis evidence')
    if not np.allclose(np.linalg.norm(axes,axis=1),1,atol=1e-6):raise ValueError('Invalid lying unit axes')
    if np.min(axes@axes[-1])<np.cos(np.radians(3)) or np.ptp(bottoms,axis=0).max()>.006 or np.ptp(lengths)>6:
        raise ValueError('Lying bottle axis/endpoints changed; observe again')
    scene=json.loads(json.dumps(scenes[-1]))
    scene['evidence']['marker_base_m']=reference['marker_base_m']
    scene['evidence']['marker_reprojection_rms_px']=report['entries']['marker']['samples'][-1]['evidence']['reprojection_rms_px']
    scene['automatic_stability']=dict(distinct_frames=20,max_bottom_spread_mm=float(np.ptp(bottoms,axis=0).max()*1000))
    scene['grasp_authorized']=False
    return scene


def prepare(memory_path,execute=False):
    """Create the automatically selected scene/route; never dispatch a guessed grasp."""
    try:
        memory_path=Path(memory_path)
        scene=validated_scene(json.loads(memory_path.read_text()))
        path=memory_path.with_name('automatic_lying_scene.json')
        path.write_text(json.dumps(scene,indent=2,allow_nan=False))
        print('LYING BOTTLE CONFIRMED: automatic cap/bottom localization; separate destination remembered. Preparing horizontal route.',flush=True)
        from .lying_plan import main
        code=main(['--scene',str(path),'--cap-length-mm','25','--placement','horizontal',
                   '--placement-support-height-mm','46','--wrist-mode','adaptive','--fast-preview',
                   '--output',str(memory_path.with_name('automatic_lying_preview.json'))])
        if code:return code
        preview=json.loads(memory_path.with_name('automatic_lying_preview.json').read_text())
        if not any(a.get('intermediate_path',{}).get('all_samples_feasible') for a in preview['alternatives']):
            raise ValueError('No accepted intermediate lying route; no motion authorized')
        recipe_path=ROOT/'tp_data/vision/lying_bottle/recipe_candidate.json'
        if recipe_path.exists():
            from .lying_recipe import marker_frame,adapt
            report=json.loads(memory_path.read_text())
            recipe=json.loads(recipe_path.read_text())
            candidate_path=active_candidate(ROOT);candidate=json.loads(candidate_path.read_text())
            marker,fit=marker_frame(report,candidate,recipe['table_z_base_m'])
            config_hash=hashlib.sha256((ROOT/'src/ur_vision_tp/config/lying_bottle_task.json').read_bytes()+
                                       (ROOT/'src/ur_vision_tp/config/grasp_tcp.json').read_bytes()).hexdigest()
            trial=adapt(recipe,scene,marker,hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
                        config_hash,candidate['model_sha256'])
            from .grasp_clearance import correct_trial
            trial=correct_trial(trial,recipe,
                json.loads((ROOT/'src/ur_vision_tp/config/lying_bottle_task.json').read_text()),
                json.loads((ROOT/'tp_data/vision/search/generated_scene.json').read_text()),
                json.loads((ROOT/'src/ur_vision_tp/config/grasp_tcp.json').read_text()))
            trial['marker_fit']=fit
            from ur_cartesian_tp.storage import write
            write(memory_path.with_name('adapted_lying_trial.json'),trial)
            print('Object-relative teaching targets prepared with %.1f mm capward clearance correction. Original taught poses retained. Live geometry review and per-transition validation are still required.' %
                  (trial['clearance_correction']['shift_m']*1000),flush=True)
        if execute:
            print('LYING VALIDATION REQUIRED: Automatic route prepared. Use NEXUS Preview lying hover, then Authorize hover only for supervised jaw-alignment inspection. Cap-grasp teaching and finger clearance remain unvalidated. No gripper commands sent.',flush=True)
            return 3
        return 0
    except (ValueError,KeyError,OSError) as error:
        print('AUTOMATIC LYING STOPPED: '+str(error),file=sys.stderr,flush=True)
        return 2
