"""Browser-only selection for lying-bottle studies. No motion interfaces."""
from .active_calibration import active_candidate

import json
import math
from pathlib import Path
import secrets
import time


def number(data,key,default,lower,upper):
    value=data.get(key,default)
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not lower<=value<=upper:
        raise ValueError(f'{key} must be {lower}..{upper} mm')
    return float(value)


class LyingWeb:
    def __init__(self,root,workflow):
        self.root=Path(root)/'tp_data/vision/lying_bottle'
        self.workflow=workflow;self.directory=None
        prior=sorted(self.root.glob('web_*/session.json'))
        if not prior:prior=sorted(self.root.glob('web_*/capture.json'))
        if prior:self.directory=prior[-1].parent

    def idle(self):
        if not self.workflow.reader_done or self.workflow.snapshot()['active']:
            raise ValueError('Finish or stop the current workflow first')

    def capture(self,data,posture=None):
        with self.workflow.lock:
            self.idle()
            diameter=number(data,'diameter_mm',40,20,70)
            length=number(data,'length_mm',128,80,200)
            support=number(data,'marker_support_mm',6,0,20)
            diagnostic=data.get('diagnostic',False)
            if not isinstance(diagnostic,bool):raise ValueError('Diagnostic fit must be true or false')
            directory=self.root/('web_'+str(time.time_ns())+'_'+secrets.token_hex(3))
            command=['ros2','run','ur_vision_tp','lying-bottle','--body-diameter-mm',str(diameter),
                     '--length-mm',str(length),'--marker-support-mm',str(support),'--web-capture',str(directory),'--bottle-first']
            if diagnostic:command.append('--diagnostic-marker-fit')
            directory.mkdir(parents=True,exist_ok=False)
            (directory/'session.json').write_text(json.dumps(dict(diameter_mm=diameter,length_mm=length,
                marker_support_mm=support,diagnostic=diagnostic,bottle_first=True,
                posture_generation=posture.get('generation') if posture else None)))
            self.workflow.start_readonly(command)
            self.directory=directory

    def _capture(self):
        if self.directory is not None and (self.directory/'invalidated.json').exists():
            raise ValueError('Bottle/camera appearance changed; old study invalidated. Acquire a new observation.')
        if self.directory is None or not (self.directory/'capture.json').is_file():
            raise ValueError('Capture a fresh lying-bottle image first')
        return json.loads((self.directory/'capture.json').read_text())

    def sync_posture(self,posture):
        """Revoke the manual study on a monitored change; retain its evidence."""
        if self.directory is None or not posture:return
        with self.workflow.lock:
            session=self.directory/'session.json'
            if not session.exists():return
            settings=json.loads(session.read_text())
            baseline=settings.get('posture_generation')
            changed=baseline is not None and baseline!=posture['generation']
            if settings.get('bottle_first'):
                changed=False
                capture_file=self.directory/'capture.json'
                if capture_file.exists() and posture.get('joints_rad') is not None:
                    import numpy as np
                    capture=json.loads(capture_file.read_text())
                    q=list(capture['evidence']['joints'].values())
                    same_view=len(q)==6 and np.max(abs(np.array(q)-np.array(posture['joints_rad'])))<.02
                    changed=same_view and posture.get('posture')=='upright'
            if changed:
                path=self.directory/'invalidated.json'
                if not path.exists():path.write_text(json.dumps(dict(reason='Bottle appearance changed in the original view',
                    generation=posture['generation'],robot_motion=False)))

    def marker(self,data):
        with self.workflow.lock:
            self.idle();capture=self._capture()
            if data.get('capture_id')!=self.directory.name:raise ValueError('Capture changed')
            target=self.directory/('marker_'+str(time.time_ns()))
            command=['ros2','run','ur_vision_tp','lying-bottle','--body-diameter-mm',str(capture['body_diameter_mm']),
                '--length-mm',str(capture['length_mm']),'--marker-support-mm',str(capture['marker_support_mm']),
                '--web-capture',str(target)]
            if capture['evidence'].get('diagnostic_marker_fit'):command.append('--diagnostic-marker-fit')
            for filename in ('geometry.json','preview.json','preview_manifest.json'):
                path=self.directory/filename
                if path.exists():path.unlink()
            self.workflow.start_readonly(command)
            (self.directory/'marker_manifest.json').write_text(json.dumps({'directory':target.name}))

    def search_marker(self,data):
        """Internal destination-search stage; motion requires an explicit authorization."""
        with self.workflow.lock:
            self.idle();self._capture()
            if data.get('capture_id')!=self.directory.name:raise ValueError('Capture changed')
            execute=data.get('authorize_motion',False)
            if not isinstance(execute,bool):raise ValueError('Motion authorization must be boolean')
            target=self.directory/('marker_search_'+str(time.time_ns()))
            self.workflow.start_marker_search(target/'memory.json',execute=execute)
            for filename in ('geometry.json','preview.json','preview_manifest.json'):
                path=self.directory/filename
                if path.exists():path.unlink()
            (self.directory/'marker_manifest.json').write_text(json.dumps({'directory':target.name,'kind':'search'}))

    def _marker_reference(self,capture):
        manifest=self.directory/'marker_manifest.json'
        if not manifest.exists():
            return capture['evidence'] if capture['evidence'].get('marker_base_m') is not None else None
        settings=json.loads(manifest.read_text())
        name=settings['directory']
        if not name.startswith('marker_') or Path(name).name!=name:raise ValueError('Invalid marker observation reference')
        if settings.get('kind')=='search':
            path=self.directory/name/'memory.json'
            if not path.exists():return None
            from .search_memory import reference_from_memory
            candidate_path=active_candidate(self.root.parents[2])
            candidate=json.loads(candidate_path.read_text())
            report=json.loads(path.read_text())
            reference=reference_from_memory(report,candidate_path,candidate,marker_only=True)
            sample=report['entries']['marker']['samples'][-1]
            other=dict(marker_base_m=reference['marker_base_m'],
                marker_reprojection_rms_px=sample['evidence']['reprojection_rms_px'],
                image_stamp_ns=sample['image_stamp_ns'],candidate_sha256=report['candidate_sha256'],
                calibration=report['camera_calibration'],diagnostic_marker_fit=False)
        else:
            path=self.directory/name/'capture.json'
            if not path.exists():return None
            other=json.loads(path.read_text())['evidence']
        first=capture['evidence']
        if other.get('marker_base_m') is None:return None
        if other['candidate_sha256']!=first['candidate_sha256'] or other['calibration']!=first['calibration']:
            raise ValueError('Bottle/marker calibration changed between views')
        if abs(other['image_stamp_ns']-first['image_stamp_ns'])>120_000_000_000:
            raise ValueError('Separate observations are more than 120 seconds apart; reacquire the bottle')
        return other

    def reconstruct(self,data):
        from .lying_bottle import reconstruct_axis
        from .calibration import Calibration
        with self.workflow.lock:
            self.idle();capture=self._capture()
            if data.get('capture_id')!=self.directory.name:raise ValueError('Capture changed; select endpoints again')
            from .lying_bottle import validate_endpoints
            points=validate_endpoints(data.get('points'),Calibration.from_dict(capture['evidence']['calibration'])).tolist()
            (self.directory/'selection.json').write_text(json.dumps({'points':points}))
            self._reconstruct_selected(capture,points)
            return self.snapshot()

    def _reconstruct_selected(self,capture,points):
        from .lying_bottle import reconstruct_axis
        from .calibration import Calibration
        reference=self._marker_reference(capture)
        if reference is None:return
        evidence=dict(capture['evidence'])
        evidence.update(marker_base_m=reference['marker_base_m'],marker_reprojection_rms_px=reference['marker_reprojection_rms_px'],
            diagnostic_marker_fit=reference.get('diagnostic_marker_fit',False),marker_pending=False)
        if reference is not capture['evidence']:
            evidence['marker_observed_image_stamp_ns']=reference['image_stamp_ns']
            evidence['marker_position_source']='separate_view'
        result=reconstruct_axis(points,Calibration.from_dict(evidence['calibration']),
            evidence['T_base_camera'],evidence['marker_base_m'][2],capture['body_diameter_mm'],
            capture['length_mm'],capture['marker_support_mm'])
        result.update(evidence=evidence,selected_endpoints_px=points,
            requested_task='horizontal_cap_transfer',capture_id=self.directory.name)
        if evidence.get('diagnostic_marker_fit'):
            result['limitations'].append('Diagnostic marker fit: geometry not verified for motion.')
        temporary=self.directory/'geometry.tmp';temporary.write_text(json.dumps(result,indent=2,allow_nan=False))
        temporary.replace(self.directory/'geometry.json')
        for filename in ('preview_manifest.json','preview.json'):
            path=self.directory/filename
            if path.exists():path.unlink()

    def preview(self,data):
        with self.workflow.lock:
            self.idle();self._capture()
            if data.get('capture_id')!=self.directory.name:raise ValueError('Capture changed; reload the study')
            self._finish_pending()
            scene=self.directory/'geometry.json'
            if not scene.is_file():raise ValueError('Select cap and bottom centres, then reconstruct')
            support=number(data,'placement_support_mm',46,0,300)
            cap=number(data,'cap_length_mm',25,10,40)
            preview=self.directory/'preview.json'
            if preview.exists():preview.unlink()
            command=['ros2','run','ur_vision_tp','lying-plan','--scene',str(scene),
                '--cap-length-mm',str(cap),'--placement','horizontal',
                '--placement-support-height-mm',str(support),'--wrist-mode','adaptive',
                '--output',str(self.directory/'preview.json')]
            self.workflow.start_readonly(command)
            (self.directory/'preview_manifest.json').write_text(json.dumps(dict(support_mm=support,cap_length_mm=cap)))

    def _finish_pending(self):
        with self.workflow.lock:
            if self.directory is None or (self.directory/'geometry.json').exists():return
            selection=self.directory/'selection.json'
            if selection.exists():self._reconstruct_selected(self._capture(),json.loads(selection.read_text())['points'])

    def image(self):
        if self.directory is None:raise ValueError('No frozen image')
        p=self.directory/'image.jpg'
        if p.exists():return p.read_bytes()
        p=self.directory/'failure/image.png'
        if p.exists():
            import cv2
            ok,jpeg=cv2.imencode('.jpg',cv2.imread(str(p)))
            if ok:return jpeg.tobytes()
        raise ValueError('No frozen image available yet')

    def snapshot(self):
        result=dict(capture_id=None,capture_ready=False,geometry=None,preview=None,
                    robot_motion=False,grasp_authorized=False)
        if self.directory is None:return result
        result['capture_id']=self.directory.name
        result['capture_ready']=(self.directory/'capture.json').is_file()
        failure=self.directory/'failure/diagnostics.json'
        result['capture_state']='ready' if result['capture_ready'] else ('failed' if failure.exists() else 'pending')
        if failure.exists() and not result['capture_ready']:
            diagnostic=json.loads(failure.read_text())
            reasons=diagnostic.get('rejection_counts',{})
            result['capture_error']=max(reasons,key=reasons.get) if reasons else 'Synchronized capture failed'
            result['decoded_ids']=diagnostic.get('last_decoded_ids',[])
        invalidated=self.directory/'invalidated.json'
        if invalidated.exists():
            result.update(capture_ready=False,capture_state='invalidated',capture_error=json.loads(invalidated.read_text())['reason'])
        if result['capture_ready']:
            capture=self._capture()
            try:self._finish_pending()
            except (ValueError,KeyError) as error:result['reconstruction_error']=str(error)
            try:result['marker_ready']=self._marker_reference(capture) is not None
            except (ValueError,KeyError) as error:result['marker_ready']=False;result['reconstruction_error']=str(error)
            result['selected_points']=json.loads((self.directory/'selection.json').read_text())['points'] if (self.directory/'selection.json').exists() else None
            result['parameters']={key:capture[key] for key in ('body_diameter_mm','length_mm','marker_support_mm')}
        result['has_image']=(self.directory/'image.jpg').is_file() or (self.directory/'failure/image.png').is_file()
        for name in ('geometry','preview'):
            if invalidated.exists():continue
            p=self.directory/(name+'.json')
            if not p.exists() or (name=='preview' and not (self.directory/'preview_manifest.json').exists()):continue
            d=json.loads(p.read_text())
            if name=='geometry':
                result[name]=dict(length_mm=d['reconstructed_length_mm'],axis=d['bottom_to_cap_axis_base'],
                    marker_support_mm=d['marker_support_mm'],
                    midpoint=d['axis_midpoint_base_m'],points=d['selected_endpoints_px'],
                    diagnostic=d['evidence'].get('diagnostic_marker_fit',False),
                    marker_error_px=d['evidence']['marker_reprojection_rms_px'])
            else:
                result[name]=dict(alternatives=[dict(jaw=a['jaw_axis_assumption'],
                    feasible=a.get('adaptive_wrist_ik',{}).get('all_sampled_targets_feasible',False),
                    path_feasible=a.get('intermediate_path',{}).get('all_samples_feasible',False),
                    samples=len(a.get('intermediate_path',{}).get('samples',[]))) for a in d['alternatives']],
                    collisions_checked=False,live_start_checked=False)
        return result
