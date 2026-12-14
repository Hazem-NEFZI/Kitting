"""Timestamped separate-view table observations. No search motion or robot commands."""
from collections import deque
import hashlib
import time
import numpy as np

MARKER_TTL = 120.
BOTTLE_TTL = 30.


class SceneMemory:
    def __init__(self):
        self.rows = {name:deque(maxlen=20) for name in ('marker','bottle')}
        self.entries = {}
        self.generation = 0; self.invalidations = []
        self.misses = {role:0 for role in self.rows}
        self.last_stamp = {role:None for role in self.rows}

    def add(self, role, position, stamp, observed_at, evidence):
        point=np.asarray(position,float)
        if role not in self.rows or point.shape!=(3,) or not np.isfinite(point).all():
            raise ValueError('Invalid remembered observation')
        if not np.isfinite(observed_at) or stamp<=0:
            raise ValueError('Invalid observation time')
        if self.last_stamp[role] is not None and stamp<=self.last_stamp[role]:
            return False
        if role=='bottle' and self.rows[role]:
            previous_posture=self.rows[role][-1]['evidence'].get('posture')
            if previous_posture != evidence.get('posture'):
                self.invalidate('Bottle posture changed',observed_at)
            elif evidence.get('posture')=='lying' and 'lying_scene' in evidence and 'lying_scene' in self.rows[role][-1]['evidence']:
                before=self.rows[role][-1]['evidence']['lying_scene'];after=evidence['lying_scene']
                old_axis=np.asarray(before['bottom_to_cap_axis_base'],float)
                new_axis=np.asarray(after['bottom_to_cap_axis_base'],float)
                shifted=np.linalg.norm(np.asarray(before['bottom_face_centre_base_m'])-np.asarray(after['bottom_face_centre_base_m']))>.006
                if old_axis@new_axis<np.cos(np.radians(3)) or shifted:
                    self.invalidate('Lying bottle axis or bottom moved',observed_at)
        self.last_stamp[role]=stamp; self.misses[role]=0
        previous=self.entries.get(role)
        threshold=.003 if role=='marker' else .006
        if previous is not None and np.linalg.norm(point-previous['position_base_m'])>threshold:
            self.invalidate(role+' moved',observed_at)
        rows=self.rows[role]
        rows.append(dict(position_base_m=point.tolist(),image_stamp_ns=int(stamp),
                         observed_at_unix_s=float(observed_at),evidence=evidence))
        if len(rows)<20:return False
        points=np.array([r['position_base_m'] for r in rows])
        if np.ptp(points,axis=0).max()>.006:return False
        # Do not stitch together observations separated by an arbitrary interval.
        if rows[-1]['observed_at_unix_s']-rows[0]['observed_at_unix_s']>5:return False
        self.entries[role]=dict(position_base_m=np.median(points,axis=0).tolist(),
            observed_at_unix_s=rows[-1]['observed_at_unix_s'],
            oldest_observed_at_unix_s=rows[0]['observed_at_unix_s'],
            peak_to_peak_mm=(np.ptp(points,axis=0)*1000).tolist(),samples=list(rows))
        return True

    def invalidate(self,reason,now):
        self.entries.clear()
        for rows in self.rows.values():rows.clear()
        self.generation+=1
        self.invalidations.append(dict(reason=reason,at_unix_s=float(now),generation=self.generation))
        self.invalidations=self.invalidations[-100:]

    def missing(self,role,stamp,now,expected_visible=False,appearance_present=False):
        """Only count missing targets when their last position is inside the FOV."""
        if role not in self.rows or not np.isfinite(now) or stamp<=0:
            raise ValueError('Invalid visibility observation')
        if self.last_stamp[role] is not None and stamp<=self.last_stamp[role]:return
        self.last_stamp[role]=stamp
        if appearance_present:
            self.misses[role]=0
            return
        if not expected_visible:
            self.misses[role]=0
            return
        self.misses[role]+=1
        if self.misses[role]>=5 and role in self.entries:
            self.invalidate(role+' absent from expected view',now)

    def expire(self,now):
        for role,ttl in [('marker',MARKER_TTL),('bottle',BOTTLE_TTL)]:
            if role in self.entries:
                age=now-self.entries[role]['oldest_observed_at_unix_s']
                if not np.isfinite(age) or not 0<=age<=ttl:
                    self.invalidate(role+' expired or time reset',now)
                    return

    def report(self,candidate_hash,model_hash,calibration,now=None):
        return dict(schema=1,kind='separate_view_upright_scene_v1',robot_motion=False,
            horizontal_plane_preview=True,created_at_unix_s=time.time() if now is None else now,
            candidate_sha256=candidate_hash,model_sha256=model_hash,camera_calibration=calibration,
            entries=self.entries,generation=self.generation,invalidations=self.invalidations,
            limitations=['Stationary observations only; no automatic camera or arm search.',
                         'Keep bottle, destination, mount and support heights fixed.',
                         'Motion of unseen objects cannot be detected.',
                         'Pickup must re-observe the bottle before descent.'])


def reference_from_memory(report,candidate_path,candidate,now=None, *, marker_only=False, historical=False):
    now=time.time() if now is None else now
    if report.get('schema')!=1 or report.get('kind')!=('destination_marker_memory_v1' if marker_only else 'separate_view_upright_scene_v1') or report.get('horizontal_plane_preview') is not True:
        raise ValueError('Not a separate-view horizontal scene memory')
    if report.get('search_policy',{}).get('state') in ('STOP','STOP_HOLDING'):
        raise ValueError('Search policy stopped; collect a new scene')
    actual=hashlib.sha256(candidate_path.read_bytes()).hexdigest()
    if report.get('candidate_sha256')!=actual or report.get('model_sha256')!=candidate['model_sha256'] or report.get('camera_calibration')!=candidate['camera_calibration']:
        raise ValueError('Search-memory calibration fingerprint changed')
    result=dict(horizontal_plane_preview=True,marker_position_source='separate_view_memory')
    roles=[('marker','marker_base_m',MARKER_TTL)]
    if not marker_only:roles.append(('bottle','cap_base_m',BOTTLE_TTL))
    for role,key,ttl in roles:
        entry=report.get('entries',{}).get(role)
        if entry is None:raise ValueError('Search memory missing '+role)
        age=now-float(entry['oldest_observed_at_unix_s'])
        if not np.isfinite(age) or not (0<=age and (historical or age<=ttl)):
            raise ValueError(f'Search-memory {role} expired or future-dated; observe again')
        points=np.asarray([s['position_base_m'] for s in entry['samples']],float)
        stamps=[s['image_stamp_ns'] for s in entry['samples']]
        if points.shape!=(20,3) or not np.isfinite(points).all() or len(set(stamps))!=20 or stamps!=sorted(stamps) or np.ptp(points,axis=0).max()>.006:
            raise ValueError('Search memory lacks 20 consistent distinct observations')
        times=np.asarray([s['observed_at_unix_s'] for s in entry['samples']],float)
        if not np.isfinite(times).all() or np.any(np.diff(times)<0) or times[-1]-times[0]>5 or not np.isclose(times[0],entry['oldest_observed_at_unix_s'],rtol=0,atol=1e-6) or not np.isclose(times[-1],entry['observed_at_unix_s'],rtol=0,atol=1e-6):
            raise ValueError('Search-memory observation times are inconsistent')
        point=np.asarray(entry['position_base_m'],float)
        if point.shape!=(3,) or not np.allclose(point,np.median(points,axis=0),atol=1e-8):
            raise ValueError('Search-memory summary differs from observations')
        result[key]=point.tolist()
    if historical:
        result['historical_only']=True
        result['requires_live_revalidation']=True
    return result
