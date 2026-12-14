"""Bounded three-joint observation targets and fail-closed search policy. No ROS."""
import itertools
import numpy as np

SEARCH_JOINTS=('shoulder_pan_joint','wrist_2_joint','wrist_3_joint')


class ConfirmationHold:
    """Latch a useful view while stable poses accumulate; never resume blindly."""
    def __init__(self):
        self.started=None

    def update(self, marker_seen, bottle_seen, entries, now):
        if set(entries)=={'marker','bottle'}:return 'READY'
        if self.started is None and bottle_seen and (marker_seen or 'marker' in entries):
            self.started=now
        if self.started is not None:
            if now-self.started>=8.:
                raise RuntimeError('Both targets were observed; search held still but stable poses were not confirmed within 8 seconds. No pick/place authorized.')
            return 'CONFIRMING'
        return 'SEARCH'


def search_grid(centre,limits,half_ranges_deg):
    """Preview only: fixed other joints, no clipping, no implicit angle wrapping."""
    if set(centre)!=set(limits) or not set(SEARCH_JOINTS)<=centre.keys():
        raise ValueError('Need complete model joint names and limits')
    if set(half_ranges_deg)!=set(SEARCH_JOINTS):
        raise ValueError('Specify ranges for Base, Wrist 2 and Wrist 3 only')
    if any(not np.isfinite(v) or not limits[n][0]<=v<=limits[n][1] for n,v in centre.items()):
        raise ValueError('Observation centre outside model limits')
    ranges=np.array([half_ranges_deg[n] for n in SEARCH_JOINTS],float)
    if not np.isfinite(ranges).all() or np.any(ranges<0) or np.any(ranges>30):
        raise ValueError('Offline search half-ranges must be 0..30 degrees; not collision authorization')
    choices=[(0.,) if value==0 else (-np.radians(value),0.,np.radians(value)) for value in ranges]
    remaining=[];rejected=[]
    for offsets in itertools.product(*choices):
        q=dict(centre)
        for name,offset in zip(SEARCH_JOINTS,offsets):q[name]+=offset
        if any(not limits[n][0]<=v<=limits[n][1] for n,v in q.items()):
            rejected.append(q)
        else:remaining.append(q)
    ordered=[];prior=dict(centre)
    while remaining:
        index=min(range(len(remaining)),key=lambda i:sum((remaining[i][n]-prior[n])**2 for n in SEARCH_JOINTS))
        prior=remaining.pop(index);ordered.append(prior)
    return dict(search_joints=list(SEARCH_JOINTS),targets=ordered,rejected_joint_limits=rejected,
                robot_motion=False,validated_motion_path=False,
                maximum_views=27, note='Joint endpoints only. Collision-checked transitions and current-start recovery absent.')


class SearchPolicy:
    """Search/revalidation decisions for a future executor; cannot issue movement."""
    def __init__(self,memory,max_views=27,max_restarts=2,timeout_s=120.,repeat_views=False):
        if not isinstance(max_views,int) or not 1<=max_views<=2_000_001 or (max_restarts is not None and (not isinstance(max_restarts,int) or not 0<=max_restarts<=5)) or (timeout_s is not None and (not np.isfinite(timeout_s) or not 1<=timeout_s<=300)):
            raise ValueError('Invalid bounded-search budget')
        self.memory=memory;self.max_views=max_views;self.max_restarts=max_restarts;self.timeout_s=timeout_s
        self.repeat_views=bool(repeat_views)
        self.started=None;self.views=0;self.restarts=0;self.generation=memory.generation
        self.state='SEARCH';self.holding=False;self.validated={};self.reason=None

    def update(self,now):
        if not np.isfinite(now):raise ValueError('Invalid policy time')
        if self.started is None:self.started=now
        if self.state in ('STOP','STOP_HOLDING'):return self.state
        if now<self.started or (self.timeout_s is not None and now-self.started>self.timeout_s):
            return self.stop('Search time budget expired or time reset')
        self.memory.expire(now)
        if self.memory.generation!=self.generation:
            self.generation=self.memory.generation;self.validated.clear();self.restarts+=1
            if self.holding:return self.stop('Scene changed while holding bottle')
            if self.max_restarts is not None and self.restarts>self.max_restarts:return self.stop('Scene changed too many times')
            self.state='SEARCH'
        if self.holding:return self.state
        if set(self.memory.entries)=={'marker','bottle'}:
            self.state='READY_FOR_REVALIDATION'
        else:self.state='SEARCH'
        return self.state

    def request_next_view(self,now):
        self.update(now)
        if self.state!='SEARCH':return None
        if self.views>=self.max_views and not self.repeat_views:
            self.stop('Search view budget exhausted');return None
        index=self.views%self.max_views;self.views+=1
        return index

    def revalidate(self,role,position,stamp,now):
        self.update(now)
        if self.state!='READY_FOR_REVALIDATION' or role not in self.memory.entries:
            return False
        point=np.asarray(position,float)
        if point.shape!=(3,) or not np.isfinite(point).all() or not isinstance(stamp,int) or stamp<=0:
            raise ValueError('Invalid target revalidation')
        entry=self.memory.entries[role]
        # Replayed/stale images cannot authorize a physical action.
        if stamp<=entry['samples'][-1]['image_stamp_ns']:return False
        previous=self.validated.get(role)
        if previous is not None and stamp<=previous['stamp']:return False
        threshold=.003 if role=='marker' else .006
        if np.linalg.norm(point-entry['position_base_m'])>threshold:
            self.memory.invalidate(role+' changed during revalidation',now)
            self.update(now);return False
        self.validated[role]=dict(at=now,stamp=stamp,generation=self.generation)
        return True

    def begin_grasp(self,now):
        self.update(now)
        if self.state!='READY_FOR_REVALIDATION':return False
        if not all(role in self.validated and self.validated[role]['generation']==self.generation and 0<=now-self.validated[role]['at']<=3 for role in ('marker','bottle')):
            return False
        self.holding=True;self.state='HOLDING';return True

    def stop(self,reason):
        self.reason=reason;self.state='STOP_HOLDING' if self.holding else 'STOP';return self.state


def expected_visible(position,role,cal,base_camera,margin=12):
    """Only declare expected visibility when the complete target disk fits."""
    import cv2
    from .tracking import checked_transform
    point=np.asarray(position,float)
    if point.shape!=(3,) or not np.isfinite(point).all() or role not in ('marker','bottle'):
        raise ValueError('Invalid visibility geometry')
    radius=.013 if role=='bottle' else .079/np.sqrt(2)+.01
    theta=np.linspace(0,2*np.pi,48,endpoint=False)
    cloud=point+np.c_[radius*np.cos(theta),radius*np.sin(theta),np.zeros(len(theta))]
    inverse=np.linalg.inv(checked_transform(base_camera))
    camera=cloud@inverse[:3,:3].T+inverse[:3,3]
    if np.any(camera[:,2]<=.05):return False
    pixels,_=cv2.projectPoints(camera,np.zeros(3),np.zeros(3),cal.k,cal.d)
    pixels=pixels.reshape(-1,2)
    return bool(np.all(pixels>=margin) and np.all(pixels[:,0]<=cal.width-1-margin) and np.all(pixels[:,1]<=cal.height-1-margin))


def raster_spec(centre,limits,step_deg=5.):
    """Compact user-requested raster: Base +/-90, Wrist2 +/-22.5, Wrist3 +/-90.

    No motion authorization; transitions must be planned in an actual collision scene.
    """
    if set(centre)!=set(limits) or not set(SEARCH_JOINTS)<=centre.keys():
        raise ValueError('Need complete centre joints and model limits')
    if not np.isfinite(step_deg) or not 1<=step_deg<=15:
        raise ValueError('Raster step must be 1..15 degrees')
    if any(not np.isfinite(v) or not limits[n][0]<=v<=limits[n][1] for n,v in centre.items()):
        raise ValueError('Raster centre outside model limits')
    axes={}
    for name,extent in zip(SEARCH_JOINTS,[90.,22.5,90.]):
        positive=np.unique(np.r_[np.arange(0.,extent,step_deg),extent])
        offsets=np.r_[-positive[:0:-1],positive]
        values=centre[name]+np.radians(offsets)
        if np.any(values<limits[name][0]) or np.any(values>limits[name][1]):
            raise ValueError('Raster range exceeds model limits: '+name)
        axes[name]=values.tolist()
    count=int(np.prod([len(v) for v in axes.values()]))
    if count>1_000_000:raise ValueError('Raster exceeds offline point budget')
    return dict(schema=1,kind='three_joint_serpentine_raster_v1',centre_joints_rad=dict(centre),
        axes_rad=axes,order_slow_to_fast=list(SEARCH_JOINTS),
        half_ranges_deg=dict(zip(SEARCH_JOINTS,[90.,22.5,90.])),step_deg=float(step_deg),
        target_count=count,robot_motion=False,validated_motion_path=False,
        limitations=['This compact specification is not a trajectory or an executable plan.',
                     'Recovery, centre-to-first-view and every transition require collision-checked planning.',
                     'Wrist3 revolution count is preserved without angle wrapping.',
                     'Observed objects can end the search early; complete raster coverage is not guaranteed.'])


def raster_targets(spec):
    """Yield a snake raster; only one selected axis changes between grid neighbours."""
    centre=spec['centre_joints_rad'];axes=spec['axes_rad'];row=0
    for index,base in enumerate(axes[SEARCH_JOINTS[0]]):
        wrists=axes[SEARCH_JOINTS[1]] if index%2==0 else list(reversed(axes[SEARCH_JOINTS[1]]))
        for wrist in wrists:
            yaws=axes[SEARCH_JOINTS[2]] if row%2==0 else list(reversed(axes[SEARCH_JOINTS[2]]))
            for yaw in yaws:
                result=dict(centre)
                result.update(dict(zip(SEARCH_JOINTS,[base,wrist,yaw])))
                yield result
            row+=1


def base_only_spec(centre, limits, step_deg=15.):
    spec=raster_spec(centre,limits,step_deg)
    for name in SEARCH_JOINTS[1:]:
        spec['axes_rad'][name]=[centre[name]]
        spec['half_ranges_deg'][name]=0.
    spec['target_count']=len(spec['axes_rad'][SEARCH_JOINTS[0]])
    spec['kind']='base_only_search_v1'
    return spec
