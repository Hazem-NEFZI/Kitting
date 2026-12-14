"""Supervised small joint search from an already-reached centre. No gripper I/O."""
import time
import numpy as np
from .search_policy import SEARCH_JOINTS,search_grid
from .tracking import checked_transform


def pose_guard(model,joints,mount,tcp):
    from ur_velocity_tp.cli import WORKSPACE_MIN,WORKSPACE_MAX
    if any(not model.limits[n][0]+.05<=joints[n]<=model.limits[n][1]-.05 for n in model.names):
        raise RuntimeError('Search pose approaches a model joint limit')
    p,r,_=model.fk_jacobian(joints)
    if not np.all((p>=WORKSPACE_MIN)&(p<=WORKSPACE_MAX)):
        raise RuntimeError('Search tool outside configured workspace')
    grasp=p+r@tcp
    # Conservative search-only floor. This is not an obstacle/collision model.
    if grasp[2]<.08:
        raise RuntimeError('Search grasp TCP below 80 mm base_link search floor')
    a=np.eye(4);a[:3,:3]=r;a[:3,3]=p
    camera=a@mount
    if camera[2,2]>-.5 or camera[2,3]<.15:
        raise RuntimeError('Search camera must point down and remain above 150 mm in base_link')


def segment_guard(model,start,goal,centre,mount,tcp):
    if set(start)!=set(model.names) or set(goal)!=set(model.names):
        raise RuntimeError('Search joint names differ from model')
    if any(not np.isfinite(v) for v in [*start.values(),*goal.values()]):
        raise RuntimeError('Nonfinite search joint')
    for name in model.names:
        if name not in SEARCH_JOINTS and abs(goal[name]-start[name])>1e-8:
            raise RuntimeError('Search cannot command '+name)
        if name in SEARCH_JOINTS and max(abs(start[name]-centre[name]),abs(goal[name]-centre[name]))>np.radians(5.5):
            raise RuntimeError('Search exceeds supervised +/-5 degree envelope')
    count=max(2,int(np.ceil(max(abs(goal[n]-start[n]) for n in model.names)/np.radians(.5)))+1)
    for fraction in np.linspace(0,1,count):
        q={n:start[n]+fraction*(goal[n]-start[n]) for n in model.names}
        pose_guard(model,q,mount,tcp)


def move_joints(robot,goal,centre,fixed,mount,tcp,observe_callback=lambda:None,clock=time.monotonic):
    """50 Hz jerk-limited feedback; finite per-move limits even for endless search."""
    from std_msgs.msg import Float64MultiArray
    from ur_velocity_tp.motion_profile import JointVelocityProfile
    from ur_velocity_tp.cli import joint_and_workspace_guard
    model=robot.model;start=robot.measured()
    target=dict(start)
    for name in SEARCH_JOINTS:target[name]=goal[name]
    segment_guard(model,start,target,centre,mount,tcp)
    profile=JointVelocityProfile(6,.03,.06,.3)
    began=prior=clock();best=float('inf');progress=began;stable=0
    try:
        while True:
            robot.spin_for(max(0.,prior+.02-clock()));observe_callback()
            now=clock();dt=now-prior
            if not 0<dt<=.15:raise RuntimeError('Search feedback gap exceeded watchdog interval')
            robot.check_signals();q=robot.measured()
            if any(abs(q[n]-fixed[n])>np.radians(.25) for n in model.names if n not in SEARCH_JOINTS):
                raise RuntimeError('A fixed search joint moved')
            pose_guard(model,q,mount,tcp)
            error=np.array([target[n]-q[n] if n in SEARCH_JOINTS else 0. for n in model.names])
            distance=float(np.max(abs(error)))
            if distance<best-np.radians(.01):best=distance;progress=now
            if now-began>60 or now-progress>10:raise RuntimeError('Search joint move stalled or timed out')
            within=distance<np.radians(.15)
            desired=np.zeros(6) if within else np.clip(.8*error,-.03,.03)
            velocity=profile.step(desired,min(dt,.05))
            predicted={n:q[n]+velocity[i]*.25 for i,n in enumerate(model.names)}
            pose_guard(model,predicted,mount,tcp)
            p,_,_=model.fk_jacobian(q);joint_and_workspace_guard(model,q,velocity,p)
            command=Float64MultiArray();command.data=[float(v) for v in velocity]
            robot.publisher.publish(command)
            stable=stable+1 if within and np.max(abs(velocity))<.002 else 0
            if stable>=5:return
            prior=now
    finally:
        robot.zero();robot.spin_for(.18)


class SupervisedSearch:
    def __init__(self,robot,centre,mount,tcp,half_range_deg=5.,observe_callback=lambda:None):
        if not np.isfinite(half_range_deg) or not 0<half_range_deg<=5:
            raise ValueError('Supervised search range must be >0 and <=5 degrees')
        self.robot=robot;self.centre=dict(centre);self.mount=checked_transform(mount)
        self.tcp=np.asarray(tcp,float);self.observe_callback=observe_callback
        if self.tcp.shape!=(3,) or not np.isfinite(self.tcp).all():raise ValueError('Invalid search TCP')
        current=robot.measured()
        if any(abs(current[n]-centre[n])>np.radians(.5) for n in robot.model.names):
            raise RuntimeError('Already reach the taught search centre; measured joints must match within 0.5 degrees, with no angle wrapping')
        # Preserve the measured non-search joints exactly throughout this scan.
        self.fixed=dict(current);seed=dict(centre)
        for n in robot.model.names:
            if n not in SEARCH_JOINTS:seed[n]=current[n]
        grid=search_grid(seed,robot.model.limits,{n:half_range_deg for n in SEARCH_JOINTS})
        if grid['rejected_joint_limits']:raise RuntimeError('Requested search envelope crosses a joint limit')
        self.targets=grid['targets'];previous=dict(current)
        for target in self.targets+[self.targets[0]]:
            segment_guard(robot.model,previous,target,centre,self.mount,self.tcp);previous=target
        self.active=False;self.events=[]

    def start(self):
        from ur_velocity_tp.cli import VELOCITY,TRAJECTORY
        from rcl_interfaces.srv import GetParameters
        request=GetParameters.Request();request.names=['joints']
        result=self.robot.call(GetParameters,'/'+VELOCITY+'/get_parameters',request)
        if len(result.values)!=1 or list(result.values[0].string_array_value)!=self.robot.model.names:
            raise RuntimeError('Search controller joint order mismatch')
        current=self.robot.measured()
        if any(abs(current[n]-self.fixed[n])>.002 for n in current):
            raise RuntimeError('Robot moved during search confirmation')
        self.active=True
        try:
            self.robot.switch(VELOCITY,TRAJECTORY)
            self.robot.wait_for_fresh_streams(time.monotonic());self.robot.readiness(velocity_active=True)
        except BaseException:
            self.close();raise

    def hold(self):
        self.robot.zero();self.robot.spin_for(.002);self.robot.check_signals();q=self.robot.measured()
        pose_guard(self.robot.model,q,self.mount,self.tcp)
        if any(abs(q[n]-self.centre[n])>np.radians(5.5) for n in SEARCH_JOINTS):
            raise RuntimeError('Measured search joint left its bounded envelope')
        if any(abs(q[n]-self.fixed[n])>np.radians(.25) for n in q if n not in SEARCH_JOINTS):
            raise RuntimeError('A fixed search joint moved during observation')

    def move(self,index):
        if not self.active:raise RuntimeError('Search controller not active')
        move_joints(self.robot,self.targets[index],self.centre,self.fixed,self.mount,self.tcp,self.observe_callback)
        self.events.append(dict(view_index=index,time_unix_s=time.time(),joints=self.robot.measured()))

    def close(self):
        if self.active:
            try:
                for _ in range(8):self.robot.zero();self.robot.spin_for(.025)
            finally:
                self.active=False
                try:self.robot.restore_trajectory()
                except Exception as error:raise RuntimeError('Use pendant Stop: search controller restoration failed') from error
