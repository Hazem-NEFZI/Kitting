"""Planning-only time dilation for a slower final approach.

This changes controller interpolation: callers MUST subsequently fit dynamics
and validate the complete resulting path. It is not obstacle proximity control.
"""
import math
from .validation import duration


def slow_approach(trajectory, start_time, ratio):
    points=trajectory.joint_trajectory.points
    times=[duration(p) for p in points]
    if (len(times)<2 or not all(math.isfinite(t) for t in times)
            or times[0]<0 or any(b<=a for a,b in zip(times,times[1:]))
            or not math.isfinite(start_time) or not 0<=start_time<times[-1]
            or not math.isfinite(ratio) or not 1<=ratio<=8):
        raise ValueError('Invalid approach timing')
    count=len(trajectory.joint_trajectory.joint_names)
    if any(len(p.velocities)!=count or len(p.accelerations)!=count
           or not all(math.isfinite(x) for x in (*p.positions,*p.velocities,*p.accelerations)) for p in points):
        raise ValueError('Approach timing requires finite full derivatives')
    window=times[-1]-start_time
    updates=[]
    for point,t in zip(points,times):
        if start_time==0:
            # Entire path is already close: use slow speed immediately.
            new_t=t*ratio;k=ratio;derivative=0.
        else:
            u=max(0.,min(1.,(t-start_time)/window))
            k=1+(ratio-1)*(3*u*u-2*u*u*u)
            derivative=(ratio-1)*(6*u-6*u*u)/window
            new_t=t+(ratio-1)*window*(u**3-.5*u**4)
        ns=round(new_t*1e9)
        updates.append((ns,[v/k for v in point.velocities],
                        [a/k**2-v*derivative/k**3 for v,a in zip(point.velocities,point.accelerations)]))
    if any(b[0]<=a[0] for a,b in zip(updates,updates[1:])):
        raise ValueError('Approach timing rounded to duplicate timestamps')
    for point,(ns,velocities,accelerations) in zip(points,updates):
        point.time_from_start.sec,point.time_from_start.nanosec=divmod(ns,1_000_000_000)
        point.velocities=velocities;point.accelerations=accelerations
    return dict(start_time_s=start_time,slowdown_ratio=ratio,duration_s=duration(points[-1]))
