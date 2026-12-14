"""Pure validation shared by planning and execution; no robot commands here."""
import math
from fractions import Fraction
from functools import lru_cache


def polynomial_bounds(coefficients, tolerance=1e-10):
    """Conservative range on [0, 1], without numerical root classification.

    Convert power coefficients to Bernstein coefficients using exact rational
    arithmetic, then subdivide with outward-rounded interval arithmetic. The
    convex hull encloses every value, including repeated/near-degenerate roots.
    Depth/work limits return a wider enclosure, never an optimistic estimate.
    """
    if not coefficients or not all(math.isfinite(x) for x in coefficients):
        raise ValueError('Nonfinite interpolation coefficients')
    n = len(coefficients)-1
    exact = [Fraction(x) for x in coefficients]
    bernstein = []
    for k in range(n+1):
        value = sum((exact[i]*Fraction(math.comb(k, i), math.comb(n, i))
                     for i in range(k+1)), Fraction())
        try:
            rounded = float(value)
        except OverflowError as error:
            raise ValueError('Interpolation bounds overflow') from error
        if not math.isfinite(rounded):
            raise ValueError('Interpolation bounds overflow')
        bernstein.append((math.nextafter(rounded, -math.inf),
                          math.nextafter(rounded, math.inf)))
    stack = [(bernstein, 0)]
    lower, upper, work = math.inf, -math.inf, 0
    while stack:
        values, depth = stack.pop()
        lo, hi = min(v[0] for v in values), max(v[1] for v in values)
        end_lo = min(values[0][0], values[-1][0])
        end_hi = max(values[0][1], values[-1][1])
        work += 1
        if (depth >= 18 or work >= 4096 or
                (end_lo-lo <= tolerance and hi-end_hi <= tolerance)):
            lower, upper = min(lower, lo), max(upper, hi)
            continue
        rows = [values]
        while len(rows[-1]) > 1:
            rows.append([(math.nextafter(math.nextafter(a[0]/2, -math.inf)+
                                          math.nextafter(b[0]/2, -math.inf), -math.inf),
                          math.nextafter(math.nextafter(a[1]/2, math.inf)+
                                         math.nextafter(b[1]/2, math.inf), math.inf))
                         for a, b in zip(rows[-1], rows[-1][1:])])
        stack.append(([row[0] for row in rows], depth+1))
        stack.append(([row[-1] for row in reversed(rows)], depth+1))
    if not math.isfinite(lower) or not math.isfinite(upper):
        raise ValueError('Interpolation bounds overflow')
    return lower, upper


@lru_cache(maxsize=4096)
def segment_geometry(x, y, velocity0, velocity1, acceleration0, acceleration1, dt):
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError('Trajectory timestamps are not strictly increasing')
    c1, c2 = velocity0*dt, acceleration0*dt*dt/2
    d, v, ac = y-x-c1-c2, velocity1*dt-c1-2*c2, acceleration1*dt*dt-2*c2
    c = (x, c1, c2, 10*d-4*v+ac/2, -15*d+7*v-ac, 6*d-3*v+ac/2)
    if not all(math.isfinite(value) for value in c):
        raise ValueError('Nonfinite interpolation coefficients')
    # Keep differentiation exact for the stored binary64 coefficients; integer
    # multiplication rounded to float could otherwise shave off a derivative peak.
    first = tuple(i*Fraction(c[i]) for i in range(1, 6))
    second = tuple(i*first[i] for i in range(1, 5))
    position = polynomial_bounds(c)
    speed = max(abs(v) for v in polynomial_bounds(first))
    acceleration = max(abs(v) for v in polynomial_bounds(second))
    return c, position, speed, acceleration


def trajectory_segments(trajectory):
    jt = trajectory.joint_trajectory
    for a, p in zip(jt.points, jt.points[1:]):
        dt = duration(p)-duration(a)
        if any(len(values) != len(jt.joint_names) for point in (a, p)
               for values in (point.positions, point.velocities, point.accelerations)):
            raise ValueError('Timed trajectory must include velocity and acceleration for every joint')
        yield dt, [segment_geometry(x, y, a.velocities[k], p.velocities[k],
                                   a.accelerations[k], p.accelerations[k], dt)
                   for k, (x, y) in enumerate(zip(a.positions, p.positions))]


def validate_position_bounds(trajectory, bounds):
    """Check continuous interpolation, not just knots or collision samples.

    1e-9 rad accommodates outward rounding at an exactly touching joint bound.
    """
    names = trajectory.joint_trajectory.joint_names
    if set(names) != set(bounds):
        raise ValueError('Joint path bounds must cover every trajectory joint')
    for _, segments in trajectory_segments(trajectory):
        for name, (_, (lo, hi), _, _) in zip(names, segments):
            if lo < bounds[name][0]-1e-9 or hi > bounds[name][1]+1e-9:
                raise ValueError('Interpolated joint/path bounds exceeded: '+name)


def check_workspace(translation, bounds):
    if len(bounds) != 6 or not all(math.isfinite(v) for v in bounds):
        raise ValueError('Workspace needs six finite values xmin ymin zmin xmax ymax zmax')
    if any(bounds[i] >= bounds[i+3] for i in range(3)):
        raise ValueError('Workspace minima must be less than maxima')
    if any(not bounds[i] <= translation[i] <= bounds[i+3] for i in range(3)):
        raise ValueError('Target is outside configured Cartesian workspace')


def check_positions(names, positions, limits):
    if len(names) != len(positions) or len(set(names)) != len(names):
        raise ValueError('Malformed joint vector')
    for name, value in zip(names, positions):
        if name not in limits or not math.isfinite(value):
            raise ValueError('Unknown joint or nonfinite position: ' + name)
        lo, hi, _, _ = limits[name]
        if not lo <= value <= hi:
            raise ValueError('Joint limit exceeded: ' + name)


def duration(point):
    return point.time_from_start.sec + point.time_from_start.nanosec*1e-9


def validate_trajectory(trajectory, names, limits, max_samples=5000):
    jt = trajectory.joint_trajectory
    if set(jt.joint_names) != set(names) or len(jt.points) < 2:
        raise ValueError('Trajectory must contain precisely the discovered arm joints')
    if trajectory.multi_dof_joint_trajectory.points:
        raise ValueError('Multi-DOF trajectories are unsupported')
    previous = -1.0
    for point in jt.points:
        check_positions(jt.joint_names, point.positions, limits)
        t = duration(point)
        if t < 0 or t <= previous:
            raise ValueError('Trajectory timestamps are not strictly increasing')
        previous = t
        for values, column in ((point.velocities, 2), (point.accelerations, 3)):
            if len(values) != len(names):
                raise ValueError('Timed trajectory must include velocity and acceleration for every joint')
            for joint, value in zip(jt.joint_names, values):
                if not math.isfinite(value) or abs(value) > limits[joint][column] + 1e-6:
                    raise ValueError('Velocity/acceleration limit exceeded: ' + joint)
    if previous <= 0:
        raise ValueError('Trajectory has zero duration')
    # Endpoint velocities alone do not bound the controller's interpolation.
    for _ in collision_samples(trajectory, limits=limits, max_samples=max_samples):
        pass


def stretch_trajectory(trajectory, velocity, acceleration):
    """Uniform time dilation preserves MoveIt's path and lowers v and a.

    Humble's older Cartesian service lacks scaling request fields. Its MoveIt
    timing is retained, then t'=k*t, v'=v/k, a'=a/k². Never synthesize timing
    for an untimed service result.
    """
    factor = max(1/velocity, 1/math.sqrt(acceleration))
    for point in trajectory.joint_trajectory.points:
        nanos = round(duration(point)*factor*1e9)
        point.time_from_start.sec, point.time_from_start.nanosec = divmod(nanos, 10**9)
        point.velocities = [v/factor for v in point.velocities]
        point.accelerations = [v/(factor*factor) for v in point.accelerations]


def fit_trajectory_dynamics(trajectory, names, limits, max_samples=5000):
    """Slow a newly planned path uniformly to meet interpolated dynamics caps.

    Never used during execution: the final timing is saved and reviewed first.
    All geometry, finite values, and timestamp checks still apply.
    """
    geometry_limits = {name: (lo, hi, math.inf, math.inf)
                       for name, (lo, hi, _, _) in limits.items()}
    validate_trajectory(trajectory, names, geometry_limits, max_samples)
    required = [1.0]
    for point in trajectory.joint_trajectory.points:
        for name, velocity, acceleration in zip(trajectory.joint_trajectory.joint_names,
                                                point.velocities, point.accelerations):
            required[0] = max(required[0], abs(velocity)/limits[name][2],
                              math.sqrt(abs(acceleration)/limits[name][3]))
    for _ in collision_samples(trajectory, limits=limits, dynamics_scale=required, max_samples=max_samples):
        pass
    if required[0] > 1:
        factor = required[0]*1.01
        stretch_trajectory(trajectory, 1/factor, 1/(factor*factor))
    else:
        factor = 1.0
    validate_trajectory(trajectory, names, limits, max_samples)
    return factor


def collision_samples(trajectory, max_step=0.005, max_samples=5000, limits=None, dynamics_scale=None):
    """Geometric samples with conservative continuous dynamics/position checks.

    Each joint travels at most max_step radians within a sampling interval.
    Discrete collision checks still cannot prove clearance from thin obstacles.
    Bounds are independent of sample density and uniform time dilation.
    """
    if not math.isfinite(max_step) or max_step <= 0 or max_samples < 1:
        raise ValueError('Invalid collision sampling step or sample budget')
    jt = trajectory.joint_trajectory
    if not jt.points:
        raise ValueError('Empty trajectory')
    count = 1
    yield list(jt.points[0].positions)
    for dt, segments in trajectory_segments(trajectory):
        if limits is not None:
            for name, (_, (lo, hi), speed, acceleration) in zip(jt.joint_names, segments):
                lower, upper, vmax, amax = limits[name]
                if lo < lower-1e-9 or hi > upper+1e-9:
                    raise ValueError('Interpolated joint limit exceeded: '+name)
                denominator = math.nextafter(dt, 0.)
                squared = math.nextafter(denominator*denominator, 0.)
                if denominator <= 0 or squared <= 0:
                    raise ValueError('Trajectory segment duration is too small')
                speed = math.nextafter(speed/denominator, math.inf)
                acceleration = math.nextafter(acceleration/squared, math.inf)
                if dynamics_scale is not None:
                    dynamics_scale[0] = max(dynamics_scale[0], speed/vmax,
                                            math.sqrt(acceleration/amax))
                elif speed > vmax+1e-6 or acceleration > amax+1e-6:
                    raise ValueError('Interpolated velocity/acceleration limit exceeded: '+name)
        ratio = max(segment[2] for segment in segments)/max_step
        if not math.isfinite(ratio):
            raise ValueError('Trajectory exceeds validation sample budget; use a shorter motion')
        steps = max(2, math.ceil(math.nextafter(ratio, math.inf)))
        count += steps
        if count > max_samples:
            raise ValueError('Trajectory exceeds validation sample budget; use a shorter motion')
        for j in range(1, steps+1):
            u = j/steps
            values = []
            for coefficients, _, _, _ in segments:
                value = coefficients[-1]
                for coefficient in reversed(coefficients[:-1]):
                    value = value*u+coefficient
                values.append(value)
            if limits is not None:
                check_positions(jt.joint_names, values, limits)
            yield values


def nearest_equivalent(target, current, lower, upper):
    """Pick the nearest 2*pi-equivalent angular target within joint bounds.

    This changes a planning goal only. MoveIt must replan and collision-check
    the resulting path; never rewrite a previously planned trajectory's knots.
    """
    centre = round((current-target)/(2*math.pi))
    candidates = [target+2*math.pi*k for k in range(centre-2, centre+3)
                  if lower <= target+2*math.pi*k <= upper]
    if not candidates:
        raise ValueError('No equivalent angular goal inside joint limits')
    return min(candidates, key=lambda value: abs(value-current))
