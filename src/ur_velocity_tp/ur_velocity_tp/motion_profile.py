"""Bound streamed joint speed, acceleration, and acceleration changes."""
import math

import numpy as np


class JointVelocityProfile:
    def __init__(self, joint_count, max_speed, max_acceleration, max_jerk):
        self.velocity = np.zeros(joint_count)
        self.acceleration = np.zeros(joint_count)
        self.max_speed = max_speed
        self.max_acceleration = max_acceleration
        self.max_jerk = max_jerk

    def reset(self):
        self.velocity.fill(0.0)
        self.acceleration.fill(0.0)

    def step(self, desired, dt):
        desired = np.asarray(desired, dtype=float)
        if (desired.shape != self.velocity.shape or not np.isfinite(desired).all() or
                not math.isfinite(dt) or dt <= 0 or
                np.max(np.abs(desired)) > self.max_speed + 1e-9):
            raise ValueError('Invalid joint velocity profile input')
        # Track the requested velocity as a damped second-order system. Simply
        # accelerating at the limit until velocity reaches the request leaves
        # nonzero acceleration at that instant and overshoots even a constant
        # request. Here acceleration is released before reaching the request.
        natural_frequency = 6.0
        requested_jerk = (natural_frequency**2*(desired-self.velocity) -
                          2*natural_frequency*self.acceleration)
        requested_acceleration = self.acceleration + np.clip(
            requested_jerk, -self.max_jerk, self.max_jerk)*dt
        jerk_step = self.max_jerk*dt
        # Begin releasing acceleration before reaching the speed cap. Clipping
        # velocity at the cap would create an unbounded acceleration step.
        upper_speed = -jerk_step + np.sqrt(jerk_step**2 +
                          2*self.max_jerk*np.maximum(0.0, self.max_speed-self.velocity))
        lower_speed = jerk_step - np.sqrt(jerk_step**2 +
                          2*self.max_jerk*np.maximum(0.0, self.max_speed+self.velocity))
        lower = np.maximum.reduce((np.full_like(self.velocity, -self.max_acceleration),
                                   self.acceleration-jerk_step, lower_speed))
        upper = np.minimum.reduce((np.full_like(self.velocity, self.max_acceleration),
                                   self.acceleration+jerk_step, upper_speed))
        if np.any(lower > upper + 1e-9):
            raise ValueError('No jerk-limited acceleration is possible at the joint speed cap')
        next_acceleration = np.clip(requested_acceleration, lower, upper)
        next_velocity = self.velocity+next_acceleration*dt
        if np.max(np.abs(next_velocity)) > self.max_speed + 1e-9:
            raise ValueError('Joint velocity profile exceeded its speed cap')
        self.acceleration = next_acceleration
        self.velocity = next_velocity
        return next_velocity.copy()


def stage_time_limit(distance_m):
    """Give longer Cartesian moves longer, but still finite, feedback time."""
    if not math.isfinite(distance_m) or distance_m < 0:
        raise ValueError('Invalid Cartesian stage distance')
    return min(150.0, max(25.0, 20.0+distance_m/0.001))


def stall_time_limit(distance_m):
    if not math.isfinite(distance_m) or distance_m < 0:
        raise ValueError('Invalid Cartesian stage distance')
    return min(20.0, max(10.0, 5.0+distance_m/0.005))
