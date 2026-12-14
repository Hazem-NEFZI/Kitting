# UR3e velocity feedback TP

This is the professor's updated task: reduce the difference between the
measured tool pose and a chosen pose by repeatedly commanding **joint
velocities**. It uses the calibrated URDF, FK, a geometric Jacobian, and
damped least-squares feedback. It does not call MoveIt or execute a planned
trajectory.

The existing driver must be restarted once with the velocity watchdog plugin.
Keep the factory calibration and External Control pendant program. In the
driver terminal, stop the previous driver with Ctrl+C, then run:

```bash
source /opt/ros/humble/setup.bash
source ~/ros2_tp_ws/install/setup.bash
export ROS_DOMAIN_ID=30 ROS_LOCALHOST_ONLY=0
ros2 launch ur_velocity_tp real_ur3e.launch.py
```

MoveIt is unnecessary for this velocity exercise. Its process may be stopped.
In a second terminal:

```bash
source /opt/ros/humble/setup.bash
source ~/ros2_tp_ws/install/setup.bash
export ROS_DOMAIN_ID=30 ROS_LOCALHOST_ONLY=0
ros2 run ur_velocity_tp servo status
ros2 run ur_velocity_tp servo preview-xyz 0 0 5
ros2 run ur_velocity_tp servo move-xyz 0 0 5
ros2 run ur_velocity_tp servo move-xyz 5 -2 3
ros2 run ur_velocity_tp servo preview-xyz 0 0 40
```

`preview-xyz` calculates the first velocity command without switching controllers
or moving the arm. `move-xyz` accepts X/Y/Z offsets in **millimetres** and asks
for `MOVE` in an interactive terminal before switching controllers and moving.
It first tries the combined XYZ target. For an offset on multiple axes, if pose
error stops improving or the combined stage times out, it stops that stage, reads the current measured pose,
then tries X, Y, and Z in order toward the original target. These intermediate
paths differ from the combined path, so check clearance for both before typing
`MOVE`. A stale sensor, robot status fault, joint/workspace limit, or stalled
axis stops all further motion and reports that the target was not reached.
A single-axis stall stops without retrying the same direction. `status` and
`preview-xyz` print measured joint angles and the smallest Jacobian singular
value for diagnosis. Each motion stage prints its last sampled pose error and
joint configuration when it ends; these are diagnostic samples, not an extra
motion request or proof that the target is reachable.
For an absolute target in ROS `base_link` metres, keeping the current tool
orientation unless `--rpy` is specified:

```bash
ros2 run ur_velocity_tp servo move-to 0.015 0.222 0.649
```

Add `--rpy ROLL PITCH YAW` in degrees only when you also want to change the
tool orientation; keep that rotation close to the current one.

Only choose a target after measuring the actual current pose with `status`.
The default translation allowance is 1000 mm (one metre) of combined XYZ displacement per command;
this is a software allowance, not the robot's physical reach. To explicitly
set a different allowance, add `--max-distance-mm` to that motion command:

```bash
ros2 run ur_velocity_tp servo preview-xyz 120 0 0 --max-distance-mm 150
```

This previews a 120 mm X offset with a 150 mm allowance. The allowance applies
to the norm of the combined offset, not separately to each axis. Supply it
again on the corresponding `move-xyz` or `move-to` command if executing after
reviewing clearance. Increasing it does not establish reachability or path
clearance; workspace and joint bounds still apply, along with the same stall
and time limits. Preview checks the current pose and initial command; it does
not simulate or certify the whole path.

Each run is limited to 0.08 rad/s commanded joint speed,
0.15 rad/s² commanded acceleration and 0.75 rad/s³ commanded jerk. The controller ramps joint
velocity up and down; the time allowance grows with the requested distance
instead of requiring the same 25 seconds for every stage. The ramp uses damped
velocity tracking to avoid overshooting a constant speed request. Commands are
published at a nominal 50 Hz while callbacks are processed between ticks;
sensor callback frequency does not set the control rate. A timing gap over
150 ms stops the move instead of automatically restarting the ramp. Jacobian
damping changes continuously near singularities to avoid command jumps.
The acceleration and jerk limits describe the streamed commands, not a guarantee
of the physical robot's response. The feedback move still stops after
at most 300 seconds total. The command checks the calibration, fresh joint
states, robot status, controller state, workspace, and joint bounds. The
watchdog controller commands zero if a velocity message
has not arrived for 150 ms. The CLI commands zero and restores the scaled
trajectory controller when it ends. Use the pendant Stop if the arm does not
stop as expected.

This is **feedback control without collision planning**. It cannot detect the
table or hardware in the path. Inspect the physical workspace and start with
a small move under the lab's supervision. Near the wrist singularity, some
target directions may not converge; the controller stops at the deadline or
if pose error grows.

Build and run the offline checks:

```bash
cd ~/ros2_tp_ws
source /opt/ros/humble/setup.bash
colcon build --packages-select ur_velocity_watchdog ur_velocity_tp --symlink-install
source install/setup.bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 colcon test --packages-select ur_velocity_watchdog ur_velocity_tp
colcon test-result --verbose
```
