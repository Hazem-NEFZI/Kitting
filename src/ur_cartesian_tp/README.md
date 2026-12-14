# UR3e Cartesian TP

Teach measured poses and plan from the **current** measured state. `move-z`, `move-axis`,
`move-xyz`, `move-to`, and `move` use MoveIt's straight Cartesian path service by
default. They plan first, show the path in RViz, and require a typed `MOVE`
confirmation before execution. Other planning commands remain plan-only. No raw
joint commands, dashboard unlock, safety changes, or controller switching.

## What is available

For the real robot, with the calibrated driver and MoveIt already running:

```bash
ros2 run ur_cartesian_tp cartesian move-z -20
```

This plans a 20 mm downward move in `base_link` from the **current measured**
tool pose, keeping its orientation. Check the path in RViz, then type `MOVE`
when prompted. Use `move-z 20` to go 20 mm upward from wherever the tool is
now. Relative shortcuts accept up to 300 mm per move. To plan and move to a saved
pose, use `ros2 run ur_cartesian_tp cartesian move home`. These commands retain
the same planning, state, scene, controller, and execution checks as separate
`plan` and `execute` commands. Cartesian planning follows the requested straight
tool path and refuses partial paths. Inspect the whole RViz trajectory before confirming.

To choose an axis and distance, use `move-axis AXIS MILLIMETRES`:

```bash
ros2 run ur_cartesian_tp cartesian move-axis x 20
ros2 run ur_cartesian_tp cartesian move-axis y -10
ros2 run ur_cartesian_tp cartesian move-axis z 30
```

The axes are in `base_link` (the robot base), not the tool's local axes.
Positive and negative select opposite directions. Each command starts from the
robot's current measured pose, holds its orientation, and asks for `MOVE` after
planning. Inspect the RViz path before confirming.

To move on several axes in one planned move, give X, Y, and Z offsets in mm:

```bash
ros2 run ur_cartesian_tp cartesian move-xyz 10 -15 5
```

This requests +10 mm X, -15 mm Y, +5 mm Z. Use zero for axes you do not want
to change. The combined displacement must be 300 mm or less.

If the straight `move-xyz` path remains partial after finer sampling, the command
tries an alternative route in **X, then Y, then Z** order, skipping zero offsets.
It submits the entire route to MoveIt from the original measured start and
validates the complete returned trajectory before offering execution. All segments
must succeed; no partial movement is sent. Review the displayed alternative
corners and the whole RViz path before typing `MOVE` once. This route travels
through different space; it may also fail. MoveIt timing can smooth corners;
this is not a command to pause at each corner.

To require only the original straight line:

```bash
ros2 run ur_cartesian_tp cartesian move-xyz 10 -15 5 --straight-only
```

The fallback applies only to `move-xyz` in Cartesian mode. Service errors and
invalid responses stop immediately rather than triggering an alternative route.

For an absolute target in metres in ROS `base_link`, keeping the current tool
orientation:

```bash
ros2 run ur_cartesian_tp cartesian move-to 0.12 0.20 0.62
```

`move-to` checks the configured workspace. These are ROS `base_link` coordinates,
which can differ from the pendant's Base coordinates. A target must also be
reachable along the whole straight path with the current orientation, joint
limits, and planning scene. No planner can make every XYZ target reachable.
To specify a complete Cartesian pose, add roll, pitch, and yaw in degrees:

```bash
ros2 run ur_cartesian_tp cartesian move-to 0.12 0.20 0.62 --rpy 0 0 90
```

The roll/pitch/yaw angles use fixed `base_link` X/Y/Z axes. Changing orientation
can produce a longer arm motion; review the full path before typing `MOVE`.

See [INSPECTION.md](INSPECTION.md) for installed versions and live discovery.
The user confirmed UR3e with a bare flange. Live driver geometry and MoveIt
geometry use the same extracted factory calibration. Measured-state teaching,
planning, and small real moves have been reported working. The supplied home
is near a singularity; Cartesian IK can fail there even with a nearby target.
The supplied pose is singular/near singular (straight elbow, wrist 2 at zero);
Cartesian IK can fail there even when a pose-goal plan succeeds. Do not force
through a failed or partial Cartesian plan.

The installed UR MoveIt configuration allows only 5 ms per IK search. This
package's MoveIt launch raises it to 50 ms and five attempts for more reliable
Cartesian waypoint solving. Restart **only the MoveIt launch** after rebuilding
to apply this parameter; leave the calibrated driver running.

## Build and tests

```bash
cd ~/ros2_tp_ws
source /opt/ros/humble/setup.bash
colcon build --packages-select ur_cartesian_tp --symlink-install
source install/setup.bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 colcon test --packages-select ur_cartesian_tp --event-handlers console_direct+
colcon test-result --verbose
```

Only the new package is built. The existing UR source trees are left untouched;
installed UR binaries are used, avoiding unnecessary reinstalls or shadowing.

## Driver and MoveIt (separate terminals)

The robot computer IP is `192.168.1.102`, PC Ethernet `192.168.1.101/24`.
All terminals must use the same ROS domain; this PC uses domain 30:
`export ROS_DOMAIN_ID=30 ROS_LOCALHOST_ONLY=0`.

Stop your existing driver launch with Ctrl+C before relaunching it below; only
one driver can own the RTDE input recipe. The existing user driver was left
running after inspection. Use the already configured External Control pendant program. Attend the
pendant and use the existing laboratory startup procedure.

```bash
source /opt/ros/humble/setup.bash
source ~/ros2_tp_ws/install/setup.bash
ros2 launch ur_robot_driver ur_control.launch.py \
  ur_type:=ur3e robot_ip:=192.168.1.102 launch_rviz:=false \
  initial_joint_controller:=scaled_joint_trajectory_controller headless_mode:=false \
  kinematics_params_file:=$HOME/ros2_tp_ws/tp_data/ur3e_calibration.yaml
```

Factory calibration has been extracted to `tp_data/ur3e_calibration.yaml`.
For a different calibration file, replace
`kinematics_params_file:=/absolute/path/to/ur3e_calibration.yaml` in the driver
AND MoveIt commands. Also set the CLI `--calibration-file` to that same file. Use the same description package and safety
margin in both. The wrapper uses installed UR SRDF, IK, OMPL, joint limits and
controller configuration. Unlike this installation's vendor MoveIt launch,
it supports the same calibration-file argument as the driver. Empty calibration
uses the installed default kinematics; this is not proof of physical accuracy.

```bash
source /opt/ros/humble/setup.bash
source ~/ros2_tp_ws/install/setup.bash
ros2 launch ur_cartesian_tp moveit.launch.py ur_type:=ur3e launch_rviz:=true \
  kinematics_params_file:=$HOME/ros2_tp_ws/tp_data/ur3e_calibration.yaml
```

No Servo is launched. Neither launch in this package starts robot motion.
Confirm driver calibration matches the robot before physically executing.

## Status and teaching home

```bash
source /opt/ros/humble/setup.bash
source ~/ros2_tp_ws/install/setup.bash
ros2 run ur_cartesian_tp cartesian status
```

Status prints actual nodes, measured joints (radians), timestamp-synchronized
TF pose, live TF frame list, UR signals, controller states, MoveIt group and
chain, model links and reasons motion is unavailable. Configured defaults are
`base_link`, `tool0`, `ur_manipulator` and
`scaled_joint_trajectory_controller`. They are checked against the live model.
`tool0` represents the bare flange's UR tool convention, not an arbitrary
pendant TCP. Set the pendant TCP to zero for comparison; any nonzero TCP needs
a matching fixed link in the driver AND MoveIt URDF and `--tool TCP_LINK`.
The pendant Base frame and ROS `base_link` can differ by a fixed rotation;
never paste pendant coordinates into ROS without transforming the frame.

Manually teach the desired home using the pendant, following lab procedures.
Once stationary, capture it without moving it:

```bash
ros2 run ur_cartesian_tp cartesian save-pose home --overwrite
ros2 run ur_cartesian_tp cartesian list-poses
ros2 run ur_cartesian_tp cartesian show-pose home
```

`save-pose` subscribes to joint state and TF and reads the driver description.
The saved `home` currently matches your photo joints; re-save it after applying
calibration so its Cartesian coordinates and provenance match the new model. It needs no MoveIt process
and sends no motion or planning request. It stores the measured pose, frames,
joint positions, measurement timestamp and driver-geometry fingerprint in `~/ros2_tp_ws/tp_data/poses`.
Existing names require `save-pose home --overwrite`. To teach another target,
position it manually with the pendant and `save-pose target`. You can then
manually return to home before planning the target. The starting state always
comes from live measurement, not from a stored pose or SRDF named state.

## Plan and review (no motion)

Global options go BEFORE the subcommand:

```bash
ros2 run ur_cartesian_tp cartesian plan target
ros2 run ur_cartesian_tp cartesian --mode cartesian plan target
ros2 run ur_cartesian_tp cartesian review-plan
```

`plan-pose x y z qx qy qz qw` accepts metres and a unit quaternion in the selected
reference frame. For example, after saving home, generate a 5 mm inward offset
from its measured coordinates without inventing a home position:

```bash
python3 - <<'PY'
import json, pathlib, subprocess
p = json.loads((pathlib.Path.home()/'ros2_tp_ws/tp_data/poses/home.json').read_text())
t = p['translation_m'][:]
t[2] -= 0.005
subprocess.run(['ros2', 'run', 'ur_cartesian_tp', 'cartesian',
                '--frame', p['frame'], '--tool', p['tool'], 'plan-pose',
                *map(str, t+p['quaternion_xyzw'])], check=True)
PY
ros2 run ur_cartesian_tp cartesian review-plan
```

Run this only while the actual measured pose is your taught home if you intend
a 5 mm target offset. At this singular home, real pose-goal planning produced a
long trajectory before equivalent-angle correction; the final validated plan
was 2.49 s. A small target offset does not guarantee a small or straight
tool path. Inspect the whole plan. Cartesian planning returned fraction 0 here;
use pendant teaching to choose a nonsingular configuration under lab procedures
if a straight tool path is required. Inspect the printed start, requested pose, planned endpoint,
endpoint errors, duration, fraction, scaling and controller readiness. In RViz
select the MoveIt display and view `/display_planned_path` (replan if needed to
publish again); inspect the complete path, not only its endpoint.

**Pose mode:** MoveIt goal constraints, IK, collision-aware OMPL and installed
time parameterization; the tool path need not be straight. If IK chooses
unnecessary full-turn-equivalent joint angles, choose equivalents nearest the
measured start within bounds, then ask MoveIt to replan to that endpoint. Never
rewrite trajectory knots without replanning and collision checking.
**Cartesian mode:** linear translation plus shortest-arc orientation interpolation
represented by dual quaternions, sampled at <=5 mm and <=0.02 rad; MoveIt
computes collision-checked IK and joint trajectory, with jump filtering. Partial
paths are retried at 2.5 mm and 1 mm spacing on the same line, retaining collision
and jump checks. There is no automatic pose-planner fallback. Relative targets
use the same measured pose as the planning start state. A
fraction below 1 is rejected and does not leave an executable plan. Older
installed Humble service has no speed-scaling fields: retain MoveIt's timed
trajectory and uniformly dilate time by `max(1/v,1/sqrt(a))`; divide velocities
by that factor and accelerations by its square. Never invent timestamps for an
untimed result. Newer interfaces receive scaling fields directly.
Sampled controller interpolation is also checked between waypoints. New plans
are slowed uniformly if needed to meet interpolated dynamics limits, then
revalidated before review. Execution never retimes the reviewed trajectory.

Defaults are velocity/acceleration scaling 0.05; CLI caps scaling at 0.2.
The independent acceleration validation cap defaults to 0.25 rad/s², derived
from installed UR MoveIt acceleration limits 5 rad/s² * 0.05. If changing
scaling upward, the cap may intentionally reject the resulting trajectory;
change `--joint-acceleration-limit` deliberately if appropriate to your lab.
The target bounds default to `[-0.6,-0.6,-0.1]` through `[0.6,0.6,0.9]` m in
`base_link`. They are configurable with `--workspace xmin ymin zmin xmax ymax zmax`
and are only a broad target filter, not a collision model or a reachability claim.

## Execution boundary — your decision

The project stops here during automated validation. To move the robot yourself:

```bash
ros2 run ur_cartesian_tp cartesian execute
```

The command shows the exact saved plan and asks for `MOVE` in an
interactive terminal. There is no yes flag or automatic confirmation. Before
authorizing it, clear the workspace, attend the pendant, and ensure protective
stop/emergency stop access. Keep robot safety functions enabled. The table and
hardware reported by the user have no known geometry and are not automatically
modeled: the default scene cannot detect collisions with them. For a physically
collision-aware result, add their measured collision geometry in MoveIt/RViz
before planning. Also model attached tooling if fitted later.

After confirmation, execution verifies a <=120-second-old plan (configurable
up to 300 s), live model/calibration, unchanged scene, fresh measured joints,
start discrepancy <=0.005 rad, active selected UR trajectory controller and
FollowJointTrajectory server, External Control program, RUNNING robot mode,
and NORMAL/REDUCED safety mode. An extracted factory calibration file is
required, and its six joint origins must match the active driver description. Status topics are latched change notifications;
a fresh continuous UR I/O stream supplies the readiness heartbeat. Robot state
is checked stationary before planning and execution. Live MoveIt limit overrides
are applied in addition to URDF bounds; the selected controller must be preferred
by MoveIt and claim all six joint position interfaces. It independently rechecks joint limits and
collision validity along dense controller-interpolation samples. The trajectory
is submitted only through MoveIt's ExecuteTrajectory action. The installed
MoveIt controller manager dispatches to the selected active UR controller.
Use the same speed/cap options for `execute` if you changed them for planning.
Plans are consumed before dispatch and cannot be replayed, including after a
failure. Ctrl+C or lost monitored signals requests action cancellation;
use the pendant stop if needed. Software cancellation is not a safety function.

## Math and implementation

- `dual_quaternion.py`: dependency-free rigid transform operations and
  interpolation. Hamilton `xyzw`, active rotations, translation in metres;
  `Q=r+εd`, `d=0.5*(t,0)*r`, `t=2*(d*r*)xyz`. Composition `A*B` applies B then
  A; inverse `(r*, -r* d r*)`. Real quaternion unit norm and Study condition
  `dot(r,d)=0` are enforced. Input normalization removes rounding error;
  CLI rejects nonunit orientation outside norm tolerance 0.001. Canonical signs
  use first nonzero `w,z,y,x` component; interpolation flips both real and dual
  parts when necessary for shortest-arc SLERP. This is decoupled translation/
  rotation interpolation, not ScLERP. No raw dual quaternion reaches the driver.
- `cli.py`: ROS discovery, synchronized measurement, teaching, MoveIt services,
  endpoint FK verification, review and the single motion boundary.
- `validation.py`: finite values, workspace/joint bounds, timing and derivatives,
  timing dilation and quintic controller-interpolation samples.
- `storage.py`: validated names and atomic JSON writes for poses and plans;
  planning/execution also use a process lock to prevent concurrent replay.
- `model.py`: installed UR description generation and calibrated joint-origin
  verification before real execution. Re-teach saved poses when geometry changes.
- `launch/moveit.launch.py`: installed UR configuration with shared calibration;
  no Servo or automatic execution.
- `test/`: conversion/composition/inverse/sign/interpolation tests and validation,
  storage, trajectory and ROS interface checks.
- `config/example.yaml`: documented defaults, not a ROS parameter file.

Stale/missing state, unknown frames, nonunit input, model mismatch, planning
errors, unreachable/invalid goals, collisions, empty/untimed trajectory, partial
Cartesian path and endpoint disagreement fail with exit code 2. Any new plan
request invalidates the prior saved plan. Dense collision sampling also checks
quintic interpolation between trajectory points; finite sampling cannot prove
clearance against arbitrarily thin obstacles or replace physical safety.
MoveIt's current scene must include the real environment. The fingerprint excludes robot joint-state updates and the UR
`tool0_controller` live telemetry transform, while retaining world geometry,
attachments, other frame transforms, allowed collisions, padding and octomap.
Do not reference scene geometry to the telemetry frame. Scene changes require
replanning; new changes during actual motion remain an operator responsibility.

The ROS interfaces were inspected directly from installed definitions; see also
[MoveIt message package](https://index.ros.org/p/moveit_msgs/) and
[Humble Cartesian capability source](https://github.com/moveit/moveit2/blob/humble/moveit_ros/move_group/src/default_capabilities/cartesian_path_service_capability.cpp).

## Validation performed

The package built successfully and **36 automated tests passed**. Tests cover math, serialization,
limits, timing, interpolation overshoot, CLI parsing, confirmation refusal,
calibration mismatch, pose provenance, TF synchronization and scene fingerprints.
The isolated offline test is available as:

```bash
ROS_DOMAIN_ID=97 ROS_LOCALHOST_ONLY=1 python3 src/ur_cartesian_tp/test/offline_integration.py --mode cartesian
```

It runs installed MoveIt with synthetic joints and no hardware driver or
execution request. Real-state results and live inspection are recorded in
`tp_data/real_pose_plan_validation.log`, `tp_data/real_cartesian_plan_validation.log`,
`tp_data/live_status.json` and `INSPECTION.md`. Validation plans are marked
non-executable after testing. No motion was sent.

See [CHECKUP.md](CHECKUP.md) for the latest live planning results and limitations.

### Joint-goal recovery preview (2026-11-17)

`cartesian plan-joints` requests a MoveIt joint-space plan to six angles in degrees,
ordered Base, Shoulder, Elbow, Wrist1, Wrist2, Wrist3:

```bash
PYTHONNOUSERSITE=1 ros2 run ur_cartesian_tp cartesian \
  plan-joints 90 -90 90 -90 -90 360
```

Requires the normal live MoveIt/robot services and factory-calibration/model checks.
It uses joint constraints, validates the returned path in the configured scene,
and verifies unwrapped joint endpoints. It does not silently replace a requested
360° endpoint with0°. A planner that normalizes that endpoint is rejected rather
than having its trajectory edited. Every new planning attempt invalidates any
older pending plan.

**This recovery preview is deliberately non-executable.** The table, mounted
OnRobot/camera and nearby fixture collision geometry have not been established
for the actual setup. Empty-world self-collision checks do not establish a clear
route. It does not activate arbitrary-start recovery or execute the wider search
raster. `execute` refuses this record. General recovery/full sweep integration
remains incomplete. Existing independently reviewed Cartesian plan/execute paths
retain their prior behavior.
