# Full search execution

`kitting-search run` implements joint-space recovery followed by the full
three-joint raster. It does not grasp or actuate the gripper. Hardware execution
has not been validated for this new workflow.

The saved centre is Base 90°, Shoulder −90°, Elbow 90°, Wrist 1 −90°,
Wrist 2 −90°, Wrist 3 360°. Search half-ranges are Base 90°, Wrist 2 22.5°,
and Wrist 3 90°. Shoulder, Elbow and Wrist 1 remain fixed during the raster;
recovery may move all six joints along a MoveIt-planned route.

By default Wrist 3 uses the equivalent centre closest to its measured revolution
count, printed before confirmation. For example 360° becomes 0° when starting
near 0°, so the actual sweep is −90° to +90°. Use `--wrist3-reference exact`
to request the taught revolution count instead. Normalized continuous-joint
trajectory representations are explicitly unwrapped from the measured start,
then rechecked for limits, collisions and the exact requested endpoint.

## Required collision scene

The project previously had a robot-only scene. The preferred setup now generates
a conservative table/tool/camera model from the measurements supplied on
2026-11-26 and the saved hand-eye/TCP transforms. The model includes:

- A 50 mm thick tabletop cylinder with 720 mm radius. It contains every yaw
  orientation of the 700 × 700 mm rectangle around the base at 90/350 mm from
  adjacent edges, including 10 mm radial margin. No table yaw sketch is needed.
- A gripper cylinder enclosing the measured 90 × 60 mm footprint at every yaw,
  with 10 mm margin and total height covering both the reported 150 mm and the
  saved 152.72 mm TCP offset. The TCP/calibration files are not changed.
- The nominal D435 housing transformed from camera_link through the color
  optical frame into tool0 using the saved hand-eye calibration. Housing/frame
  dimensions come from the [manufacturer's ROS model](https://raw.githubusercontent.com/IntelRealSense/realsense-ros/ros2-development/realsense2_description/urdf/_d435.urdf.xacro).
- A mount bridge proxy and 25 mm camera connector reserves. These reserves are
  explicit construction margins, not measurements of the plate or loose cables.

This is a cleared-workspace operating mode: clear the entire recovery/search
swept volume and secure cables, rather than leaving unmodeled obstacles nearby.
The tabletop is assumed to be at base_link Z=0 because the robot is directly
mounted on it. The 98 mm height to a rotating joint is not added to the base
transform; calibrated robot geometry already contains the joint offsets.

Model fingerprints retain the saved calibration across an identical workspace
overlay: generated xacro source-path comments may differ, but the complete
parsed XML must be identical before the stable underlay representation is used.
Actual geometry, collision, limit or control metadata changes are not hidden.

Export the model without ROS initialization or hardware commands:

```bash
PYTHONNOUSERSITE=1 ros2 run ur_vision_tp kitting-search model-scene
```

With MoveIt and RViz running, install it without moving the arm:

```bash
PYTHONNOUSERSITE=1 ros2 run ur_vision_tp kitting-search model-scene --apply
```

Inspect the real assembly against the RViz shapes: table height, complete
gripper/fingers, camera, mount plate, and connector reserves. Ensure local cable
loops are inside the reviewed reserve, and secure all loose cable runs outside
moving links and obstacles. The script reports actual MoveIt contacts for the
current and search-centre states and keeps approval false. It preserves other
world objects and collision rules; only base-to-table mounting contact is added.

After that review and physically clearing the routes, explicitly record approval:

```bash
PYTHONNOUSERSITE=1 ros2 run ur_vision_tp kitting-search model-scene --approve-reviewed --cleared-table
```

Apply and approval are deliberately separate: successful geometry installation
does not prove that the real workspace matches it. No manual JSON edits are
needed for this workflow. Changed measurements, calibration, camera reference,
exported model, geometry, or planning scene invalidate execution. Neither setup
command sends arm or gripper commands. Restarting MoveIt loses its scene; apply
and review again after a restart. `--margin-mm`, `--connector-margin-mm` and
`--tabletop-z-m` support a corrected model; changes require re-apply and review.

The generated geometry is in `tp_data/vision/search/generated_scene.json`,
the state checks in `generated_scene_state_checks.json`, and the offline visual
preview in `generated_scene_preview.png`. Regenerate the preview after model edits:

```bash
MPLCONFIGDIR=/tmp/ur-kitting-matplotlib python3 tools/render_collision_model.py
```

### Custom collision scenes

For an independently built scene, capture a **read-only, unverified** draft:

With MoveIt running, capture a **read-only, unverified** draft:

```bash
source /opt/ros/humble/setup.bash
source ~/ros2_tp_ws/install/setup.bash
export ROS_DOMAIN_ID=30 ROS_LOCALHOST_ONLY=0
PYTHONNOUSERSITE=1 ros2 run ur_vision_tp kitting-search scene-contract
```

The resulting `tp_data/vision/search/scene_contract.json` lists exact live object
geometry hashes. Inspect the actual measured scene against the physical setup,
confirm that the table/fixtures and complete mounted tool are included, document
that verification in `measurement_notes`, and set `environment_verified: true`
only when it is true. Editing the verification flag cannot create missing
geometry; an empty robot-only scene is rejected even with that flag set.
`scene-contract --output PATH` captures a new draft after legitimate scene edits;
it refuses to overwrite an existing file.

The contract must identify at least one table and one solid tool attachment.
Table/tool geometry changes, broad collision exclusions, inappropriate tool
touch links, and any later planning-scene change stop the session. No route is
guaranteed from every joint configuration. Invalid starts, unreachable targets,
or an obstructed sweep stop before dispatching the affected trajectory. Checks
cover the configured static scene, not unmodeled or moving obstacles.

## Run

### Start the lab services if they are stopped

Use this environment in each terminal:

```bash
source /opt/ros/humble/setup.bash
source ~/ros2_tp_ws/install/setup.bash
export ROS_DOMAIN_ID=30 ROS_LOCALHOST_ONLY=0
```

Terminal 1, hardware driver with the saved factory calibration and port workaround:

```bash
PYTHONNOUSERSITE=1 ros2 launch ur_robot_driver ur_control.launch.py \
  ur_type:=ur3e robot_ip:=192.168.1.102 \
  kinematics_params_file:=$HOME/ros2_tp_ws/tp_data/ur3e_calibration.yaml \
  runtime_config_package:=ur_velocity_watchdog \
  initial_joint_controller:=scaled_joint_trajectory_controller \
  headless_mode:=false launch_rviz:=false script_command_port:=50014
```

Terminal 2, unchanged calibrated RGB profile:

```bash
PYTHONNOUSERSITE=1 ros2 launch ur_vision_tp rgb.launch.py
```

Terminal 3, matching MoveIt model and RViz:

```bash
PYTHONNOUSERSITE=1 ros2 launch ur_cartesian_tp moveit.launch.py \
  ur_type:=ur3e \
  kinematics_params_file:=$HOME/ros2_tp_ws/tp_data/ur3e_calibration.yaml \
  launch_rviz:=true
```

Use a fourth terminal for scene setup and the search commands. Geometry setup
does not require starting External Control; arm execution does. Keep the existing
pendant gripper-control program and the saved TCP configuration unchanged.

### Search session

Keep the hardware driver, camera, MoveIt and pendant External Control program
running. Preview recovery without motion:

```bash
PYTHONNOUSERSITE=1 ros2 run ur_vision_tp kitting-search run --view
```

Recover and search with one session confirmation:

```bash
PYTHONNOUSERSITE=1 ros2 run ur_vision_tp kitting-search run --execute --view
```

Review the printed centre and RViz recovery path, then type `SEARCH`. This is
the only confirmation in that search session. Full execution requires a fresh
synchronized camera/joint frame before recovery. Q in the camera window or
Ctrl+C cancels; stream/readiness faults request cancellation of an active
MoveIt action. If action acceptance/cancellation cannot be confirmed, the
program reports that the pendant Stop is needed. No blind retry is performed.

The executor moves from the centre to the first raster corner in one-joint
steps. It then snakes Wrist 3, steps Wrist 2, and advances Base. It retraces the
same grid at the end rather than jumping back across the envelope. Default
spacing is 5° and stationary dwell is 3 seconds. There are 15,059 possible grid
observations, so full coverage can take many hours at these conservative speeds;
search exits early when both fresh targets are remembered. `--step-deg` accepts
1–15°; `--dwell-seconds` accepts 1–10 seconds. No overall time limit applies.

Every transition is planned and densely collision-checked before execution.
Search path constraints also bound interpolated motion, keeping the three
non-search joints within 0.001 rad of the centre. UR readiness, calibrated
geometry, exact continuous-joint endpoints, trajectory dynamics, measured
start, plan age and unchanged scene are checked again before each dispatch.
Long slow paths have a finite 100,000-sample validation budget; spacing remains
at most 10 ms rather than becoming coarser. Invalid/over-budget paths stop.

Camera frames continue to display during planning and motion, while detection
and target memory updates use stationary synchronized observations. Bottle and
marker need not be simultaneously visible. Their existing freshness, consistency
and movement-invalidation rules remain active. Motion outside the camera's view
cannot be detected, and this command deliberately stops after search: pickup
still requires live re-observation and the separate kitting workflow.

Execution events are stored in `tp_data/vision/search/execution_*.json`; successful
target memory is stored in `tp_data/vision/search/memory.json`. Cartesian and
velocity motion locks are held throughout the full search session.
The execution log retains the latest 10,000 visits with total/dropped counts to
bound memory during an indefinite search.

## Validation scope

Hardware-free tests cover complete sweep extents and reversible adjacency,
repeat-until-found policy, explicit Wrist 3 references, missing/changed collision
geometry, disabled collision checking, fixed-joint drift, consumed plans,
interpolated bounds, simulated action completion, action cancellation, and
recovery failure. These tests do not establish physical table/tool clearance.

On 2026-11-26 the combined velocity/vision/Cartesian suite passed 293 tests:

```bash
PYTHONNOUSERSITE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest \
  --import-mode=importlib -q \
  src/ur_velocity_tp/test src/ur_vision_tp/test src/ur_cartesian_tp/test
```

The real installed MoveIt smoke test uses only synthetic states in isolated
DDS domain 98 on localhost. It starts robot_state_publisher and MoveIt, never
the hardware driver, and sends no trajectory execution or gripper requests:

```bash
ROS_DOMAIN_ID=98 ROS_LOCALHOST_ONLY=1 PYTHONNOUSERSITE=1 \
  python3 src/ur_vision_tp/test/offline_scene_integration.py
```

It passed the production scene-install command (approval remained false),
current/search-centre checks, 45 sampled sweep states, joint recovery planning
from the recorded random pose, a path-constrained 5° step, and deliberate
table-collision rejection. The sampled states do not establish validity of all
15,059 views or every transition; live execution independently checks each path.
Saved reports are in `tp_data/vision/search/validation/`.

### Faster search experiment (2026-11-26)

`run` now defaults to 15-degree grid spacing (845 grid views), velocity and
acceleration scaling 0.04, independent acceleration cap 0.2 rad/s², and 1.2-second
stationary dwell. Accepted but unconfirmed detections extend the dwell up to four
seconds to collect the unchanged twenty-frame stability evidence. Raw appearance
candidates alone do not extend it. Every segment still goes through MoveIt and
interpolated collision/dynamics checks. These settings are an experiment, not a
measured hardware cycle-time or industrial reliability claim. Override with
`--step-deg 5 --speed-scale .01 --dwell-seconds 3` for the previous slow settings.

The stationary camera window shows decoded marker outlines, cap candidate boxes,
confirmation sample counts, and rejection reasons. A candidate box does not
mean a valid grasp pose. Partial/undecoded markers never authorize placement.

Optional single-invocation handoff:

```bash
ros2 run ur_vision_tp kitting-search run --view --pick-place --execute
```

Search must finish successfully before the existing upright kitting entry point
is called. Search nodes and locks are released first. The horizontal taught recipe
is used, the bottle is re-observed live against fresh search memory, and the
existing MOVE confirmation is retained. If the final search view cannot see the
bottle, or memory has expired, that re-observation fails closed; autonomous
return-to-bottle-view recovery is not implemented. The existing kitting transfer
uses velocity control and does not inherit MoveIt collision checking from search.
Do not treat this optional handoff as a collision-checked whole-task planner.

### Continuous sensor processing during search

Search `run` owns a dedicated single-threaded ROS executor for its RGB,
CameraInfo and joint subscriptions. It continues servicing callbacks while the
foreground plans, validates trajectories, waits for confirmation, or processes
vision. Only that executor spins the search reader. Its callback exceptions are
forwarded to the existing stop/cancel path, and it is joined before reader
teardown or the optional kitting handoff. Sensor timestamp tolerances are
unchanged; errors now report the measured age in milliseconds.

Hardware-free regression:

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
ROS_LOG_DIR=/tmp/ur-search-camera-test-logs ROS_DOMAIN_ID=98 ROS_LOCALHOST_ONLY=1 \
  PYTHONNOUSERSITE=1 python3 src/ur_vision_tp/test/offline_search_camera_integration.py
```

This publishes synthetic images on `/offline_search/*` only. It checks that a
foreground pause does not stall camera acquisition, and that stopping the
publisher still makes timestamp validation reject the stream. It does not
connect to a robot driver or send motion/gripper commands.

Search marker confirmation now fits both IPPE alternatives against the known
horizontal marker plane before deciding whether position is ambiguous. Similar
unconstrained PnP reprojection scores alone no longer discard a front-facing
marker. The 1.5-pixel fit gate, 20-mm fit displacement gate, 3-mm ambiguity gate,
and twenty-frame stability checks remain. The stationary overlay is no longer
overwritten by the raw motion preview. Rejection counts distinguish no decoded
marker (including actual visible IDs) from failed pose fitting and missing cap
appearance. A recent raw stationary frame is saved at `memory.latest.png` next
to the selected memory output for diagnosis; it is not motion authorization.

Once a metric-valid bottle observation is available together with a metric-valid
or freshly remembered marker, search now latches a stationary confirmation hold.
No further raster moves are requested. Twenty-frame stability remains required
before handoff. If it cannot be achieved within eight seconds, the session stops
with a confirmation error instead of resuming the sweep or authorizing a grasp.
The execution log now includes the last detection/confirmation state, sample
counts, confirmed roles and rejection counts.

### Search centre update, 2026-11-30

The default `run`, `model-scene`, and `plan-raster` centre is now
`tp_data/vision/search/views/table_centre_pendant_20261130.json`, from the user's
pendant photograph: Base 90°, Shoulder -120°, Elbow 40.01°, Wrist 1 -30°,
Wrist 2 -90°, Wrist 3 90°. The previous 20261117 file is preserved. The new
centre and unchanged full sweep pass offline joint-limit checks. Camera optical
axis at the centre is approximately [0.0294, 0.3396, -0.9401] in base_link.
These FK results do not approve a recovery path or collision-free sweep; run a
fresh live MoveIt preview before execution. Existing collision geometry/contracts
are not silently rewritten or reapproved by this centre update.

### Default base-only search and bottle-view return (2026-11-30)

`kitting-search run` now defaults to `--search-mode base`. Recovery still uses
joint-space planning to the new taught pose. During search, only the base moves
through the existing ±90° range (0..180°); the other five joints are constrained
within 0.001 rad of the taught values along each planned segment. At 15° spacing
there are 13 grid views. `--search-mode raster` explicitly restores the former
three-joint raster.

Target observations remain independent. A cap appearance observed before the
marker stores the observation joints and bounded pending image geometry; it
cannot authorize a grasp. Once the marker plane is confirmed, the executor can
return to the saved cap view and collect fresh metric bottle observations. With
`--pick-place`, a bottle confirmed from an earlier view is revisited before the
handoff, freshly confirmed, and compared against its remembered position (6-mm
gate). No further search sweep moves are made during this final observation.
Failed return/confirmation aborts the session; it does not actuate the gripper.
Search locks and nodes are released before existing kitting starts. Existing
SEARCH and MOVE confirmations, freshness gates, and the velocity-controlled
kitting route's requirement for a clear physical path remain.

With driver, camera and MoveIt already running:

```bash
source install/setup.bash
PYTHONNOUSERSITE=1 ros2 run ur_vision_tp kitting-search run --execute --view --pick-place
```

The camera hardware must produce frames. This change does not repair USB frame
timeouts or provide collision avoidance for the existing velocity-controlled
pick/place transfer.

### Search feedback and collision-service pipeline (2026-11-30)

A recorded 92.4-second run contained about 12 seconds of planned motion and
stopped after separately confirming both targets with `Measured state or UR
heartbeat lost during search`. The search robot node now owns a continuous ROS
executor after initial model/readiness discovery, independently of foreground
vision. Its wait/spin methods poll that executor without spinning the same node
twice; TF catch-up uses those same methods and snapshots joint-history iteration.
Freshness limits are unchanged. Executor teardown precedes node teardown.

MoveIt state-validity requests are now pipelined in a bounded window of eight.
Trajectory validation, interpolation sample density, joint limits, scene binding,
pre-execution revalidation, and fail-on-any-invalid-state behavior remain. Queued
read-only futures are canceled on failure. No motion requests are pipelined.
The isolated real-MoveIt integration test passed all 13 base poses and recovery
and constrained-sweep plans; one base trajectory checked 335 collision samples in
approximately 0.18 seconds. This is offline validation throughput, not measured
hardware cycle time. Evidence:
`tp_data/vision/search/validation/20261130_collision_pipeline_offline_report.json`.

### Transfer and final return (2026-11-30)

The `above_place` transfer segment alone now permits 12.5 mm/s Cartesian feedback
and 0.095 rad/s joint speed, versus the previous 10 mm/s and 0.08 rad/s. Joint
acceleration (0.15 rad/s²), jerk (0.75 rad/s³), orientation rate, convergence,
workspace, joint-limit prediction, watchdog and feedback freshness gates remain.
The 0.095 cap stays below the configured velocity watchdog's 0.10 cap. All other
segments keep their previous speeds. The application does not promise a 25%
whole-task time reduction; speed caps and route/robot geometry determine timing.

A successful combined search/kitting command now runs `--return-only` after
release, retreat and controller restoration have all succeeded. Return uses the
same fresh-start MoveIt path/scene validation to the selected search centre, and
exits without another sweep or gripper I/O. Kitting failure skips return. Direct
CLI sessions request RETURN; the dashboard Start action authorizes this exact
additional prompt within the same run. Dashboard completion is reported only
after return succeeds. MoveIt checks the installed static scene; objects such as
the placed bottle must remain physically clear of the recovery/return route.
No physical grasp/release sensor or automatic obstacle mapping is added.
