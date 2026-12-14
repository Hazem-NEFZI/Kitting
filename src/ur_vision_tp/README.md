# UR3e RGB vision milestone

The setup is a wrist-mounted RealSense D435 (eye-in-hand), UR3e and ROS 2
Humble. The gripper was removed for the calibration/control tests. The project
uses RGB only. The package includes RGB acquisition, ArUco measurements,
offline hand–eye calibration, read-only tracking and velocity previews.

**`vision return-view` is a separate real-robot motion command** that requires
interactive `MOVE` confirmation. Track, snapshot, detect and preview do not
command the arm. The return-view loop uses RGB pose feedback, the calibrated
camera mounting transform and the watchdog joint-velocity controller, without
MoveIt. It is intended for the bounded first hardware test described below.
Deep learning and grasping are not implemented. Factory CameraInfo intrinsics
remain unverified independently, and sensor residuals are not physical accuracy.

## Build and inspect prerequisites

```bash
cd ~/ros2_tp_ws
source /opt/ros/humble/setup.bash
colcon build --packages-select ur_vision_tp --symlink-install
source install/setup.bash
ros2 run ur_vision_tp vision doctor
```

This PC already has RealSense ROS driver 4.57.7, OpenCV 4.5.4 with ArUco,
`cv_bridge`, NumPy, and ROS 2. `pyrealsense2` is not required: acquisition uses
the installed ROS driver. Keep the system OpenCV/cv_bridge combination rather
than installing another OpenCV distribution over it. Both legacy and modern
OpenCV ArUco APIs are supported by the detector.

## First real-camera test: no robot movement

Connect the D435 over USB. Do not start a second camera driver if one already
owns it. Camera acquisition needs neither MoveIt nor the UR driver.

Terminal 1:

```bash
cd ~/ros2_tp_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=30 ROS_LOCALHOST_ONLY=0
ros2 launch ur_vision_tp rgb.launch.py
```

This requests 640x480 RGB at 30 Hz and explicitly disables depth, infrared,
RGBD, point clouds, depth alignment, and motion sensors. It includes only the
RealSense launch. For another supported profile use, for example,
`color_profile:=1280,720,30`. Check the actual resolution/rate in the next step;
a device/driver may substitute a supported profile. Intrinsics depend on the
selected profile. The RGB camera's optical TF is not a hand-eye calibration.

Terminal 2:

```bash
cd ~/ros2_tp_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=30 ROS_LOCALHOST_ONLY=0
ros2 run ur_vision_tp vision check
ros2 run ur_vision_tp vision snapshot
```

`check` observes several seconds of timestamp-matched RGB/CameraInfo messages
and prints measured FPS, maximum inter-frame gap, optical frame, K, and D.
It rejects stale timestamps, invalid intrinsics, RGB/info dimension or frame
mismatches, cropped/binned calibration, and invalid image payloads. `snapshot`
saves an image and metadata into a new directory printed as
`capture_directory`, under `~/ros2_tp_ws/tp_data/vision/captures/`.
All commands are bounded by a timeout; disconnected cameras do not wait forever.
For a differently named existing driver use `--image-topic` and `--info-topic`.

Neither a passing stream check nor a marker measurement verifies robot reach,
collision clearance, independent metric accuracy, or visual control stability.

## Marker baseline

Generate a marker with an intentional surrounding white margin:

```bash
ros2 run ur_vision_tp vision marker
```

Print `~/ros2_tp_ws/tp_data/vision/marker_0.png` flat on matte paper. **Measure
the physical black-square side**, excluding the white margin. A PNG does not
have a guaranteed printed physical size; printer scaling changes it.
Put it in the camera view while the robot remains stationary, then run
`vision snapshot` again. Using the exact printed capture directory:

```bash
ros2 run ur_vision_tp vision detect /absolute/path/to/capture_directory
```

That detects corners and IDs without claiming metric depth. Once the side is
measured, add its measured length, for example **only if it measures 80 mm**:

```bash
ros2 run ur_vision_tp vision detect /absolute/path/to/capture_directory --marker-size-mm 80
```

Each run saves `annotated.png` and `detections.json` in a new detection
subdirectory. It verifies the capture image checksum before processing.
Metric pose uses raw K/D, the measured marker side, and IPPE-square PnP;
no RealSense depth is read. It reports positive-depth candidates and their
point reprojection RMS. A planar marker can have ambiguous pose solutions;
the lowest reprojection candidate is not automatically trusted for motion.
Use multiple views/board geometry and independent validation before control.

Detection first uses the standard ArUco threshold profile. If no valid code is
found, it tries one bounded frame-shadow profile (threshold constant 15,
polygon accuracy 0.05). Dictionary/error-correction checks remain enabled,
and each detection records `detector_profile`. A real D435 image of a marker
in a wooden frame is retained as a regression fixture in `test/data`.

`T_camera_marker` maps marker-frame coordinates into the RGB optical frame.
It is **not** a robot-base target. No hand-eye transform is fabricated or
published. Existing evidence is never silently overwritten.

## Tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 colcon test --packages-select ur_vision_tp
colcon test-result --test-result-base build/ur_vision_tp --verbose
```

Tests use synthetic RGB projections and timestamps, not a connected camera.
See `docs/project_review/PROJECT_REVIEW.md` at the workspace root for the
requirements mapping, existing TP evidence, proposed industrial application,
and work still needed for the complete project.

Sources: [RealSense ROS wrapper](https://github.com/realsenseai/realsense-ros),
[OpenCV ArUco](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html),
[OpenCV calibration and PnP](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html).

## Offline hand–eye calibration

The framed marker was remeasured on 2026-10-20: its **outer black square is
79 mm**, excluding the white margin and wooden frame. The earlier 100 mm
assumption is superseded by `tp_data/vision/target.json`.

With the ROS/workspace environment sourced, run from the workspace root:

```bash
PYTHONNOUSERSITE=1 python3 tools/calibrate_handeye.py
```

`PYTHONNOUSERSITE=1` selects the compatible Ubuntu NumPy/SciPy packages instead
of the user's NumPy 1.26 installation paired with Ubuntu SciPy 1.8.
The tool reads the 15 recorded stationary poses (using the pose 3 and 7 retries).
It never plays bags or connects to robot command interfaces. It checks exact
image/CameraInfo timestamps, joint coverage and nearest samples within 5 ms,
stationarity, duplicate IDs, and unchanged intrinsics. It samples up to 21
frames per pose and gives every robot pose one aggregated observation.

Both planar IPPE branches initialize the fit. Pose-level RANSAC and robust
image-space optimization estimate `T_tool0_camera` and the fixed board pose
while retaining the measured marker size and factory K/D. Every output uses:

```
T_base_marker = T_base_tool0 @ T_tool0_camera @ T_camera_marker
```

The camera frame is `camera_color_optical_frame`, not `camera_link`. The robot
frame is factory-calibrated `tool0`, not an arbitrary pendant TCP. The solver
rejects datasets without rotation about at least two axes. Leave-one-pose-out
fits are initialized only from their training poses. A 5 px held-out RMS
screen is an engineering diagnostic, not a physical accuracy certification.
Reports retain rejected poses and never approve robot motion automatically.
A new independent pose must be evaluated with the saved transforms frozen.
Do not move the marker or camera mounting between collection and validation.

Method conventions: [OpenCV hand–eye and PnP documentation](https://docs.opencv.org/4.5.2/d9/d0c/group__calib3d.html).

## First live tracking test (stationary robot)

```bash
source ~/ros2_tp_ws/install/setup.bash
PYTHONNOUSERSITE=1 ros2 run ur_vision_tp vision track
```

The 10-second read-only test subscribes to RGB, CameraInfo and measured joints.
Keep the robot and marker stationary. The current defaults select the saved
79 mm calibration and its passing independent validation. Override them with
`--candidate` and `--validation` when using a different calibration dataset.
There are no robot command publishers or controller switching calls.

It reports the marker centre in `base_link`, using timestamp-matched joint FK
and `T_base_tool0 @ T_tool0_camera @ T_camera_marker`. Both planar alternatives
are saved; the displayed estimate uses the lowest reprojection error. The
fixed board reference is used only to report a discrepancy, never to replace
the measured position. A successful test writes a unique JSON report beneath
`tp_data/vision/tracking`. Position variation and reference discrepancy are
internal diagnostics, not measured physical accuracy. This command does not
implement visual servoing or authorize movement.

## Read-only PBVS velocity preview

The desired RGB view from 2026-10-21 is stored in
`tp_data/vision/desired_views/20261021T083052.json`. It includes its source image
checksum, factory intrinsics, measured 79 mm marker size, both IPPE candidates,
and the hand–eye file checksum. This first reference selects the lower
reprojection-error branch; planar pose ambiguity remains a measurement limitation.

```bash
source ~/ros2_tp_ws/install/setup.bash
PYTHONNOUSERSITE=1 ros2 run ur_vision_tp vision preview
```

Keep the arm and marker stationary while the command runs. It reports visual
pose error and **unsmoothed proposed** joint velocities for 10 seconds. It never
publishes those velocities or switches controllers. First run it at the desired
view, where errors should be near zero. It uses RGB-derived marker poses, the
calibrated mounting transform and measured joint FK/Jacobian; it does not use
MoveIt. The full transform chain accounts for the camera-to-tool offset.

For a stationary marker, the desired tool pose is computed as:

```
T_base_tool_desired = T_base_tool_current @ T_tool_camera
                     @ T_camera_marker_current
                     @ inverse(T_camera_marker_desired) @ inverse(T_tool_camera)
```

The base-frame tool position/orientation errors feed the existing damped
Jacobian feedback with a proposed joint-velocity norm cap of 0.02 rad/s. The
proposal is zero inside 1.5 mm / 0.5 degrees, outside the first-test envelope of
30 mm / 10 degrees, or if the two planar reprojection RMS scores differ by less
than 0.5 px. These are preview bounds, not a validated hardware control loop.
The JSON report preserves all measured alternatives, errors and proposed values.
Do not connect this display-rate, stationary-only preview directly to a velocity
controller; actual execution still requires camera-loss handling, smoothing,
watchdog timing and motion guards integrated into a dedicated control loop.

### Stationary preview corner stabilization

The initial single-frame preview showed intermittent orientation noise despite
stable marker XYZ. Because the camera rotates about a target roughly half a
metre away, sub-degree orientation errors can produce several millimetres of
apparent camera/tool correction. The preview now estimates the current marker
pose from the median corners of nine recent distinct frames (at most 0.8 s old).
It rejects transient corner outliers and requires at least six corner-frame
inliers. A gap above 0.2 s clears the window; marker loss or measured arm movement
also clears it. Time-coverage waiting alone does not reset valid recent frames.

Raw corners, raw poses, raw proposed corrections and filtered results are saved
for comparison. The desired view and physical tolerances are unchanged. No
reference position is substituted for a measurement. A persistent corner shift
is retained. Aggregated reprojection RMS above 2.5 px blocks the proposal. This
window is intended only for the stationary preview, not a moving-arm controller.

## Bounded return to the saved view (REAL ROBOT)

```bash
PYTHONNOUSERSITE=1 ros2 run ur_vision_tp vision return-view
```

This is a separate **motion** command. It prints the measured visual correction
and requires an interactive `MOVE` before switching controllers. Use only with
the original fixed marker and unchanged camera mounting, visible marker, clear
return path and pendant available. Preview and track remain subscription-only.

The loop continuously estimates the marker from RGB and computes the desired
tool pose; MoveIt is not used. Each marker observation is transformed to base_link
with joint FK interpolated at the image timestamp. A nine-observation robust
window estimates the fixed board in base_link, so moving-camera corners are
never averaged directly. The initial fixed-board estimate is not taken from
the hand–eye training reference. The loop reuses the watchdog velocity controller,
checks its joint order, verifies the active calibrated robot geometry and TF,
and uses the existing acceleration/jerk-limited velocity profile.

First-test bounds: 0.02 rad/s per joint, 0.08 rad/s² acceleration,
0.4 rad/s³ jerk, initial/ongoing correction <=30 mm / 10 degrees,
total tool travel <=40 mm / 12 degrees, joint excursion <=15 degrees, timeout 90 s. No axis fallback.
It stops for unavailable valid visual feedback above 120 ms, timing overruns,
UR safety/program/I/O faults, invalid measured joints, joint/workspace limits,
fixed-board estimate drift above 5 mm / 2 degrees, growing error or 12 s without
progress. It does not provide collision avoidance. Termination requires ten
fresh visual observations within 1.5 mm / 0.5 degrees and 2 px corner RMS while
speed has settled; a further stationary check uses 2.5 mm / 0.8 degrees / 3 px.
These are sensor-based estimates, not externally measured robot accuracy.

Every exit after a controller-switch attempt sends zero and attempts to restore
the trajectory controller. A restoration failure reports that pendant Stop is
needed. The hardware watchdog separately zeros expired commands. Execution
reports are stored under `tp_data/vision/tracking/*_return_view/`.

The closed-loop geometry/direction is covered by synthetic checks. An offline
UR3e model simulation of a -5 degree elbow displacement converged within the
configured tolerances. Actual camera/driver scheduling and physical motion
still require the supervised first hardware test.

After the interactive `MOVE` prompt, the execution command discards the old
image/info/joint-history buffers and reacquires fresh coverage. An image whose
joint bracket spans more than 10 ms is skipped rather than interpolated across
or treated as an immediate fatal startup error. No joint extrapolation is used.
During movement, failure to obtain fresh valid feedback within 120 ms still
stops execution. This specifically handles the callback gap caused by terminal
confirmation and does not change velocity, acceleration or jerk limits.

## Camera/joint pipeline check before repeating a stopped movement

```bash
PYTHONNOUSERSITE=1 ros2 run ur_vision_tp vision check-feedback
```

This command keeps the trajectory controller active, never switches controllers
and never sends joint commands. It runs the same live marker/joint/board
estimation pipeline for ten seconds, reporting valid updates, worst update gap,
and stale-feedback checks. A failure must be investigated before another motion
attempt. The same calibration, joint and readiness checks apply at startup.

The execution reader retains eight matched image/CameraInfo pairs. It selects
the newest unprocessed image already covered by measured joints; a newer image
waiting for its joint bracket stays pending. This prevents continually chasing
the newest camera frame and dropping a usable older one. Images older than
120 ms are never selected, the 10 ms joint interpolation limit is unchanged,
and the accepted image's actual timestamp is also checked for freshness.
Execution reports include synchronization and estimator diagnostics.

### Camera delivery and bounded reliable subscriptions

All vision readers now default to `--camera-qos reliable`, with a volatile,
five-message queue. The camera publisher must offer reliable delivery. For an
explicit best-effort publisher, use `--camera-qos best_effort`. Reliable delivery
is not proof of timely delivery: the execution path still rejects image ages
above 120 ms and joint interpolation gaps above 10 ms.

A single read-only comparison measures both subscription modes sequentially,
12 seconds each after discovery. It records raw image delivery, CameraInfo,
matched pairs, arrival gaps, timestamp gaps and age, including stream failure
at the end of the observation. No robot node or command publisher is created.

```bash
PYTHONNOUSERSITE=1 ros2 run ur_vision_tp vision transport-check
```

Results are saved under `tp_data/vision/captures/*_transport_check/transport.json`.
A passing transport test still requires `vision check-feedback` with the selected
QoS before a supervised return-view test. Neither check proves future continuity;
the runtime stop remains enabled. `vision check` now reports effective FPS in
addition to the median-interval rate, which can hide dropped frames.

### Shared preview and return estimator

`vision preview` now runs the same `VisualFeedback` estimator as `return-view`.
It reads robot state and camera observations, without switching controllers or
publishing motion commands. It requires the robot readiness checks used by
execution. The desired image corners and live observations are fitted with the
same robust reprojection objective; the original desired IPPE pose remains a
seed and is never overwritten in the saved file. An image that matches the
reference while its inferred 3D correction is large blocks movement. Increasing
image error also stops a return. These checks do not replace physical validation.

Offline regression covers the actual saved desired corners, zero correction for
matching observations, and the return direction after simulated positive X/Y/Z
camera translations. The old stationary tracking preview remains internal legacy
code and is no longer dispatched by the CLI.

### Experimental IBVS proposal (read-only)

`vision ibvs-preview` computes a damped image-Jacobian velocity proposal from
four undistorted marker corners. The camera velocity mapping includes the
camera-to-tool rotation and translational mounting offset. Approximate depth
comes from the median positive-depth planar pose candidates; orientation is
not used as a target error. Assumes a rigid, stationary marker and stationary
robot during this initial preview. A numerical finite-difference regression
checks all six Jacobian columns and the error descent direction.

```bash
PYTHONNOUSERSITE=1 ros2 run ur_vision_tp vision ibvs-preview
```

This command creates camera and joint subscriptions only. It never switches
controllers or publishes robot commands. The 0.02 rad/s proposal norm cap is
not a validated execution controller. Physical IBVS execution is not enabled;
validate fresh measurements and proposed directions before adding it. PBVS
return-view remains a separate, explicitly confirmed experimental method.

### Supervised experimental IBVS return

`vision ibvs-return` now provides bounded execution through the same watchdog,
controller restoration, joint/workspace checks and velocity smoothing used by
PBVS. It requires interactive MOVE confirmation. Maximum initial image error is
20 px, command norm 0.02 rad/s, and image freshness 120 ms. Final success requires
an image error at most 2 px; it makes no claim of millimetre pose accuracy. If the
initial image is already within 2 px, it returns without switching controllers.
Travel and joint excursion guards remain enabled. This integration still needs
supervised physical validation. Earlier text describing IBVS as preview-only
refers to its initial implementation.

### IBVS loss terminates the current attempt

During IBVS execution, missing accepted camera feedback beyond 120 ms causes an
immediate zero command followed by the existing zero-and-controller-restoration
cleanup. The result reports `stopped_feedback_lost`, `target_reached: false`,
`automatic_resume: false`. Restoring visibility does not resume that attempt.
Other safety or control errors retain their existing stop behavior. This is an
attempt termination, not a safety-rated holding controller or active search.
Stationary visibility reacquisition and moving loss-stop behavior require
separate tests; never enter the arm workspace to obstruct the camera.

### Confirmed gripper TCP (2026-11-10)

The user confirmed pendant `Pince_OnRobot`: translation (0,0,152.72) mm,
rotation vector (0,0,0) rad, relative to the zero-tool reference. Saved in
`config/grasp_tcp.json` with its provenance; not independently measured here.
The teacher confirmed payload 1.130 kg, CoG (-8,27,24) mm for the complete
assembly. Payload is configured on the pendant, not changed by this launch.

```bash
PYTHONNOUSERSITE=1 ros2 launch ur_vision_tp grasp_tcp.launch.py
```

This publishes only `tool0 -> grasp_tcp` into TF. Start exactly one publisher
for that child frame. It neither activates a pendant TCP nor controls the arm.
Existing motion commands continue to refer to tool0. The camera calibration
continues to map optical camera coordinates into tool0.

Pure geometry helpers in `tool_geometry.py` provide base/grasp pose composition,
conversion from desired grasp pose to desired tool0 pose, and the correctly
shifted geometric Jacobian. Tests include all six calibrated UR3e joint columns
against finite differences. Grasp/approach execution is not enabled by adding
this frame. Collision geometry, actual grasp point accuracy and object-dependent
finger contact positions must still be validated before pick-and-place.

### Preliminary bottle localisation — read only

The sanitizer bottle is a temporary development object, not a final application
selection. Reported dimensions: total height 128 mm, cap diameter initially
reported 26 mm, cap height interpreted as 25 mm (not independently verified),
body/base diameter 45 mm. Mass 30–50 g is an estimate; bottle nearly empty.
Neither those dimensions nor the cap attachment establish a valid grasp.

```bash
PYTHONNOUSERSITE=1 ros2 run ur_vision_tp vision bottle-localize
```

Subscribes only to RGB, camera information and measured joints. Matches robot
pose to the image, uses the factory robot model hash and saved hand–eye transform,
and reports an approximate cap-top centre in base_link. Uses known cap diameter
and undistorted ellipse major-axis size under weak perspective; rejects axis
ratios below 0.8. It uses no depth stream. Diameter must correspond to the actual
segmented cap boundary. Systematic bias, table plane, yaw, contact height and
collision clearance remain unverified. Small stationary scatter measures only
repeatability, not accuracy. Results never authorize a grasp or generate an arm
trajectory. Hand–eye calibration and current servo target are not modified.

### Vision-initialized bottle kitting (experimental, supervised)

Wrist update: `kitting run` now precomputes local inverse-kinematics targets
with wrist_2_joint exactly -90 degrees, retaining the taught grasp TCP positions
while seeking fingers vertically downward and allowing yaw to vary. The old
taught tilt is not held. No target is used unless FK verifies <=0.5 mm TCP error
and <=5 degrees from vertically downward. This can reject
targets that were reachable without the joint constraint. It is not collision
checking or proof of path reachability. Before pickup closure and supported
placement release, and throughout their gripper dwell, measured Wrist 2 must be
within -90 +/-0.5 degrees or execution stops.
Measured finger tilt must also remain within 5 degrees of downward
during the contact actuation and dwell. The initial empty-gripper opening
is separate. Transit still uses the existing Cartesian feedback controller;
Wrist 2 is NOT locked throughout transit. Local IK joint solutions are preflight
targets, not direct joint trajectory commands. These changes need supervised
hardware validation; run the default read-only preview first. Other robot
commands, such as `servo move-xyz`, do not inherit this constraint.

`ros2 run ur_vision_tp kitting` is a single-command sequence after one-time
contact teaching. Each run detects both the 26 mm cap and marker 0 (79 mm),
using synchronized stationary RGB/joints and the saved hand–eye calibration.
It then runs a fixed route through the existing watchdog velocity controller.
Kitting reconstructs the undistorted cap contour on a plane 122 mm above the
observed marker plane (128 mm upright bottle minus 6 mm marker support). It fits
a circle with deterministic RANSAC and robust refinement, checking a 22..30 mm
diameter, at least two-thirds contour consensus within 1.5 mm and overall 90th
percentile radial error <=2 mm. This known-plane model replaces the earlier
near-frontal apparent-size gate and 40 mm depth-disagreement gate; size-only
depth is now diagnostic. These millimetre checks describe reconstructed contour
fit, not independent robot accuracy. The 6 mm temporal spread check remains.
This assumes known geometry, not independently recovered object height.
The standalone `bottle-localize` command retains its original size-only method.
Old scans/recipes must not be mixed with this geometry method; reteach using a
new scan. These constants apply only to this development bottle/support.
This is vision-initialized open-loop manipulation, **not continuous visual
servoing**, autonomous grasp verification, or a completed project comparison.
No hardware execution of this new routine has been validated.

A stored contact offset replaces the manual Y/Z corrections used in the first
successful supervised trial. Do not infer it from chat, screenshots or the TCP
name. Both objects must remain upright/flat on their original supports; marker
orientation is not used to rotate the grasp. Keep the original fingers, cap,
TCP and calibration. Changing support heights or grasp geometry requires
reteaching. Only the bottle and marker's horizontal positions may vary.

One-time teaching, with an empty gripper at a clear observation posture:

```bash
ros2 run ur_vision_tp kitting scan --output /tmp/kitting_reference.json
```

This is read-only and requires cap and marker visible together. Without moving
the bottle or marker after that scan, use the supervised procedure to position
the open fingers at the successful grasp contact pose. While stationary:

```bash
ros2 run ur_vision_tp kitting teach pick --scan /tmp/kitting_reference.json
```

Then perform the supervised grasp and placement, keeping the marker fixed.
At the supported placement contact pose, before retreating, record:

```bash
ros2 run ur_vision_tp kitting teach place --scan /tmp/kitting_reference.json
```

Teaching only reads robot state and saves offsets; it sends no motion or I/O.
It asks for `TEACH` to affirm the contact and unchanged reference positions.
The recipe is saved under `tp_data/vision/kitting/recipe.json`. Default transit
clearance is 60 mm above the higher taught tool contact, and transfer is limited
to 300 mm. These are route geometry constraints, not collision detection.

Subsequent runs start with **empty open fingers**, the original orientation,
cap and marker visible, and all people outside the workspace:

```bash
# Read-only fresh detection and route preview:
ros2 run ur_vision_tp kitting run
# One MOVE confirmation for the entire experimental sequence:
ros2 run ur_vision_tp kitting run --execute
```

Execution scans again after confirmation and refuses scene/robot changes. It
opens output 1, raises vertically, approaches above the cap, descends to the
taught contact, closes output 1, lifts, transfers above the newly detected
marker, lowers to the taught support contact, opens, then retreats. Gripper
I/O uses the existing pendant thread: True closes at its configured settings,
False releases. A three-second guarded dwell is **not grip or support feedback**.
The operator must supervise and use pendant Stop on a failed grasp, slip or
unexpected contact. There is no force-based contact detection or collision
avoidance. The marker's 6 mm support height is represented by the taught place
offset, not a blind reversal of the lift distance.

No automatic retry, axis fallback, failure release, or automatic resume is
performed. Failures during arm execution command zero and attempt restoration
of the trajectory controller; the current gripper output is retained. Never
rerun with an object still held: startup explicitly opens the gripper. Execution
events are saved under `tp_data/vision/kitting`; completed motion does not imply
sensor-verified successful placement.

#### Optional visual correction above pickup

The completed open-loop implementation and taught recipe were copied to
`tp_data/vision/kitting/baselines/20261110_successful_open_loop/` before this change.
The default command retains its original behavior. Enable the experimental stage
explicitly:

```bash
# Read-only scene/route preview and display of alignment bounds:
ros2 run ur_vision_tp kitting run --visual-align
# Supervised whole sequence with visual alignment above pickup:
ros2 run ur_vision_tp kitting run --visual-align --execute
```

After reaching above_pick, the arm settles before collecting another synchronized
30-observation scene (at least 20 accepted). Cap and marker must both remain
visible from this closer view. The arm heartbeat, joints and program/safety
signals continue to be checked while observing. The controller watchdog holds
zero without an active motion command. Scan failure stops the routine before
pickup descent; it does not fall back to an earlier image or search blindly.

The correction compares the current measured grasp TCP against the fresh cap
centre plus the taught contact offset, at the original hover height. It updates
XY only, using up to three corrections of at most 5 mm each, and checks again
after every correction. Alignment tolerance is 2 mm XY; correction or apparent
cap displacement above 15 mm, cap-height change above 3 mm, destination movement
above 3 mm, or wrong hover height stops the attempt. All revised IK targets must
pass the existing wrist, tilt, workspace and position checks before descent.
Contact heights and destination are frozen from the preflight. No automatic
retry, release, or descent occurs after failed alignment. Events include the
fresh scene observations, XY error and correction attempts.

This is discrete stop-observe-correct feedback using geometric pose estimates,
not continuous IBVS or a validated hybrid controller. The transfer and final
descent remain open-loop with respect to images. Passing the default preview
checks the initial scene and route; it does not prove that both targets will
remain visible at the hover or validate the new feedback stage on hardware.
No new hardware test has been performed for this option. Supervise its first
execution with an empty gripper, clear full route, and pendant ready.

#### See the live camera

With the RGB driver already running, launch this in a graphical desktop terminal:

```bash
ros2 run ur_vision_tp vision view
```

A resizable 960x720 window displays the unchanged 640x480 camera stream. Green
outlines/crosses indicate cap candidates and blue outlines indicate decoded
markers. The header shows counts; it does not certify a valid pose or executable
grasp. No robot command publishers, controller services or gripper calls are
created. Q/Esc or closing the window exits; a five-second stream loss stops the
viewer. Display scaling does not alter camera intrinsics or increase field of
view. Fully visible off-centre caps are processed with the known-plane contour
method; cropped/occluded caps, severe reflection and nearly edge-on planes may
still be rejected. A fourth bounded ArUco threshold profile (window max 91,
constant 15) handles some unevenly lit saved marker images without changing
dictionary error correction or bypassing pose validation.

For evaluating plane-normal jitter with a marker confirmed flat on a horizontal
table, `kitting run --visual-align --horizontal-plane` fits translation/yaw while
fixing the marker normal to base +Z. Reprojection error must remain <=1.5 px;
large fit displacement is rejected. Full execution requires a recipe taught with
this same plane model; old contact teaching cannot be silently reused for it.
It uses a physical table assumption;
it is not an independent measurement that the table is horizontal.

For supervised contact revalidation, `kitting run --horizontal-plane
--approach-only --execute` opens an explicitly empty gripper, raises/approaches
above the pickup and stops, without descent, grip, transfer or release at a
contact. The routine prints a persistent reference-scan path for teaching and
restores the trajectory controller afterward. It may use the old recipe solely
to establish this noncontact hover. Keep both targets fixed after this scan.
Teach the new contacts into a separate recipe using the global
`--recipe ~/ros2_tp_ws/tp_data/vision/kitting/recipe_horizontal.json` option before
`teach pick --scan PATH` and `teach place --scan PATH`. Mixing plane modes in a
recipe is rejected. Full execution requires both contacts taught under that
mode, plus the usual explicitly confirmed and supervised run.

Hover coverage update (16 November): visual-align preflight now projects target
outlines through the calibrated camera mounting transform. It searches up to
120 mm additional hover height and wrist-3 seed alternatives of 0/+/-30/+/-60
degrees, retaining IK/workspace checks and freezing contact positions. Selected
height/yaw and pixel bounds are printed for review; a changed selection after
confirmation stops the run. These projections do not establish collision clearance.
For horizontal-table mode, the initial scan still requires cap and marker; hover
alignment then observes the cap using the fixed preflight horizontal marker plane.
The marker MUST remain stationary; movement of an unseen marker cannot be detected.
Other modes still require both targets at hover. No stale cap image is substituted:
current cap contours and synchronized measured joints remain mandatory. Records
label the marker position as preflight_fixed_plane rather than a live detection.
On the captured failed run, an offline replay found a view with +20 mm hover and
-30 degree wrist-3 seed adjustment that predicted the full cap within a 12 px image
margin. It still needs live preview and supervised hardware validation.

Alignment IK recalculation now runs in a numeric worker while the main thread
continues ROS callbacks, zero velocity and robot-state checks. It rechecks fresh
streams/controller readiness before using the result. Measured movement above
0.002 rad or a 30-second planning timeout aborts. This fixes the observed
stale-joint-state stop after an otherwise accepted 1.54 mm alignment measurement;
the stale-state threshold itself is unchanged.

### Separate lying-bottle → upright development workflow

The upright `kitting` recipes do not support a bottle on its side. The separate
`lying-bottle` entry point is a **read-only, manually annotated geometry prototype**.
It does not execute pickup, roll the wrist, actuate the gripper, or modify either
existing recipe. There is intentionally no `--execute` option yet.

Keep the bottle, robot and face-up 79 mm marker 0 stationary and visible. Measure
the cylindrical body outside diameter (not the 26 mm cap). Run, replacing `40`
with that measurement in millimetres:

```bash
source ~/ros2_tp_ws/install/setup.bash
PYTHONNOUSERSITE=1 ros2 run ur_vision_tp lying-bottle --body-diameter-mm 40
```

The synchronized camera image freezes. Click the **centre of the cap's outer end
face**, then the **centre of the bottom end face**; Enter accepts, right-click
resets, Esc cancels. These are centres of the circular end faces, not the top
silhouette edges. If a face centre cannot be located, cancel and use another
stationary view. Reports, original and annotated images are saved under
`tp_data/vision/lying_bottle/<timestamp>/`.

The prototype assumes the body rests level as a cylinder on the same horizontal
table as the marker: axis height = marker Z − 6 mm + body radius. It reconstructs
two rays at that height, checks their distance against the 128 mm measured length
(15 mm development tolerance), and reports the bottom-to-cap axis and the object
rotation that would make this axis point up. Override dimensions using
`--length-mm` / `--marker-support-mm` only with measured values. A tapered or tilted
bottle needs a different support model. Axial roll is unobserved; the report is
not a full six-degree pose or a valid motion recipe.

Next development stages: validate annotated geometry on actual camera views,
automate bottle/cap endpoint detection, validate a side-lying grasp with the
installed finger span and table clearance, then plan the held-object turning
sweep, upright destination pose, IK and visual feedback. The 37 mm opening and
Wrist 2 contact requirement must be checked for this new grasp. A 90° object
rotation alone does not specify a safe robot path.

Offline cap-grasp/reorientation feasibility preview (no ROS commands):

```bash
PYTHONNOUSERSITE=1 ros2 run ur_vision_tp lying-plan \
  --scene ~/ros2_tp_ws/tp_data/vision/lying_bottle/1794824942063277971/geometry.json \
  --cap-length-mm 25
```

The user measured cap axial length 25 mm and selected a cap grasp because the
body cannot fit the mounted opening. This study uses a 26 mm cap, required opening
30 mm, grasp at cap mid-length, six 15° turning samples, and an upright place pose
with the bottle bottom on the marker plane. It compares both jaw-axis conventions
and their 180° reversals, with fixed Wrist 2 and diagnostic unrestricted Wrist 2.
Full-orientation local IK requires <=0.5 mm TCP and <=0.5° orientation errors;
position-only IK would not preserve the held bottle's direction. Failed local
solutions do not establish global unreachability.

The turning lift bounds a simplified bottle by a sphere around the cap grasp,
maintaining at least 30 mm bottle/table clearance. This excludes the gripper,
robot, cables, tray walls and other obstacles. The cap surface/table gap is about
7 mm in the saved scene; finger extension below the TCP is unmeasured. Tool jaw
axis and actual grasp TCP need physical validation. Reports under
`tp_data/vision/lying_bottle/plan_*/preview.json` are explicitly non-executable.

For the user's **table-supported tipping** demonstration, add `--table-supported`:

```bash
PYTHONNOUSERSITE=1 ros2 run ur_vision_tp lying-plan \
  --scene ~/ros2_tp_ws/tp_data/vision/lying_bottle/1794824942063277971/geometry.json \
  --cap-length-mm 25 --table-supported
```

This separate offline model starts with the same cap-centre grasp and samples
0..90° tipping every 5°. It keeps an ideal fixed contact at the initial lower
bottom rim; the bottle-bottom centre and cap follow rigid-body arcs around that
point. A cylindrical body envelope is tangent to the table throughout. The final
bottom centre shifts horizontally by one body radius relative to its initial
position. The upright bottle then lifts 60 mm and transfers to the marker, where
the computed bottom face centre rests on the marker plane. This is not a claim
that a real tapered bottle will pivot without rolling/sliding. No force control,
contact sensing, friction/stability validation or camera feedback is provided.
The report flags `contact_model_validated: false`. Finger clearance remains
unmeasured and no execution flag exists. The airborne model remains the default.

Saved-scene replay on 2026-11-16: fixed-Wrist-2 local IK rejected the approach for
all four tested jaw orientations. Diagnostic free-wrist reversed alternatives
passed through 45° tipping but failed at 50° (approximately 4.16 mm TCP and 1.88°
orientation errors). These are local-search failures, not proof of global
unreachability, and do not justify relaxing the acceptance guards or commanding
that partial path on the robot.

### Upright-bottle reliability trials

`kitting-trials` runs **one** existing supervised upright-bottle routine and saves
its outcome in a uniquely named trial folder. No automatic repeats or retries.
The default is a motion-free preview; `--execute` retains the normal interactive
`MOVE` confirmation and all existing guards. Only the bottle is implemented;
additional items will need validated object-specific detection and recipes.

With an empty gripper, upright bottle and flat marker visible, use:

```bash
source ~/ros2_tp_ws/install/setup.bash
PYTHONNOUSERSITE=1 ros2 run ur_vision_tp kitting-trials run --execute
```

After controller cleanup it asks whether pickup and upright placement succeeded,
and optionally asks for an independently measured horizontal placement error in
millimetres and notes. Blank means unknown; do not substitute the controller's
reported tool error for physical bottle placement error. Cycle measurement
`sequence_elapsed_s` includes initial opening, moves, gripper dwell, visual
alignment and controller cleanup; it excludes scan/planning/operator confirmation.
`run_elapsed_s` includes those startup/confirmation delays. A controller-completed
sequence is not automatically a successful physical grasp.

Begin with 10 supervised trials, changing bottle/marker positions within the
visible, clear working area between trials. Keep support heights, camera mount,
TCP and fingers unchanged. Avoid selecting only easy successful runs; retain
scan/planning failures and record their conditions. This is a development sample,
not a statistical reliability certification. Initial views, physical placements
and failures should be documented for later matched comparisons.

Each trial saves attempt metadata, `run.json` (including pre-motion failures),
and human observations when provided. Session `trials.csv` and `summary.json`
are regenerated under `tp_data/vision/trials/bottle_upright/`. Unknown physical
results are listed explicitly. Reported success fraction counts human-confirmed
completed successes over all execute-requested, non-cancelled attempts; missing
reports remain visible and never count as successes. Previews and cancellations
are excluded. View the summary without ROS or robot commands:

```bash
PYTHONNOUSERSITE=1 ros2 run ur_vision_tp kitting-trials summary
```

If observation entry was interrupted, use the printed trial ID:

```bash
PYTHONNOUSERSITE=1 ros2 run ur_vision_tp kitting-trials record \
  --trial TRIAL_ID --pick yes --place yes --placement-error-mm 3
```

Only enter a distance if measured. For later open-loop comparisons add
`--method open-loop` to `run`; this disables hover visual alignment, so review its
preview and use comparable starting conditions. Method groups are separate in
the summary. Existing upright recipes are not modified by the trial logger.

Kitting cap segmentation now evaluates the original white-region profile
(V>=190) and a bright-top alternative (V>=245). Each contour must pass the same
known-height 26 mm circle reconstruction before uniqueness is checked. Nested
profiles must agree within 3 mm; distinct metric-valid caps or inconsistent
boundaries remain rejected. This handles some cap/white-shoulder merging and
small marker-patch distractors without increasing geometry tolerances. It is
still appearance/geometry filtering, not learned object identification. Scan
evidence records `cap_segmentation_profile`.

### Separate-view memory and future active table search

The user wants camera-up recovery, active table search and pickup without bottle
and destination co-visibility. Current implementation completes the **memory and
stationary observation layer**, not autonomous recovery/search motion. The user
currently has no robot available and will provide observation-pose joints later.

`kitting-search observe` is subscription-only. It can confirm marker 0 in one
stationary view and the cap in another. It also buffers recent cap contours, so
cap-first observations can be reconstructed after the marker plane is obtained.
Both entities remain on the same unchanged horizontal table/support model; they
need not share a camera image. Each stored point needs 20 distinct synchronized
stationary observations spanning <=5 seconds with <=6 mm coordinate spread.
Marker movement >3 mm revokes the pair. Hand-eye/model/intrinsic fingerprints and
observation evidence are saved. Marker evidence expires after 120 seconds and
bottle evidence after 30 seconds, measured from the oldest contributing sample.
Unseen object movement cannot be detected; these are operational time bounds,
not guarantees of physical freshness.

When hardware is available, first test stationary collection. To collect separate
views, an operator must position the robot using the lab procedure; this command
itself NEVER moves it. Frames while joints are moving are rejected. Do not move
the bottle, marker or camera mount between observations:

```bash
source ~/ros2_tp_ws/install/setup.bash
PYTHONNOUSERSITE=1 ros2 run ur_vision_tp kitting-search observe --seconds 60 --view
```

The command stops once both entries are confirmed. It saves
`tp_data/vision/search/memory.json`, or an explicitly incomplete report on timeout.
Return to a stationary bottle-visible view, then first use a motion-free preview:

```bash
PYTHONNOUSERSITE=1 ros2 run ur_vision_tp kitting-trials run \
  --search-memory ~/ros2_tp_ws/tp_data/vision/search/memory.json
```

The destination may now be out of view. Kitting still requires a fresh cap scan,
rejects a cap estimate >6 mm from memory, checks memory again after confirmation,
and keeps the existing final-scan and hover visual-alignment checks. Expired or
inconsistent memory stops before motion. The marker must remain fixed. Only
after this mode is tested should supervised execution use the normal explicit
`--execute` flag and MOVE confirmation. No automatic return to a bottle-visible
pose is implemented by this option.

Read-only search-waypoint teaching is also available when the robot returns:

```bash
PYTHONNOUSERSITE=1 ros2 run ur_vision_tp kitting-search teach-view --name table_left
```

Records synchronized stationary joint angles, tool/camera transforms and model/
calibration hashes under `tp_data/vision/search/views/`. The camera must point
at least 30 degrees below horizontal. `validated_motion_path` is explicitly false:
these are observation targets, not validated trajectories. No execute option is
provided for search. Do not replay recorded joints as a blind recovery move.

Remaining active-search work: obtain two or three observation configurations,
measure/model table, tray, robot/tool/finger/cable obstacles and admissible starting
states, implement collision-checked recovery and waypoint transitions, validate
detection/coverage at each view, and implement bounded SEARCH/OBSERVE/REVALIDATE/
PICK/PLACE/STOP behavior. A camera-up start cannot be certified from camera images
alone. Arbitrary starting poses are not currently supported.

#### Three-joint grid and changed-target policy (offline development)

User confirmed the search axes are **Base (`shoulder_pan_joint`), Wrist 2
(`wrist_2_joint`), Wrist 3 (`wrist_3_joint`)**. The remaining three joints stay at
the taught observation values. This is a search-phase specification; the existing
-90° Wrist 2 gripper-actuation requirement remains unchanged for upright kitting.
User will supply the central observation joint configuration later.

With a recorded central view, this command creates at most 27 observation joint
targets, using negative/zero/positive offsets on the chosen axes. Example ranges
below are software-preview inputs, **not validated physical sweep limits**:

```bash
PYTHONNOUSERSITE=1 ros2 run ur_vision_tp kitting-search plan-grid \
  --view ~/ros2_tp_ws/tp_data/vision/search/views/table_centre.json \
  --base-range-deg 10 --wrist2-range-deg 10 --yaw-range-deg 10
```

All half-ranges must be explicitly supplied and are bounded by software to
0..30°. Joint-limit violations are rejected without clipping/wrapping. Targets
are ordered by nearby joint distance; this does not validate a connecting path.
Reports include camera directions, `robot_motion:false` and
`validated_motion_path:false`. Camera/table/obstacle coverage, cable clearance,
self-collision, every transition and the route from the actual starting pose
still require validation. There is no `--execute` option.

Read-only continuous scene-change watching:

```bash
PYTHONNOUSERSITE=1 ros2 run ur_vision_tp kitting-search observe \
  --watch --seconds 60 --view
```

Unlike snapshot collection, `--watch` continues after both objects are confirmed.
A marker change >3 mm or bottle change >6 mm revokes **both** remembered targets
and starts fresh confirmation. A target absent on five distinct frames is revoked
only when its full expected image footprint fits in the camera; leaving the FOV
alone is not proof that the object disappeared. Calibration, sample consistency
and TTL checks still apply. Replayed old image timestamps cannot revoke a newer
position. Pending old cap evidence is cleared when the scene generation changes.
Changing an unseen object remains unobservable until a new valid view or expiry.
Test target movement only while the robot is stopped; watcher sends no commands.

`SearchPolicy` is a pure decision model for a future search executor. It bounds
search to <=27 views, a <=120-second default budget and <=2 scene-change restarts.
Missing/changed observations return it to SEARCH; complete memory moves it to
READY_FOR_REVALIDATION. New distinct observations of both targets within three
seconds are required for its simulated grasp transition. If the scene changes
while holding, it enters STOP_HOLDING; it never proposes a searching sweep or
release. Budget exhaustion enters STOP and requires an explicit new session.
Policy-stopped reports cannot be used as kitting input.

**Integration boundary:** these policy transitions and grid targets do not yet
move the arm, provide live grasp-phase tracking or automatically restart kitting.
The existing hardware routine still stops on failed scans/changed scenes and
requires explicit restart. Actual automatic reacquisition, interrupted-descent
retreat and held-object destination replanning need an executor with validated
recovery paths and hardware tests. No arbitrary-start or sudden-change handling
on the moving robot is claimed by offline policy tests.

#### Until-found observation mode (2026-11-16 update)

At the user's request, `observe` now has **no elapsed-time timeout by default**:

```bash
PYTHONNOUSERSITE=1 ros2 run ur_vision_tp kitting-search observe --until-found --view
```

It continues until both targets have fresh confirmed observations, or the operator
cancels with Ctrl+C / Q. `--watch --view` instead keeps monitoring even after both
are confirmed. Explicit `--seconds N` remains an optional finite-session tool;
it is mutually exclusive with `--until-found`. `--watch` and `--until-found` are
also mutually exclusive because they have different completion conditions.

The no-timeout policy permits repeated passes over the same bounded set of
three-joint view targets and repeated ordinary reacquisition. It does not enlarge
the joint ranges. Individual target-observation TTLs remain120s/30s: continuing
search must not turn an old position into a valid grasp target. Calibration,
geometry, robot-state faults and STOP_HOLDING behavior remain unchanged.

This is still a read-only collector and offline policy. There is no automatic
robot sweep until taught observation joints, collision-checked paths and hardware
validation are supplied. Tests of unlimited policy time do not certify indefinite
physical operation of the robot.

### First supervised small search experiment — 2026-11-17

User supplied the central joint pose on the pendant: Base90°, Shoulder−90°,
Elbow90°, Wrist1−90°, Wrist2−90°, Wrist3**360°**. It is stored as
`tp_data/vision/search/views/table_centre_pendant_20261117.json`, with source
explicitly marked as a photo, not a live measurement. Calibrated FK predicts a
downward camera axis. Wrist3 is preserved unwrapped at2π, not silently set to0.
The pendant Cartesian values were not used because its active feature/TCP are
not visible in the photograph.

A new **supervised search-only** opt-in is available. It does not recover from
an arbitrary start and does not grasp or actuate the gripper. The measured robot
must already match the specified centre within0.5° on every joint. Wrong starts,
including a whole revolution mismatch, stop before controller switching. A live
snapshot can instead be recorded using `teach-view` at an already-reached view.

With camera and UR ROS driver running, External Control active, gripper empty,
robot at the supplied centre, full small sweep physically clear and operator
attending the pendant:

```bash
source ~/ros2_tp_ws/install/setup.bash
PYTHONNOUSERSITE=1 ros2 run ur_vision_tp kitting-search observe \
  --until-found --view --execute-search \
  --search-view ~/ros2_tp_ws/tp_data/vision/search/views/table_centre_pendant_20261117.json
```

Type `SEARCH` only after checking the empty gripper and entire sweep clearance.
The default sweep is ±5° on Base/Wrist2/Wrist3, with maxjoint speed0.03rad/s,
jerk/acceleration limiting and the existing watchdog controller. Shoulder,
elbow and Wrist1 receive zero velocity; unexpected fixed-joint drift stops.
Search half-range may be reduced with `--sweep-deg` but cannot exceed5° in this
experimental executor. Observation dwell defaults3seconds per view. At most27
configurations repeat until both fresh targets are remembered, cancellation or
fault. This small sweep may not cover the whole table; until-found does not
promise eventual detection. Individual stalled moves retain60second/10second
progress fault guards even though the overall search has no elapsed timeout.

All endpoints and connecting joint interpolation samples (<=0.5° spacing) are
checked for model joint limits, configured tool workspace, grasp-TCP search floor
Z>=80mm in base_link, camera height>=150mm and downward camera direction. Live
measured and predicted next states are checked. These are geometric envelopes,
**not collision avoidance or a complete robot/tool/cable obstacle model**.
Live robot readiness, active model/TF and controller joint order are verified.
No synchronized observation or missing/stale camera stream stops further motion.
The operator still verifies physical sweep clearance. Do not move targets by
hand within the robot's moving workspace for this experiment.

Observations are acquired only while stationary; movement frames are rejected.
A target can be remembered from a different view. Controller is zeroed and
restored on success, cancellation and faults. Search-only execution logs record
visited views. The command ends after saving both targets; it DOES NOT descend,
close/open gripper, transfer, resume after faults or automatically return to a
bottle-visible pose. Existing pickup requires that fresh bottle-visible view.
General collision-checked recovery, wider table coverage and seamless
search-to-task handoff remain separate development work.

### Revised wide sweep specification — 2026-11-17

User corrected the desired ranges: **Base ±90°, Wrist3/end-effector yaw ±90°,
Wrist2 only45° total (±22.5°)**. Around the supplied90,-90,90,-90,-90,360° centre,
absolute ranges are Base0..180°, Wrist2−112.5..−67.5°, Wrist3 270..450°. Shoulder,
elbow and Wrist1 remain fixed. Wrist3 revolution count is not normalized to0°.

The wide serpentine pattern is available as a compact OFFLINE specification:

```bash
PYTHONNOUSERSITE=1 ros2 run ur_vision_tp kitting-search plan-raster
```

Wrist3 is the fast back-and-forth axis, Wrist2 steps between rows, and Base steps
between planes. Consecutive raster neighbours change only one selected joint,
by at most the requested sampling step (default5°, endpoint increments can be
smaller). `--step-deg` controls offline sampling only, NOT angular speed. It
includes exact limits and centre offsets. Default15059possible observation
configurations are represented compactly rather than expanded into trajectories;
search can stop early when both targets are found. A complete exhaustive pass
would be very long, even before motion/planning/dwell overhead.

The saved `raster_preview.json` has robot_motion=false and
validated_motion_path=false. Model joint-limit conflicts reject the specification
instead of clipping or wrapping it. Recovery from the actual starting pose,
centre-to-first-raster view and all connecting motions need collision-checked
planning with real table/tool/camera/fixture geometry. The existing physical
--execute-search executor STILL rejects ranges over5° and wrong starts. This
new command does not bypass those restrictions or enable the wide raster.
## Full recovery and raster search (2026-11-17)

`kitting-search run --execute --view` now provides one-confirmation MoveIt
recovery and the repeated Base ±90° / Wrist 2 ±22.5° / Wrist 3 ±90° raster.
It requires an operator-verified collision scene containing the measured table,
fixtures and attached gripper/camera geometry; robot-only scenes are rejected.
It stops after finding both targets and does not actuate the gripper.
`kitting-search model-scene --apply` now generates and installs conservative
table/gripper/D435 collision proxies from the supplied measurements and saved
transforms. Review in RViz, clear the complete swept volume and secure cables,
then use `model-scene --approve-reviewed --cleared-table`. Setup sends no arm or
gripper commands. Mount/connector margins require physical review; they are not
new measurements. The 2026-11-26 isolated MoveIt collision/planning smoke test
passed, including recovery planning and a constrained sweep step; real hardware
execution of the new full workflow remains unvalidated.
See [full setup, commands and validation limits](../../docs/project_review/FULL_SEARCH.md).


## Local kitting dashboard

Build `ur_vision_tp`, then keep the robot driver, RGB camera and MoveIt launches
running in their existing terminals. In a sourced terminal:

```bash
source /opt/ros/humble/setup.bash
source ~/ros2_tp_ws/install/setup.bash
export ROS_DOMAIN_ID=30 ROS_LOCALHOST_ONLY=0
PYTHONNOUSERSITE=1 ros2 run ur_vision_tp kitting-web
```

Open **http://127.0.0.1:8080** on the robot computer. The server binds to loopback
only. It does not start robot motion on startup. The page provides live RGB,
measured joint angles and an orbitable joint-chain schematic, ROS readiness,
workflow output, recovery preview, Start search & pick/place, and cancellation.
The schematic is not a collision model; use RViz for geometry/path review.

Clicking Start explicitly authorizes SEARCH and MOVE for that one fixed
base-only search/return/upright-kitting command. It requires fresh camera/joint
messages, a live I/O heartbeat, running External Control, and normal/reduced
safety status. CLI readiness, freshness, scene-contract, collision checks for
search, locks and kitting re-observation remain in force. Start empty, clear the
complete recovery/search/transfer route, and attend the pendant. The existing
velocity-controlled pick/place transfer does not gain MoveIt collision checking.
Stop workflow sends SIGINT to the owned workflow process group to request its
normal cancellation. It is not an emergency stop; use the pendant when needed.
Preview does not send arm/gripper commands. No arbitrary shell commands are
accepted by the HTTP API. Logs are stored in `tp_data/dashboard/`.

Driver/camera/MoveIt startup is intentionally separate from Start; missing
services or camera hardware timeouts must be resolved first. Ctrl+C in the web
server terminal requests workflow cancellation and closes the server.

Validation: dashboard tests exercise localhost/session authorization, fixed
commands, stale telemetry gating, duplicate-run rejection and the actual PTY
prompt bridge using a synthetic child process, without robot commands. Browser
layout/live hardware operation still require checking on the robot computer.

Dashboard diagnostics include **Copy diagnostics**, **Download report**, and
**Select log**, with clipboard fallback selection when browser clipboard access
is unavailable. The last saved run/error is restored after a web-server restart.
Reports contain a bounded (up to 2 MB) saved run log, confirmed error, elapsed
run time, stage events, search profile, ROS environment and sensor/heartbeat
ages. Session authorization tokens are excluded. Stage buttons explain each
workflow step; robot views switch between orbit, top and side projections.
Filtering changes only the displayed activity; downloaded diagnostics retain
the run log. Selecting the log disables follow mode so copying is not disrupted
by incoming output.

Careful/Balanced/Efficient profiles map to search velocity and acceleration
scales 0.02/0.04/0.05. They apply to recovery and base search, with the existing
independent acceleration limit, freshness and collision validation. They do not
increase contact, grip or placement speeds. Exact duplicate IK targets within
a route reuse certified solutions only if still inside the solver's local seed
bounds. Alignment planning explicitly requires new I/O and joint samples before
checking the unchanged heartbeat threshold; genuine missing feedback still
stops the task.

### NEXUS interface and JARVIS console

The local dashboard is now branded **NEXUS**. It includes a perspective,
depth-sorted shaded joint-chain renderer, orbit/pitch/zoom controls, optional
visualizer-only auto orbit, top/side views, smoothed display interpolation and
an expandable RGB camera. Robot motion is rendered from measured joints; when
telemetry goes stale the visualizer shows no active robot state. This is a
schematic rather than an imported mesh or a collision model. Display animation
never changes physical robot motion. Reduced-motion preferences disable
smoothing and decorative animation.

JARVIS is a bounded local command assistant, not a general language model. Type
`help`, `status`, `preview recovery`, `show camera`, `top view`, `side view`,
`rotate view`, `reset view`, `efficient mode`, `copy diagnostics`, or
`stop workflow`. `start mission` prepares an explicit authorization button;
speech/text alone does not authorize motion. Stop uses the existing cancellation
endpoint and is not an emergency stop. Voice input uses the browser's optional
SpeechRecognition API and may use its recognition provider. Unsupported browsers
(including many Firefox installations) show a disabled Mic control and retain
all typed commands. Spoken replies are opt-in via browser speech synthesis.
No API key, external LLM, CDN dependency or extra robot-control endpoint is used.

The redesign was checked with the system JavaScriptCore engine for JavaScript
syntax, intent parsing/negations, explicit-click motion authorization, and live/
stale DOM/rendering paths, in addition to existing backend authorization tests.
Browser screenshot verification was unavailable because Firefox snap-confine
could not launch inside this environment. Verify the visual result on the local
robot computer after restarting `kitting-web` and refreshing the page.

### Lying bottle: horizontal placement study

`lying-plan --scene <geometry.json> --cap-length-mm 25 --placement horizontal
--placement-support-height-mm 46` produces an offline, constant-orientation cap
transfer study. The bottle axis midpoint is placed over marker XY; the support
height is measured from the table, independently of the marker support height.
The stages are above-pick, pick, lift, above-place, place and retreat. This mode
has no execution option and does not prove box-rim support, finger clearance,
continuous-path collision validity or the tool jaw-axis convention. Diagnostic
marker captures remain unvalidated geometry. Free-wrist IK is evidence only and
never overrides the existing Wrist-2 requirement.

For the authorized lying-horizontal task, `--wrist-mode adaptive` allows Wrist 2
only within -95..-85 degrees while preserving full tool orientation. It does not
change the upright kitting constraint. Feasible alternatives also receive an
offline Cartesian intermediate study at <=3 mm steps, rejecting >5 degree joint
jumps. These samples are not a timed trajectory, live-start recovery, collision
certificate, carried-object model, or executable recipe. The captured marker
support must reflect the printed surface height, independently of the box rim
placement height. The reported 7 mm fingertip thickness alone does not establish
finger-to-TCP clearance at the grasp contact.

### NEXUS lying-bottle browser study

Select **Task > Lying bottle · horizontal**. **Freeze camera** runs the fixed
subscription-only capture command without OpenCV windows. Select CAP outer-face
centre, then BOTTOM-face centre on the frozen browser image; coordinates scale
back to sensor pixels. **Reconstruct bottle** checks the saved synchronized
calibration/geometry; **Preview horizontal route** studies the 46 mm support and
adaptive Wrist 2. Defaults: body 40 mm, length 128 mm, marker support 6 mm, cap
length 25 mm. Diagnostic marker fit is explicitly labelled and remains read-only.
The shared workflow lock prevents capture/preview overlap with an upright run;
Stop cancels the current subprocess. Errors and study summaries are included in
Copy diagnostics. Changing endpoint selection invalidates the previous preview.
The upright Start action is disabled in lying mode. No lying-motion endpoint or
executable recipe is exposed until finger/jaw geometry, support and live path
validation are complete. MoveIt scene installation alone is not operator approval.

### Live posture observation (experimental, read-only)

NEXUS runs a background overhead appearance monitor. Four distinct stationary
frames stabilize a provisional upright/lying white-bottle hypothesis. Side views,
multiple candidates, stale streams and missing image-time joints remain unknown.
The first observed change, motion or expiration revokes the stable indication;
its generation invalidates a frozen lying study. The indicator does not establish
object identity, metric grasp pose or destination position, and is not wired to
automatic motion dispatch. It is not a trained general object detector. The
upright workflow and the unvalidated lying execution are not automatically
switched by this experimental display. A fully decoded destination or fresh
separate-view destination reference is still required for actual task planning.

### Bottle-first, destination-later browser observations

NEXUS **Freeze bottle view** uses `--bottle-first --web-capture`: synchronized
RGB, camera calibration and image-time robot joints are saved even if marker 0
is absent or fails its plane fit. This option cannot be used for the interactive
CLI without browser capture. **Save bottle points** preserves the two image
endpoints independently; metric reconstruction waits for a valid marker plane.
**Observe destination marker** collects that plane from a later camera pose,
using the original bottle camera transform for back-projection. Intrinsics and
hand-eye fingerprints must agree and observations must be within 120 seconds.
This is an offline study, not an executable grasp memory; live pickup
re-observation and path validation remain necessary. The marker observation
button reads the current view; it does not automatically drive a marker search.
Moving the camera to another view no longer invalidates the bottle study merely
because a posture-display generation changed. A confirmed upright appearance
from the original bottle viewpoint still revokes a lying study. Brief unknown
posture observations do not refresh evidence age and are tolerated only for a
bounded interval; stale or repeated missing evidence loses confirmation.

### NEXUS supervised cap-grasp teaching

Restart `ros2 run ur_vision_tp kitting-web` after updating the package and refresh
NEXUS. The **Cap-grasp controller** operates independently of automatic search.
It does not execute a pick/place sequence automatically.

1. Reach the validated lying-cap hover with the existing search/hover controls.
2. Enable supervised teaching with the pendant attended. With the empty capped
   bottle supported and the fingers visibly empty, tick that confirmation and
   press **Confirm empty fingers**. This initializes the persistent holding state.
3. Choose 0.5 or 1 mm initially. Use X/Y/Z buttons to adjust the grasp TCP in
   `base_link`. Z− descends one increment; it never commands an automatic full
   descent. Rotation controls turn about the grasp TCP, in base axes. The
   focused arrow-key controller accepts individual presses; held keys do not
   repeat. Leaving the browser disarms further moves.
4. Save measured **hover**, **pregrasp**, and **grasp** points as you establish
   alignment and clearance. Saving is read-only with respect to the robot.
5. Only when the fingers straddle the cap and clear the table, confirm alignment
   and press **Close on cap**. Closure is separate from movement; inspect the
   physical result. A conservative attached bottle envelope is installed before
   closure. I/O acknowledgement is not proof of a grip.
6. Use small Z+ moves for the supervised lift test; save **lift**. Teach
   **preplace**, **place**, **retreat**, and **home** similarly. Each saved point
   can be previewed and explicitly executed individually through a complete
   Cartesian path; partial paths and changed scene/model fingerprints fail closed.
7. Release only over a supporting surface with **Open fingers**. Once the bottle
   is supported and the fingers visibly empty, confirm empty fingers to transfer
   the carried-object collision envelope to a static world obstacle at release. It is not removed merely because an
   open command was accepted.

Teaching points and the conservative holding state survive web/process restarts
in `tp_data/vision/lying_bottle/teaching.json`. These are fixed workspace points,
not an object-relative recipe for a subsequently moved bottle. Calibration/TCP/
configuration changes block reuse. Automatic recipe replay remains disabled.
Software Stop cancels through the existing MoveIt execution path; use the pendant
for an emergency or if cancellation cannot be confirmed. Collision checks remain
mandatory and may stop descent if the conservative model does not permit it.

If the original generic held-bottle envelope intersects the table at a taught
cap grasp, use **Calibrate supported bottle model** before lifting. This requires
explicit confirmation that the bottle is still held at the cap and resting flat
on the table, and the robot must be within 2 mm / 2 degrees of the recorded grasp.
The calibrated envelope uses the saved, calibration-bound lying-bottle axis,
verified table height, and current measured tool pose. Its 2 mm radial padding is
shifted upward by 2 mm so it remains tangent to the support plane while enclosing
the entire measured 40 mm bottle; the body is not shrunk. No allowed-collision
entries are changed. This action only updates geometry and persists the tool-to-
bottle transform; it never commands movement or gripper I/O. Use **Preview lift
+10 mm** before **Lift +10 mm**. Opening/confirming release subsequently transfers
this calibrated geometry to the world rather than using the earlier generic one.

If the free-height monocular marker estimate disagrees with that support plane
by more than 3 mm, supported calibration independently refits all 20 saved marker
images at the reviewed table height plus the measured marker support height.
Every image must pass the unchanged 1.5 px reprojection gate, positive-depth and
PnP ambiguity checks. Each marker XY adjustment and the batch spread must stay
within 3 mm; height discrepancies above 10 mm still stop. This is a physical-plane
constraint, not a change to the hand-eye calibration or collision permissions.
Its evidence is stored with the carried-bottle geometry. Search memory, bottle
XY/axis, destination geometry and saved teaching points are not rewritten.

The initial supported lift has a separate, bounded contact policy: only
`teaching_held_bottle` against `table_search_envelope`, at its top face, may have
up to **0.100 mm** numerical penetration. The complete cylinder's lowest point
is independently checked against the same limit. Every other contact, failed
constraint and joint limit rejects. Contact frame aliases require a coincident
fixed-frame chain proven by the checked URDF. No ACM entries are changed.
Calibration checks use this policy without moving. It is then available only
for a freshly planned positive-base-Z jog of at most 20 mm, while within 0.5 mm /
0.2 degrees of that calibrated supported grasp, with the exact calibrated shape
still attached. Every sampled state must stay inside the upward corridor.
Cartesian IK generation cannot express a depth-limited contact and therefore
does not use its binary collision filter for this scoped lift. Its complete
output still undergoes continuous joint-limit validation and **both** independent
MoveIt collision passes, with explicit support-contact checks on every sample.
Fresh measured-state checks also run immediately before dispatch. All ordinary
jogs and later transport retain the normal strict collision behavior. This does
not authorize a grasp, a lift, or any continuation automatically.

After saving the final **Lift** point, the teaching panel's **Saved destination**
controls can centre the physical bottle midpoint over remembered marker XY.
Confirm that the destination/rigid cover have stayed fixed and the grip is
secure, then use **Preview above destination** before **Move above destination**.
This explicitly confirmed historical-memory reuse still verifies calibration,
model and observation consistency; timestamps are never rewritten as fresh.
The current tool height and orientation are retained. The carried envelope must
clear the cover by at least 30 mm, the current height must be at least the saved
Lift height (2 mm tolerance), and the bottle must be horizontal within 2 degrees.
The ordinary full Cartesian path and both strict collision passes apply. There
is no descent, release or automatic saving of Preplace. After alignment jogs,
save **Above destination** manually, then teach placement separately.

Teaching speed scaling (2026-12-14): empty-confirmed travel to Hover, Lift,
Above destination, Retreat or Home uses 0.08; possible loaded travel and saved
destination transport use 0.04. Upward +10/+20 mm jogs use 0.02. Fine jogs and
saved Pregrasp/Grasp/Place approaches retain 0.01. Velocity and acceleration
scaling match; the joint acceleration cap is five times scaling in rad/s².
Hover-only planning uses 0.04. Each plan prints its actual scaling; percentages
are limits relative to the model, not guaranteed TCP speed or duration. These
settings require a new preview and retain dynamics, scene, start-state and
collision checks. Higher-speed physical trials have not been validated merely
by passing software tests. Saved teaching geometry and calibration are unchanged.

Long Cartesian teaching travel also applies planning-time dilation for a final
50 mm target approach toward nominal 0.02 scaling. The transition begins at
the last waypoint outside that radius, using MoveIt FK; if the whole path is
close, it starts slow. Time, velocity and acceleration are transformed together.
The resulting quintic interpolation is fitted to dynamics limits and checked
against collisions again before saving; execution independently rechecks it.
This is target approach timing, not live obstacle-distance feedback. Interpolation
and dynamics fitting can further change the actual speed/duration. Contact
stages and fine jogs retain their precision limits. Hover-only search recovery
uses its separate 0.04 limit and does not use this Cartesian timing profile.

Object-relative recipe candidates are prepared by `lying_recipe.py`. Pickup
targets follow the observed cap and directed bottle axis; placement targets
follow the decoded marker position and yaw. Home keeps its saved robot joints.
All 20 marker corner sets must pass the known-height reprojection fit. The
recipe binds both the kinematic-description hash and the complete planner-model
hash separately, plus camera/configuration fingerprints. The original teaching
is retained. A proposed 30 mm pregrasp is explicitly unvalidated.

`tp_data/vision/lying_bottle/recipe_candidate.json` and the search output
`adapted_lying_trial.json` contain proposals only. Automatic Start mission still
pauses for lying-grasp validation: there is no enabled complete-cycle executor.
The recorded release currently intersects the coarse all-yaw gripper proxy by
about 38 mm in isolated FCL. Full replay cannot be certified from endpoint IK
alone or by ignoring that collision. Existing fingers' open/close commands do
not report measured width or physical grip/release success.

Release now reuses the attachment's object ID for its world representation.
MoveIt otherwise retains a detached world object under the old attachment ID;
adding another ID creates a duplicate bottle. Isolated tests verify exactly one
world bottle after release and its removal on reattachment. This bookkeeping
fix does not waive the remaining gripper/released-bottle collision.

The measured body/cap and separate-finger candidates expose shoulder interference
at the original cap grasp. `grasp_clearance.py` now proposes a bounded capward
TCP shift (6 mm for the saved calibration), preserving all construction margins
and the world placement of the bottle. Pickup and placement targets shift
consistently with an opposite change to the carried-object offset; Home and the
original teaching are retained. The corrected recorded-layout release passes
isolated FCL; the full Cartesian retreat passes 104 samples on each validation
run. `capward_clearance_validation.json` stores evidence and source hashes.
Automatic search handoff includes this correction in its non-executable trial.
An already corrected trial cannot be corrected again. Physical geometry review,
fresh observations and live path checks are still required; this correction
does not enable full-cycle execution or certify command-only grip/release.
