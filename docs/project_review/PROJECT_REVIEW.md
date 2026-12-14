# Project review and implementation roadmap

Review date: 2026-10-19. This is an engineering review, not a completed
experiment report or a claim that the whole project is implemented.

## Decision

Develop a **vision-guided small-parts kitting cell**: identify small rigid
components on a table, estimate their poses, align the wrist camera/tool over
the selected part using visual feedback, and eventually pick and place it into
an assembly tray. Start with two or three matte, asymmetric, graspable parts
with known dimensions; determine the actual part set with the group before
collecting the learning dataset. Printed/textured rectangular parts are a
controlled first prototype, not a claim of production-ready metal-part handling.

This is a recommendation, not a professor-assigned scenario or a finalized
team choice. Kitting is an established material-handling application, and the
task naturally supports the comparisons in the brief. It is more practical for
this tabletop setup than interfacing a live CNC machine or claiming human-safe
production deployment. See [UR material handling](https://www.universal-robots.com/applications/material-handling/)
and [UR industrial applications](https://www.universal-robots.com/applications/).

Confirmed by the user: UR3e, Intel RealSense D435 rigidly mounted on the wrist
(eye-in-hand), gripper mounted as subsequently reported, application not yet selected. A first
physical milestone can therefore be marker/object localization and noncontact
visual alignment. **A full pick-and-place demonstration requires the gripper,
its actuation, TCP/payload configuration, and grasp validation.**

Update 2026-10-20: the supplied `Downloads/gripper.py` calls
`/io_and_status_controller/set_io`, `fun=1`, `pin=1`: state 0 requests open,
state 1 requests close. Its standalone main automatically opens, waits two
seconds and closes; it was inspected, not executed. The supplied pendant photo
shows the matching thread: `digital_out[1] == True` triggers `2FG Grip (0)`;
False triggers `2FG Release (30)`. This relies on that pendant program/thread
and wiring; SetIO success alone is not confirmation that fingers moved or a
part was grasped. Exact gripper model, TCP, payload, feedback and real actuation
remain unverified. The new ZIP contains one JPEG and a ~75.9-second MP4; the
photo and sampled video frames were inspected without hardware commands.
The teacher's requested method, initially written as "runsec" in chat, was
confirmed by the user as **RANSAC**. Include robust outlier rejection in the
correspondence/pose-estimation comparisons. The current single-marker IPPE
measurement is a baseline, not a RANSAC implementation; four corners alone
offer little redundancy for rejecting a bad correspondence. Use redundant
board/keypoint matches and validate inlier counts/residuals for the robust stage.

## What the brief actually requires

Source: `/home/hazem-nefzi/Downloads/Project-3A.pdf`, pages 1–2.

| Requirement | Evidence available now | Missing evidence / next work |
|---|---|---|
| RGB acquisition, image processing, calibration and validation against factory values | TP3 pinhole geometry; D435 ROS driver installed | Live RGB capture; measured intrinsics and distortion; independent calibration/held-out reprojection tests |
| Joint and Cartesian velocity control under ROS 2 | Joint-velocity streaming with Cartesian FK/Jacobian feedback; user-reported smooth XYZ moves | Separate joint-space target control/native Cartesian interface are not demonstrated; clarify the expected interface with the professor, then log repeatable trials |
| Hand-eye calibration | Eye-in-hand mounting now confirmed | Estimate and independently validate `T_tool0_camera_color_optical`; no identity guess |
| ArUco detection and pose | Relevant camera geometry in TP3; new measurement-only package | Real marker observations, physical marker dimensions, reprojection and pose-repeatability results |
| Graspable-object detection: OpenCV versus deep learning | No implementation/data in supplied homework | Classical object baseline, labelled dataset, trained/fine-tuned model, held-out detector comparison |
| Pose: OpenCV versus deep learning versus structure from motion | Simulated geometry only | Object model/correspondences, learned keypoints or genuine learned pose, static multi-view reconstruction and metric scale |
| Open-loop MoveIt baseline | `ur_cartesian_tp` exists; earlier user-reported motion success | Vision-initialized one-shot target, measured scene/tool geometry, matched repeatable comparison trials |
| Closed-loop IBVS, PBVS, hybrid comparison | TP4/VisionLock simulated IBVS; real robot pose feedback exists | Camera-feedback IBVS/PBVS/hybrid, correct frames, feature-loss stop, matched trials and metrics |
| Industrial application including all preceding steps | Proposed kitting cell | Part/tray specification, gripper, complete application state machine and success-rate study |
| LaTeX report for each step, figures/videos, code and analysis | TP reports are useful background | Project-specific reports based on actual measurements and reproducible experiment records |
| Presentation and live demo | Brief specifies 15-minute presentation + 5-minute demo | Demo script and backup recording; date printed as 09/02/2027 afternoon (confirm interpretation with course staff) |

The brief explicitly requires **RGB-only RealSense use**. Owning a depth camera
does not authorize replacing the required monocular comparisons with depth
frames. Metric depth for marker IBVS can be estimated from known marker/board
geometry and calibrated RGB PnP; its uncertainty must be evaluated.

## Archive and report review

All four ZIP inventories, MATLAB source files and supporting mathematical
helpers were inspected. Text was extracted from the project brief and all four
reports. CSV values were checked directly; the binary figures were not executed
as MATLAB objects. MATLAB/Octave is not installed here, so MATLAB simulations
were **not rerun**. Supplied `.mat`/`.fig`/PNG artifacts remain source evidence,
not new measurements. The input audit records archive entries and checksums.

| Material | Useful contribution | Verified from supplied data | Transfer limitation |
|---|---|---|---|
| TP2 | Joint feedback; dual-quaternion pose error; base-frame geometric Jacobian; damped inverse | Joint-law final error is consistent with `50*(0.99)^1000` degrees; report records ideal pose convergence | Seven-joint KUKA geometry and unrestricted simulated commands must not be used on the six-joint UR3e |
| TP3 | Transform points into the camera frame, then pinhole projection | Nine exported points at 0.8 m; pixels 312/512/712 and 200-pixel spacing match K and geometry | Synthetic K=800, principal point=512 and 1024² images are not D435 calibration |
| TP4 | Four-point normalized IBVS, interaction matrix, fixed nominal depths, consistent rigid-body integration | 501 CSV samples; RMS first below 1/0.1/0.01 px at 3.68/5.20/6.70 s; final RMS ~6.53e-5 px | No image detector, robot joints, actuator latency, saturation, or noisy physical measurements; assumes visibility and 0.7 m depth estimates |
| VisionLock | Six correspondences; noise; displaced target; imposed one-point dropout; speed bounding; diagnostic plots | 501 samples/scenario; final RMS 0.032897/0.032635/0.032635 px; dropout count 6→5; recovery below 1 px at 6.42 s in moving/challenge | True point depths come from simulation; known identities; imposed dropout; free-camera speeds up to 0.55 m/s are not UR3e controller settings |

VisionLock's low RMS uses noiseless simulated projections for evaluation, even
when the controller sees noisy features. It does not demonstrate sub-noise
physical detector accuracy. Moving and challenge exports are distinct, but
nearly identical performance with five versus six features is one scenario,
not statistical proof that feature loss is harmless.

TP4 uses fixed desired-view depth estimates; VisionLock uses current true
simulated depths. Keep this difference explicit in comparisons. The MATLAB
files use scalar-first quaternion components; ROS uses `xyzw`. The two
dual-quaternion conjugations in the homework have different meanings. Also,
TP2's `dualq2uthetaRt` uses an unclamped acos, whereas TP3/TP4 clamp its input;
the ROS implementation should retain its own validated quaternion conventions.

The reports acknowledge their limitations. Reuse their derivations with proper
attribution, rather than relabelling simulation results as real-camera results.
The project brief says submitted reports are checked for plagiarism and
AI-generated content; prepare project reports according to the instructor's
rules, in the students' own understanding and supported by real records.

## Current ROS workspace

`ur_velocity_tp` is joint-measurement/FK pose feedback, not yet PBVS: its error
does not come from a camera-estimated object pose. It computes bounded joint
velocities with a calibrated URDF Jacobian, damped inversion and a damped
speed ramp. The independent watchdog times out a missing command stream.

This is a Cartesian **task** implemented through joint-velocity commands. It
does not by itself demonstrate a native Cartesian velocity controller or a
separate `q_desired - q_measured` joint-target feedback mode. Clarify whether
both are required by "joint and Cartesian velocity controllers" and record
those tests explicitly rather than counting one interface twice.

User-reported hardware results include smooth individual and combined XYZ
moves, a smooth 70/70/-70 mm move (~121 mm norm) with 1.12 mm reported position
error, and singular configurations where the controller stopped instead of
reaching its target. These errors come from encoder/FK estimates; they are not
independent external position measurements. The -90/-80/+40 mm trial was only
previewed/offline-tested in the visible conversation; no successful physical
result for it has been supplied. Preserve that distinction.

The one-metre software allowance is not a workspace or reach guarantee.
Axis fallback changes the Cartesian path and must be declared in comparisons.
Do not count a stalled/partially completed trial as success. Keep actual
controller limits identical across methods for a fair comparison.

`ur_cartesian_tp` is the MoveIt branch, despite its package name. Its Cartesian
path service is still MoveIt. It can supply the brief's open-loop baseline:
detect once and plan once, then omit further image corrections during that
execution. Its robot joint controller still has internal feedback; "open-loop"
here refers to the object/image task, not unregulated motor operation.

No camera-object TF, hand-eye file, project detector, trained project weights,
SfM comparison or project visual controller was found in the inspected custom
packages. A detector library being installed does not establish that a suitable
model or training dataset exists.

Local dependency inspection found ROS 2 Humble, RealSense ROS wrapper 4.57.7,
OpenCV 4.5.4 (legacy ArUco API), cv_bridge, NumPy 1.26.4, PyTorch 2.11.0,
TorchVision 0.26.0 and Ultralytics 8.4.46. `pyrealsense2` and ROS
`camera_calibration` were not found. The former is unnecessary for the ROS RGB
pipeline; a separate camera-calibration workflow is still needed. GPU presence,
CUDA usability, camera USB access and live RGB topics have not been verified.

## First implemented milestone

New package: `src/ur_vision_tp`. It provides:

1. `rgb.launch.py`: only the installed RealSense driver, with RGB enabled and
   depth/infrared/RGBD/pointcloud/alignment disabled.
2. `vision doctor`: local dependency/API inspection without a camera or robot.
3. `vision check`: subscription-only matching of fresh RGB and CameraInfo;
   reports actual FPS/profile/intrinsics and refuses inconsistent measurements.
4. `vision snapshot`: unique evidence directory containing raw-image PNG,
   timestamps, optical frame, K/D, topic names and checksum. Extrinsics stay null.
5. `vision marker` and `vision detect`: printable marker and saved-image
   detection; optional known-size RGB PnP reports positive-depth planar pose
   candidates and reprojection errors, never a robot target.

This milestone can run while the UR3e is stationary. It contains no robot
command publisher or controller switching and does not depend on MoveIt.
Its tests are synthetic; live-camera results must be obtained next by the user.

## Order of work and acceptance evidence

### 1. Real RGB and marker observations — next lab step

Run `vision doctor`, launch the camera once, run `vision check`, save a snapshot,
generate/print/measure a marker, then detect it in a captured image. Keep the
robot stationary. Verify actual RGB profile, monotonically fresh timestamps,
expected optical frame and visible corners across several views. Confirm depth
topics are absent/disabled. The D435 is a depth-capable sensor but depth data
must not feed this project's algorithms.

### 2. Camera calibration and validation

Use a flat, dimensionally measured calibration board and varied image positions,
tilts and distances. Collect a diverse set (about 20–30 good views is a starting
target, not a guaranteed adequate count). Fit RGB K/D at one fixed profile;
retain per-view errors and held-out reprojection results. Compare fx/fy/cx/cy
and distortion to factory CameraInfo at that same profile. Reject badly blurred,
tiny or poorly distributed corner sets. Validate on views not used for fitting.
Changing resolution/cropping requires the correct profile intrinsics.

### 3. Eye-in-hand calibration

Hold a board fixed in the robot base/world. Capture synchronized stationary
observations of `T_base_tool0` and RGB `T_camera_board` from diverse robot
orientations, including rotations around different axes. Do not reuse a set
with only translations or one rotation axis. Use the robot pose at the image
timestamp rather than a later CLI query.

Estimate `T_tool0_camera` (OpenCV `calibrateHandEye` takes gripper-to-base and
target-to-camera samples). Evaluate multiple methods and held-out pairs. The
stationary-board consistency check is:

`T_base_board = T_base_tool0 * T_tool0_camera * T_camera_board`.

Validate independent held-out translation/rotation residuals and look for
systematic variation with pose. Store transforms with parent/child names,
units, optical-frame convention, calibration IDs and source timestamps.
Publish the measured transform only after validation. A mounting change
invalidates it. Include the camera/bracket in tool geometry and configure the
actual payload/CoG using measured hardware data before later robot trials.

### 4. Noncontact marker visual servoing

Port the IBVS interaction matrix from TP4; use normalized, undistorted features
with stable IDs/order. Estimate depths using the RGB board/marker model, not
RealSense depth. Use a reference recorded at a validated desired camera pose.
Implement PBVS from a current RGB pose estimate and the same desired pose.
Define hybrid explicitly, for example a 2.5D task combining image centroid,
estimated distance and orientation; derive its interaction matrix and scaling.
Do not call arbitrary switching between two controllers a validated hybrid.

The existing velocity CLI runs to a fixed target. It cannot simply be invoked
once per video frame. Add a persistent bounded controller that accepts fresh
observations, uses the image timestamps, and retains the watchdog/robot-state
checks. Stop/zero on missing or ambiguous targets, stale images/TF, excessive
errors, timing gaps or bad conditioning; a camera stream at 30 Hz does not
provide 50 independent image observations per second. Never extrapolate a lost
target indefinitely from cached measurements.

Keep expensive image detection/training outside the bounded command loop;
consume the latest validated observation with its timestamp. Reuse exclusive
motion ownership so a visual controller cannot compete with a running manual
velocity command or MoveIt execution.

Important frame conversion: the existing UR Jacobian maps joint rates to
geometric velocity **at tool0**, expressed in base coordinates. IBVS yields a
body twist **at the camera optical origin**, expressed in camera coordinates.
With `r = p_base_camera - p_base_tool0` and `R_cb = R_base_camera.T`, use

`J_camera = [[R_cb, -R_cb*skew(r)], [0, R_cb]] * J_tool0`.

This includes the camera lever arm. A full spatial adjoint using translation
from the base origin cannot be blindly multiplied into the existing geometric
Jacobian. Verify this mapping with finite differences before robot use.

### 5. Object perception and required comparisons

Choose actual parts, measurable coordinate frames and grasp locations. Use
ArUco as a controlled geometric baseline/reference, not as a substitute for
the required graspable-object detector. Compare a classical OpenCV detector
(e.g. segmentation/contours for the selected objects) with a trained/fine-tuned
deep detector on the **same held-out data**. Split by scene/session, not adjacent
video frames. Include clutter, lighting changes and distractors. Report precision,
recall, false positives, latency and failures, plus annotated examples.

A 2D detection bounding box is not a 6D pose. For OpenCV pose use known 3D
geometry/keypoint correspondences and PnP. For the deep pose comparison use
genuine learned keypoints/pose outputs with an explicitly documented geometric
solver, or another validated pose model. Describe object symmetries and partial
observability. A planar orientation estimate is not automatically full grasp pose.

For SfM collect static, textured multi-view scenes with parallax; monocular
reconstruction needs a documented metric-scale reference, such as measured
geometry or validated robot/camera motion. Evaluate held-out views/known geometry.
It is a reconstruction/pose baseline, not automatically a real-time substitute
for the servo observation loop. A calibrated RGB/marker reference is not fully
independent ground truth if it shares the same intrinsics/PnP errors as the method
being scored; label that limitation and add fixture/metrology checks where possible.

### 6. Matched application and controller experiments

Use the same initial observations, target, bounds, part/tray setup and datasets
for MoveIt one-shot, IBVS, PBVS and hybrid. Record image error, task-pose error,
confidence, command/measured velocity, timestamps, minimum singular values,
speed saturation, time to settle, overshoot, feature visibility and stop reason.
Use repeated trials and report distributions/success counts, not only the best
video. A pilot of five trials/condition can establish the protocol; choose a
larger sample size based on variability and available lab time.

Run target displacements or occlusion experiments only with a controlled lab
procedure, starting with prerecorded/replayed data and stopped-arm changes.
Report failures and partial motion. Test dropout and stale input offline before
using the robot. After mounting and validating the gripper, add grasp/transfer/
release, a verified TCP and camera-to-grasp geometry. Model the real table,
bracket, gripper and obstacles for planned moves; a target bounding box alone
does not prove clearance for streamed visual control.

### 7. Reports and demonstration

Keep a source/version manifest, calibration files, timestamped captures, labelled
data split, training config/weights provenance, experiment CSVs and video IDs.
Each LaTeX step report should state its problem, methods, block diagram,
algorithm, implementation, measured results, failures and limitations. Separate
simulation figures from real measurements. Build a repeatable five-minute demo
with a tested setup/recovery procedure and a backup recording.

## Planned architecture (not fully implemented)

```mermaid
flowchart LR
    C[D435 RGB + CameraInfo] --> P[ArUco and object measurements]
    K[Validated K and D] --> P
    P --> V[IBVS / PBVS / hybrid]
    H[Validated tool0 to RGB optical transform] --> V
    J[Timestamped UR joints and calibrated Jacobian] --> V
    V --> G[Freshness, limits, conditioning and watchdog]
    G --> R[UR joint velocity controller]
    P --> M[One-shot MoveIt comparison]
    M --> T[Trajectory controller]
    R --> U[UR3e]
    T --> U
    U --> C
    P --> L[Experiment logs and video]
    V --> L
```

## Primary implementation references

- [RealSense ROS wrapper](https://github.com/realsenseai/realsense-ros): RGB
  profile, namespace/topic and enable/disable parameters. Installed launch source
  was also inspected directly to match this PC's driver version.
- [OpenCV ArUco](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html):
  marker detection, physical size, camera calibration and pose conventions.
- [OpenCV calibration/PnP/hand-eye reference](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html):
  calibrated projection, PnP and hand-eye input/output conventions.
- [UR velocity streaming](https://docs.universal-robots.com/Universal_Robots_ROS_Documentation/rolling/doc/ur_robot_driver/ur_robot_driver/doc/usage/position_velocity_control.html):
  direct streaming differs from time-parameterized trajectory execution.

Unprovided materials, final team allocation, actual parts, gripper choice,
mounting geometry and experimental evidence can change the implementation plan.
This review covers the named inputs and inspected workspace, not absent files.

Suggested team workstreams, to be agreed rather than assumed: (1) camera
calibration/perception/data, (2) bounded IBVS/PBVS/hybrid control and integration,
(3) MoveIt baseline/application/gripper. Share hand-eye calibration and the
experiment protocol across workstreams. Each person should retain enough
understanding to explain the complete signal chain in the presentation.
