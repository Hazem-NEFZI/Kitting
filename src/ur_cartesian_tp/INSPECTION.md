# Inspection and validation on 2026-10-06

## Detected setup

- Physical model: **UR3e**, confirmed by the user; bare flange, table mount,
  nearby hardware with geometry unspecified.
- PC Ethernet `enp3s0`: **192.168.1.101/24**; real robot **192.168.1.102**
  reachable by ICMP, dashboard, primary interface and RTDE.
- ROS Humble, ROS_DOMAIN_ID **30**, ROS_LOCALHOST_ONLY **0**.
- Installed ur_robot_driver / ur_moveit_config / ur_controllers **2.12.0**,
  ur_description **2.9.0**, moveit_ros_move_group **2.5.9**.
- Existing UR source trees are retained unchanged; the new Python package uses
  installed UR binaries. No package reinstalls were performed.

## Live state

Initially only rosout/parameter_events were visible. During work a separate
user-launched real driver appeared and acquired the RTDE input recipe. My
additional inspection-driver launch failed with `speed_slider_mask ... controlled
by another RTDE client`. Only my failed launch was stopped. The user driver
was not terminated or reconfigured.

Verified real joint states, live TF and installed MoveIt services. Planning
chain **ur_manipulator**, **base_link -> tool0**. Frames also include world,
base, flange, ft_frame, arm links and tool0_controller (live controller TCP
telemetry, distinct from the URDF tool link).

Active: **scaled_joint_trajectory_controller**, joint_state_broadcaster,
io_and_status_controller, speed_scaling_state_broadcaster,
force_torque_sensor_broadcaster, tcp_pose_broadcaster, ur_configuration_controller.
Inactive: joint_trajectory_controller and the forward position/velocity/effort,
force, passthrough, freedrive and tool-contact controllers.

Robot mode RUNNING (7), safety mode NORMAL (1), External Control program true.
The selected scaled controller and MoveIt joint/action mapping were verified.

## Home and calibration

The live joints matched the photo's `[0, -90, 0, -90, 0, 0]` degrees within
measurement noise. `tp_data/poses/home.json` contains a read-only snapshot
of the real measured state and synchronized joint-derived tool TF. In the
existing default-calibration model its position is approximately
`[0.000023, 0.223150, 0.693950]` m in base_link; orientation about
`[-0.707107, -0.000010, -0.000017, 0.707107]` in xyzw order.

The photo's Cartesian display is not this live ROS pose and was not imported.
It shows a rotation vector, not a quaternion, and may refer to a different
TCP/frame or entered target. No Cartesian home coordinates were invented.

Actual factory calibration was read without motion using ur_calibration and
saved to **tp_data/ur3e_calibration.yaml**, hash **calib_8310840621031238929**.
The existing user driver uses default kinematics. My first calibrated MoveIt
launch correctly failed the driver/model consistency check. For plan-only
validation I used MoveIt matching the current driver. The CLI now explicitly
blocks execution unless the extracted calibration origins match the driver.

Before execution: restart the user driver and MoveIt with the same extracted
file (exact commands in README), then overwrite home/targets from measurements.
Pose provenance prevents silently using poses taught with different geometry.
Pendant zero TCP versus a nonzero TCP calibration remains a physical fact to
verify. No attached-tool geometry was supplied; tool0 is used for the bare flange.

## Validation results

- Package built successfully; **27 tests passed**, zero failures/errors, recorded by colcon.
- Isolated localhost ROS domain 97: actual installed MoveIt successfully planned
  both a pose goal and full Cartesian fraction **1.0** from synthetic joints.
  No hardware driver was present in that test, and no execution action was sent.
- Real measured state: successful collision-aware pose-goal plan for a **5 mm
  inward Z target offset**. Final endpoint error **0.000612 m, 0.005160 rad**;
  timed duration **2.494309 s**, scaling **0.05 / 0.05**. Review exposed full-turn-equivalent IK goals in an earlier 41.6 s plan.
  The planner now selects nearest bounded equivalent goals and asks MoveIt to
  replan; the final largest joint change was 0.293 rad. The complete trajectory
  must still be reviewed.
- Real Cartesian attempt from that same singular home: fraction **0.0**,
  rejected; no executable partial plan saved.
- Collision checks used the configured robot-only scene. The physical table
  and nearby hardware are not modeled, so these checks do not validate clearance
  against them. Add measured geometry before a physical collision-aware motion.
- Hardware execution was deliberately not attempted. Validation plans are
  non-executable and must be recomputed/reviewed before any execution.
- Test setup launches were stopped; the user's real driver was left running.

Raw evidence: tp_data/live_status.json, home_capture.log,
real_pose_plan_validation.log, real_cartesian_plan_validation.log,
validated_pose_plan.json, and ur3e_calibration.yaml.
