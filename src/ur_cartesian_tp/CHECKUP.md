# Checkup — 6 October 2026

No robot execution was requested during this review.

## Fixes

- Relative targets use the exact measured planning start pose.
- Partial Cartesian plans get at most two finer-sampling attempts on the same
  line, retaining collision and jump checks. No shortened path or pose fallback
  is executed. Invalid fractions are rejected.
- TF is allowed up to three seconds to catch up, while freshness and exact
  joint/TF timestamp synchronization remain enforced.
- Sampled controller interpolation is checked for position, velocity, and
  acceleration limits, including short segments. New plans can be uniformly
  slowed and revalidated before review. Execution retains the saved timing.
- One-point trajectories are rejected, validation precedes start-point indexing,
  EOF cancels confirmation, and uncertain goal acceptance or failed cancellation
  explicitly directs the operator to use pendant Stop.

## Evidence

- Build completed; 33 automated tests passed.
- Cartesian integration passed with synthetic joints and installed MoveIt on
  localhost ROS domain 97, without a hardware driver or execution requests.
- Live calibrated model, fresh state, and controller readiness checks passed.
- A live 5 mm downward Cartesian plan passed full trajectory validation:
  100% completion, approximately 4.1 seconds, endpoint errors rounded to 0.0 mm
  and 0.00 degrees. The arm was not commanded to move.
- A +2 mm Y planning probe returned a complete path; that probe was not executed
  or subjected to full trajectory validation.
- The +10/-15/+5 mm diagonal remained partial at all tested resolutions.
  The +5/-2/0 mm straight path was partial as well. Earlier pose-planning success
  does not establish that a straight path exists.
- The broader synthetic pose-mode run returned a MoveIt self-collision error
  and was correctly rejected. Pose-mode success is not claimed for that run.

## Remaining conditions

Wrist 2 was about 0.01755 rad (1.0 degree), close to the zero-angle wrist
singularity. Larger straight paths may require a different starting posture
selected under the lab's robot procedures.

The live IK timeout was still 0.005 seconds. Restart the existing MoveIt launch
to apply the package's 0.05-second configuration. Keep the calibrated driver
running. Duplicate ROS node names did not prove duplicate planning servers;
the process check found one local move_group server.

The table and nearby hardware require measured collision geometry in MoveIt
for automatic obstacle detection. Review the full RViz path and physical
workspace before confirming MOVE. Discrete interpolation and collision checks
are not a continuous safety proof, and not every XYZ target admits a straight
Cartesian path at the requested orientation.
