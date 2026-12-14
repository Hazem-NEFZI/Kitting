# Local validation of the first vision milestone

Date: 2026-10-19. This file describes local software checks, not physical camera
or visual-servoing experiments.

- Input inventory: `python3 tools/review_project_inputs.py` completed. Its audit
  hashes the project PDF and 64 files across the four supplied ZIP archives,
  extracts report text summaries, and checks exported CSV evidence.
- `colcon build --packages-select ur_vision_tp --symlink-install`: passed.
- `ros2 run ur_vision_tp vision doctor`: passed locally; environment result
  saved as `local_environment.json`. The output explicitly marks live-camera
  verification false.
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 colcon test --packages-select ur_vision_tp`:
  passed. `colcon test-result --test-result-base build/ur_vision_tp --verbose`:
  **18 tests, 0 errors, 0 failures, 0 skipped**.
- Python byte compilation of the new package, launch and audit script passed.
- Printable `tp_data/vision/marker_0.png` generated through the installed CLI.

Tests cover timestamp freshness and pair matching, optical-frame/resolution/
payload/calibration rejection, duplicate messages, changing intrinsics,
known metric PnP recovery with distortion, rendered-image ArUco detection,
missing markers, absent/invalid marker dimensions, preserved planar pose
candidates, capture-image integrity, annotation artifacts, non-overwriting
evidence, RGB-only launch configuration, and ROS reader startup on isolated
domain 118 without robot command interfaces.

The startup test uses a real ROS reader node but no camera publisher, UR
driver, MoveIt or controller connection. The launch-description test does not
execute the RealSense driver. No robot motion was requested during this work.
The existing robot-control packages were not modified for this milestone.

Not validated yet: USB/device access, a live D435 RGB stream, actual frame rate,
physical marker dimensions, real image detections, independent intrinsics,
hand-eye calibration, robot-camera transform, camera/bracket tool geometry,
object perception, visual control, or pick-and-place. These require lab data
and the staged validation described in PROJECT_REVIEW.md.
