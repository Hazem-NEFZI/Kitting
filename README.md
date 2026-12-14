# UR3e vision-guided kitting workspace

ROS 2 Humble / MoveIt 2 workspace for a supervised UR3e, OnRobot 2FG7 and
eye-in-hand RealSense D435. NEXUS supplies search, preview and manual teaching.

## Current handoff: 14 December 2026

**The complete one-click lying-bottle cycle is not implemented or enabled.**
Object-relative target proposals, adaptive trajectory timing and manual teaching
are implemented. A new 6 mm capward correction resolves the modeled shoulder
overlap at the recorded release: isolated FCL accepts release and both full
retreat checks (104 samples each). This is an offline result requiring physical
review, fresh observations and live planning before a robot trial.

- [Current implementation status and outstanding work](docs/project_review/LYING_ONE_CLICK_STATUS_2026-12-14.txt)
- [Team handoff](docs/project_review/TEAM_HANDOFF_2026-12-14.md)
- [Vision, NEXUS and teaching instructions](src/ur_vision_tp/README.md)
- [Cartesian planning instructions](src/ur_cartesian_tp/README.md)
- [Velocity control instructions](src/ur_velocity_tp/README.md)
- [Academic report](reports/Kitting_Project_Academic_Report.pdf)

The latest combined vision/Cartesian test run passed **560 tests**. Isolated
MoveIt tests used localhost DDS domain 98, synthetic joints and no hardware
driver. No physical success is implied by these checks.

## Checkout and build

Use Ubuntu 22.04 with ROS 2 Humble installed. Several defaults and historical
artifacts refer to `~/ros2_tp_ws`; use that workspace name or review the paths.
The two Universal Robots dependencies are pinned submodules. Their local
MoveIt changes are supplied as a reproducible patch, not discarded.

```bash
git clone --recurse-submodules https://github.com/Hazem-NEFZI/Kitting.git ~/ros2_tp_ws
cd ~/ros2_tp_ws
python3 tools/apply_vendor_patches.py
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src --rosdistro humble -r -y
PYTHONNOUSERSITE=1 colcon build --symlink-install
source install/setup.bash
```

The vision package additionally requires the RealSense ROS driver and an OpenCV
build with ArUco support compatible with system `cv_bridge`; see its README.
Do not install an incompatible pip OpenCV over the ROS environment.

## Unit tests without robot commands

```bash
cd ~/ros2_tp_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/src/ur_vision_tp:$PWD/src/ur_cartesian_tp:$PWD/src/ur_velocity_tp:$PYTHONPATH"
python3 -m pytest -q src/ur_vision_tp/test src/ur_cartesian_tp/test
```

The isolated MoveIt integration script is separate and enforces
`ROS_DOMAIN_ID=98 ROS_LOCALHOST_ONLY=1`. Read its docstring before running it.
The physical lab uses domain 30. Approval and freshness recorded on the original
PC are not authorization for another machine, changed objects or changed mounts.

## Included data

Calibration results, taught poses, scene proposals, tests, reports and small
experiment artifacts are included. Generated build/install output, runtime logs,
caches and raw ROS bag databases are excluded. The separate recordings and their
sizes are listed in [the recording manifest](docs/project_review/RAW_RECORDINGS_MANIFEST.json).
Keep raw recordings outside normal Git and obtain them from the lab when needed.
Historical absolute paths and freshness timestamps are retained as evidence;
they do not authorize reuse of an old plan.

Third-party dependency sources and retained local changes are documented in
[THIRD_PARTY.md](THIRD_PARTY.md). Their upstream licenses apply to their content.
