# Install the team workspace

## Supported starting point

Use Ubuntu 22.04 with ROS 2 Humble. The repository does not install an operating
system, ROS itself, robot firmware or URCaps. Follow the [official Humble Ubuntu
installation guide](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html)
first. Do development without a robot connected until the checks below pass.

## 1. Install the development tools

```bash
sudo apt update
sudo apt install -y git python3-colcon-common-extensions python3-rosdep python3-pytest
```

Initialize rosdep once on a new PC; keep an existing configuration:

```bash
if [ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]; then
  sudo rosdep init
fi
rosdep update
```

## 2. Clone all pinned dependencies

Use a new/empty destination. Keep an existing lab workspace intact.

```bash
git clone --recurse-submodules https://github.com/Hazem-NEFZI/Kitting.git ~/ros2_tp_ws
cd ~/ros2_tp_ws
```

Already cloned without dependencies?

```bash
cd ~/ros2_tp_ws
git submodule update --init --recursive
```

## 3. Install dependencies and build

```bash
cd ~/ros2_tp_ws
bash tools/bootstrap_workspace.sh --install-deps
source /opt/ros/humble/setup.bash
source ~/ros2_tp_ws/install/setup.bash
```

The helper verifies the driver revision, applies the preserved MoveIt patch,
runs rosdep and builds with colcon. It starts no ROS nodes and sends no hardware
commands. Future rebuilds can omit dependency installation:

```bash
cd ~/ros2_tp_ws
bash tools/bootstrap_workspace.sh
```

## 4. Check the environment

```bash
cd ~/ros2_tp_ws
bash tools/bootstrap_workspace.sh --check
```

This checks pinned dependencies, patch compatibility, the selected hand-eye
candidate checksum, essential saved data, ROS Python modules and OpenCV ArUco.
It does not prove physical calibration or collision clearance. For checkout-only
inspection without ROS Python imports:

```bash
cd ~/ros2_tp_ws
python3 tools/workspace_doctor.py --static
```

## 5. Run the existing tests

```bash
cd ~/ros2_tp_ws
source /opt/ros/humble/setup.bash
source ~/ros2_tp_ws/install/setup.bash
export PYTHONNOUSERSITE=1 ROS_DOMAIN_ID=98 ROS_LOCALHOST_ONLY=1
export PYTHONPATH="$PWD/src/ur_vision_tp:$PWD/src/ur_cartesian_tp:$PWD/src/ur_velocity_tp:$PYTHONPATH"
python3 -m pytest -q src/ur_vision_tp/test src/ur_cartesian_tp/test
```

The snapshot passed 560 tests on the lab PC. New installations can expose
dependency or version differences; report those with the doctor output.

For isolated real MoveIt/FCL integration, after the build:

```bash
cd ~/ros2_tp_ws
source /opt/ros/humble/setup.bash
source ~/ros2_tp_ws/install/setup.bash
export PYTHONNOUSERSITE=1 ROS_DOMAIN_ID=98 ROS_LOCALHOST_ONLY=1
python3 src/ur_vision_tp/test/offline_scene_integration.py
```

This script enforces domain 98/localhost, uses synthetic joints and starts no
robot driver. It checks recorded fixtures, not a live robot or full kitting cycle.

## Common setup problems

| Symptom | Action |
| --- | --- |
| Dependency directories are empty | Run `git submodule update --init --recursive`. |
| Missing `rclpy` or ROS message modules | Source `/opt/ros/humble/setup.bash`, then the workspace setup. |
| Vendor patch conflict or wrong revision | Inspect local dependency edits; do not reset them blindly. See `THIRD_PARTY.md`. |
| Missing `cv2.aruco` or incompatible `cv_bridge` | Use the ROS/system OpenCV combination. Avoid mixing pip OpenCV/NumPy with incompatible system binaries. |
| Missing recordings for replay | Obtain the separate ROS bags listed in the recording manifest. Metadata alone is insufficient. |
| Old absolute paths in historical JSON | Preserve evidence; resolve runtime paths for this machine deliberately. |
| Physical scene or plan is rejected | Reobserve/review/replan. Offline fixtures and another PC's approval are not current scene authorization. |

Detailed hardware launch commands and the NEXUS workflow are in
[the vision README](../src/ur_vision_tp/README.md). Local robot/PC IPs and DDS
domain 30 are lab-specific. Starting the lab stack is separate from installation.
