<p align="center">
  <img src="docs/assets/readme-hero.svg" alt="NEXUS — an illustrated UR3e, camera and kitting worktable" width="100%" />
</p>

<p align="center">
  <strong>A shared robotics workspace for seeing, teaching and planning.</strong><br />
  UR3e · OnRobot 2FG7 · RealSense D435 · NEXUS
</p>

<p align="center">
  <img alt="ROS 2 Humble" src="https://img.shields.io/badge/ROS_2-Humble-68d9e8?style=flat-square&amp;labelColor=132438" />
  <img alt="Ubuntu 22.04" src="https://img.shields.io/badge/Ubuntu-22.04-e6a777?style=flat-square&amp;labelColor=132438" />
  <img alt="MoveIt 2" src="https://img.shields.io/badge/Planning-MoveIt_2-b4a2ff?style=flat-square&amp;labelColor=132438" />
  <img alt="560 tests passed in the recorded snapshot" src="https://img.shields.io/badge/Tests-560_passed_(snapshot)-75d7b2?style=flat-square&amp;labelColor=132438" />
</p>

<p align="center">
  <a href="docs/SETUP.md">Install</a> ·
  <a href="CONTRIBUTING.md">Contribute</a> ·
  <a href="docs/project_review/TEAM_HANDOFF_2026-12-14.md">Team handoff</a> ·
  <a href="docs/project_review/LYING_ONE_CLICK_STATUS_2026-12-14.txt">Current status</a> ·
  <a href="reports/Kitting_Project_Academic_Report.pdf">Academic report</a>
</p>

## What is inside

A ROS 2 Humble / MoveIt 2 workspace for supervised, vision-guided kitting.
NEXUS brings workspace observation, search memory, trajectory preview and
manual Cartesian teaching into one local dashboard.

| <img src="docs/assets/camera.svg" width="84" alt="Isometric camera" /> | <img src="docs/assets/memory.svg" width="84" alt="Isometric memory stack" /> | <img src="docs/assets/robot.svg" width="84" alt="Isometric robot arm" /> | <img src="docs/assets/check.svg" width="84" alt="Isometric review block" /> |
| :---: | :---: | :---: | :---: |
| **Observe** | **Remember** | **Plan** | **Review** |
| RGB, ArUco and known-bottle observations | Saved poses, calibration and object-relative proposals | MoveIt paths, interpolated limits and adaptive timing | NEXUS previews, teaching and measured results |

## Current milestone · 14 December 2026

> **The complete one-click lying-bottle cycle is not implemented or enabled.**
> The repository supports team development and supervised experiments. Offline
> geometry and test results require physical review before a robot trial.

| Capability | State |
| --- | --- |
| NEXUS search, preview and manual teaching | Implemented |
| Remembered poses and separate bottle/marker observations | Implemented |
| Object-relative pickup/placement target adaptation | Proposal generation implemented |
| Adaptive travel/approach timing | Implemented; physical validation still required |
| 6 mm capward correction at the recorded release | Offline collision check passed |
| Corrected full retreat | 104 interpolated samples passed on each of two isolated checks |
| One-click pick → transfer → release → Home | Pending complete-cycle implementation and validation |
| Physical grip/release feedback | Not available in the current open/close-command integration |

The capward correction moves proposed TCP targets toward the cap face while
preserving the bottle's placement. It retains the original teaching and Home
joint revolution counts. See [the full status](docs/project_review/LYING_ONE_CLICK_STATUS_2026-12-14.txt)
and [permanent validation evidence](tp_data/vision/lying_bottle/capward_clearance_validation.json).

## Get started

Use **Ubuntu 22.04 with ROS 2 Humble** and the development tools installed.
[The setup guide](docs/SETUP.md) includes prerequisites and troubleshooting.
Clone into a new/empty destination; many runtime defaults use `~/ros2_tp_ws`.

```bash
git clone --recurse-submodules https://github.com/Hazem-NEFZI/Kitting.git ~/ros2_tp_ws
cd ~/ros2_tp_ws
bash tools/bootstrap_workspace.sh --install-deps
source /opt/ros/humble/setup.bash
source ~/ros2_tp_ws/install/setup.bash
```

This applies the preserved driver patch, resolves ROS dependencies and builds
from source. It starts no robot driver and sends no robot or gripper commands.
The two Universal Robots dependencies are pinned submodules; their local changes
are preserved in [the vendor patch](vendor_patches/ur_driver_humble.patch).

Check the installation:

```bash
cd ~/ros2_tp_ws
bash tools/bootstrap_workspace.sh --check
```

The checker inspects dependency revisions, patch compatibility, calibration data
and Python modules without starting ROS nodes. Use `--static` with
`python3 tools/workspace_doctor.py` to inspect checkout/data only.

## How the pieces connect

```mermaid
flowchart LR
    Camera["D435 RGB + camera info"] --> Vision["Bottle / ArUco observations"]
    Vision --> Memory["Search memory + calibration"]
    Memory --> Targets["Object-relative proposals"]
    Teach["Saved teaching"] --> Targets
    Targets --> Review["Operator review in NEXUS"]
    Review --> Planner["MoveIt planning + validation"]
    Planner --> Driver["UR driver + watchdog"]
    Driver --> Robot["Supervised UR3e motion"]
```

The diagram describes the components, not an enabled automatic replay. Manual
gripper commands remain separate, and accepted I/O does not prove a grip.

## Run the tests

```bash
cd ~/ros2_tp_ws
source /opt/ros/humble/setup.bash
source ~/ros2_tp_ws/install/setup.bash
export PYTHONNOUSERSITE=1 ROS_DOMAIN_ID=98 ROS_LOCALHOST_ONLY=1
export PYTHONPATH="$PWD/src/ur_vision_tp:$PWD/src/ur_cartesian_tp:$PWD/src/ur_velocity_tp:$PYTHONPATH"
python3 -m pytest -q src/ur_vision_tp/test src/ur_cartesian_tp/test
```

**Recorded snapshot: 560 tests passed.** Isolated MoveIt/FCL integration runs
separately with domain 98, localhost-only networking and synthetic joints.
It starts no hardware driver. Instructions are in [SETUP.md](docs/SETUP.md).
The physical lab uses domain 30; keep installation/tests separate from hardware
launches and review the current scene before any physical trial.

## Work with the team

1. **Get access.** Hazem invites teammates under GitHub **Settings → Collaborators**.
   Each person accepts the invitation and authenticates Git with their own account.
2. **Make a branch.** Work on `feature/your-change`, build and run relevant tests.
3. **Push and review.** Push your branch, open a pull request and have a teammate review it.

```bash
cd ~/ros2_tp_ws
git switch -c feature/your-change
# Make changes, test them, and git add the intended files.
git commit -m "Describe the behavior changed"
git push -u origin HEAD
```

Public cloning alone does not grant push access. Contributors without an
invitation can push to a fork and open a PR. The full update/branch/PR workflow
and dependency-patch policy are in [CONTRIBUTING.md](CONTRIBUTING.md).

## Find your starting point

| Location | Purpose |
| --- | --- |
| [`src/ur_vision_tp`](src/ur_vision_tp) | Perception, NEXUS, calibration, search memory and teaching |
| [`src/ur_cartesian_tp`](src/ur_cartesian_tp) | MoveIt plans, scene checks, trajectory validation and adaptive timing |
| [`src/ur_velocity_tp`](src/ur_velocity_tp) | Existing velocity-control workflows |
| [`src/ur_velocity_watchdog`](src/ur_velocity_watchdog) | Velocity watchdog integration |
| [`tools`](tools) | Bootstrap, environment checks and experiment/review utilities |
| [`tp_data`](tp_data) | Saved teaching, calibration, small experiment artifacts and offline evidence |
| [`docs/project_review`](docs/project_review) | Current handoff, implementation reviews and remaining work |
| [`reports`](reports) | Academic reports and LaTeX source |

The upstream dependencies and their licenses are documented in [THIRD_PARTY.md](THIRD_PARTY.md).
Project package metadata declares its own licenses; upstream licenses remain
with the submodules.

## Data and reproducibility

**Included:** source, tests, calibration results, taught poses, scene proposals,
small captures, experiment baselines, reports and the handoff documents.

**Transferred separately:** 37 raw ROS recordings, approximately 9.16 GB decimal.
Their paths and sizes are in [the recording manifest](docs/project_review/RAW_RECORDINGS_MANIFEST.json).
Generated build/install output, runtime logs, caches, locks and credentials are
excluded by `.gitignore`.

Historical paths and timestamps are retained as evidence. Another machine's
saved approval does not authorize a new physical session. See the
[team handoff](docs/project_review/TEAM_HANDOFF_2026-12-14.md) for what remains
before full-cycle execution.
