# Third-party dependencies

These upstream repositories are pinned as submodules. Clone with
`--recurse-submodules`, or run `git submodule update --init --recursive`.
Their upstream license and contribution files remain in each dependency.

| Path | Upstream | Pinned commit |
| --- | --- | --- |
| `src/Universal_Robots_ROS2_Driver` | https://github.com/UniversalRobots/Universal_Robots_ROS2_Driver | `9091458e6990b4e6954ebc94c1bbd18a00c24cd9` |
| `src/Universal_Robots_ROS2_Description` | https://github.com/UniversalRobots/Universal_Robots_ROS2_Description | `4925c3edbfc1397cf76a4dbf2dab44a797ddd6a7` |

The lab driver's MoveIt launch parameters and joint-state-monitor configuration
are preserved in `vendor_patches/ur_driver_humble.patch`. Apply using
`python3 tools/apply_vendor_patches.py` before building. The helper is idempotent
and refuses an unexpected upstream revision or a conflicting patch. It issues
no ROS requests, robot commands or gripper commands.

The measured gripper model also cites the OnRobot simplified geometry source
in its module documentation. This attribution is not a claim that the mounted
custom fingers were independently verified against stock geometry.
