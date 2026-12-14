#!/usr/bin/env bash
# Configure/build the checkout; never launches ROS nodes or controls hardware.
set -eo pipefail
workspace_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
install_dependencies=false
check_only=false
for argument in "$@"; do
  case "$argument" in
    --install-deps) install_dependencies=true ;;
    --check) check_only=true ;;
    --help|-h)
      echo 'Usage: bash tools/bootstrap_workspace.sh [--check | --install-deps]'
      echo 'Default: apply the pinned vendor patch and build. --check changes no files.'
      exit 0 ;;
    *) echo "Unknown argument: $argument" >&2; exit 2 ;;
  esac
done
if $check_only && $install_dependencies; then
  echo 'Choose --check or --install-deps, not both.' >&2; exit 2
fi
if [[ ! -f /opt/ros/humble/setup.bash ]]; then
  echo 'ROS 2 Humble is missing. See docs/SETUP.md (Ubuntu 22.04).' >&2; exit 2
fi
for command_name in git python3 colcon; do
  if ! command -v "$command_name" >/dev/null 2>&1; then
    echo "Missing $command_name. See docs/SETUP.md." >&2; exit 2
  fi
done
cd "$workspace_root"
source /opt/ros/humble/setup.bash
export PYTHONNOUSERSITE=1
if $check_only; then
  python3 tools/workspace_doctor.py
  exit $?
fi
python3 tools/apply_vendor_patches.py
if $install_dependencies; then
  if ! command -v rosdep >/dev/null 2>&1; then
    echo 'rosdep is missing. See docs/SETUP.md.' >&2; exit 2
  fi
  rosdep install --from-paths src --ignore-src --rosdistro humble -r -y
fi
colcon build --symlink-install
echo
echo 'Build complete. In each new terminal, source:'
echo 'source /opt/ros/humble/setup.bash'
echo "source \"$workspace_root/install/setup.bash\""
echo 'No robot driver, camera, dashboard or motion was started.'
