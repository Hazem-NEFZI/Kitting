# Work together on Kitting

Read [the current handoff](docs/project_review/TEAM_HANDOFF_2026-12-14.md) before
changing the automatic lying sequence. The complete one-click cycle is pending.

## Get permission to push

Hazem owns this personal repository. For direct pushes, Hazem opens
**Settings → Collaborators → Add people**, selects each teammate's GitHub
username and sends the invitation. Each teammate must accept it. See
[GitHub's collaborator instructions](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/repository-access-and-collaboration/inviting-collaborators-to-a-personal-repository).

Public clone access does not grant push access. Without an invitation, fork the
repository, push to your fork and open a pull request against `Hazem-NEFZI/Kitting`.
Authenticate Git using your own GitHub account; never commit credentials.

## Make a feature branch

Start from an updated main branch. If you have local changes, save/commit them
before pulling. The driver's preserved local patch makes that submodule appear
modified by design; check its diff before changing it.

```bash
cd ~/ros2_tp_ws
git switch main
git pull --ff-only origin main
git submodule update --init --recursive
python3 tools/apply_vendor_patches.py
git switch -c feature/your-change
```

## Build, test and push

```bash
cd ~/ros2_tp_ws
bash tools/bootstrap_workspace.sh
source /opt/ros/humble/setup.bash
source ~/ros2_tp_ws/install/setup.bash
export PYTHONNOUSERSITE=1 ROS_DOMAIN_ID=98 ROS_LOCALHOST_ONLY=1
export PYTHONPATH="$PWD/src/ur_vision_tp:$PWD/src/ur_cartesian_tp:$PWD/src/ur_velocity_tp:$PYTHONPATH"
python3 -m pytest -q src/ur_vision_tp/test src/ur_cartesian_tp/test
git diff --check
git diff --stat
```

Stage the files you intended to change, then:

```bash
cd ~/ros2_tp_ws
git commit -m "Describe the behavior changed"
git push -u origin HEAD
```

On GitHub, open **Compare & pull request** and target `main`. Include the
concrete change, test results and any remaining physical validation. Another
team member should review the change before merging. This is the documented
team workflow; branch protection is not configured by these instructions.

If you forked the project, `origin` should point to your fork and `upstream`
to this repository. Open the PR from your fork to `Hazem-NEFZI/Kitting:main`.

## Keep the checkout reproducible

- Commit project source, focused tests and relevant documentation.
- Preserve original teaching/calibration evidence. Keep proposals separate and
  label whether evidence is historical, offline or physically verified.
- Keep generated build/install output, raw bags, locks, caches and credentials
  out of Git. The root `.gitignore` covers common cases.
- Upstream UR repositories are pinned submodules. Preserve local changes as
  reviewed patches; do not commit a gitlink to a private/unpublished commit.
- If a third-party pin changes, review its license/dependencies and update the
  patch and pinned-revision checks together.
- Do not infer measured grip/release success from accepted open/close I/O, or
  remove freshness/collision checks to make a plan proceed.

## Useful places to contribute

| Area | Start here |
| --- | --- |
| Complete-cycle state machine | `src/ur_vision_tp/ur_vision_tp/lying_auto.py` and the handoff's remaining-work list |
| Object-relative proposals | `lying_recipe.py`, `grasp_clearance.py` and their tests |
| Planning and interpolation | `src/ur_cartesian_tp/ur_cartesian_tp/cli.py`, `validation.py`, `approach_timing.py` |
| NEXUS interface | `src/ur_vision_tp/ur_vision_tp/web/` and `dashboard.py` |
| Setup/reproducibility | `tools/`, `docs/SETUP.md`, `THIRD_PARTY.md` |
