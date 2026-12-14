# Team handoff — 14 December 2026

Start with the root README and `LYING_ONE_CLICK_STATUS_2026-12-14.txt`.
The latest implementation is in this checkout; earlier status reports describe
historical states and can contain superseded blockers.

## Working areas

- `ur_cartesian_tp`: measurement/readiness, MoveIt planning, scene fingerprints,
  trajectory dynamics, bounded collision-check pipeline and adaptive timing.
- `ur_vision_tp`: NEXUS dashboard, search memory, lying-bottle proposals,
  calibration, manual teaching, support-contact handling and geometry.
- `ur_velocity_tp` and `ur_velocity_watchdog`: existing velocity-control flow.
- `tp_data/vision/lying_bottle`: original teaching, recipe and geometry proposals,
  capward correction, and permanent offline validation evidence.
- `tp_data/experiments`: historical experiment baselines and manifests.

## Latest correction

The cap is modeled separately from the body. `grasp_clearance.py` computes a
bounded TCP correction toward the cap face while preserving the world bottle
pose using the opposite carried-object offset. For the saved calibration it is
6 mm. Original teaching and Home joint revolution counts are unchanged.
`lying_auto.prepare` adds this correction to non-executable trial proposals.

Permanent evidence is `tp_data/vision/lying_bottle/capward_clearance_validation.json`.
The corrected recorded release and entire retreat pass real FCL in isolated
MoveIt. Full-cycle execution is still disabled. Commanded gripper opening is
not measured width, and successful I/O is not proof of grip/release.

## Work still required

1. Review the measured finger/cap geometry and corrected grasp on the physical
   setup. Plan every physical transition against the freshly reviewed scene.
2. Implement the complete-cycle state machine with fresh pre-descent observation,
   source/model checks, destination updates, cancellation, durable holding state
   and stop-on-fault behavior.
3. Define command-only gripper failure handling. Never silently mark fingers
   empty based only on an accepted open command.
4. Validate supported release/settling on the rigid cover and all payload-state
   transitions. Do not waive collisions to make the sequence proceed.
5. Test changed bottle/marker layouts after the recorded-layout trial passes.

## Environment and data

Ubuntu 22.04, ROS 2 Humble, UR3e, OnRobot 2FG7, D435 eye-in-hand; original lab
network uses robot `192.168.1.102`, PC `192.168.1.101`, DDS domain 30. Offline
MoveIt testing uses domain 98 and localhost only, with no robot driver.

The original installation uses `~/ros2_tp_ws`. JSON records can refer to the
original owner's absolute paths; resolve them deliberately on a different PC.
Do not rewrite historical records to appear fresh. The raw recordings listed
in `RAW_RECORDINGS_MANIFEST.json` must be transferred separately if bag replay
or recalibration from original images is needed. Bag metadata without its
database is not a usable recording.

The public repository deliberately excludes credentials, raw recording databases,
build products, Python caches, transient locks and runtime logs. Public source
snapshots do not transfer the original machine's physical approval.
