# Current project plan — 2026-11-26

Project reference: Project-3A.pdf. Historical engineering details remain in
PROJECT_REVIEW.md and the chronological STATUS_2026-11-10.md.

## Intended final application

RGB-only vision-driven multi-item kitting with UR3e and mounted OnRobot 2FG7.
The bottle is one confirmed item; other items and kit assignments are undecided.
Each additional item needs identification, measured geometry, a validated grasp,
placement recipe and destination assignment. Do not treat the bottle detector or
its fixed height as a general multi-object pose estimator.

## Current baseline

User confirmed successful complete upright-bottle pick/place with horizontal-table
geometry and stop-observe-correct pickup alignment. Saved contact recipe:
`tp_data/vision/kitting/recipe_horizontal.json`. This is discrete visual feedback,
not continuous IBVS, general 6D pose estimation or an AI detector. No collision
avoidance or grasp sensor. Controller completion is separate from observed task
success. Existing marker IBVS/PBVS experiments are separate evidence.

Lying-bottle work is PAUSED at the user's request. Separate geometry/airborne/
table-supported previews exist but no accepted executable complete route.

## Work order

1. **Now: evaluate upright bottle reliability.** Use one supervised trial at a
   time, preserve failed scans/plans, observe physical pickup/placement, measure
   horizontal placement error where possible, and record cycle time. Start with
   10 varied-position development trials. `kitting-trials run --execute` uses the
   existing motion guards and MOVE confirmation; it does not change the recipe.
2. **Review and physically validate recovery/search.** The taught centre is
   [90,-90,90,-90,-90,360] degrees. MoveIt recovery and the repeated Base/Wrist 3
   ±90°, Wrist 2 ±22.5° raster are implemented with separate-view fresh memory.
   `kitting-search model-scene` builds the table/tool/D435 model using the user's
   700×700×50 mm table, base offsets 90/350 mm, 90×60×150 mm gripper, unchanged
   TCP and saved hand-eye calibration. Camera housing uses nominal manufacturer
   geometry; bridge/connector reserves are explicit assumptions to review.
   An isolated MoveIt test passed the centre, 45 sampled sweep states, recovery
   planning, a constrained search step and deliberate table-collision rejection.
   These are synthetic tests, not physical clearance validation. The operator
   must review the installed proxies and clear the entire swept volume before
   approval. No arbitrary-start route is guaranteed. See FULL_SEARCH.md.
   Search still stops after finding both targets; automatic handoff to pickup
   and scene-change recovery across the full object task remain integration work.
3. Select the remaining physical kit items and slot assignments. Preserve a
   separate validated recipe per item; do not infer gripper feasibility from a
   detector label. Define kit-completion checks and failure recovery behavior.
4. Capture and label RGB datasets across separate sessions, lighting, clutter,
   orientations and negative scenes. Keep session-level holdout data.
5. Compare OpenCV object detection with a trained/fine-tuned learned detector on
   the same holdout. Add actual item identity and ambiguity handling.
6. Compare measured geometric pose/reconstruction, learned pose/keypoints and
   SfM as required by the brief. Document which pose components are observed,
   assumptions, metric scale and RANSAC scope. Independently assess calibration.
7. Improve visual servoing and compare matched trials against open-loop behavior;
   retain separate IBVS/PBVS/hybrid and MoveIt baseline requirements. Do not call
   the current stop-observe-correct method a completed hybrid controller.
8. Integrate multi-item sequencing and destination verification. Finalize report,
   plots, demonstration and presentation with physical results and limitations.

## Requirements still open

- Independent camera intrinsic accuracy evaluation (factory intrinsics currently).
- Learned detector and geometric/learned/SfM pose comparisons.
- Matched MoveIt/open-loop/visual-control evaluation and hybrid-control work.
- Final additional objects, kit layout and completion verification.
- Quantified repeatability, physical placement accuracy, failure rate and timing.
- Final student-authored reports, demonstration and presentation.

Calibration/TCP/finger/support assumptions remain in effect. Wrist 2 is checked
at gripper actuation; it is not promised locked throughout all robot motion.
