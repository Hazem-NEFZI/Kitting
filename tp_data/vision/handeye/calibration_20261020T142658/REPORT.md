# Offline hand–eye calibration, 79 mm marker

Status: candidate for independent validation; not enabled for robot motion.

Corrected the initial 100 mm assumption to the user-measured 79 mm black square.
The baseline calibrateHandEye fit depends strongly on individual planar pose
orientations. The new calculation optimizes observed 2D corners jointly across
all robot poses, with fixed measured marker size and fixed factory K/D.
Both IPPE branches were tested as initializations; the resulting fit is not
simply a branch switch. In particular, pose 15's single-view orientation remains
noisy relative to the jointly fitted prediction.

- 15 stationary poses, including retries for poses 3 and 7; all retained.
- 21 frames sampled per pose; unique marker ID 0 required.
- RANSAC over robot poses, 32 deterministic trials, 5 px screening threshold.
- Training median point RMS: 1.873 px.
- Leave-one-pose-out median/max: 2.491 / 4.074 px.
- Maximum extrinsic change when omitting a pose: 1.404 mm,
  0.150 degrees.

These are internal consistency metrics, not independent millimetre accuracy.
The camera intrinsics remain driver-provided rather than independently calibrated.
No transform was published and no robot command was sent.

## Next validation

Capture one new stationary robot view of the same fixed marker and record its
image, CameraInfo and joint states. Evaluate it using the saved transforms,
without fitting to that new pose:

```bash
PYTHONNOUSERSITE=1 python3 tools/calibrate_handeye.py \
  --validate-bag tp_data/vision/handeye/validation_01 \
  --candidate tp_data/vision/handeye/calibration_20261020T142658/candidate.json
```

The marker and camera mounting must remain fixed. This validation requires the
same target, model, and intrinsics. The command refuses reuse of a training bag.
