# Saved visual-return evaluation

Offline analysis only. Camera-derived pose errors are estimates, not independently measured accuracy. Trials used different controller revisions; they cannot establish repeatability statistics.

| Trial | Status | Seconds | Image start → end (px) | Pose start → end (mm) |
|---|---|---:|---:|---:|
| 20261021T085742_return_view_5bfc15fa | stopped | 0.6 | 47.82 → 44.85 | 24.45 → 21.28 |
| 20261023T093950_return_view_d7888cd2 | stopped | 17.8 | 0.21 → 3.35 | 10.56 → 5.63 |
| 20261023T094545_return_view_9e6044c1 | reached | 23.3 | 3.34 → 0.60 | 11.59 → 1.47 |
| 20261023T094816_return_view_71711254 | reached | 7.9 | 6.10 → 0.56 | 2.53 → 1.09 |
| 20261023T095353_return_view_abe99cf2 | stopped | 3.3 | 5.93 → 1.22 | 2.93 → 3.53 |

## Findings and next step

The stored trials show useful image convergence, but a single planar square does not provide an independently verified millimetre pose target. When corner error is small while inferred pose disagrees, further motion must remain blocked. Successful earlier runs demonstrate feasibility, not robust validation in all directions.

The earlier target/live objective mismatch has been corrected. Current preview and execution share the same estimator. The Y trial remains incomplete; do not label it a successful repeatability test.

Next engineering step: replay measured corners and timestamped joint poses under a fixed controller revision, then validate against an independent reference or a rigid multi-marker board with measured geometry. A board provides additional spatial constraints; it does not guarantee elimination of planar ambiguity. Retain image/pose disagreement stops and supervised small-motion tests. Do not increase travel, error or watchdog limits to force a pass.

The saved execution logs lack the raw corners and synchronized joint poses needed to reproduce the estimator output. Future execution records should include these measurements.
