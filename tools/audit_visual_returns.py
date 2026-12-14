#!/usr/bin/env python3
"""Offline audit of saved returns; no ROS imports or hardware access."""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def audit(root=ROOT):
    rows=[]
    for path in sorted((root/'tp_data/vision/tracking').glob('*_return_view_*/execution.json')):
        r=json.loads(path.read_text());samples=r.get('samples',[])
        if not samples:continue
        pix=np.array([s['corner_rms_px'] for s in samples]);mm=np.array([s['position_error_mm'] for s in samples]);deg=np.array([s['orientation_error_deg'] for s in samples])
        near=pix<=2.;tail=slice(max(0,len(samples)-15),len(samples))
        rows.append(dict(file=str(path.relative_to(root)),target=r.get('desired_view'),status=r['status'],samples=len(samples),
                         duration_s=(samples[-1]['image_stamp_ns']-samples[0]['image_stamp_ns'])/1e9,
                         initial_image_px=float(pix[0]),last_image_px=float(pix[-1]),min_image_px=float(min(pix)),
                         initial_pose_mm=float(mm[0]),last_pose_mm=float(mm[-1]),
                         tail_pose_mm_range=[float(min(mm[tail])),float(max(mm[tail]))],
                         near_image_samples=int(sum(near)),
                         near_image_pose_mm_range=[float(min(mm[near])),float(max(mm[near]))] if near.any() else None,
                         near_image_pose_deg_range=[float(min(deg[near])),float(max(deg[near]))] if near.any() else None))
    out=root/'tp_data/vision/evaluation';out.mkdir(parents=True,exist_ok=True)
    (out/'return_audit.json').write_text(json.dumps(dict(robot_motion=False,trials=rows,limitations=['Camera estimates are not independent physical ground truth.','Controller versions changed between trials.','A commanded 5 mm offset is not proof of an actual 5 mm displacement.']),indent=2)+'\n')
    lines=['# Saved visual-return evaluation','', 'Offline analysis only. Camera-derived pose errors are estimates, not independently measured accuracy. Trials used different controller revisions; they cannot establish repeatability statistics.','', '| Trial | Status | Seconds | Image start → end (px) | Pose start → end (mm) |','|---|---|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {Path(r['file']).parent.name} | {r['status']} | {r['duration_s']:.1f} | {r['initial_image_px']:.2f} → {r['last_image_px']:.2f} | {r['initial_pose_mm']:.2f} → {r['last_pose_mm']:.2f} |")
    lines+=['','## Findings and next step','','The stored trials show useful image convergence, but a single planar square does not provide an independently verified millimetre pose target. When corner error is small while inferred pose disagrees, further motion must remain blocked. Successful earlier runs demonstrate feasibility, not robust validation in all directions.','','The earlier target/live objective mismatch has been corrected. Current preview and execution share the same estimator. The Y trial remains incomplete; do not label it a successful repeatability test.','','Next engineering step: replay measured corners and timestamped joint poses under a fixed controller revision, then validate against an independent reference or a rigid multi-marker board with measured geometry. A board provides additional spatial constraints; it does not guarantee elimination of planar ambiguity. Retain image/pose disagreement stops and supervised small-motion tests. Do not increase travel, error or watchdog limits to force a pass.','','The saved execution logs lack the raw corners and synchronized joint poses needed to reproduce the estimator output. Future execution records should include these measurements.']
    (out/'RETURN_AUDIT.md').write_text('\n'.join(lines)+'\n')
    print(out/'RETURN_AUDIT.md')
    return rows

if __name__=='__main__':audit()
