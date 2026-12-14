"""Bounded, timestamped search overlays for the local dashboard. No robot commands."""
import json
from pathlib import Path
import time
import cv2
import numpy as np


def publish(output,frame,stamp,joints,decoded,lying,caps,memory,posture,reason=None):
    output=Path(output);picture=frame.copy()
    for marker in decoded:
        corners=np.asarray(marker['corners_px'],np.int32).reshape(-1,2)
        cv2.polylines(picture,[corners],True,(255,160,0),2)
        cv2.putText(picture,'ID '+str(marker['id']),tuple(corners[0]),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,160,0),1)
    for proposal in lying:
        cap=np.array(proposal['cap_face_px']);bottom=np.array(proposal['bottom_face_px'])
        cv2.line(picture,tuple(cap.astype(int)),tuple(bottom.astype(int)),(0,220,255),2)
        grip=np.array(proposal.get('cap_grip_centre_px',cap)).astype(int)
        cv2.circle(picture,tuple(grip),5,(0,220,255),2)
        cv2.putText(picture,'CAP PROPOSAL',tuple(grip+[8,0]),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,220,255),1)
    for cap in caps:
        x,y,w,h=map(int,cap['bbox_xywh']);cv2.rectangle(picture,(x,y),(x+w,y+h),(0,220,255),2)
    counts={role:len(rows) for role,rows in memory.rows.items()}
    cv2.putText(picture,f"Marker {counts['marker']}/20 Bottle {counts['bottle']}/20 - {posture or 'observing'}",(8,20),cv2.FONT_HERSHEY_SIMPLEX,.45,(80,255,170),1)
    data=dict(created_at_unix_s=time.time(),image_stamp_ns=int(stamp),joints_rad=joints,
        decoded_ids=[m['id'] for m in decoded],lying_candidates=len(lying),upright_candidates=len(caps),
        posture=posture,counts=counts,confirmed_roles=list(memory.entries),reason=reason,
        scope='Stationary appearance/pose progress. Grasp authorization is separate.')
    output.parent.mkdir(parents=True,exist_ok=True)
    ok,jpeg=cv2.imencode('.jpg',picture,[cv2.IMWRITE_JPEG_QUALITY,85])
    if not ok:raise ValueError('Could not encode search overlay')
    p=output.with_suffix('.perception.jpg');temporary=p.with_suffix('.tmp');temporary.write_bytes(jpeg.tobytes());temporary.replace(p)
    p=output.with_suffix('.perception.json');temporary=p.with_suffix('.tmp');temporary.write_text(json.dumps(data,allow_nan=False));temporary.replace(p)


def current(output,joints,now=None):
    """Never show a remembered overlay as live after the camera/arm changes view."""
    now=time.time() if now is None else now
    try:
        output=Path(output);data=json.loads(output.with_suffix('.perception.json').read_text())
        age=now-data['created_at_unix_s']
        image_age=now-data['image_stamp_ns']/1e9
        if not 0<=age<=.5 or not -.1<=image_age<=.5:return None
        q=data['joints_rad']
        if not q or any(n not in joints or abs(joints[n]-value)>.003 for n,value in q.items()):return None
        return data
    except (OSError,ValueError,TypeError,KeyError):return None
