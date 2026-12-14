"""Conservative overhead appearance monitor. Never supplies grasp targets."""
import math
import cv2
import numpy as np
from .bottle_detection import candidates


def appearance(image, downward_cosine, expected_cap_diameter_px=None, lying_proposals=None):
    """Known white-bottle hypotheses, not semantic identity or metric pose.

    Restrict interpretation to near-overhead views: a side view of an upright
    bottle can otherwise look like a lying bottle. Ambiguity stays unknown.
    """
    unknown=dict(candidate='unknown',bbox=None,reason='No unique bottle appearance')
    if not math.isfinite(downward_cosine) or downward_cosine<.93:
        return dict(unknown,reason='Need a near-overhead stationary view to distinguish posture')
    if image is None or image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3:
        raise ValueError('Expected BGR camera frame')
    height,width=image.shape[:2]
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,np.array([0,0,130],np.uint8),np.array([179,100,255],np.uint8))
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    bodies=[]
    for contour in contours:
        area=cv2.contourArea(contour);x,y,w,h=cv2.boundingRect(contour)
        if not 600<=area<=.05*height*width or x<=3 or y<=3 or x+w>=width-3 or y+h>=height-3:continue
        (_, _),(a,b),_=cv2.minAreaRect(contour)
        short,long=sorted((a,b))
        if short<12 or not 2.4<=long/short<=4.2 or area/(a*b)<.65:continue
        bodies.append([x,y,w,h])
    caps,_=candidates(image,min_axis_ratio=.65 if expected_cap_diameter_px is not None else .8,min_area=80)
    if expected_cap_diameter_px is not None:
        if not math.isfinite(expected_cap_diameter_px) or expected_cap_diameter_px<=0:raise ValueError('Invalid expected cap diameter')
        caps=[c for c in caps if .55*expected_cap_diameter_px<=max(c['bbox_xywh'][2:])<=1.7*expected_cap_diameter_px]
    if lying_proposals is not None and len(lying_proposals)==1:
        x,y,w,h=lying_proposals[0]['bbox_xywh']
        outside=[c for c in caps if not (x-4<=c['bbox_xywh'][0]+c['bbox_xywh'][2]/2<=x+w+4 and y-4<=c['bbox_xywh'][1]+c['bbox_xywh'][3]/2<=y+h+4)]
        if not outside:return dict(candidate='lying',bbox=[x,y,w,h],reason='Narrow cap and shoulder match one lying bottle; small bright fixtures excluded by size')
        return dict(unknown,reason='Multiple bottle-sized appearances')
    if lying_proposals is not None and len(lying_proposals)>1:return dict(unknown,reason='Multiple lying-bottle cap/shoulder candidates')
    if len(bodies)==1 and not caps:
        return dict(candidate='lying',bbox=bodies[0],reason='Elongated white-body appearance in overhead view')
    if not bodies and len(caps)==1:
        return dict(candidate='upright',bbox=caps[0]['bbox_xywh'],reason='Single circular-cap appearance in overhead view')
    if bodies or caps:return dict(unknown,reason='Competing or ambiguous bottle appearances')
    return unknown


def expected_cap_pixels(calibration, base_camera):
    """Broad appearance-size prior for the known 26 mm cap, never metric grasp evidence."""
    camera=np.asarray(base_camera,float)
    downward=-camera[2,2]
    distance=(camera[2,3]-.128)/downward if downward>0 else -1.
    if distance<.15:return None
    return float(.026*(calibration.k[0,0]+calibration.k[1,1])/2/distance)


class PostureTracker:
    """Fresh distinct observations; revoke stable appearance on the first change."""
    def __init__(self):
        self.stamp=None;self.at=None;self.pending=None;self.count=0;self.stable='unknown'
        self.bbox=None;self.generation=0;self.reason='Waiting for camera';self.last_joints=None
        self.misses=0

    def update(self, observation, stamp, now, joints):
        if not math.isfinite(now) or not isinstance(stamp,int) or stamp<=0:raise ValueError('Invalid posture timestamp')
        if self.stamp is not None and stamp<=self.stamp:return
        label=observation['candidate'];bbox=observation.get('bbox')
        if label not in ('unknown','lying','upright'):raise ValueError('Invalid posture hypothesis')
        q=np.asarray(joints,float)
        if q.shape!=(6,) or not np.isfinite(q).all():raise ValueError('Expected six finite joints')
        if label=='unknown':
            self.stamp=stamp;self.misses+=1;self.reason=observation['reason']
            # One missed image-time match must not repeatedly erase an otherwise
            # stationary hypothesis. Unknown observations never refresh its age.
            if self.misses>=3 or self.at is None or now-self.at>.6:
                if self.stable!='unknown':self.generation+=1
                self.stable='unknown';self.count=0;self.pending='unknown'
            return
        self.misses=0
        changed=self.pending!=label or self.at is None or now-self.at>.6
        if self.last_joints is not None and np.max(abs(q-self.last_joints))>np.radians(.2):changed=True
        if bbox is not None and self.bbox is not None:
            previous=np.array(self.bbox,float);current=np.array(bbox,float)
            if np.linalg.norm((previous[:2]+previous[2:]/2)-(current[:2]+current[2:]/2))>8:changed=True
            if np.max(abs(current[2:]/previous[2:]-1))>.15:changed=True
        if changed:
            if self.stable!='unknown':self.generation+=1
            self.stable='unknown';self.count=0
        self.pending=label;self.bbox=bbox;self.at=now;self.stamp=stamp;self.last_joints=q
        self.count=self.count+1 if label!='unknown' else 0
        if self.count>=4:self.stable=label
        self.reason=observation['reason']

    def snapshot(self,now):
        fresh=self.at is not None and 0<=now-self.at<=.6
        if not fresh and self.stable!='unknown':
            self.generation+=1;self.stable='unknown';self.count=0
        return dict(posture=self.stable if fresh else 'unknown',candidate=self.pending if fresh else 'unknown',
                    stable_frames=self.count if fresh else 0,bbox=self.bbox if fresh else None,
                    reason=self.reason if fresh else 'Camera/posture observation stale',generation=self.generation,
                    joints_rad=self.last_joints.tolist() if self.last_joints is not None else None,
                    scope='Overhead appearance hypothesis only; not bottle identity or metric grasp pose',
                    automatic_dispatch_enabled=False,grasp_authorized=False)
