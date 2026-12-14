"""Known white bottle silhouette proposals. Geometry is verified separately.

A narrow cap end must be distinguishable from the wide bottom. An elongated
white region alone is never enough to choose which end to grip.
"""
import cv2
import numpy as np


def _candidates(image, downward_cosine, closing_size=9, min_value=130):
    if not np.isfinite(downward_cosine) or downward_cosine < .93:
        return []
    if image is None or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('Expected BGR image')
    height,width=image.shape[:2]
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,np.array([0,0,min_value],np.uint8),np.array([179,100,255],np.uint8))
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((closing_size,closing_size),np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    result=[]
    for contour in contours:
        x,y,w,h=cv2.boundingRect(contour);area=cv2.contourArea(contour)
        if not 600<=area<=.2*height*width or min(x,y)<=3 or x+w>=width-3 or y+h>=height-3:
            continue
        solid=np.zeros((h,w),np.uint8)
        cv2.drawContours(solid,[contour-np.array([x,y],dtype=np.int32)],-1,255,cv2.FILLED)
        yy,xx=np.nonzero(solid);pixels=np.column_stack((xx+x,yy+y)).astype(float)
        centre=pixels.mean(axis=0)
        values,vectors=np.linalg.eigh(np.cov((pixels-centre).T))
        along=vectors[:,-1];across=np.array([-along[1],along[0]])
        longitudinal=(pixels-centre)@along;transverse=(pixels-centre)@across
        lo,hi=longitudinal.min(),longitudinal.max();length=hi-lo
        def band(a,b):
            part=transverse[(longitudinal>=lo+a*length)&(longitudinal<=lo+b*length)]
            return float(np.percentile(part,98)-np.percentile(part,2)) if len(part)>10 else 0.
        body=band(.35,.65);ends=[band(.07,.18),band(.82,.93)]
        if body<12 or not 2.4<=length/body<=4.8:continue
        narrow=int(np.argmin(ends));wide=1-narrow
        # A cylindrical lookalike with equal ends has no observable cap direction.
        if not .45<=ends[narrow]/body<=.82 or ends[wide]/body<.83 or ends[narrow]/ends[wide]>.82:
            continue
        shoulder=band(.25,.4) if narrow==0 else band(.6,.75)
        if shoulder<body*.85 or ends[narrow]/shoulder>.85:continue
        endpoint=[]
        for a,b,t in [(0,.05,lo),(.95,1,hi)]:
            part=transverse[(longitudinal>=lo+a*length)&(longitudinal<=lo+b*length)]
            endpoint.append((centre+along*t+across*np.median(part)).tolist())
        cap=np.array(endpoint[narrow]);bottom=np.array(endpoint[wide])
        # Known 25 mm cap on the 128 mm bottle: visual grip-centre proposal.
        neck=cap+(bottom-cap)*(25./2/128.)
        result.append(dict(cap_face_px=endpoint[narrow],bottom_face_px=endpoint[wide],
            cap_grip_centre_px=neck.tolist(),cap_to_shoulder_width_ratio=ends[narrow]/shoulder,
            bbox_xywh=[x,y,w,h],body_width_px=body,cap_width_px=ends[narrow],
            segmentation_profile='white_silhouette_narrow_cap_v1',
            scope='Known bottle appearance proposal; requires metric and temporal validation'))
    return result


def candidates(image, downward_cosine):
    """Bounded segmentation recovery for label gaps and shaded transparent body."""
    for closing,value in [(9,130),(13,130),(13,110)]:
        found=_candidates(image,downward_cosine,closing,value)
        if found:
            for row in found:row['segmentation_profile']=f'white_silhouette_cap_close{closing}_v{value}'
            return found
    return []


def reconstruct(proposal,cal,base_camera,marker,body_diameter_mm=40.,length_mm=128.,marker_support_mm=6.):
    from .lying_bottle import reconstruct_axis
    scene=reconstruct_axis([proposal['cap_face_px'],proposal['bottom_face_px']],cal,base_camera,
                           marker[2],body_diameter_mm,length_mm,marker_support_mm)
    # Pixel width checks are approximate only; endpoint/plane reconstruction has
    # its own measured-length rejection and determines the metric grasp target.
    ratio=proposal['cap_width_px']/proposal['body_width_px']
    if not .45<=ratio<=.82:raise ValueError('Lying cap/body silhouette ratio is inconsistent')
    # Check absolute body size as well as silhouette proportions. A small white
    # fixture with the same aspect ratio must not become a 40 mm bottle.
    axis=np.array(scene['bottom_to_cap_axis_base'])
    transverse=np.cross(axis,[0.,0.,1.]);transverse/=np.linalg.norm(transverse)
    centre=np.array(scene['axis_midpoint_base_m'])
    points=np.array([centre-transverse*body_diameter_mm/2000,centre+transverse*body_diameter_mm/2000])
    camera=np.asarray(base_camera,float)
    optical=(points-camera[:3,3])@camera[:3,:3]
    pixels,_=cv2.projectPoints(optical,np.zeros(3),np.zeros(3),cal.k,cal.d)
    expected_width=float(np.linalg.norm(pixels[1]-pixels[0]))
    if not np.isfinite(expected_width) or expected_width<=1e-6:raise ValueError('Cannot validate apparent bottle width')
    if not .65<=proposal['body_width_px']/expected_width<=1.35:
        raise ValueError('Lying body width inconsistent with measured 40 mm bottle')
    scene['body_width_check']=dict(observed_px=proposal['body_width_px'],expected_px=expected_width)
    return scene
