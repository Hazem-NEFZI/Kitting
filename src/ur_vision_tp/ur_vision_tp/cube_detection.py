"""Classical white-cube appearance baseline. 2D candidates, not grasp poses."""
import cv2
import numpy as np


def candidates(image):
    if image is None or image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3:
        raise ValueError('Expected uint8 BGR image')
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    # Initial controlled-scene baseline; parameters must be evaluated on held-out scenes.
    mask=cv2.inRange(hsv,np.array([0,0,190],np.uint8),np.array([179,90,255],np.uint8))
    kernel=np.ones((3,3),np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    found=[];height,width=image.shape[:2]
    for contour in contours:
        area=float(cv2.contourArea(contour))
        if not 400<=area<=.2*height*width:continue
        x,y,w,h=cv2.boundingRect(contour)
        if x<=1 or y<=1 or x+w>=width-1 or y+h>=height-1:continue
        rect=cv2.minAreaRect(contour);rw,rh=rect[1]
        if min(rw,rh)<=0:continue
        aspect=max(rw,rh)/min(rw,rh);fill=area/(rw*rh)
        poly=cv2.approxPolyDP(contour,.025*cv2.arcLength(contour,True),True)
        if aspect>1.5 or fill<.8 or len(poly)!=4 or not cv2.isContourConvex(poly):continue
        found.append(dict(label='white_square_candidate',bbox_xywh=[x,y,w,h],centre_px=list(map(float,rect[0])),
                          quadrilateral_px=poly.reshape(4,2).tolist(),area_px=area,aspect_ratio=aspect,rectangular_fill=fill))
    return sorted(found,key=lambda r:r['area_px'],reverse=True),mask


def run_capture(args,detector=candidates,method='OpenCV HSV threshold + quadrilateral geometry',folder_label='cube_detection',limitation='White square appearance is not unique cube identification. No metric position, orientation or grasp inferred; physical height still requires confirmation.'):
    import json,hashlib
    from pathlib import Path
    from .cli import new_directory,write_json,write_png
    from .calibration import Calibration
    capture=Path(args.capture).expanduser().resolve();meta=json.loads((capture/'metadata.json').read_text())
    if meta.get('image_file')!='image.png':raise ValueError('Unexpected image filename')
    source=capture/'image.png'
    if hashlib.sha256(source.read_bytes()).hexdigest()!=meta['image_sha256']:raise ValueError('Snapshot checksum mismatch')
    image=cv2.imread(str(source));Calibration.from_dict(meta['calibration']).check_image(image)
    found,mask=detector(image);annotated=image.copy()
    for i,det in enumerate(found):
        poly=np.array(det.get('quadrilateral_px',det.get('outline_px')),np.int32);cv2.polylines(annotated,[poly],True,(0,255,0),2)
        x,y,_,_=det['bbox_xywh'];cv2.putText(annotated,f'candidate {i}',(x,max(15,y-6)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,0),1)
    folder=new_directory(capture,folder_label)
    report=dict(schema=1,robot_motion=False,depth_used=False,method=method,
                source_capture=str(capture),image_sha256=meta['image_sha256'],calibration=meta['calibration'],candidates=found,
                pose_available=False,grasp_authorized=False,
                limitation=limitation)
    write_png(folder/'annotated.png',annotated);write_png(folder/'mask.png',mask);write_json(folder/'detections.json',report)
    return dict(report,report=str(folder/'detections.json'),annotated_image=str(folder/'annotated.png'))
