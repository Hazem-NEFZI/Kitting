"""White circular cap appearance baseline; no metric pose or grasp inference."""
import cv2
import numpy as np


def candidates(image, min_axis_ratio=.65, min_value=190, min_area=250):
    if not np.isfinite(min_area) or not 80 <= min_area <= 250:
        raise ValueError('Minimum cap area must be in 80..250 pixels')
    if not np.isfinite(min_axis_ratio) or not .2 <= min_axis_ratio <= 1:
        raise ValueError('Invalid minimum cap axis ratio')
    if not isinstance(min_value, int) or not 190 <= min_value <= 250:
        raise ValueError('Cap brightness threshold must be an integer in 190..250')
    if image is None or image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3:
        raise ValueError('Expected uint8 BGR image')
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,np.array([0,0,min_value],np.uint8),np.array([179,90,255],np.uint8))
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    found=[];height,width=image.shape[:2]
    for contour in contours:
        area=float(cv2.contourArea(contour));perimeter=cv2.arcLength(contour,True)
        if not min_area<=area<=.1*height*width or perimeter<=0 or len(contour)<5:continue
        x,y,w,h=cv2.boundingRect(contour)
        if x<=1 or y<=1 or x+w>=width-1 or y+h>=height-1:continue
        circularity=4*np.pi*area/perimeter**2
        ellipse=cv2.fitEllipse(contour);major=max(ellipse[1]);minor=min(ellipse[1])
        poly=cv2.approxPolyDP(contour,.02*perimeter,True)
        if major<=0 or minor/major<min_axis_ratio or circularity<.65 or len(poly)<6:continue
        angle=np.radians(ellipse[2]);rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        normalized=(contour.reshape(-1,2)-np.array(ellipse[0]))@rotation/(np.array(ellipse[1])/2)
        radial_error=float(np.percentile(abs(np.linalg.norm(normalized,axis=1)-1),90))
        ellipse_fill=area/(np.pi*major*minor/4)
        if radial_error>.15 or not .8<=ellipse_fill<=1.1:continue
        found.append(dict(label='white_circular_cap_candidate',bbox_xywh=[x,y,w,h],centre_px=list(map(float,ellipse[0])),
                          outline_px=contour.reshape(-1,2).tolist(),ellipse_axes_px=list(map(float,ellipse[1])),
                          area_px=area,circularity=float(circularity),ellipse_radial_error_p90=radial_error,ellipse_fill=float(ellipse_fill)))
    return sorted(found,key=lambda r:r['area_px'],reverse=True),mask


def run_capture(args):
    from .cube_detection import run_capture as saved_detection
    return saved_detection(args,detector=candidates,method='OpenCV white-region segmentation + circular/elliptic geometry',
                           folder_label='bottle_detection',limitation='A white circular cap is not unique bottle identification. No 6D pose, metric location, yaw or grasp inferred; rotational symmetry and dimensions require separate treatment.')
