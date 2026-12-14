import json,time
import cv2
import numpy as np
from ur_vision_tp.perception_feedback import publish,current
from ur_vision_tp.search_memory import SceneMemory


def test_overlay_is_live_only_for_same_view_and_fresh_sensor_image(tmp_path):
    path=tmp_path/'memory.json';now=time.time()
    image=np.zeros((100,100,3),np.uint8)
    proposal=dict(cap_face_px=[30,30],bottom_face_px=[30,80],cap_grip_centre_px=[30,35])
    publish(path,image,int(now*1e9),{'joint':1.},[dict(id=0,corners_px=[[40,40],[60,40],[60,60],[40,60]])],
            [proposal],[],SceneMemory(),'lying')
    data=current(path,{'joint':1.},now=now+.01)
    assert data['decoded_ids']==[0] and data['lying_candidates']==1
    assert cv2.imread(str(path.with_suffix('.perception.jpg'))) is not None
    assert current(path,{'joint':1.1},now=now+.01) is None
    assert current(path,{'joint':1.},now=now+1) is None
    # CPU processing time must not make an old sensor image fresh again.
    data=json.loads(path.with_suffix('.perception.json').read_text());data['image_stamp_ns']-=2_000_000_000
    path.with_suffix('.perception.json').write_text(json.dumps(data))
    assert current(path,{'joint':1.},now=now+.01) is None
