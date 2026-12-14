"""Viewer lifecycle regression, with no real GUI or ROS connections."""
from types import SimpleNamespace
import numpy as np
import pytest


@pytest.mark.parametrize('visibility,keys,expected_spins', [
    ([0.,1.,1.,0.], [-1,-1,-1,-1], 4),
    ([-1.,-1.], [-1,-1,ord('q')], 3)])
def test_window_mapping_and_unsupported_visibility_do_not_exit_early(monkeypatch, visibility, keys, expected_spins):
    import rclpy
    import cv_bridge
    from ur_vision_tp import camera_view, acquisition
    monkeypatch.setenv('DISPLAY', ':test')
    image=np.zeros((480,640,3),dtype=np.uint8)
    class Reader:
        last_pair=None
        destroyed=False
        def __init__(self,*args): pass
        def get_clock(self):return SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=100))
        def destroy_node(self):self.destroyed=True
    reader=Reader(); spins=[]
    def spin(node, **kwargs):
        spins.append(1)
        if len(spins)>=2: node.last_pair=(SimpleNamespace(header=None),None,None)
    monkeypatch.setattr(acquisition,'RGBReader',lambda *args:reader)
    monkeypatch.setattr(acquisition,'stamp_ns',lambda header:1)
    monkeypatch.setattr(acquisition,'validate_pair',lambda *args,**kwargs:None)
    monkeypatch.setattr(cv_bridge,'CvBridge',lambda:SimpleNamespace(imgmsg_to_cv2=lambda *args:image))
    monkeypatch.setattr(rclpy,'init',lambda **kwargs:None)
    monkeypatch.setattr(rclpy,'ok',lambda:True)
    monkeypatch.setattr(rclpy,'shutdown',lambda:None)
    monkeypatch.setattr(rclpy,'spin_once',spin)
    monkeypatch.setattr(camera_view,'annotate',lambda im,cal:im)
    for name in ('namedWindow','resizeWindow','imshow','destroyAllWindows'):
        monkeypatch.setattr(camera_view.cv2,name,lambda *args:None)
    values=iter(visibility); presses=iter(keys)
    monkeypatch.setattr(camera_view.cv2,'getWindowProperty',lambda *args:next(values))
    monkeypatch.setattr(camera_view.cv2,'waitKey',lambda *args:next(presses))
    result=camera_view.run(SimpleNamespace(image_topic='image',info_topic='info',camera_qos='reliable'))
    assert len(spins)==expected_spins
    assert result==dict(robot_motion=False,frames_displayed=1)
    assert reader.destroyed
