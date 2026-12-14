"""Isolated synthetic camera test: no driver, robot, or motion interfaces."""
import os
import time
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from ur_vision_tp.acquisition import RGBReader, camera_qos, stamp_ns, validate_pair
from ur_vision_tp.search_camera import SearchCameraExecutor


def main():
    if os.environ.get('ROS_DOMAIN_ID')!='98' or os.environ.get('ROS_LOCALHOST_ONLY')!='1':
        raise RuntimeError('Requires isolated DDS domain 98 and localhost only')
    rclpy.init(args=[])
    reader=RGBReader('/offline_search/image','/offline_search/info')
    publisher=Node('offline_search_camera_publisher')
    images=publisher.create_publisher(Image,'/offline_search/image',camera_qos())
    infos=publisher.create_publisher(CameraInfo,'/offline_search/info',camera_qos())
    def publish():
        image=Image();image.header.stamp=publisher.get_clock().now().to_msg()
        image.header.frame_id='offline_optical';image.width=4;image.height=4
        image.encoding='rgb8';image.step=12;image.data=[0]*48
        info=CameraInfo();info.header=image.header;info.width=4;info.height=4
        info.distortion_model='plumb_bob';info.k=[10.,0.,2.,0.,10.,2.,0.,0.,1.]
        images.publish(image);infos.publish(info)
    timer=publisher.create_timer(.03,publish)
    owner=SearchCameraExecutor(reader)
    owner.executor.add_node(publisher)
    try:
        deadline=time.monotonic()+5
        while reader.last_pair is None and time.monotonic()<deadline:time.sleep(.02)
        assert reader.last_pair is not None,reader.last_error
        first=stamp_ns(reader.last_pair[0].header)
        # The foreground does no ROS spinning throughout this simulated planning pause.
        time.sleep(.8)
        owner.poll()
        pair=reader.last_pair
        assert stamp_ns(pair[0].header)>first
        validate_pair(pair[0],pair[1],reader.get_clock().now().nanoseconds)
        timer.cancel();time.sleep(.7)
        try:validate_pair(*reader.last_pair[:2],reader.get_clock().now().nanoseconds)
        except ValueError as error:assert 'timestamp' in str(error)
        else:raise AssertionError('Stopped stream was accepted')
        print('PASS: real ROS callbacks stayed fresh during blocked foreground; stopped stream rejected.')
    finally:
        owner.close();reader.destroy_node();publisher.destroy_node();rclpy.shutdown()


if __name__=='__main__':main()
