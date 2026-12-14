"""Read-only marker-loss/reacquisition state machine. No robot interfaces."""
import time


class Visibility:
    def __init__(self):
        self.state='ACQUIRING';self.consecutive=0;self.last_valid=None;self.last_stamp=None
        self.losses=0;self.recoveries=0

    def update(self,now,stamp,valid):
        if self.last_valid is not None and now-self.last_valid>.12:
            if self.state=='TRACKING':self.losses+=1
            self.state='LOST';self.consecutive=0
        if stamp is None or (self.last_stamp is not None and stamp<=self.last_stamp):return self.state
        self.last_stamp=stamp
        if not valid:
            self.consecutive=0
            if self.state=='TRACKING':self.losses+=1
            self.state='LOST';return self.state
        self.last_valid=now;self.consecutive+=1
        if self.consecutive>=5:
            if self.state=='LOST':self.recoveries+=1
            self.state='TRACKING'
        return self.state


def run_check(args):
    import json
    from pathlib import Path
    import rclpy
    from cv_bridge import CvBridge
    from .acquisition import RGBReader,stamp_ns,validate_pair
    from .markers import detect
    from .cli import new_directory,write_json
    desired=json.loads(Path(args.desired_view).read_text())
    node=None;rclpy.init(args=[]);machine=Visibility();events=[]
    try:
        node=RGBReader(args.image_topic,args.info_topic,args.camera_qos);bridge=CvBridge()
        started=time.monotonic();last=None;previous=None
        print('READ ONLY. Robot must stay stationary. Show marker, cover it briefly, then uncover it. Observing for 30 seconds.',flush=True)
        while time.monotonic()-started<30:
            rclpy.spin_once(node,timeout_sec=.02);now=time.monotonic();stamp=None;valid=False
            if node.last_pair is not None:
                image,info,cal=node.last_pair;t=stamp_ns(image.header)
                if t!=last:
                    last=t;stamp=t
                    try:
                        validate_pair(image,info,node.get_clock().now().nanoseconds,max_age=.12)
                        if cal.to_dict()!=desired['calibration']:raise RuntimeError('Camera intrinsics changed')
                        found=[m for m in detect(bridge.imgmsg_to_cv2(image,'bgr8'),cal,desired['dictionary'],desired['marker_side_m']) if m['id']==desired['marker_id']]
                        valid=len(found)==1 and bool(found[0]['pose_candidates']) and found[0]['pose_candidates'][0]['reprojection_point_rms_px']<=2.5
                    except ValueError:valid=False
            state=machine.update(now,stamp,valid)
            if state!=previous:
                print(state,flush=True);events.append(dict(elapsed_s=now-started,state=state));previous=state
        report=dict(robot_motion=False,losses=machine.losses,recoveries=machine.recoveries,
                    final_state=machine.state,passed=machine.losses>=1 and machine.recoveries>=1 and machine.state=='TRACKING',events=events,
                    limitation='Stationary visibility test only. No search motion or controller recovery is validated.')
        folder=new_directory(args.output_dir,'reacquisition_check');write_json(folder/'report.json',report)
        return dict(report,report=str(folder/'report.json'))
    finally:
        if node is not None:node.destroy_node()
        rclpy.shutdown()
