"""Read-only comparison of camera delivery. No robot imports or publishers."""
import time
import numpy as np
import rclpy
from .acquisition import RGBReader, stamp_ns


def summarize(records, started, ended):
    if not records:
        return dict(frames=0, passed=False, reason='No frames received')
    arrivals=np.array([r[0] for r in records])
    stamps=np.array([r[1] for r in records],dtype=np.int64)
    ages=np.array([r[2] for r in records])
    gaps=np.diff(np.r_[started,arrivals,ended])
    sensor_gaps=np.diff(stamps)/1e9
    return dict(frames=len(records),effective_fps=len(records)/(ended-started),
                max_arrival_gap_ms=float(max(gaps)*1000),
                max_sensor_gap_ms=float(max(sensor_gaps)*1000) if len(sensor_gaps) else None,
                max_age_ms=float(max(ages)*1000),
                stale_frames=int(sum(ages>.12)),future_frames=int(sum(ages<-.05)),
                passed=bool(len(records)/(ended-started)>=27 and max(gaps)<=.12
                            and np.all((ages>=-.05)&(ages<=.12))
                            and np.all(sensor_gaps>0) and np.all(sensor_gaps<=.12)))


class TransportReader(RGBReader):
    def __init__(self,image_topic,info_topic,mode):
        self.recording=False
        self.image_records=[];self.info_records=[];self.pair_records=[]
        super().__init__(image_topic,info_topic,mode)

    def record(self,message,records):
        if self.recording:
            t=stamp_ns(message.header)
            records.append((time.monotonic(),t,(self.get_clock().now().nanoseconds-t)/1e9))

    def on_image(self,message):
        self.record(message,self.image_records)
        super().on_image(message)

    def on_info(self,message):
        self.record(message,self.info_records)
        super().on_info(message)

    def _match(self):
        previous=self.last_pair
        super()._match()
        if self.last_pair is not None and self.last_pair is not previous:
            self.record(self.last_pair[0],self.pair_records)


def run_transport_check(args):
    from .cli import new_directory,write_json
    results={}
    rclpy.init(args=[])
    try:
        for mode in ('best_effort','reliable'):
            node=TransportReader(args.image_topic,args.info_topic,mode)
            try:
                warmup=time.monotonic()+2.
                while time.monotonic()<warmup:
                    rclpy.spin_once(node,timeout_sec=.02)
                endpoints=node.get_publishers_info_by_topic(args.image_topic)
                print('READ ONLY: measuring '+mode+' camera delivery for 12 seconds.',flush=True)
                started=time.monotonic();node.recording=True
                while time.monotonic()-started<12:
                    rclpy.spin_once(node,timeout_sec=.02)
                ended=time.monotonic();node.recording=False
                results[mode]=dict(
                    image_publishers=[dict(node=e.node_namespace+'/'+e.node_name,
                                           reliability=str(e.qos_profile.reliability),
                                           durability=str(e.qos_profile.durability)) for e in endpoints],
                    images=summarize(node.image_records,started,ended),
                    camera_info=summarize(node.info_records,started,ended),
                    matched_pairs=summarize(node.pair_records,started,ended),
                    last_acquisition_error=node.last_error)
            finally:
                node.destroy_node()
    finally:
        rclpy.shutdown()
    good=[mode for mode in ('reliable','best_effort')
          if results[mode]['matched_pairs']['passed']
          and len(results[mode]['image_publishers'])==1]
    report=dict(robot_motion=False,results=results,
                recommended_qos=good[0] if good else None,
                next_step=('Run check-feedback with the recommended QoS before any motion.'
                           if good else 'Neither mode passed; do not execute visual motion.'))
    folder=new_directory(args.output_dir,'transport_check')
    write_json(folder/'transport.json',report)
    return dict(report,report=str(folder/'transport.json'))
