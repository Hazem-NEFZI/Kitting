"""Explicitly confirmed, bounded visual return to a saved view; no MoveIt."""
from collections import deque,OrderedDict
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time
import cv2
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image,CameraInfo
from std_msgs.msg import Float64MultiArray
from rcl_interfaces.srv import GetParameters
from ur_velocity_tp.cli import (Robot,VELOCITY,TRAJECTORY,joint_and_workspace_guard)
from ur_velocity_tp.model import description
from ur_velocity_tp.kinematics import feedback_velocity
from ur_velocity_tp.motion_profile import JointVelocityProfile
from .acquisition import RGBReader,stamp_ns,validate_pair,camera_qos
from .tracking import checked_transform
from .markers import detect
from .pbvs_control import BoardEstimator,tool_target,pose_error,guard_error,synchronized_joints


class VisionRobot(Robot):
    _store=RGBReader._store
    def _match(self):
        RGBReader._match(self)
        if self.last_pair is not None:
            t=stamp_ns(self.last_pair[0].header)
            if not self.matched_pairs or stamp_ns(self.matched_pairs[-1][0].header)!=t:
                self.matched_pairs.append(self.last_pair)
    def on_image(self,m):
        if self.vision_enabled:RGBReader.on_image(self,m)

    def on_info(self,m):
        if self.vision_enabled:RGBReader.on_info(self,m)

    def __init__(self,args):
        super().__init__(args)
        self.vision_enabled=True
        self._images,self._infos=OrderedDict(),OrderedDict()
        self.matched_pairs=deque(maxlen=8)
        self.samples=[];self.last_pair=None;self.last_error='No images'
        self.history=deque(maxlen=1500)
        self.pose_sync_reason='Waiting for measured joints'
        self.create_subscription(Image,args.image_topic,self.on_image,camera_qos(getattr(args,'camera_qos','reliable')))
        self.create_subscription(CameraInfo,args.info_topic,self.on_info,camera_qos(getattr(args,'camera_qos','reliable')))

    def on_joints(self,m):
        super().on_joints(m)
        if len(m.name)!=len(m.position) or len(set(m.name))!=len(m.name):return
        try:t=stamp_ns(m.header)
        except ValueError:return
        q=dict(zip(m.name,m.position))
        if all(np.isfinite(v) for v in q.values()):self.history.append((t,q))

    def reset_visual_streams(self):
        self.history.clear();self._images.clear();self._infos.clear()
        if hasattr(self,'matched_pairs'):self.matched_pairs.clear()
        self.samples.clear();self.last_pair=None
        self.pose_sync_reason='Waiting for post-confirmation image/joint coverage'

    def pose_at(self,t):
        q,self.pose_sync_reason=synchronized_joints(self.history,t,self.model.names)
        if q is None:return None
        p,r,_=self.model.fk_jacobian(q);a=np.eye(4);a[:3,:3]=r;a[:3,3]=p
        return a


def select_synchronized_pair(robot,last_image):
    """Select the newest unprocessed fresh pair covered by measured joints."""
    now_ns=robot.get_clock().now().nanoseconds;reason='';waits=0
    for pair in reversed(robot.matched_pairs):
        t=stamp_ns(pair[0].header)
        if last_image is not None and t<=last_image:continue
        if not -.05<=(now_ns-t)/1e9<=.12:
            reason='No fresh synchronized image within 120 ms';continue
        a=robot.pose_at(t)
        if a is None:
            reason=robot.pose_sync_reason;waits+=1;continue
        return pair,a,'',waits
    return None,None,reason,waits


class VisualFeedback:
    def __init__(self,robot,candidate,desired):
        from cv_bridge import CvBridge
        self.robot=robot;self.candidate=candidate;self.desired=desired;self.bridge=CvBridge()
        self.x=checked_transform(candidate['T_tool0_camera'])
        self.bstar=checked_transform(desired['pose_candidates'][desired['selected_branch']]['T_camera_marker'])
        from .reprojection_tracker import refine_reference
        from .calibration import Calibration
        self.bstar=refine_reference(desired['corners_px'],Calibration.from_dict(desired['calibration']),
                                    desired['marker_side_m'],self.bstar)
        from .reprojection_tracker import ReprojectionTracker
        self.estimator=ReprojectionTracker();self.last_image=None;self.valid_time=0.;self.goal=None
        self.board=None;self.corners_error=float('inf');self.reason='Waiting for nine fresh RGB poses'
        self.diagnostics=dict(updates=0,waiting_for_joint_coverage=0,rejected_pose=0,estimator_wait=0)
        self.accepted_image_stamp=None
        self.last_observation=None
        self.startup_observations=deque(maxlen=180)
        self.processing_ms=deque(maxlen=1000)
        self.processed_image_gaps_ms=deque(maxlen=1000)

    def update(self):
        started=time.monotonic()
        try:
            return self._update()
        finally:
            self.processing_ms.append((time.monotonic()-started)*1000)

    def _update(self):
        pair,a,reason,waits=select_synchronized_pair(self.robot,self.last_image)
        self.diagnostics['waiting_for_joint_coverage']+=waits
        if pair is None:
            if reason:self.reason=reason
            return False
        image,info,cal=pair;t=stamp_ns(image.header)
        if self.last_image is not None:
            self.processed_image_gaps_ms.append((t-self.last_image)/1e6)
        self.last_image=t
        validate_pair(image,info,self.robot.get_clock().now().nanoseconds,max_age=.12)
        if cal.to_dict()!=self.candidate['camera_calibration']:raise RuntimeError('Camera intrinsics changed')
        target=self.candidate['target']
        markers=[m for m in detect(self.bridge.imgmsg_to_cv2(image,desired_encoding='bgr8'),cal,
                                  target['dictionary'],target['black_square_side_m']) if m['id']==target['marker_id']]
        if len(markers)!=1:
            self.reason='Target marker lost or duplicated';return False
        m=markers[0];poses=m['pose_candidates']
        self.last_observation=dict(image_stamp_ns=t,T_base_tool0=a.tolist(),
                                   corners_px=m['corners_px'],pose_candidates=poses)
        b=self.estimator.update(t,a,self.x,m['corners_px'],cal,target['black_square_side_m'],poses)
        self.startup_observations.append(dict(observation=self.last_observation,estimator=dict(self.estimator.status)))
        if b is None:
            self.diagnostics['estimator_wait']+=1
            self.reason='Waiting for a consistent marker window: '+json.dumps(self.estimator.status)
            return False
        self.goal=tool_target(b,self.bstar,self.x);self.board=b
        pix=np.array(m['corners_px'])-np.array(self.desired['corners_px'])
        self.corners_error=float(np.sqrt(np.mean(np.sum(pix*pix,axis=1))))
        self.valid_time=time.monotonic();self.reason=''
        self.accepted_image_stamp=t;self.diagnostics['updates']+=1
        return True

    def require_fresh(self):
        image_stale=(self.accepted_image_stamp is not None and
                     (self.robot.get_clock().now().nanoseconds-self.accepted_image_stamp)/1e9>.12)
        if self.goal is None or time.monotonic()-self.valid_time>.12 or image_stale:
            raise RuntimeError('Camera feedback unavailable: '+(self.reason or 'no valid marker update for 120 ms')+
                               '; diagnostics='+json.dumps(self.diagnostics))


class IBVSFeedback(VisualFeedback):
    """Fresh pixel feedback; pose candidates supply approximate depth only."""
    def _update(self):
        pair,a,reason,waits=select_synchronized_pair(self.robot,self.last_image)
        self.diagnostics['waiting_for_joint_coverage']+=waits
        if pair is None:
            if reason:self.reason=reason
            return False
        image,info,cal=pair;t=stamp_ns(image.header);self.last_image=t
        validate_pair(image,info,self.robot.get_clock().now().nanoseconds,max_age=.12)
        if cal.to_dict()!=self.candidate['camera_calibration']:raise RuntimeError('Camera intrinsics changed')
        target=self.candidate['target']
        markers=[m for m in detect(self.bridge.imgmsg_to_cv2(image,'bgr8'),cal,target['dictionary'],target['black_square_side_m']) if m['id']==target['marker_id']]
        if len(markers)!=1 or not markers[0]['pose_candidates']:
            self.reason='IBVS marker missing, duplicated or without valid depth';return False
        m=markers[0];self.depth=float(np.median([p['translation_m'][2] for p in m['pose_candidates']]))
        if not .1<=self.depth<=1.5:raise RuntimeError('IBVS depth outside validated range')
        self.cal=cal;self.corners=np.array(m['corners_px'])
        self.corners_error=float(np.sqrt(np.mean(np.sum((self.corners-np.array(self.desired['corners_px']))**2,axis=1))))
        if self.corners_error>20:raise RuntimeError('IBVS first-test image offset exceeds 20 px')
        self.goal=a.copy();self.board=np.eye(4)
        self.last_observation=dict(image_stamp_ns=t,T_base_tool0=a.tolist(),corners_px=m['corners_px'],pose_candidates=m['pose_candidates'])
        self.valid_time=time.monotonic();self.accepted_image_stamp=t;self.reason=''
        self.diagnostics['updates']+=1
        return True


def current(robot):
    q=robot.measured();p,r,j=robot.model.fk_jacobian(q);a=np.eye(4);a[:3,:3]=r;a[:3,3]=p
    return q,a,j


def collect(robot,candidate,desired,feedback=None):
    if feedback is None:feedback=(IBVSFeedback if getattr(robot,'ibvs_mode',False) else VisualFeedback)(robot,candidate,desired)
    start=time.monotonic()
    q0,a0,_=current(robot)
    while time.monotonic()-start<5:
        robot.spin_for(.02);updated=feedback.update()
        q,a,_=current(robot)
        if any(abs(q[n]-q0[n])>.002 for n in q):raise RuntimeError('Robot moved during visual preflight')
        if updated and feedback.goal is not None:
            try:
                feedback.require_fresh()
            except RuntimeError:
                # Startup work can age the first decoded frame. Await a new
                # accepted observation; never extend the runtime age limit.
                continue
            e,w=pose_error(feedback.goal,a);guard_error(e,w)
            return feedback,q,a
    from .cli import new_directory,write_json
    folder=new_directory(Path.home()/'ros2_tp_ws/tp_data/vision/tracking','failed_preflight')
    write_json(folder/'observations.json',dict(robot_motion=False,candidate=feedback.candidate,
               desired=feedback.desired,samples=list(feedback.startup_observations)))
    raise RuntimeError('Visual preflight timed out: '+feedback.reason+'; saved observations: '+str(folder/'observations.json'))


def check_visual_agreement(feedback,current_pose):
    e,w=pose_error(feedback.goal,current_pose)
    if feedback.corners_error<=2. and (np.linalg.norm(e)>.0025 or np.linalg.norm(w)>np.radians(.5)):
        raise RuntimeError('Image matched, pose uncertain: image error is within 2 px but pose exceeds 2.5 mm / 0.5 degrees; further correction is blocked')


class FeedbackLost(RuntimeError):
    pass


def require_control_feedback(robot,feedback):
    try:
        feedback.require_fresh()
    except RuntimeError as error:
        if isinstance(feedback,IBVSFeedback):
            # Zero immediately; the outer finally block also zeros and restores
            # the trajectory controller. Reappearance never resumes this run.
            robot.zero()
            raise FeedbackLost(str(error)) from error
        raise


def drive(robot,feedback,start_pose,records):
    profile=JointVelocityProfile(6,.02,.08,.4)
    started=prior=time.monotonic();last_print=0.;best=float('inf');progress=started;stable=0
    initial_board=feedback.board.copy()
    ibvs=isinstance(feedback,IBVSFeedback)
    initial_corner_error=feedback.corners_error
    initial_joints=robot.measured()
    settling=False
    while time.monotonic()-started<90:
        robot.spin_for(max(0.,prior+.02-time.monotonic()))
        now=time.monotonic();dt=now-prior
        if dt>.12:raise RuntimeError('Visual control timing gap exceeded 120 ms')
        robot.check_signals();fresh=feedback.update();require_control_feedback(robot,feedback)
        q,a,j=current(robot);e,w=pose_error(feedback.goal,a);guard_error(e,w)
        if any(abs(q[n]-initial_joints[n])>np.radians(15) for n in q):
            raise RuntimeError('First-test joint excursion exceeds 15 degrees')
        travel,turn=pose_error(a,start_pose)
        if np.linalg.norm(travel)>.04 or np.linalg.norm(turn)>np.radians(12):
            raise RuntimeError('First-test travel bound exceeded: 40 mm / 12 degrees')
        bp,bw=pose_error(feedback.board,initial_board)
        if np.linalg.norm(bp)>.005 or np.linalg.norm(bw)>np.radians(2):
            raise RuntimeError('Estimated fixed marker moved or its pose estimate drifted')
        if fresh and now-started>2 and feedback.corners_error>initial_corner_error+.75:
            raise RuntimeError('Observed image error increased during return; stopping inconsistent pose correction')
        if fresh and not settling:
            check_visual_agreement(feedback,a)
        metric=feedback.corners_error*.001 if ibvs else float(np.linalg.norm(e)+.05*np.linalg.norm(w))
        within=np.linalg.norm(e)<=.0015 and np.linalg.norm(w)<=np.radians(.5) and feedback.corners_error<=2.
        if np.linalg.norm(e)<=.0025 and np.linalg.norm(w)<=np.radians(.5) and feedback.corners_error<=2.:
            settling=True
        if metric<best-.0001:best=metric;progress=now
        if not within and now-progress>12:raise RuntimeError('Visual error stopped decreasing')
        if not settling and now-started>2 and metric>best+.003:raise RuntimeError('Visual error increased')
        if settling:desired=np.zeros(6)
        elif ibvs:
            from .ibvs import velocity as image_velocity
            desired,_,_=image_velocity(feedback.corners,feedback.desired['corners_px'],feedback.cal,feedback.depth,a,feedback.x,j)
        else:desired=feedback_velocity(j,e,w,.02)
        velocity=profile.step(desired,min(dt,.04))
        if max(abs(velocity))>.02000001:raise RuntimeError('Visual joint speed cap exceeded')
        joint_and_workspace_guard(robot.model,q,velocity,a[:3,3])
        command=Float64MultiArray();command.data=velocity.tolist();robot.publisher.publish(command)
        if fresh:
            records.append(dict(image_stamp_ns=feedback.last_image,position_error_mm=float(np.linalg.norm(e)*1000),
                                orientation_error_deg=float(np.degrees(np.linalg.norm(w))),corner_rms_px=feedback.corners_error,
                                commanded_joint_velocity_rad_s=velocity.tolist(),observation=feedback.last_observation))
            stable=stable+1 if settling and max(abs(velocity))<.001 else 0
            if stable>=10:return
        if now-last_print>=1:
            print(f'Visual error: {np.linalg.norm(e)*1000:.2f} mm, {np.degrees(np.linalg.norm(w)):.2f} deg',flush=True)
            last_print=now
        prior=now
    raise RuntimeError('Visual return timed out after 90 seconds')



def stop_and_restore(robot):
    # Disable RGB callbacks before service spinning: a camera parsing failure
    # must not prevent the controller restoration attempt.
    robot.vision_enabled=False
    for _ in range(8):
        try:
            robot.zero();rclpy.spin_once(robot,timeout_sec=.02)
        except Exception:
            pass
    robot.restore_trajectory()


def run_return(args):
    from .cli import new_directory,write_json
    candidate_path=Path(args.candidate).expanduser().resolve();candidate=json.loads(candidate_path.read_text())
    validation=json.loads(Path(args.validation).expanduser().read_text())
    desired=json.loads(Path(args.desired_view).expanduser().read_text())
    if (Path(validation['candidate']).resolve()!=candidate_path or not validation['pixel_screen_passed'] or
        validation['transforms_refitted'] is not False):raise RuntimeError('Independent calibration validation required')
    if (hashlib.sha256(candidate_path.read_bytes()).hexdigest()!=desired['candidate_sha256'] or
        candidate['camera_calibration']!=desired['calibration'] or
        candidate['marker_side_m']!=desired['marker_side_m'] or
        candidate['target']['marker_id']!=desired['marker_id'] or
        candidate['parent_frame']!='tool0' or candidate['child_frame']!='camera_color_optical_frame'):
        raise RuntimeError('Saved view does not match the calibration and marker')
    expected=description(str(Path(args.calibration_file).expanduser().resolve()))
    if hashlib.sha256(expected.encode()).hexdigest()!=candidate['model_sha256']:
        raise RuntimeError('Factory robot model differs from calibration')
    lock=None;robot=None;switched=False;records=[];outcome='cancelled';initialized=False
    try:
        data=Path.home()/'ros2_tp_ws/tp_data';lock=(data/'velocity.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rclpy.init(args=[]);initialized=True;robot=VisionRobot(args);robot.ibvs_mode=args.command=='ibvs-return';robot.spin_for(2);robot.load_model();robot.spin_for(.3);robot.readiness()
        # Check the actual controller joint order rather than assuming it.
        request=GetParameters.Request();request.names=['joints']
        response=robot.call(GetParameters,'/'+VELOCITY+'/get_parameters',request)
        if len(response.values)!=1 or list(response.values[0].string_array_value)!=robot.model.names:
            raise RuntimeError('Velocity controller joint order does not match the Jacobian')
        feedback,initial_q,start=collect(robot,candidate,desired);robot.check_initial_tf(start[:3,3],start[:3,:3])
        if args.command=='preview':
            print('READ ONLY: shared execution estimator; no controller switch or motion.',flush=True)
            records=[];started=time.monotonic();printed=0.
            while time.monotonic()-started<args.seconds:
                robot.spin_for(.02)
                if not feedback.update():continue
                feedback.require_fresh()
                q,a,j=current(robot);e,w=pose_error(feedback.goal,a)
                blocked=None
                try:
                    guard_error(e,w);check_visual_agreement(feedback,a)
                except RuntimeError as error:blocked=str(error)
                row=dict(image_stamp_ns=feedback.accepted_image_stamp,position_error_mm=float(np.linalg.norm(e)*1000),
                         orientation_error_deg=float(np.degrees(np.linalg.norm(w))),corner_rms_px=feedback.corners_error,
                         blocked_reason=blocked,estimator=dict(feedback.estimator.status),observation=feedback.last_observation)
                records.append(row)
                if time.monotonic()-printed>=1:
                    print(f'PREVIEW error: {row["position_error_mm"]:.2f} mm, {row["orientation_error_deg"]:.2f} deg | image error: {feedback.corners_error:.2f} px',flush=True)
                    if blocked:print('PREVIEW BLOCKED: '+blocked,flush=True)
                    printed=time.monotonic()
            folder=new_directory(args.output_dir,'shared_preview');write_json(folder/'preview.json',dict(robot_motion=False,candidate=str(candidate_path),desired_view=str(Path(args.desired_view).resolve()),samples=records))
            return dict(robot_motion=False,samples=len(records),report=str(folder/'preview.json'))
        if args.command=='check-feedback':
            print('READ ONLY: checking live camera/joint feedback for 10 seconds. No movement.',flush=True)
            started=time.monotonic();last=started;max_gap=0.;accepted=0;missed=0
            events=[];first_sample=len(robot.samples)
            while time.monotonic()-started<10:
                robot.spin_for(.02);robot.check_signals();robot.measured()
                fresh=feedback.update()
                if fresh:
                    now=time.monotonic();max_gap=max(max_gap,now-last);last=now;accepted+=1
                try:feedback.require_fresh()
                except RuntimeError:missed+=1
                events.append(dict(elapsed_s=time.monotonic()-started,valid=fresh,
                                   reason=feedback.reason,estimator=dict(feedback.estimator.status),
                                   image_stamp_ns=feedback.last_image,
                                   processing_ms=feedback.processing_ms[-1],
                                   acquisition_error=robot.last_error))
            max_gap=max(max_gap,time.monotonic()-last)
            stamps=robot.samples[first_sample:]
            gaps=np.diff(np.asarray(stamps,dtype=np.int64))/1e6
            def stats(values):
                return {"p50":float(np.median(values)),"p95":float(np.percentile(values,95)),
                        "max":float(max(values))} if len(values) else {}
            report=dict(robot_motion=False,valid_updates=accepted,max_valid_update_gap_ms=max_gap*1000,
                        stale_feedback_checks=missed,diagnostics=feedback.diagnostics,
                        estimator=dict(feedback.estimator.status),
                        received_pairs=len(stamps),camera_stamp_gap_ms=stats(gaps),
                        processed_image_gap_ms=stats(feedback.processed_image_gaps_ms),
                        processing_ms=stats(feedback.processing_ms),
                        last_reason=feedback.reason,feedback_check_passed=accepted>=100 and missed==0)
            folder=new_directory(args.output_dir,'feedback_check');write_json(folder/'feedback.json',dict(report,events=events))
            report['report']=str(folder/'feedback.json')
            return report
        if robot.ibvs_mode and feedback.corners_error<=2.:
            return dict(robot_motion=False,status='already_image_matched',method='IBVS',image_error_px=feedback.corners_error)
        check_visual_agreement(feedback,start)
        if robot.ibvs_mode:print(f'IBVS image correction: {feedback.corners_error:.2f} px. Pose-error values below are not used by IBVS.',flush=True)
        e,w=pose_error(feedback.goal,start)
        print(f'Camera-derived return: {np.linalg.norm(e)*1000:.2f} mm, {np.degrees(np.linalg.norm(w)):.2f} deg. Max joint speed: 0.02 rad/s.')
        if not sys.stdin.isatty():raise RuntimeError('Real movement requires an interactive terminal')
        if input('Clear the return path, keep the pendant ready. Type MOVE: ').strip()!='MOVE':return dict(robot_motion=False,status='cancelled')
        robot.reset_visual_streams()
        robot.wait_for_fresh_streams(time.monotonic());robot.readiness()
        q,_,_=current(robot)
        if any(abs(q[n]-initial_q[n])>.002 for n in q):raise RuntimeError('Robot moved during confirmation')
        feedback,_,start=collect(robot,candidate,desired)
        switched=True;robot.switch(VELOCITY,TRAJECTORY);robot.wait_for_fresh_streams(time.monotonic());robot.readiness(velocity_active=True)
        feedback,_,start=collect(robot,candidate,desired,feedback=feedback)
        check_visual_agreement(feedback,start)
        drive(robot,feedback,start,records)
        robot.zero();robot.spin_for(.25)
        final,_,a=collect(robot,candidate,desired,feedback=feedback);e,w=pose_error(final.goal,a)
        if np.linalg.norm(e)>.0025 or np.linalg.norm(w)>np.radians(.8) or final.corners_error>(2. if robot.ibvs_mode else 3.):
            raise RuntimeError('Settled visual pose is outside final tolerance')
        outcome='reached'
        if robot.ibvs_mode:return dict(robot_motion=True,status=outcome,method='IBVS',final_image_error_px=final.corners_error)
        return dict(robot_motion=True,status=outcome,final_error_mm=float(np.linalg.norm(e)*1000),
                    final_error_deg=float(np.degrees(np.linalg.norm(w))))
    except FeedbackLost as error:
        outcome='stopped_feedback_lost'
        return dict(robot_motion=switched,status=outcome,target_reached=False,automatic_resume=False,reason=str(error))
    except BaseException:
        outcome='stopped';raise
    finally:
        try:
            if robot is not None and switched:
                try:stop_and_restore(robot)
                except Exception as error:
                    outcome='controller_restore_failed'
                    raise RuntimeError('Use pendant Stop: controller restoration failed: '+str(error)) from error
        finally:
            if robot is not None:robot.destroy_node()
            if initialized and rclpy.ok():rclpy.shutdown()
            if lock is not None:lock.close()
            if switched:
                folder=new_directory(args.output_dir,'return_view')
                write_json(folder/'execution.json',dict(status=outcome,robot_motion=True,candidate=str(candidate_path),
                           desired_view=str(Path(args.desired_view).resolve()),samples=records,
                           feedback_diagnostics=feedback.diagnostics if 'feedback' in locals() else {},
                           feedback_last_reason=feedback.reason if 'feedback' in locals() else '',
                           method='IBVS' if getattr(robot,'ibvs_mode',False) else 'RGB PBVS with measured-joint motion compensation; no MoveIt'))
                print('Execution report:',folder/'execution.json')
