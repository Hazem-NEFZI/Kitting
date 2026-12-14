"""Loopback-only ROS dashboard. Starting this server never starts robot motion."""
from .active_calibration import active_candidate

import argparse
from collections import deque
import json
import math
import os
import re
from pathlib import Path
import secrets
import select
import signal
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT=Path.home()/'ros2_tp_ws'
SPEEDS={'careful':'.02','balanced':'.04','efficient':'.05'}
DWELLS={'careful':'1.2','balanced':'.8','efficient':'.6'}


def motion_timings():
    """Bounded local diagnostics included by NEXUS Copy diagnostics."""
    reports = {}
    for folder in ('lying_teach_moveit', 'search_moveit'):
        for operation in ('plan', 'execute'):
            path = ROOT/'tp_data'/folder/(operation+'_timing.json')
            try:
                if path.stat().st_size <= 256_000:
                    reports[folder+'/'+operation] = dict(
                        file_updated_unix_s=path.stat().st_mtime,
                        report=json.loads(path.read_text()))
            except (OSError, ValueError):
                continue
    return reports


class Workflow:
    def __init__(self):
        self.lock=threading.RLock(); self.process=None; self.lines=deque(maxlen=400)
        self.tail=''; self.phase='Idle'; self.code=None; self.authorized=False
        self.sent=set(); self.run_id=None;self.reader_done=True;self.started=None;self.elapsed=0.;self.error=None;self.profile='balanced';self.task_mode=None
        self.events=[]
        history=sorted((ROOT/'tp_data/dashboard').glob('*.log'))
        if history:
            self.run_id=history[-1].stem
            with history[-1].open('rb') as stream:
                stream.seek(max(0,history[-1].stat().st_size-24000))
                text=stream.read().decode('utf-8',errors='replace')
            self.lines.append(text);self.tail=text[-8192:];self._error_from_tail()
            self.phase='Previous run stopped' if self.error else 'Previous run log'

    def snapshot(self):
        with self.lock:
            return dict(active=self.process is not None and self.process.poll() is None,
                phase=self.phase,exit_code=self.code,log=''.join(self.lines)[-24000:],run_id=self.run_id,
                error=self.error,elapsed_s=round(time.monotonic()-self.started if self.started is not None and not self.reader_done else self.elapsed,1),
                profile=self.profile,task_mode=self.task_mode,events=list(self.events))

    def start(self, execute, profile='balanced'):
        command=['ros2','run','ur_vision_tp','kitting-search','run','--search-mode','base','--pick-place']
        command.extend(['--dwell-seconds',DWELLS.get(profile,'invalid')])
        if profile!='balanced':command.extend(['--speed-scale',SPEEDS.get(profile,'invalid')])
        if execute:command.append('--execute')
        self._launch(command,execute,profile)

    def start_auto(self, execute, profile='balanced'):
        command=['ros2','run','ur_vision_tp','kitting-search','run','--search-mode','base',
                 '--auto-posture','--pick-place']
        command.extend(['--dwell-seconds',DWELLS.get(profile,'invalid')])
        if profile!='balanced':command.extend(['--speed-scale',SPEEDS.get(profile,'invalid')])
        if execute:command.append('--execute')
        self._launch(command,execute,profile)

    def approve_scene(self):
        self._launch(['ros2','run','ur_vision_tp','kitting-search','model-scene',
                      '--approve-reviewed','--cleared-table'],False,'balanced')

    def start_lying_hover(self, execute=False):
        command=['ros2','run','ur_vision_tp','lying-hover']
        if execute:command.append('--execute')
        self._launch(command,execute,'balanced')

    def start_teaching(self, data):
        from .lying_teach import checked_request
        request=checked_request(data)
        self._launch(['ros2','run','ur_vision_tp','lying-teach','--request',
                      json.dumps(dict(data,**request),allow_nan=False)],request['execute'],'careful')

    def start_marker_search(self, output, execute=False):
        command=['ros2','run','ur_vision_tp','kitting-search','run','--marker-only',
                 '--search-mode','base','--output',str(output)]
        if execute:command.append('--execute')
        self._launch(command,execute,'balanced')

    def start_readonly(self, command):
        # Internal fixed builders only; never accept command text from HTTP.
        if command[:4] not in (['ros2','run','ur_vision_tp','lying-bottle'],['ros2','run','ur_vision_tp','lying-plan']):
            raise ValueError('Unknown read-only workflow')
        if '--execute' in command:raise ValueError('Read-only workflow cannot execute')
        self._launch(command,False,'balanced')

    def _launch(self, command, execute, profile):
        with self.lock:
            if profile not in SPEEDS:raise ValueError('Unknown search speed profile')
            if not self.reader_done or (self.process is not None and self.process.poll() is None):raise ValueError('A workflow is already running')
            self.lines.clear();self.sent.clear();self.tail='';self.code=None;self.authorized=execute
            self.phase='Starting';self.run_id=time.strftime('%Y%m%dT%H%M%S')+'_'+secrets.token_hex(3)
            self.task_mode='auto' if '--auto-posture' in command else ('upright' if '--pick-place' in command else 'utility')
            self.error=None;self.profile=profile;self.events=[];self.started=time.monotonic();self.elapsed=0.
            directory=ROOT/'tp_data/dashboard';directory.mkdir(parents=True,exist_ok=True)
            log=(directory/(self.run_id+'.log')).open('w')
            master,slave=os.openpty()
            try:
                self.process=subprocess.Popen(command,stdin=slave,stdout=slave,stderr=slave,
                    start_new_session=True,env=dict(os.environ,PYTHONNOUSERSITE='1'),cwd=ROOT)
            except BaseException:
                os.close(master);log.close();raise
            finally:os.close(slave)
            self.reader_done=False
            threading.Thread(target=self._read,args=(master,log,self.process),daemon=True).start()

    def _error_from_tail(self):
        errors=re.findall(r'(?:STOPPED|FAILED):[^\r\n]+',self.tail)
        if errors:self.error=errors[-1]

    def report(self):
        report=self.snapshot()
        if self.run_id is not None:
            path=ROOT/'tp_data/dashboard'/(self.run_id+'.log')
            if path.is_file():
                with path.open('rb') as stream:
                    stream.seek(max(0,path.stat().st_size-2_000_000))
                    report['log']=stream.read().decode('utf-8',errors='replace')
                report['log_path']=str(path)
        return report

    def _consume(self, text, master):
        with self.lock:
            self.lines.append(text);self.tail=(self.tail+text)[-8192:];previous=self.phase
            self._error_from_tail()
            # These exact existing prompts are authorized by the explicit dashboard
            # Start action. No other prompt or arbitrary shell input is answered.
            for prompt,answer in [('Type SEARCH:','SEARCH'),('Type MOVE:','MOVE'),('Type RETURN:','RETURN'),('Type HOVER:','HOVER'),('Type TEACH:','TEACH')]:
                if self.authorized and prompt in self.tail and answer not in self.sent:
                    os.write(master,(answer+'\n').encode());self.sent.add(answer)
            if 'Returning the empty gripper' in text:self.phase='Returning to search pose'
            elif 'Returning to' in text or 'returning to' in text:self.phase='Returning to bottle'
            elif 'BOTH TARGETS OBSERVED' in text:self.phase='Confirming targets'
            elif 'Search observation' in text or 'Observations require' in text:self.phase='Searching'
            elif 'Entering upright pick/place' in text:self.phase='Pick and place'
            elif 'Recovering to' in text:self.phase='Returning to search pose' if 'RETURN' in self.sent else 'Moving to search pose'
            elif 'STOPPED' in text or 'FAILED' in text:self.phase='Stopped with error'
            if self.phase!=previous:
                self.events.append(dict(phase=self.phase,elapsed_s=round(time.monotonic()-self.started,1) if self.started else 0.))
                self.events=self.events[-40:]

    def _read(self, master, log, process):
        executed=self.authorized
        try:
            while True:
                ready,_,_=select.select([master],[],[],.2)
                if ready:
                    try:data=os.read(master,8192)
                    except OSError:
                        if process.poll() is None:self.stop()
                        break
                    if not data:break
                    text=data.decode('utf-8',errors='replace');log.write(text);log.flush();self._consume(text,master)
                elif process.poll() is not None:break
        except Exception:
            self.stop()
        finally:
            os.close(master);log.close();code=process.wait()
            with self.lock:
                self.code=code;self.reader_done=True;self.elapsed=time.monotonic()-self.started
                if self.phase!='Cancellation requested':
                    if code==3 and 'LYING VALIDATION REQUIRED:' in self.tail:self.phase='Awaiting lying-grasp validation'
                    else:self.phase=('Completed' if executed else 'Preview complete') if code==0 else 'Stopped with error'

    def stop(self):
        with self.lock:
            self.authorized=False
            if self.process is not None and self.process.poll() is None:
                self.phase='Cancellation requested'
                try:os.killpg(self.process.pid,signal.SIGINT)
                except ProcessLookupError:pass


class Sensors:
    def __init__(self, calibration):
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from rclpy.qos import QoSProfile,DurabilityPolicy,ReliabilityPolicy
        from sensor_msgs.msg import Image,JointState,CameraInfo
        from std_msgs.msg import Bool
        from ur_dashboard_msgs.msg import RobotMode,SafetyMode
        from ur_msgs.msg import IOStates
        from .search_camera import SearchCameraExecutor
        from ur_velocity_tp.model import description
        from ur_velocity_tp.kinematics import Kinematics
        self.lock=threading.Lock();self.jpeg=None;self.camera_at=0.;self.joints_at=0.
        self.joints={};self.points=[];self.signals={};self.error=None;self.model=None;self.io_at=0.;self.cal=None
        from .posture_monitor import PostureTracker
        self.posture=PostureTracker();self.posture_lock=threading.Lock();self.posture_stop=threading.Event()
        self.frame=None;self.frame_stamp=0;self.joint_history=deque(maxlen=1000);self.mount=None
        try:
            from .tracking import checked_transform
            self.mount=checked_transform(json.loads((active_candidate(ROOT)).read_text())['T_tool0_camera'])
        except (OSError,ValueError,KeyError):pass
        try:self.model=Kinematics(description(str(calibration)))
        except Exception as error:self.error=str(error)
        self.node=Node('ur_kitting_web_dashboard')
        self.node.create_subscription(Image,'/camera/camera/color/image_raw',self.image,qos_profile_sensor_data)
        self.node.create_subscription(CameraInfo,'/camera/camera/color/camera_info',self.info,qos_profile_sensor_data)
        self.node.create_subscription(JointState,'/joint_states',self.joint,qos_profile_sensor_data)
        self.node.create_subscription(IOStates,'/io_and_status_controller/io_states',self.io,10)
        latched=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL,reliability=ReliabilityPolicy.RELIABLE)
        for key,kind,topic in [('program',Bool,'/io_and_status_controller/robot_program_running'),
            ('robot_mode',RobotMode,'/io_and_status_controller/robot_mode'),
            ('safety_mode',SafetyMode,'/io_and_status_controller/safety_mode')]:
            self.node.create_subscription(kind,topic,lambda msg,k=key:self.signal(k,msg),latched)
        self.owner=SearchCameraExecutor(self.node)
        self.posture_thread=threading.Thread(target=self._posture_loop,name='nexus-posture-monitor',daemon=True)
        self.posture_thread.start()

    def _posture_loop(self):
        import numpy as np
        from .posture_monitor import appearance,expected_cap_pixels
        last=None
        while not self.posture_stop.wait(.15):
            with self.lock:
                frame=self.frame;stamp=self.frame_stamp;history=list(self.joint_history);age=time.monotonic()-self.camera_at;cal=self.cal
            if frame is None or stamp==last:continue
            last=stamp;now=time.monotonic()
            observation=dict(candidate='unknown',bbox=None,reason='Need fresh stationary image-time joints and hand-eye model')
            joints=np.zeros(6)
            try:
                if history and self.model is not None and self.mount is not None and age<.25:
                    t,q,speed=min(history,key=lambda row:abs(row[0]-stamp))
                    joints=np.array([q[n] for n in self.model.names])
                    if abs(t-stamp)<=10_000_000 and speed<.003:
                        from .lying_detection import candidates as lying_candidates
                        position,rotation,_=self.model.fk_jacobian(q)
                        transform=np.eye(4);transform[:3,:3]=rotation;transform[:3,3]=position
                        camera=transform@self.mount;downward=float(-camera[2,2])
                        proposals=lying_candidates(frame,downward)
                        size=expected_cap_pixels(cal,camera) if cal is not None else None
                        observation=appearance(frame,downward,size,proposals)
                with self.posture_lock:self.posture.update(observation,int(stamp),now,joints)
            except (ValueError,RuntimeError,KeyError) as error:
                observation['reason']='Posture monitor: '+str(error)
                with self.posture_lock:self.posture.update(observation,int(stamp),now,np.zeros(6))

    def io(self,msg):
        with self.lock:self.io_at=time.monotonic()

    def info(self,msg):
        from .calibration import Calibration
        try:cal=Calibration.from_dict(dict(width=msg.width,height=msg.height,frame_id=msg.header.frame_id,
            distortion_model=msg.distortion_model,k=list(msg.k),d=list(msg.d)))
        except ValueError:return
        with self.lock:self.cal=cal

    def image(self,msg):
        import cv2
        import numpy as np
        from .acquisition import stamp_ns
        try:
            age=(self.node.get_clock().now().nanoseconds-stamp_ns(msg.header))/1e9
            if not -.1<=age<=.5:return
            if time.monotonic()-self.camera_at<.09:return
            if msg.encoding not in ('bgr8','rgb8') or msg.step<msg.width*3:return
            frame=np.frombuffer(msg.data,dtype=np.uint8).reshape(msg.height,msg.step)[:,:msg.width*3].reshape(msg.height,msg.width,3).copy()
            if msg.encoding=='rgb8':frame=cv2.cvtColor(frame,cv2.COLOR_RGB2BGR)
            ok,jpeg=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,80])
            if ok:
                with self.lock:
                    self.jpeg=jpeg.tobytes();self.camera_at=time.monotonic()
                    self.frame=frame;self.frame_stamp=stamp_ns(msg.header)
        except (ValueError,TypeError,cv2.error):return

    def signal(self,key,msg):
        with self.lock:self.signals[key]=(getattr(msg,'data',getattr(msg,'mode',None)),time.monotonic())

    def joint(self,msg):
        from .acquisition import stamp_ns
        import numpy as np
        from ur_velocity_tp.kinematics import axis_rotation
        try:
            age=(self.node.get_clock().now().nanoseconds-stamp_ns(msg.header))/1e9
            if not -.1<=age<=.5:return
            q=dict(zip(msg.name,msg.position))
            if self.model is None or not set(self.model.names)<=q.keys():return
            q={name:float(q[name]) for name in self.model.names}
            if not all(math.isfinite(v) for v in q.values()):return
            rotation=np.eye(3);position=np.zeros(3);points=[[0.,0.,0.]]
            for joint in self.model.chain:
                position=position+rotation@joint.origin;rotation=rotation@joint.rotation
                if joint.kind!='fixed':
                    points.append(position.tolist());rotation=rotation@axis_rotation(joint.axis,q[joint.name])
            points.append(position.tolist())
            velocities=dict(zip(msg.name,msg.velocity))
            speed=max(abs(float(velocities.get(n,float('inf')))) for n in q)
            with self.lock:
                self.joints=q;self.points=points;self.joints_at=time.monotonic()
                self.joint_history.append((stamp_ns(msg.header),q,speed))
        except ValueError:return

    def snapshot(self):
        now=time.monotonic()
        with self.lock:
            camera_age=now-self.camera_at;joint_age=now-self.joints_at
            states={k:v for k,(v,t) in self.signals.items()} if now-self.io_at<1. else {}
            ready=camera_age<.5 and joint_age<.5 and states.get('program') is True and states.get('robot_mode')==7 and states.get('safety_mode') in (1,2) and self.owner.failure is None
            posture=None
            if hasattr(self,'posture'):
                with self.posture_lock:posture=self.posture.snapshot(now)
            return dict(camera_live=camera_age<.5,joints_live=joint_age<.5,ready=ready,posture=posture,
                camera_age_ms=round(camera_age*1000,1) if self.camera_at else None,
                joint_age_ms=round(joint_age*1000,1) if self.joints_at else None,
                io_age_ms=round((now-self.io_at)*1000,1) if self.io_at else None,
                joints_deg={k:round(math.degrees(v),2) for k,v in self.joints.items()},
                points=self.points,signals=states,error=self.error)

    def close(self):
        self.posture_stop.set();self.posture_thread.join(timeout=2.)
        self.owner.close();self.node.destroy_node()


def scene_review_status():
    try:
        data=json.loads((ROOT/'tp_data/vision/search/scene_contract.json').read_text())
        saved=data.get('environment_verified') is True and data.get('workspace_cleared') is True
        return dict(saved=saved,live_geometry_checked_on_start=True)
    except (OSError,ValueError,TypeError):return dict(saved=False,live_geometry_checked_on_start=True)


def make_handler(workflow,sensors,port):
    from .lying_web import LyingWeb
    lying=LyingWeb(ROOT,workflow)
    token=secrets.token_urlsafe(32);allowed={f'127.0.0.1:{port}',f'localhost:{port}'}
    static=Path(__file__).with_name('web')
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def reply(self,code,data,mime='application/json'):
            if not isinstance(data,bytes):data=json.dumps(data).encode()
            self.send_response(code);self.send_header('Content-Type',mime);self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff');self.send_header('X-Frame-Options','DENY')
            self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob:; frame-ancestors 'none'")
            self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        def valid_host(self):return self.headers.get('Host') in allowed
        def do_GET(self):
            if not self.valid_host():return self.reply(403,{'error':'Localhost only'})
            path=self.path.split('?')[0]
            if path=='/api/state':
                feedback=sensors.snapshot();lying.sync_posture(feedback.get('posture'))
                from .perception_feedback import current
                with sensors.lock:measured=dict(getattr(sensors,'joints',{}))
                perception=current(ROOT/'tp_data/vision/search/memory.json',measured) if workflow.snapshot()['active'] else None
                return self.reply(200,dict(sensors=feedback,workflow=workflow.snapshot(),lying=lying.snapshot(),perception=perception,scene_review=scene_review_status(),capabilities=dict(automatic_posture_search=True,lying_hover=True,lying_grasp_execution=False),token=token))
            if path=='/api/teaching':
                from .lying_teach import snapshot
                try:return self.reply(200,snapshot())
                except (ValueError,OSError) as exc:return self.reply(409,dict(error=str(exc)))
            if path=='/api/report':
                from .lying_teach import diagnostic_snapshot
                return self.reply(200,dict(schema=1,workflow=workflow.report(),sensors=sensors.snapshot(),
                teaching=diagnostic_snapshot(),lying=lying.snapshot(),motion_timings=motion_timings(),environment={key:os.environ.get(key) for key in ('ROS_DOMAIN_ID','ROS_LOCALHOST_ONLY','ROS_DISTRO')},
                limits='Search collision checked; existing kitting transfer uses velocity control. Software Stop is not an emergency stop.'))
            if path=='/api/camera.jpg':
                with sensors.lock:jpeg=sensors.jpeg;age=time.monotonic()-sensors.camera_at
                if jpeg is None or age>.5:return self.reply(503,{'error':'Camera frames unavailable'})
                if workflow.snapshot()['active']:
                    from .perception_feedback import current
                    with sensors.lock:measured=dict(getattr(sensors,'joints',{}))
                    if current(ROOT/'tp_data/vision/search/memory.json',measured) is not None:
                        overlay=ROOT/'tp_data/vision/search/memory.perception.jpg'
                        try:jpeg=overlay.read_bytes()
                        except OSError:pass
                return self.reply(200,jpeg,'image/jpeg')
            if path=='/api/lying/image.jpg':
                try:return self.reply(200,lying.image(),'image/jpeg')
                except (ValueError,OSError) as error:return self.reply(404,{'error':str(error)})
            assets={'/':('index.html','text/html; charset=utf-8'),'/app.js':('app.js','text/javascript'),'/lying.js':('lying.js','text/javascript'),'/commands.js':('commands.js','text/javascript'),'/teaching.js':('teaching.js','text/javascript'),'/style.css':('style.css','text/css')}
            if path not in assets:return self.reply(404,{'error':'Not found'})
            name,mime=assets[path];return self.reply(200,(static/name).read_bytes(),mime)
        def do_POST(self):
            origin=self.headers.get('Origin')
            if (not self.valid_host() or origin not in {f'http://{host}' for host in allowed}
                or not secrets.compare_digest(self.headers.get('X-Dashboard-Token',''),token)):
                return self.reply(403,{'error':'Invalid local session'})
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=1024:raise ValueError('Invalid request size')
                data=json.loads(self.rfile.read(size))
                if not isinstance(data,dict):raise ValueError('Invalid request')
                if self.path=='/api/lying/capture':
                    if not sensors.snapshot()['ready']:raise ValueError('Fresh camera, joints and running UR program required')
                    lying.capture(data,posture=sensors.snapshot().get('posture'))
                elif self.path=='/api/lying/marker':
                    if not sensors.snapshot()['ready']:raise ValueError('Fresh camera, joints and running UR program required')
                    lying.marker(data)
                elif self.path=='/api/lying/reconstruct':return self.reply(200,lying.reconstruct(data))
                elif self.path=='/api/lying/preview':lying.preview(data)
                elif self.path=='/api/scene/review':
                    if data.get('reviewed_scene') is not True or data.get('workspace_clear') is not True:
                        raise ValueError('Review the collision model in RViz and confirm the recovery/search swept volume is clear first')
                    workflow.approve_scene()
                elif self.path in ('/api/lying/hover-preview','/api/lying/hover'):
                    execute=self.path=='/api/lying/hover'
                    if execute and data.get('authorize_motion') is not True:raise ValueError('Hover motion must be explicitly authorized')
                    if not sensors.snapshot()['ready']:raise ValueError('Fresh camera, joints and running UR program required')
                    workflow.start_lying_hover(execute=execute)
                elif self.path=='/api/teaching':
                    if not sensors.snapshot()['ready']:raise ValueError('Fresh camera, joints and running UR program required')
                    workflow.start_teaching(data)
                elif self.path=='/api/stop':workflow.stop()
                elif self.path in ('/api/start','/api/preview'):
                    if self.path=='/api/start' and data.get('authorize_motion') is not True:raise ValueError('Motion must be explicitly authorized')
                    if not sensors.snapshot()['ready']:raise ValueError('Fresh camera, joints and running UR program required')
                    profile=data.get('profile','balanced')
                    if profile not in SPEEDS:raise ValueError('Unknown search speed profile')
                    mode=data.get('task_mode','upright')
                    if mode not in ('auto','upright'):raise ValueError('Unknown executable task mode')
                    if mode=='auto':workflow.start_auto(self.path=='/api/start',profile=profile)
                    elif profile=='balanced':workflow.start(self.path=='/api/start')
                    else:workflow.start(self.path=='/api/start',profile=profile)
                else:return self.reply(404,{'error':'Unknown action'})
                return self.reply(200,{'ok':True})
            except (ValueError,OSError,TypeError,KeyError) as error:return self.reply(409,{'error':str(error)})
    return Handler


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--port',type=int,default=8080)
    parser.add_argument('--calibration-file',type=Path,default=ROOT/'tp_data/ur3e_calibration.yaml')
    args=parser.parse_args(argv)
    if not 1024<=args.port<=65535:parser.error('Use a port in 1024..65535')
    import rclpy
    rclpy.init(args=[]);sensors=None;server=None;workflow=Workflow()
    try:
        sensors=Sensors(args.calibration_file)
        server=ThreadingHTTPServer(('127.0.0.1',args.port),make_handler(workflow,sensors,args.port))
        server.daemon_threads=True
        print(f'Local robot dashboard: http://127.0.0.1:{args.port} — no motion until Start is clicked.',flush=True)
        server.serve_forever()
    except KeyboardInterrupt:pass
    finally:
        workflow.stop()
        if server is not None:server.server_close()
        if sensors is not None:sensors.close()
        if rclpy.ok():rclpy.shutdown()
