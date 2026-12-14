"""Bounded initial table contact for a supervised, supported bottle lift.

No ACM or world geometry changes. MoveIt's contacts remain enabled. Only the
held bottle / support-table pair may touch within 0.1 mm, inside a narrow upward
Cartesian corridor. Every other collision, constraint and joint limit rejects.
"""
import copy
import math
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

PAIR=frozenset(('teaching_held_bottle','table_search_envelope'))
CONTACT_DEPTH_M=.0001


def validate_attachment(actual, expected):
    """Compare physical shapes, allowing MoveIt's lossless pose normalization."""
    if actual.get('link_name')!=expected.get('link_name'):
        raise RuntimeError('Calibrated bottle attachment link changed')
    touches=actual.get('touch_links',[])
    if len(set(touches))!=len(touches) or set(touches)!=set(expected['touch_links']):
        raise RuntimeError('Calibrated bottle touch links changed')
    a,e=actual['object'],expected['object']
    if a.get('id')!=e.get('id') or a['header']['frame_id']!=e['header']['frame_id']:
        raise RuntimeError('Calibrated bottle frame or identity changed')
    for key in ('meshes','mesh_poses','planes','plane_poses'):
        if a.get(key,[]) or e.get(key,[]):raise RuntimeError('Unexpected calibrated bottle shape')
    if len(a.get('primitives',[]))!=1 or len(a.get('primitive_poses',[]))!=1:
        raise RuntimeError('Calibrated bottle primitive count changed')
    ap,ep=a['primitives'][0],e['primitives'][0]
    ad,ed=np.asarray(ap['dimensions'],float),np.asarray(ep['dimensions'],float)
    if ap['type']!=ep['type'] or ad.shape!=ed.shape or not np.isfinite(ad).all() or not np.allclose(ad,ed,rtol=0,atol=1e-12):
        raise RuntimeError('Calibrated bottle dimensions changed')
    def pose(value):
        if value is None:return np.zeros(3),Rotation.identity()
        p=np.array([value['position'][axis] for axis in 'xyz'],float)
        q=np.array([value['orientation'][axis] for axis in 'xyzw'],float)
        if not np.isfinite(np.r_[p,q]).all() or abs(np.linalg.norm(q)-1)>1e-8:
            raise RuntimeError('Invalid calibrated bottle transform')
        return p,Rotation.from_quat(q)
    def composed(obj):
        p,r=pose(obj.get('pose'));local,q=pose(obj['primitive_poses'][0])
        return p+r.apply(local),r*q
    pa,ra=composed(a);pe,re=composed(e)
    if np.linalg.norm(pa-pe)>1e-10 or (ra.inv()*re).magnitude()>1e-10:
        raise RuntimeError('Calibrated bottle transform changed')


class SupportContact:
    def __init__(self, origin, rise_m, geometry):
        self.position=np.asarray(origin['translation_m'],float)
        self.rotation=Rotation.from_quat(origin['quaternion_xyzw'])
        self.rise=float(rise_m)
        self.table=float(geometry['support_z_base_m'])
        if (self.position.shape!=(3,) or not np.isfinite(self.position).all()
                or not math.isfinite(self.table) or not 0<=self.rise<=.020
                or geometry.get('source')!='observed_axis_and_recorded_supported_grasp'
                or not np.isclose(geometry['nominal_radius_m'],.020,rtol=0,atol=1e-9)
                or not np.isclose(geometry['radius_m'],.022,rtol=0,atol=1e-9)
                or not np.isclose(geometry['height_m'],.132,rtol=0,atol=1e-9)):
            raise ValueError('Invalid supported-contact lift geometry')
        self.geometry=copy.deepcopy(geometry)
        self.accepted_contacts=0

    def check_pose(self, position, quaternion):
        position=np.asarray(position,float)
        relative=position-self.position
        angle=(self.rotation.inv()*Rotation.from_quat(quaternion)).magnitude()
        if (not np.isfinite(relative).all() or np.linalg.norm(relative[:2])>.0005
                or not -CONTACT_DEPTH_M<=relative[2]<=self.rise+.0002
                or angle>np.radians(.2)):
            raise RuntimeError('Supported lift left its upward-only 0.5 mm / 0.2 degree corridor')
        # Entire cylinder must remain well inside the reviewed 720 mm table
        # envelope. Contacts at an edge or the underside are never support.
        centre=position+Rotation.from_quat(quaternion).apply(self.geometry['centre_tool_m'])
        axis=(Rotation.from_quat(quaternion)*Rotation.from_quat(
            self.geometry['quaternion_tool_xyzw'])).apply([0.,0.,1.])
        bottom=centre[2]-.5*self.geometry['height_m']*abs(axis[2])-self.geometry['radius_m']*math.sqrt(max(0.,1-axis[2]**2))
        if bottom<self.table-CONTACT_DEPTH_M:
            raise RuntimeError('Supported bottle cylinder penetrates the table by over 0.100 mm')
        if np.linalg.norm(centre[:2])+.066+.022>=.72:
            raise RuntimeError('Supported bottle is too close to the table envelope edge')

    def check_result(self, response, identity_frames=('base_link',)):
        if any(not c.result for c in response.constraint_result):
            raise RuntimeError('Supported lift violates a MoveIt constraint')
        if response.valid:
            if response.contacts:raise RuntimeError('Inconsistent MoveIt collision result')
            return
        if not response.contacts:
            raise RuntimeError('Invalid supported-lift state without collision details')
        for contact in response.contacts:
            pair=frozenset((contact.contact_body_1,contact.contact_body_2))
            if (pair!=PAIR or not math.isfinite(contact.depth)
                    or not 0<=contact.depth<=CONTACT_DEPTH_M
                    or contact.header.frame_id not in identity_frames
                    or not math.isfinite(contact.position.z)
                    or abs(contact.position.z-self.table)>.0002
                    or not math.isfinite(contact.normal.z) or abs(contact.normal.z)<.99):
                raise RuntimeError('Unsupported collision: '+contact.contact_body_1+' / '+contact.contact_body_2+
                                   f' (depth {contact.depth*1000:.4f} mm)')
        self.accepted_contacts+=1

    def check_state(self, robot, state, response):
        from ur_cartesian_tp.validation import check_positions
        joint=state.joint_state
        if (len(joint.name)!=6 or len(joint.position)!=6 or len(set(joint.name))!=6
                or set(joint.name)!=set(robot.names)):
            raise RuntimeError('Supported lift requires exactly the six checked arm joints')
        check_positions(joint.name,joint.position,robot.limits)
        self.check_pose(*robot.fk(state).to_pose())
        frames={'base_link'}
        # MoveIt reports contacts in its planning frame (normally world).
        # Accept an alias only when the checked URDF proves a fixed, exactly
        # coincident chain to base_link; never assume world and base coincide.
        text=getattr(robot,'description','')
        if text:
            links={j.find('child').get('link'):j for j in ET.fromstring(text).findall('joint')}
            link='base_link'
            while link in links:
                joint=links[link];origin=joint.find('origin')
                xyz=np.array([float(v) for v in (origin.get('xyz','0 0 0') if origin is not None else '0 0 0').split()])
                rpy=np.array([float(v) for v in (origin.get('rpy','0 0 0') if origin is not None else '0 0 0').split()])
                if joint.get('type')!='fixed' or xyz.shape!=(3,) or rpy.shape!=(3,) or np.any(xyz!=0) or np.any(rpy!=0):break
                link=joint.find('parent').get('link')
                if link in frames:raise RuntimeError('Invalid cyclic fixed frame chain')
                frames.add(link)
        self.check_result(response,frames)


def supported_valid_state(robot, state, policy):
    from moveit_msgs.srv import GetStateValidity
    request=GetStateValidity.Request();request.robot_state=state
    request.group_name=robot.args.group
    result=robot.call(GetStateValidity,'/check_state_validity',request,5)
    policy.check_state(robot,state,result)


def enable_supported_lift(robot, policy):
    """Install process-local checks for this one freshly planned teaching jog.

    IK generation may cross intended support contact; its output is NEVER an
    authorization. Both complete pre-execution collision passes still run,
    using the unchanged live scene and explicit contact-depth checks.
    """
    from moveit_msgs.srv import GetCartesianPath,GetStateValidity
    from ur_cartesian_tp.validation import validate_trajectory,collision_samples,check_positions
    from ur_cartesian_tp.performance import check_collision_window,phase
    raw_call=robot.call;raw_readiness=robot.readiness
    if robot.args.mode!='cartesian' or robot.args.frame!='base_link' or robot.args.tool!='tool0':
        raise RuntimeError('Supported lift requires base_link Cartesian tool0 planning')

    def call(kind, name, request, timeout=15):
        if kind is GetCartesianPath:
            if name!='/compute_cartesian_path':raise RuntimeError('Unknown Cartesian service')
            for waypoint in request.waypoints:
                p=waypoint.position;q=waypoint.orientation
                policy.check_pose([p.x,p.y,p.z],[q.x,q.y,q.z,q.w])
            request=copy.deepcopy(request)
            # A binary collision check cannot express a bounded support contact.
            # All path states are independently checked below, twice by cli.
            request.avoid_collisions=False
        return raw_call(kind,name,request,timeout)

    def valid_state(state):supported_valid_state(robot,state,policy)

    def readiness():
        raw_readiness()
        # Includes the final measured state immediately before execution.
        state,_,_=robot.stationary();valid_state(state)

    def validate_path(trajectory,start):
        budget=robot.args.validation_samples
        validate_trajectory(trajectory,robot.names,robot.limits,budget)
        client=getattr(robot,'validity_client',None)
        if client is None:
            client=robot.create_client(GetStateValidity,'/check_state_validity');robot.validity_client=client
        if not client.wait_for_service(timeout_sec=2.):raise RuntimeError('Collision validation service unavailable')
        states={}
        def requests():
            for positions in collision_samples(trajectory,max_samples=budget):
                check_positions(trajectory.joint_trajectory.joint_names,positions,robot.limits)
                request=GetStateValidity.Request();request.group_name=robot.args.group
                request.robot_state=copy.deepcopy(start);joint=request.robot_state.joint_state
                mapping=dict(zip(joint.name,joint.position))
                mapping.update(zip(trajectory.joint_trajectory.joint_names,positions))
                joint.name,joint.position=list(mapping),list(mapping.values());joint.velocity=[];joint.effort=[]
                yield request
        def submit(request):
            future=client.call_async(request);states[future]=request.robot_state;return future
        def wait(future):
            result=robot.wait(future,5);state=states.pop(future)
            policy.check_state(robot,state,result)
            result=copy.deepcopy(result);result.valid=True
            return result
        try:
            with phase(robot,'collision_check') as timing:
                count=check_collision_window(requests(),submit,wait)
                timing['samples']=count
        finally:states.clear()
        print(f'Supported lift collision validation: {count} samples; only bottle/table contact <=0.100 mm allowed.',flush=True)
        return count

    robot.call=call;robot.valid_state=valid_state;robot.readiness=readiness;robot.validate_path=validate_path
    print('SUPPORTED FIRST LIFT: upward only; bottle/table contact limit 0.100 mm; all other collisions reject.',flush=True)
