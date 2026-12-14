"""Conservative collision proxies from measurements, TCP and hand-eye geometry.

Pure geometry only: importing/building this model cannot contact ROS or move an
arm. Construction margins and nominal camera dimensions are explicit metadata.
"""
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

from .tracking import checked_transform

TABLE_ID = 'table_search_envelope'
TOOL_ID = 'tool_search_assembly'


def positive(value, name):
    try:value = float(value)
    except (TypeError,ValueError) as error:raise ValueError(name+' needs a numeric measurement') from error
    if not math.isfinite(value) or value <= 0:
        raise ValueError(name+' must be finite and positive')
    return value


def box_corners(dimensions, transform):
    dims = np.asarray(dimensions, float)
    if dims.shape != (3,) or not np.isfinite(dims).all() or np.any(dims <= 0):
        raise ValueError('Box dimensions must be three finite positive lengths')
    t = checked_transform(transform)
    local = np.array(list(itertools.product(*[[-v/2, v/2] for v in dims])))
    return local@t[:3,:3].T+t[:3,3]


def build_scene_model(measurements, candidate, tcp, camera_reference,
                      tabletop_z_m=0., margin_m=.01, connector_margin_m=.025):
    """Build orientation-independent table and tool proxies, never approval.

    A padded cylinder covers the gripper at any unmeasured rotation about tool Z.
    The camera box is transformed from camera_link via the nominal color optical
    frame to the measured hand-eye frame. A bridge box and an enlarged camera
    box reserve space for the plate/local connectors; loose cables are not modeled.
    """
    if measurements.get('schema') != 1 or candidate.get('parent_frame') != 'tool0' or candidate.get('child_frame') != 'camera_color_optical_frame':
        raise ValueError('Unexpected measurements or hand-eye frame convention')
    if tcp.get('parent_frame') != 'tool0' or tcp.get('child_frame') != 'grasp_tcp':
        raise ValueError('Unexpected TCP frame convention')
    if camera_reference.get('camera_model') != 'D435' or camera_reference.get('schema') != 1:
        raise ValueError('Expected D435 mechanical reference')
    tabletop_z_m = float(tabletop_z_m)
    margin_m = float(margin_m);connector_margin_m = float(connector_margin_m)
    if not math.isfinite(tabletop_z_m) or abs(tabletop_z_m) > .2:
        raise ValueError('Tabletop Z must be within 200 mm of the mount frame')
    if not math.isfinite(margin_m) or not .005 <= margin_m <= .05:
        raise ValueError('Geometry margin must be 5..50 mm')
    if not math.isfinite(connector_margin_m) or not .01 <= connector_margin_m <= .08:
        raise ValueError('Local connector margin must be 10..80 mm')
    table = measurements['table'];gripper = measurements['gripper']
    width = positive(table['width_mm'], 'Table width')/1000
    depth = positive(table['depth_mm'], 'Table depth')/1000
    thickness = positive(table['thickness_mm'], 'Table thickness')/1000
    offsets = np.asarray(table['base_centre_to_adjacent_edges_mm'], float)/1000
    if offsets.shape != (2,) or not np.isfinite(offsets).all() or not (0 <= offsets[0] <= depth and 0 <= offsets[1] <= width):
        raise ValueError('Base centre must lie within the reported table rectangle')
    farthest = math.hypot(max(offsets[0], depth-offsets[0]), max(offsets[1], width-offsets[1]))
    # Round outward to a centimetre so the saved model is easy to inspect.
    radius = math.ceil((farthest+margin_m)*100-1e-10)/100
    height = positive(gripper['reported_height_mm'], 'Gripper height')/1000
    body_width = positive(gripper['reported_body_width_mm'], 'Gripper width')/1000
    body_depth = positive(gripper['body_depth_mm'], 'Gripper depth')/1000
    finger_length = positive(gripper['finger_length_mm'], 'Finger length')/1000
    opening = positive(gripper['maximum_finger_opening_mm'], 'Finger opening')/1000
    if finger_length >= height or opening >= body_width or max(width, depth) > 3 or height > .5:
        raise ValueError('Inconsistent table/gripper dimensions')
    tcp_xyz = np.asarray(tcp['translation_m'], float)
    tcp_rotation = np.asarray(tcp['rotation_vector_rad'], float)
    if tcp_xyz.shape != (3,) or not np.isfinite(tcp_xyz).all() or tcp_rotation.shape != (3,) or not np.isfinite(tcp_rotation).all() or not np.allclose(tcp_rotation, 0) or not np.allclose(tcp_xyz[:2], 0) or abs(tcp_xyz[2]-height) > .03:
        raise ValueError('Measured gripper and saved zero-rotation axial TCP do not agree')
    tool_camera = checked_transform(candidate['T_tool0_camera'])
    link_optical = checked_transform(camera_reference['T_camera_link_color_optical'])
    tool_link = tool_camera@np.linalg.inv(link_optical)
    camera_pose = tool_link.copy()
    camera_pose[:3,3] += tool_link[:3,:3]@np.asarray(camera_reference['body_centre_camera_link_m'], float)
    nominal_dims = np.asarray(camera_reference['body_dimensions_camera_link_m'], float)
    nominal_corners = box_corners(nominal_dims, camera_pose)
    # Preserve the optical calibration/TCP; inflate only collision geometry.
    camera_dims = nominal_dims+2*connector_margin_m
    camera_corners = box_corners(camera_dims, camera_pose)
    gripper_radius = math.hypot(body_width, body_depth)/2+margin_m
    gripper_height = max(height, float(tcp_xyz[2]))+margin_m
    gripper_pose = np.eye(4);gripper_pose[2,3] = gripper_height/2
    # Mount bridge: enclose the flange and both nominal camera end planes in XY.
    # Its thickness is an explicit proxy to be visually checked, not a measurement.
    xy = np.vstack((nominal_corners[:,:2], [[-body_width/2,-body_depth/2],[body_width/2,body_depth/2]]))
    low = xy.min(axis=0)-margin_m;high = xy.max(axis=0)+margin_m
    plate_height = max(.015, float(nominal_corners[:,2].min()))+margin_m
    mount_pose = np.eye(4);mount_pose[:2,3] = (low+high)/2;mount_pose[2,3] = plate_height/2
    components = [
        dict(name='gripper_all_yaw_envelope', primitive='cylinder', dimensions_m=[gripper_height, gripper_radius], T_tool0_shape=gripper_pose.tolist()),
        dict(name='d435_with_local_connector_reserve', primitive='box', dimensions_m=camera_dims.tolist(), T_tool0_shape=camera_pose.tolist()),
        dict(name='mount_bridge_proxy', primitive='box', dimensions_m=[float(high[0]-low[0]),float(high[1]-low[1]),plate_height], T_tool0_shape=mount_pose.tolist()),
    ]
    centre = np.eye(4);centre[2,3] = tabletop_z_m-thickness/2
    result = dict(schema=1,kind='measured_workspace_collision_model_v1',
        environment_verified=False,robot_motion=False,applied_to_moveit=False,
        workspace_policy='cleared_table_and_recovery_swept_volume_only',
        reported_dimensions_m=dict(table_width=width,table_depth=depth,table_thickness=thickness,
            base_to_edges=offsets.tolist(),gripper_width=body_width,gripper_depth=body_depth,
            gripper_height=height,finger_length=finger_length,finger_opening=opening),
        world=[dict(id=TABLE_ID,frame='base_link',primitive='cylinder',dimensions_m=[thickness,radius],T_frame_shape=centre.tolist())],
        attached=[dict(id=TOOL_ID,link_name='tool0',touch_links=['tool0','flange','wrist_3_link'],components=components)],
        camera_reference=dict(source=camera_reference['source'],nominal_body_dimensions_m=nominal_dims.tolist(),
            T_tool0_camera_link=tool_link.tolist(),T_tool0_body=camera_pose.tolist()),
        margins_m=dict(gripper_and_table=margin_m,local_camera_connectors=connector_margin_m),
        assumptions=['Robot is mounted directly on the tabletop; tabletop Z in base_link must match the mount reference.',
            'Reported gripper height starts at the flange/adapter reference and includes fingers; proxy begins at tool0 Z=0.',
            'Finger outer footprint fits inside the reported body footprint, including at the 37 mm opening.',
            'D435 nominal manufacturer optical-to-body transform approximates this unit; hand-eye calibration is unchanged.',
            'Mount bridge and connector reserves cover local hardware only after visual review.',
            'Loose cables must be secured outside all swept volumes; no deformable cable or dynamic obstacle model.'],
        limitations=['Conservative table cylinder includes extra space beyond the rectangular tabletop.',
            'No fixtures, table legs, nearby robots or objects are inferred from photos.',
            'Clearing only the destination is insufficient; the complete recovery and search routes must be clear.',
            'This model is not a grasp model and does not include a carried bottle.'],
        input_sha256={name:hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
                      for name,value in [('measurements',measurements),('candidate',candidate),('tcp',tcp),('camera_reference',camera_reference)]})
    return result


def load_scene_model_inputs(measurements_path, candidate_path, tcp_path, camera_path, **kwargs):
    return build_scene_model(*(json.loads(Path(p).read_text()) for p in
        (measurements_path,candidate_path,tcp_path,camera_path)),**kwargs)
