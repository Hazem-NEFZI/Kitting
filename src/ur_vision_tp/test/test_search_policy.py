import numpy as np
import pytest
from ur_vision_tp.search_memory import SceneMemory
from ur_vision_tp.search_policy import SearchPolicy,search_grid,SEARCH_JOINTS,expected_visible
from ur_vision_tp.calibration import Calibration


def ready():
    memory=SceneMemory()
    for role,point in [('marker',[0,0,.006]),('bottle',[.1,.2,.128])]:
        for i in range(20):memory.add(role,point,i+1,100+i*.03,{})
    policy=SearchPolicy(memory);policy.update(101)
    return memory,policy


def joints():
    names=['shoulder_pan_joint','shoulder_lift_joint','elbow_joint','wrist_1_joint','wrist_2_joint','wrist_3_joint']
    return {n:0. for n in names},{n:(-np.pi,np.pi,1.) for n in names}


def test_grid_changes_exactly_three_selected_joints_and_stays_bounded():
    centre,limits=joints();centre['shoulder_lift_joint']=-1.2
    ranges=dict(zip(SEARCH_JOINTS,[10,20,30]))
    grid=search_grid(centre,limits,ranges)
    assert len(grid['targets'])==27
    assert grid['targets'][0]==centre
    for target in grid['targets']:
        for name in centre:
            if name not in SEARCH_JOINTS:assert target[name]==centre[name]
            else:assert abs(target[name]-centre[name])<=np.radians(ranges[name])+1e-10
    assert grid['robot_motion'] is False and grid['validated_motion_path'] is False


def test_limits_reject_without_clipping_or_wrapping():
    centre,limits=joints();centre[SEARCH_JOINTS[0]]=np.pi-.01
    grid=search_grid(centre,limits,dict(zip(SEARCH_JOINTS,[20,0,0])))
    assert len(grid['targets'])==2 and len(grid['rejected_joint_limits'])==1
    assert all(q[SEARCH_JOINTS[0]]<=np.pi for q in grid['targets'])


@pytest.mark.parametrize('bad',[-1,31,float('nan'),float('inf')])
def test_invalid_grid_ranges_refused(bad):
    q,limits=joints()
    with pytest.raises(ValueError):search_grid(q,limits,dict(zip(SEARCH_JOINTS,[bad,10,10])))


def test_search_budget_exhaustion_never_loops_forever():
    policy=SearchPolicy(SceneMemory(),max_views=2)
    assert policy.request_next_view(100)==0
    assert policy.request_next_view(101)==1
    assert policy.request_next_view(102) is None
    assert policy.state=='STOP'
    assert policy.request_next_view(103) is None


def test_replayed_revalidation_and_old_targets_do_not_authorize_grasp():
    memory,policy=ready()
    assert policy.state=='READY_FOR_REVALIDATION'
    assert not policy.begin_grasp(101)
    assert not policy.revalidate('marker',[0,0,.006],20,101)
    assert policy.revalidate('marker',[0,0,.006],21,101)
    assert policy.revalidate('bottle',[.1,.2,.128],21,101)
    assert not policy.begin_grasp(105)


def test_target_jump_restarts_search_and_revokes_both_targets():
    memory,policy=ready()
    assert not policy.revalidate('bottle',[.2,.2,.128],21,101)
    assert policy.state=='SEARCH' and not memory.entries
    assert policy.restarts==1
    assert policy.request_next_view(102)==0


def test_no_auto_search_or_release_while_holding():
    memory,policy=ready()
    for role,point in [('marker',[0,0,.006]),('bottle',[.1,.2,.128])]:
        assert policy.revalidate(role,point,21,101)
    assert policy.begin_grasp(101)
    memory.invalidate('marker moved',102)
    assert policy.update(102)=='STOP_HOLDING'
    assert policy.request_next_view(103) is None
    assert policy.holding is True


def test_repeated_scene_changes_are_bounded():
    memory=SceneMemory();policy=SearchPolicy(memory,max_restarts=1)
    policy.update(100);memory.invalidate('changed',101)
    assert policy.update(101)=='SEARCH'
    memory.invalidate('changed again',102)
    assert policy.update(102)=='STOP'


def test_timeout_and_clock_reset_stop_search():
    policy=SearchPolicy(SceneMemory(),timeout_s=2)
    policy.update(100);assert policy.update(103)=='STOP'
    policy=SearchPolicy(SceneMemory());policy.update(100)
    assert policy.update(99)=='STOP'


def test_expected_visibility_does_not_confuse_offscreen_with_missing():
    cal=Calibration.from_dict(dict(width=640,height=480,frame_id='camera_color_optical_frame',
        distortion_model='plumb_bob',k=[600,0,320,0,600,240,0,0,1],d=[0]*5))
    camera=np.eye(4);camera[:3,:3]=np.diag([1.,-1.,-1.]);camera[2,3]=.5
    assert expected_visible([0,0,.128],'bottle',cal,camera)
    assert not expected_visible([1,0,.128],'bottle',cal,camera)
    assert not expected_visible([0,0,.7],'bottle',cal,camera)


def test_until_found_policy_repeats_grid_without_elapsed_timeout():
    memory=SceneMemory()
    policy=SearchPolicy(memory,max_views=2,max_restarts=None,timeout_s=None,repeat_views=True)
    assert [policy.request_next_view(100+i*10000) for i in range(8)]==[0,1,0,1,0,1,0,1]
    assert policy.state=='SEARCH'
    for i in range(10):
        memory.invalidate('ordinary reacquisition',80000+i)
        assert policy.update(80000+i)=='SEARCH'
    assert policy.restarts==10


def test_indefinite_search_still_expires_targets_and_stops_while_holding():
    memory,old=ready()
    policy=SearchPolicy(memory,max_restarts=None,timeout_s=None,repeat_views=True)
    policy.update(101)
    assert policy.update(10000)=='SEARCH'
    assert not memory.entries
    memory,policy=ready();policy.timeout_s=None;policy.max_restarts=None
    for role,point in [('marker',[0,0,.006]),('bottle',[.1,.2,.128])]:
        assert policy.revalidate(role,point,21,101)
    assert policy.begin_grasp(101)
    memory.invalidate('target moved',102)
    assert policy.update(102)=='STOP_HOLDING'
    assert policy.request_next_view(103) is None


def test_wide_raster_matches_user_ranges_and_single_axis_snake_steps():
    from ur_vision_tp.search_policy import raster_spec,raster_targets
    q,limits=joints()
    q.update(dict(zip(SEARCH_JOINTS,np.radians([90,-90,360]))))
    limits['wrist_3_joint']=(-float('inf'),float('inf'),1.)
    spec=raster_spec(q,limits,5.)
    expected=[(0,180),(-112.5,-67.5),(270,450)]
    for name,bounds in zip(SEARCH_JOINTS,expected):
        assert np.degrees([spec['axes_rad'][name][0],spec['axes_rad'][name][-1]])==pytest.approx(bounds)
    count=0;prior=None
    for target in raster_targets(spec):
        count+=1
        if prior is not None:
            changes=[n for n in q if not np.isclose(target[n],prior[n])]
            assert len(changes)==1 and changes[0] in SEARCH_JOINTS
            assert abs(target[changes[0]]-prior[changes[0]])<=np.radians(5)+1e-10
        for name in set(q)-set(SEARCH_JOINTS):assert target[name]==q[name]
        prior=target
    assert count==spec['target_count']==15059
    assert not spec['robot_motion'] and not spec['validated_motion_path']


def test_wide_raster_rejects_limits_instead_of_wrapping_revolutions():
    from ur_vision_tp.search_policy import raster_spec
    q,limits=joints();q['shoulder_pan_joint']=np.radians(170)
    with pytest.raises(ValueError,match='exceeds model limits'):
        raster_spec(q,limits)
