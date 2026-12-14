"""Queued joint callbacks must not turn a live RGB stream into a false fault."""
from types import SimpleNamespace
import pytest
from ur_vision_tp.kitting_search import refresh_search_camera


def reader(pair):
    return SimpleNamespace(last_pair=pair,get_clock=lambda:SimpleNamespace(
        now=lambda:SimpleNamespace(nanoseconds=100)))


def validate(image, info, now, max_age):
    assert max_age == .5
    if image != 'fresh':
        raise ValueError('stale or future timestamp')


def test_drains_joint_callbacks_before_fresh_pair():
    node=reader(('stale',None,None)); calls=[]
    def spin(node, **kwargs):
        calls.append(1)
        if len(calls)==3:node.last_pair=('fresh',None,'cal')
    assert refresh_search_camera(node,spin,validate)==('fresh',None,'cal')
    assert len(calls)==3


@pytest.mark.parametrize('pair', [('stale',None,None),('future',None,None)])
def test_invalid_stream_still_stops(pair):
    node=reader(pair)
    ticks=iter([0,.05,.1,.2])
    with pytest.raises(ValueError,match='timestamp'):
        refresh_search_camera(node,lambda *a,**k:None,validate,clock=lambda:next(ticks))


def test_missing_stream_stops():
    ticks=iter([0,.2])
    with pytest.raises(RuntimeError,match='No fresh camera'):
        refresh_search_camera(reader(None),lambda *a,**k:None,validate,clock=lambda:next(ticks))


def test_fresh_stationary_evidence_replaces_old_processing_time(monkeypatch):
    from ur_vision_tp.kitting_search import fresh_stationary_observation
    from ur_vision_tp import acquisition
    node=reader((SimpleNamespace(header=1),None,'cal'));calls=[]
    monkeypatch.setattr(acquisition,'stamp_ns',lambda header:header)
    def measured(stamp):
        calls.append(stamp)
        if stamp<3:raise ValueError('Waiting for joints covering the image timestamp')
        return {'joint':0},0
    node.measured_at=measured
    def spin(node,**kwargs):node.last_pair=(SimpleNamespace(header=node.last_pair[0].header+1),None,'cal')
    def valid(*args,**kwargs):assert kwargs['max_age']==.12
    result=fresh_stationary_observation(node,spin,valid)
    assert result[0].header==3 and calls==[2,3]


def test_new_observation_guard_still_refuses_motion_and_stale_images(monkeypatch):
    from ur_vision_tp.kitting_search import fresh_stationary_observation
    from ur_vision_tp import acquisition
    monkeypatch.setattr(acquisition,'stamp_ns',lambda header:header)
    node=reader((SimpleNamespace(header=1),None,'cal'))
    def moving(stamp):raise ValueError('Robot must remain stationary')
    node.measured_at=moving
    ticks=iter([0,.2,.7])
    with pytest.raises(RuntimeError,match='stationary'):
        fresh_stationary_observation(node,lambda *a,**k:None,lambda *a,**k:None,clock=lambda:next(ticks))
