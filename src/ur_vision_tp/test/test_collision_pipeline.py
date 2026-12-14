"""All collision samples remain required despite overlapping read-only RPCs."""
from types import SimpleNamespace
import pytest
from ur_vision_tp.search_execution import check_collision_window


class Future:
    def __init__(self,value):self.value=value;self.cancelled=False
    def cancel(self):self.cancelled=True


def test_pipeline_checks_every_sample_and_never_exceeds_window():
    pending=[];submitted=[];checked=[];maximum=[0]
    def submit(value):
        future=Future(value);pending.append(future);submitted.append(value)
        maximum[0]=max(maximum[0],len(pending));return future
    def wait(future):
        pending.remove(future);checked.append(future.value);return SimpleNamespace(valid=True)
    assert check_collision_window(range(113),submit,wait,window=8)==113
    assert submitted==checked==list(range(113))
    assert maximum[0]==8


def test_collision_aborts_and_cancels_pending_futures():
    futures=[]
    def submit(value):
        future=Future(value);futures.append(future);return future
    with pytest.raises(RuntimeError,match='colliding'):
        check_collision_window(range(30),submit,lambda future:SimpleNamespace(valid=future.value!=2))
    assert len(futures)==10
    assert all(f.cancelled for f in futures[2:])


def test_rpc_failure_cannot_authorize_any_path():
    futures=[]
    def submit(value):
        future=Future(value);futures.append(future);return future
    def wait(future):raise RuntimeError('service unavailable')
    with pytest.raises(RuntimeError,match='service unavailable'):
        check_collision_window(range(20),submit,wait)
    assert all(f.cancelled for f in futures)
