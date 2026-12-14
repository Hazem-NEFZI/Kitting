"""Sensor callbacks must continue while the foreground blocks on planning."""
import threading
import time
import pytest
from ur_vision_tp.search_camera import SearchCameraExecutor


class Executor:
    def __init__(self,fail=False):
        self.count=0; self.fail=fail; self.closed=False; self.ready=threading.Event()
    def add_node(self,node):self.node=node
    def spin_once(self,timeout_sec):
        if self.fail:raise RuntimeError('intrinsics changed')
        self.count+=1
        self.node.append(time.monotonic())
        self.ready.set()
        time.sleep(.002)
    def wake(self):pass
    def shutdown(self,timeout_sec):self.closed=True


def test_callbacks_continue_without_foreground_pumping():
    samples=[]; executor=Executor(); reader=SearchCameraExecutor(samples,executor)
    try:
        assert executor.ready.wait(1.)
        initial=executor.count
        # Simulate foreground planning/validation that never spins the reader.
        deadline=time.monotonic()+1.
        while executor.count<initial+10 and time.monotonic()<deadline:time.sleep(.005)
        assert executor.count>=initial+10
        assert time.monotonic()-samples[-1]<.1
        reader.poll()
    finally:reader.close()
    assert not reader.thread.is_alive()
    assert executor.closed


def test_callback_exception_propagates_and_thread_is_joined():
    executor=Executor(fail=True);reader=SearchCameraExecutor([],executor)
    try:
        assert reader.stopped.wait(1.)
        with pytest.raises(RuntimeError,match='intrinsics changed'):reader.poll()
    finally:reader.close()
    assert executor.closed
