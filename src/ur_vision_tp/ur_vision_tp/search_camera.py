"""Continuously service search sensor subscriptions, never command hardware."""
import threading


class SearchCameraExecutor:
    def __init__(self, node, executor=None):
        if executor is None:
            from rclpy.executors import SingleThreadedExecutor
            executor=SingleThreadedExecutor(context=node.context)
        self.executor=executor
        self.stopped=threading.Event()
        self.failure=None
        executor.add_node(node)
        self.thread=threading.Thread(target=self._run,name='search-sensors',daemon=True)
        self.thread.start()

    def _run(self):
        try:
            while not self.stopped.is_set():
                self.executor.spin_once(timeout_sec=.02)
        except Exception as error:
            self.failure=error
            self.stopped.set()

    def poll(self, node=None, timeout_sec=0.):
        # Compatibility with spin_once callbacks; only this thread spins node.
        if timeout_sec>0:self.stopped.wait(timeout_sec)
        if self.failure is not None:
            raise RuntimeError('Search sensor executor failed: '+str(self.failure)) from self.failure
        if self.stopped.is_set():raise RuntimeError('Search sensor executor stopped')

    def close(self):
        self.stopped.set()
        self.executor.wake()
        self.thread.join(timeout=2.)
        if self.thread.is_alive():
            raise RuntimeError('Search sensor executor did not stop')
        self.executor.shutdown(timeout_sec=1.)
