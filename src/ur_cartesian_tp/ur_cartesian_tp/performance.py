"""Bounded read-only RPC pipeline and non-authorizing motion diagnostics."""
from collections import deque
from contextlib import contextmanager
from functools import wraps
import time


def check_collision_window(requests, submit, wait, window=8):
    if not isinstance(window, int) or window < 1:
        raise ValueError('Collision pipeline window must be positive')
    pending = deque()
    count = 0
    try:
        for request in requests:
            pending.append(submit(request))
            if len(pending) >= window:
                future = pending[0]
                if not wait(future).valid:
                    raise RuntimeError('State is invalid/colliding in the configured MoveIt scene')
                pending.popleft()
                count += 1
        while pending:
            if not wait(pending[0]).valid:
                raise RuntimeError('State is invalid/colliding in the configured MoveIt scene')
            pending.popleft()
            count += 1
        return count
    finally:
        for future in pending:
            future.cancel()


@contextmanager
def phase(robot, name, **details):
    start = time.monotonic()
    entry = dict(name=name, started_monotonic_s=start, **details)
    try:
        yield entry
    except BaseException:
        entry['failed'] = True
        raise
    finally:
        entry['seconds'] = time.monotonic()-start
        if not hasattr(robot, 'timings'):
            robot.timings = []
        robot.timings.append(entry)
        # Never let a long repeated search grow diagnostics without bound.
        robot.timings = robot.timings[-512:]


def timed(name):
    def decorate(function):
        @wraps(function)
        def wrapped(robot, *args, **kwargs):
            with phase(robot, name):
                return function(robot, *args, **kwargs)
        return wrapped
    return decorate


def operation(name):
    """Keep a bounded operation history, including failures, outside plan IDs."""
    def decorate(function):
        @wraps(function)
        def wrapped(robot, *args, **kwargs):
            preceding = [dict(entry, scope='before_operation')
                         for entry in getattr(robot, 'timings', [])
                         if entry.get('started_monotonic_s', 0) >
                         getattr(robot, '_timing_operation_end', 0)]
            robot.timings = []
            start = time.monotonic()
            success = False
            try:
                result = function(robot, *args, **kwargs)
                success = True
                return result
            finally:
                report = dict(operation=name, completed=success,
                              seconds=time.monotonic()-start,
                              preceding_phases=preceding, phases=list(robot.timings))
                robot._timing_operation_end = time.monotonic()
                history = list(getattr(robot, 'timing_history', []))
                robot.timing_history = (history+[report])[-2:]
                costs = {}
                for entry in robot.timings:
                    # service entries are children of the named phases.
                    if entry['name'] != 'rpc':
                        costs[entry['name']] = costs.get(entry['name'], 0)+entry['seconds']
                print('Timing '+name+' (s; nested phases): '+
                      ' | '.join(f'{key} {value:.3f}' for key, value in costs.items())+
                      f" | wall {report['seconds']:.3f}", flush=True)
                # This diagnostic write follows dispatch/completion; it never
                # edits plan.json or its integrity-protected content.
                try:
                    from pathlib import Path
                    from .storage import write
                    write(Path(robot.args.data_dir)/(name+'_timing.json'), report)
                except (OSError, ValueError):
                    pass  # Diagnostics cannot change the result of a motion.
        return wrapped
    return decorate
