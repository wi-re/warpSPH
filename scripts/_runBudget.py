"""Bound worker time while allowing a registered producer's confirmed pauses."""

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import threading
import time


HEARTBEAT_INTERVAL = 0.25
HEARTBEAT_MAX_AGE = 1.0


def _write_json(path, value):
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(value) + '\n')
    pending.replace(path)


def _read_json(path):
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


@contextmanager
def publisher_receipt(publisher, out, *, name=None):
    """Record local producer status without contacting the daemon from the parent."""
    out = Path(out)
    identity = dict(id=publisher.id, pid=os.getpid(), registration=time.monotonic())
    done = threading.Event()
    terminal = {}
    paused_seconds = 0.0
    pause_started = None

    def record_status():
        nonlocal pause_started, paused_seconds
        with publisher.lock:
            meta = {key: publisher.meta.get(key) for key in ('status', 'step', 'time')}
        terminal_status = terminal.get('status')
        if terminal_status is not None:
            meta['status'] = terminal_status
        if meta['status'] == 'paused' and not (
                publisher.pausing.is_set() and not publisher.stopping.is_set()
                and not publisher.closed.is_set() and not publisher.last_error):
            meta['status'] = 'running'
        now = time.monotonic()
        if meta['status'] == 'paused':
            if pause_started is None:
                pause_started = now
        elif pause_started is not None:
            paused_seconds += now - pause_started
            pause_started = None
        if not done.is_set():
            _write_json(out / 'daemon-status.json', dict(identity, **meta, monotonic=now,
                pausedSeconds=paused_seconds, pauseStarted=pause_started))

    def heartbeat():
        while not done.wait(HEARTBEAT_INTERVAL):
            record_status()

    thread = threading.Thread(target=heartbeat, name='daemon-status-receipt', daemon=True)
    try:
        _write_json(out / 'daemon-run.json', dict(identity, name=name,
            endpoint=publisher.info['endpoint'], adapter='native completed-step publisher'))
        record_status()
        thread.start()
    except BaseException as error:
        publisher.close('failed', str(error))
        raise
    try:
        yield terminal
        terminal.setdefault('status', 'completed')
    except BaseException:
        terminal.setdefault('status', 'failed')
        raise
    finally:
        done.set()
        thread.join(timeout=HEARTBEAT_MAX_AGE)
        now = time.monotonic()
        if pause_started is not None:
            paused_seconds += now - pause_started
        _write_json(out / 'daemon-status.json', dict(identity, **terminal, closed=True,
            monotonic=now, pausedSeconds=paused_seconds, pauseStarted=None))


def wait_active(process, out, *, timeout, on_poll=None):
    """Wait up to timeout active seconds, raising TimeoutExpired as Popen.wait does."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('Worker timeout must be positive and finite')
    out = Path(out)
    started = time.monotonic()
    identity = None
    completed_pause = 0.0
    confirmed_pause = 0.0
    while process.poll() is None:
        run = _read_json(out / 'daemon-run.json')
        status = _read_json(out / 'daemon-status.json') if run else {}
        now = time.monotonic()
        run_id, registered = run.get('id'), run.get('registration')
        if (run.get('pid') == process.pid and isinstance(run_id, str) and run_id
                and isinstance(registered, (int, float)) and 0 <= registered <= now
                and identity != (run_id, registered)):
            completed_pause += confirmed_pause
            confirmed_pause = 0.0
            identity = (run_id, registered)
        fresh_pause = False
        pause_credit = confirmed_pause
        if identity is not None:
            beat = status.get('monotonic')
            total = status.get('pausedSeconds')
            if ((status.get('id'), status.get('registration')) == identity
                    and status.get('pid') == process.pid
                    and isinstance(beat, (int, float)) and max(started, identity[1]) <= beat <= now
                    and isinstance(total, (int, float)) and 0 <= total <= beat - identity[1]):
                since = status.get('pauseStarted')
                if (status.get('status') == 'paused' and not status.get('closed')
                        and isinstance(since, (int, float)) and 0 <= since <= beat):
                    total += max(0., beat - max(started, since))
                    fresh_pause = now - beat < HEARTBEAT_MAX_AGE
                confirmed_pause = max(confirmed_pause, min(max(beat - started, 0.), total))
                pause_credit = confirmed_pause + (now - beat if fresh_pause else 0.)
        active_remaining = timeout - (now - started - completed_pause - pause_credit)
        if active_remaining <= 0:
            if (code := process.poll()) is not None:
                return code
            raise subprocess.TimeoutExpired(process.args, timeout)
        if on_poll is not None:
            on_poll()
        delay = HEARTBEAT_INTERVAL if fresh_pause else min(HEARTBEAT_INTERVAL, active_remaining)
        try:
            return process.wait(timeout=delay)
        except subprocess.TimeoutExpired:
            pass
    return process.returncode


def terminate_worker(process, *, grace=10):
    """Terminate an owned subprocess group started in its own session."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return process.wait()
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    finally:
        # The leader can exit before a descendant that still owns the log pipe.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    return process.wait()
