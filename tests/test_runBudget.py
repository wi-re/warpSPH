"""Pause budgets should depend on a current, matching producer receipt."""

import json
import os
import select
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts import _runBudget as budget


def test_successive_producer_receipts_share_one_active_budget(tmp_path, monkeypatch):
    clock = SimpleNamespace(now=10.0)
    monkeypatch.setattr(budget, 'time', SimpleNamespace(monotonic=lambda: clock.now))

    def receipts():
        elapsed = clock.now - 10.
        if elapsed < .5:
            return
        if elapsed < 2.5:
            run, registered, since, total, state = 'first', 10.5, 10.5, 0., 'paused'
        elif elapsed < 3.:
            run, registered, since, total, state = 'first', 10.5, None, 2., 'completed'
        elif elapsed < 5.:
            run, registered, since, total, state = 'second', 13., 13., 0., 'paused'
        else:
            run, registered, since, total, state = 'second', 13., None, 2., 'running'
        identity = dict(id=run, pid=123, registration=registered)
        (tmp_path / 'daemon-run.json').write_text(json.dumps(identity))
        (tmp_path / 'daemon-status.json').write_text(json.dumps(dict(identity,
            status=state, monotonic=clock.now, pauseStarted=since, pausedSeconds=total)))

    class Process:
        pid = 123
        args = ['dummy']
        returncode = 0

        def poll(self):
            receipts()
            return self.returncode if clock.now >= 15.25 else None

        def wait(self, timeout):
            clock.now += timeout
            if clock.now >= 15.25:
                return self.returncode
            raise subprocess.TimeoutExpired(self.args, timeout)

    assert budget.wait_active(Process(), tmp_path, timeout=1.5) == 0
    assert clock.now == pytest.approx(15.25)
    clock.now = 10.0
    (tmp_path / 'daemon-run.json').unlink()
    (tmp_path / 'daemon-status.json').unlink()
    with pytest.raises(subprocess.TimeoutExpired):
        budget.wait_active(Process(), tmp_path, timeout=1.125)
    assert clock.now == pytest.approx(15.125)


@pytest.mark.parametrize('mode', ['stale', 'wrong-run', 'wrong-pid', 'earlier-worker', 'closed', 'stopped'])
def test_non_paused_or_unconfirmed_worker_keeps_finite_budget(tmp_path, monkeypatch, mode):
    clock = SimpleNamespace(now=10.0)
    monkeypatch.setattr(budget, 'time', SimpleNamespace(monotonic=lambda: clock.now))
    identity = dict(id='current', pid=123, registration=9.)
    (tmp_path / 'daemon-run.json').write_text(json.dumps(identity))

    class Process:
        pid = 123
        args = ['dummy']

        def poll(self):
            status = dict(identity, status='paused', pausedSeconds=0., pauseStarted=10., monotonic=clock.now)
            if mode == 'stale':
                status['monotonic'] = 10.
            elif mode == 'wrong-run':
                status['id'] = 'unrelated'
            elif mode == 'wrong-pid':
                status['pid'] = 456
            elif mode == 'earlier-worker':
                status.update(monotonic=9.9, pauseStarted=9.1)
            elif mode == 'closed':
                status['closed'] = True
            else:
                status['status'] = 'stopped'
            (tmp_path / 'daemon-status.json').write_text(json.dumps(status))
            return None

        def wait(self, timeout):
            clock.now += timeout
            raise subprocess.TimeoutExpired(self.args, timeout)

    with pytest.raises(subprocess.TimeoutExpired):
        budget.wait_active(Process(), tmp_path, timeout=.75)
    expected = 11.0 if mode == 'stale' else 10.75
    assert clock.now == pytest.approx(expected)


@pytest.mark.skipif(not hasattr(os, 'killpg'), reason='Requires POSIX process groups')
def test_termination_closes_log_pipe_after_leader_exits():
    grandchild = ('import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); '
                  'print("ready", flush=True); time.sleep(120)')
    leader = ('import subprocess, sys; '
              'subprocess.Popen([sys.executable, "-IS", "-c", sys.argv[1]])')
    with subprocess.Popen([sys.executable, '-IS', '-c', leader, grandchild],
                          stdout=subprocess.PIPE, start_new_session=True) as process:
        try:
            assert process.wait(timeout=5) == 0
            ready, _, _ = select.select([process.stdout], [], [], 5)
            assert ready and process.stdout.readline() == b'ready\n'
            assert budget.terminate_worker(process) == 0
            assert process.communicate(timeout=5)[0] == b''
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
