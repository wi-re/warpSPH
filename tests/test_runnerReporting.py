"""Reporting must not grow with allocator history or alter the simulation."""

import importlib
from types import SimpleNamespace as NS

import pytest
import torch

runner = importlib.import_module('warpSPH.runner.runner')


def forbidden(*args, **kwargs):
    raise AssertionError('Progress queried the device or changed allocator state')


@pytest.mark.parametrize('backend', ['warp', 'native'])
def test_progress_uses_only_collected_host_values(monkeypatch, backend):
    monkeypatch.setattr(runner, '_runtime_backend', backend)
    for name in ('is_available', 'memory_allocated', 'memory_reserved',
                 'memory_stats', 'empty_cache', 'synchronize'):
        monkeypatch.setattr(torch.cuda, name, forbidden)
    row = dict(step=99, t=0.25, stepTime_ms=6.25, maxVelocity=2.0,
               densityP05=0.99, residual=float('nan'))
    before = row.copy()
    text = runner._describeStep(99, None, row, 7.0)
    assert '100 | t=0.2500/7' in text
    assert 'maxVelocity=2' in text and 'densityP05=0.99' in text
    assert 'residual=nan' in text and '6.2ms' in text
    assert row == before


@pytest.mark.parametrize('steps', [None, 10])
def test_slow_progress_is_throttled_after_redraw_and_final_is_forced(monkeypatch, steps):
    clock = [0.0]
    monkeypatch.setattr(runner.time, 'monotonic', lambda: clock[0])
    descriptions = []

    def redraw(text):
        descriptions.append(text)
        clock[0] += 0.2  # A slow terminal exceeds the nominal display interval.

    progress = NS(mininterval=0.1, total=1000, n=0, set_description=redraw)
    row = dict(t=0.25, stepTime_ms=1.0)
    runner._showStep(progress, 0, steps, row, 1.0)
    assert progress._warpSPHShownAt == 0.2
    if steps is None:
        assert progress.n == 250
    clock[0] = 0.25
    runner._showStep(progress, 1, steps, row, 1.0)
    assert len(descriptions) == 1
    runner._showStep(progress, 9, steps, row, 1.0, force=True)
    assert len(descriptions) == 2
    assert progress._warpSPHShownAt == 0.45


def test_allocator_summary_reads_one_nested_snapshot_without_flattening(monkeypatch):
    from warpSPH.runner.memory import cudaMemorySummary
    calls = []
    stats = dict(allocated_bytes=dict(all=dict(current=123, peak=456)),
                 reserved_bytes=dict(all=dict(current=789, peak=1000)),
                 reserved_bytes_by_private_pools=NS(items=forbidden))

    def nested(device):
        calls.append(device)
        return stats

    monkeypatch.setattr(torch.cuda.memory, 'memory_stats_as_nested_dict', nested)
    monkeypatch.setattr(torch.cuda, 'memory_stats', forbidden)
    assert cudaMemorySummary('cuda:1') == dict(allocated=123, reserved=789,
                                              peakAllocated=456, peakReserved=1000)
    assert calls == ['cuda:1']


def test_frame_gc_keeps_thresholds_and_refreshes_post_collection_baseline(monkeypatch):
    import gc
    snapshots = iter([100, 100 + runner._FRAME_GC_MIN_BYTES,
                     101 + runner._FRAME_GC_MIN_BYTES, 80])
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'memory_allocated', forbidden)
    monkeypatch.setattr(runner, 'cudaMemorySummary', lambda device: dict(allocated=next(snapshots)))
    collected = []
    monkeypatch.setattr(gc, 'collect', lambda: collected.append(True))
    ctx = NS(device=torch.device('cuda:1'), scratch={})
    runner.collectFrameGarbage(ctx)
    runner.collectFrameGarbage(ctx)  # Exactly the existing byte threshold: no collection.
    assert collected == []
    runner.collectFrameGarbage(ctx)
    assert collected == [True]
    assert ctx.scratch == dict(_frameGcBaseline=80, _frameGcCollections=1)
    runner.collectFrameGarbage(NS(device=torch.device('cpu'), scratch={}))


@pytest.mark.parametrize('initial_row', [False, True])
@pytest.mark.parametrize('timing_scope', ['CPU integration wall clock', 'CUDA integration events',
                                         'pipelined launch-to-finish (includes overlapped output)'])
def test_report_counts_all_accepted_steps_and_separates_other_wall(capsys, initial_row, timing_scope):
    from warpSPH.runner import CaseSpec
    from warpSPH.runner.report import reportRun
    rows = [dict(step=0, t=0.1, stepTime_ms=100),
            dict(step=1, t=0.2, stepTime_ms=300)]
    if initial_row:
        rows.insert(0, dict(step=-1, t=0.0, stepTime_ms=0))
    ctx = NS(case=NS(name='fixture'), device=torch.device('cpu'), scratch={'stepTimingScope': timing_scope},
             spec=CaseSpec(), scheme=None, schemeConfig=NS(),
             config=NS(dt=0.1), exportPath=None)
    result = NS(ctx=ctx, trajectory=rows, nSteps=2, diverged=False, videoPath=None)
    reportRun(result, 1.0)
    text = capsys.readouterr().out
    assert 'mean 200.0 ms' in text and '400ms (40% of wall)' in text
    assert timing_scope in text
    assert 'other wall' in text and '600ms' in text


@pytest.mark.parametrize(('steps', 'store'), [(0, False), (1, True)])
def test_cpu_graph_request_reports_blocker_and_realized_count(steps, store, tmp_path):
    import json
    from pathlib import Path

    from warpSPH.runner import RunConfiguration
    from warpSPH.runner.configuration import executionConfiguration

    config = RunConfiguration('tgv-wc', simulation=dict(
        nx=16, nSteps=steps, device='cpu', cudaGraph=True, pipelineOutputs=True,
        store=store, storeMode='trajectory', exportRoot=str(tmp_path), quiet=True))
    before = executionConfiguration(config.prepare())
    assert before['requested'] == 'graph'
    assert before['selected'] is None and before['wholeStep']['admitted'] is None
    assert before['acceptedSteps'] is None and before['wholeStep']['captures'] is None

    result = config.run()
    execution = executionConfiguration(result.ctx)
    assert result.nSteps == execution['acceptedSteps'] == steps
    assert execution['selected'] == 'graph'
    assert execution['stepTimingScope'] == 'CPU integration wall clock'
    assert execution['wholeStep']['admitted'] is False
    assert 'not on a CUDA device' in execution['wholeStep']['blockedReason']
    assert execution['wholeStep']['acceptedReplays'] == 0
    if store:
        path = Path(result.exportPath) / 'resolvedConfiguration.json'
        assert json.loads(path.read_text())['execution'] == execution
