"""Complete native runs: setup, diagnostics, output, rebuild and checkpoints.

These tiny numerical loops intentionally omit video. Every run streams progress;
Warp imports and no-Warp installation are separate qualification gates.
"""
from collections import Counter
from dataclasses import replace
import json
import os
import h5py
import pytest
import torch
import warp as wp
from warpSPH.runner import RunConfiguration, run
from warpSPH.native import backend
from warpSPHCore._backend import OPERATORS

pytestmark = pytest.mark.skipif(OPERATORS != 'native' or backend() != 'native',
                              reason='explicit native frontend/core required')
DEVICE = os.environ.get('WARPSPH_TEST_DEVICE', 'cpu')


def reject_warp(monkeypatch):
    def reject(*a, **k):
        kernel = a[0] if a else k.get('kernel')
        pytest.fail('complete native run attempted Warp execution: ' + str(getattr(kernel, 'key', kernel)))
    for name in ('launch', 'launch_tiled', 'capture_launch', 'capture_begin'):
        if hasattr(wp, name):
            monkeypatch.setattr(wp, name, reject)
    monkeypatch.setattr(wp.Launch, 'launch', reject)


@pytest.fixture
def guarded(monkeypatch):
    reject_warp(monkeypatch)
    from warpSPHCore.native._row_dispatch import Kernel
    original = Kernel.launch_native
    calls = Counter()
    def observe(self, *a, **k):
        calls[self.key] += 1
        return original(self, *a, **k)
    monkeypatch.setattr(Kernel, 'launch_native', observe)
    from warpSPH.native import _build as frontend_build
    from warpSPHCore.native import _build as core_build
    for module, label in ((frontend_build, 'frontend'), (core_build, 'core')):
        extension = module.build()
        class Observed:
            def __init__(self, extension, label):
                self.extension, self.label = extension, label
            def __getattr__(self, name):
                operation = getattr(self.extension, name)
                def launch(*a, **k):
                    calls[self.label + '.' + name] += 1
                    return operation(*a, **k)
                return launch
        observed = Observed(extension, label)
        monkeypatch.setattr(module, 'build', lambda observed=observed: observed)
    from warpSPHBoundaries.native import _build as boundary_build
    import warpSPHBoundaries.native.edge as boundary_edge
    import warpSPHBoundaries.native.fixed as boundary_fixed
    import warpSPHBoundaries.native.wall as boundary_wall
    import warpSPHBoundaries.native.contact as boundary_contact
    original_boundary_build=boundary_build.build
    def observed_boundary_build(family='edge'):
        return Observed(original_boundary_build(family),'boundaries')
    monkeypatch.setattr(boundary_build,'build',observed_boundary_build)
    for owner in (boundary_edge,boundary_fixed,boundary_wall,boundary_contact):
        monkeypatch.setattr(owner,'build',observed_boundary_build)
    from warpSPHBoundaries.scene import scene as boundary_scene
    def reject_box_table(*a,**kw):
        pytest.fail('complete native provider run attempted a legacy box-table path')
    monkeypatch.setattr(boundary_scene,'boxTables',reject_box_table)
    return calls


def check(result, calls):
    print(json.dumps(dict(scheme=result.ctx.scheme.name, device=DEVICE,
        dtype=str(result.state.state.positions.dtype), wall_seconds=result.wallTime,
        step_ms=result.series('stepTime_ms').tolist(), native_rows=dict(calls)), sort_keys=True), flush=True)
    assert result.nSteps == 3 and not result.diverged
    assert calls
    if result.state.adjacency is not None:
        assert result.state.adjacency.searchBackend == 'native'
    else:
        assert calls['core.radius'] > 0
    for field in ('positions', 'velocities', 'densities', 'pressures', 'supports'):
        assert getattr(result.state.state, field).isfinite().all(), field
    fluid = result.state.state.kinds == 0
    assert fluid.any() and (result.state.state.densities[fluid] > 0).all()
    assert float(result.state.t) > 0
    # Inspect serialized output, including the final step, rather than merely
    # checking that the runner assigned an export path.
    with h5py.File(result.exportPath + '/trajectory.h5', 'r') as f:
        assert len(f['times']) == 3
        last = f['times'][sorted(f['times'])[-1]][()].item()
        assert last == float(result.state.t)


@pytest.mark.parametrize('scheme', ['Monaghan', 'CRKSPH', 'CompSPH', 'GSPH', 'InutsukaGSPH', 'PESPH', 'MFM', 'MFV'])
def test_compressible_complete_run(tmp_path, guarded, scheme):
    result = RunConfiguration('gresho', simulation=dict(device=DEVICE,nx=12,nSteps=3,
        maxDt=.0001,neighborBackend='native',execution='eager',plot=False,video=False,
        store=True,storeMode='trajectory',exportInterval=1e-5,storeInterval=1,exportRoot=str(tmp_path),show=False,quiet=True,progress=True),
        solver=dict(scheme=scheme)).run()
    check(result, guarded)
    energy = result.series('totalEnergy')
    assert abs(energy[-1] - energy[0]) <= 4e-5 * abs(energy[0])


@pytest.mark.parametrize('scheme', ['deltaSPH', 'iisph', 'dfsph', 'dfsphPredictor', 'dfsphShift'])
@pytest.mark.parametrize('representation', ['particles', 'analytic'])
def test_sampled_wall_complete_run(tmp_path, guarded, monkeypatch, scheme, representation):
    from warpSPH.cases.freeSurface.dambreak import dambreakCase
    if representation == 'analytic':monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND','native')
    result = run(dambreakCase,device=DEVICE,scheme=scheme,nx=8,nSteps=3,
        maxDt=.0001,tLimit=.002,neighborBackend='native',execution='eager',
        plot=False,video=False,store=True,storeMode='trajectory',exportInterval=1e-5,storeInterval=1,exportRoot=str(tmp_path),
        show=False,quiet=True,progress=True,cudaGraph=False,pipelineOutputs=False,
        params=dict(wallRepresentation=representation))
    check(result, guarded)
    if representation == 'analytic':assert any(key.startswith('boundaries.') for key in guarded)


@pytest.mark.parametrize('scheme', ['MFM', 'MFV'])
@pytest.mark.parametrize('closure', ['none', 'project'])
def test_meshless_complete_chunk_restart(tmp_path, guarded, monkeypatch, scheme, closure):
    import test_chunkedMeshless as fixtures
    from warpSPH.io.chunkCheckpoint import writeChunkedCheckpoint
    original = fixtures.buildChunkedVerletList
    def native_search(*args, **kwargs):
        return original(*args, **(kwargs | dict(backend='native')))
    monkeypatch.setattr(fixtures, 'buildChunkedVerletList', native_search)
    def configuration(steps=4, resume=None):
        cfg = fixtures.configuration(scheme, closure, steps=steps, resume=resume)
        cfg.simulation.update(neighborBackend='native', progress=True)
        return cfg
    full = configuration().run(fixtures.chunkedCase())
    first = configuration(steps=2).run(fixtures.chunkedCase())
    path = writeChunkedCheckpoint(tmp_path/'meshless.h5', first.ctx, first.state)
    resumed = configuration(steps=2, resume=path).run(fixtures.chunkedCase(rows=1))
    assert not full.diverged and not resumed.diverged
    assert resumed.ctx.scratch['completedSteps'] == 4
    assert float(full.state.t) == float(resumed.state.t)
    assert calls_native_search(guarded)
    for name, value in vars(full.state.state).items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(getattr(resumed.state.state, name), value, rtol=0, atol=0, msg=name)
    assert abs(resumed.trajectory[-1]['relativeEnergyBudgetResidual']) < 5e-6
    for result in (full, first, resumed):
        print(json.dumps(dict(scheme=scheme, closure=closure, wall_seconds=result.wallTime,
            step_ms=result.series('stepTime_ms').tolist())), flush=True)


def calls_native_search(calls):
    return any('radius' in key or 'chunk' in key or 'search_index' in key for key in calls)


def test_complete_graph_recaptures_after_rebuild(guarded, monkeypatch):
    if not DEVICE.startswith('cuda'):
        pytest.skip('CUDA graph requires CUDA selection')
    from test_nativeNeighborhood import configuration, case_for, equal
    eager_case = case_for('sun2017DeltaSPH', 0, monkeypatch)
    identities = []
    def accepted(ctx, system, completed):
        identities.append(system.adjacency)
        if completed == 2:
            # Invalidate search snapshots while keeping the physical state fixed.
            system.adjacency.queryPositions.add_((ctx.config.domain.max - ctx.config.domain.min) * .25)
    def tensor_clock(ctx, state):
        return torch.as_tensor(eager_case.timestep(ctx, state), device=ctx.device, dtype=ctx.dtype)
    case = replace(eager_case, acceptedStep=accepted, timestep=tensor_clock)
    cfg = configuration('sun2017DeltaSPH', steps=5, graph=True)
    cfg.simulation.update(device=DEVICE, pipelineOutputs=False)
    result = cfg.run(case)
    graph = result.ctx.scratch['stepGraph']
    assert graph.disabled is None and graph.captures >= 2
    assert graph.replays >= 2 and graph.fallbacks >= 1
    assert identities[1] is not identities[2]
    identities.clear()
    cfg.simulation['execution'] = 'eager'
    control = cfg.run(case)
    equal(control, result)
    for label, value in (('graph', result), ('eager', control)):
        print(json.dumps(dict(execution=label, wall_seconds=value.wallTime,
            step_ms=value.series('stepTime_ms')[-value.nSteps:].tolist(),
            captures=graph.captures, replays=graph.replays, rebuild_fallbacks=graph.fallbacks)), flush=True)


def test_sampled_wall_inverse_repair_preserves_run(monkeypatch):
    from warpSPH.cases.freeSurface.dambreak import dambreakCase
    from warpSPHCore.pinv import wrapper
    from warpSPHCore.pinv.native import nt_pinv
    def trajectory():
        return run(dambreakCase, device=DEVICE, scheme='deltaSPH', nx=8, nSteps=3,
            maxDt=.0001, tLimit=.002, neighborBackend='native', execution='eager',
            plot=False, video=False, store=False, progress=True, quiet=True,
            show=False, cudaGraph=False, pipelineOutputs=False)
    monkeypatch.setattr(wrapper, 'OPERATORS', 'warp')
    control = trajectory()
    monkeypatch.setattr(wrapper, 'OPERATORS', 'native')
    original = nt_pinv.pinv_warp
    calls = []
    def observe(*a, **k):
        calls.append(1)
        return original(*a, **k)
    monkeypatch.setattr(nt_pinv, 'pinv_warp', observe)
    reject_warp(monkeypatch)
    result = trajectory()
    assert calls and result.nSteps == control.nSteps == 3
    assert not result.diverged and not control.diverged
    assert float(result.state.t) == float(control.state.t)
    tolerance = 4e-5 if result.state.state.positions.dtype == torch.float32 else 5e-10
    for name in ('positions', 'velocities', 'densities', 'pressures', 'supports'):
        torch.testing.assert_close(getattr(result.state.state, name), getattr(control.state.state, name),
                                   rtol=tolerance, atol=tolerance, msg=name)
    for label, value in (('reference_inverse', control), ('native_inverse', result)):
        print(json.dumps(dict(inverse=label, wall_seconds=value.wallTime,
            step_ms=value.series('stepTime_ms')[-value.nSteps:].tolist())), flush=True)
