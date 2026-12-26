"""Whole-step graph checks against an independently enqueued Warp step."""
from dataclasses import fields, replace

import pytest
import torch
import warp as wp

from decks import configuration
from run_cuda import build
from warpSPH.sample.spmhd import sampleSPMHD
from warpSPH.modules.adaptiveSupport.residentMonaghan import NOT_CONVERGED
from warpSPH.initializers.spmhd import initializeSPMHD
from stepper import SPMHDGraph, advance
from warpSPH.systems.baseState import BaseParticleState, BaseSystem, BaseSystemUpdate
from warpSPH.utils.cudaGraph import forkedStream

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA graph checks')


def tensors(system):
    for obj in (system, system.state, system.rates):
        for field in fields(obj):
            value = getattr(obj, field.name)
            # Only some force and cleaning choices use the reduction scratch.
            if isinstance(value, torch.Tensor) and field.name != 'rateReduction':
                yield field.name, value


@pytest.mark.parametrize('case,sigma', [('mshk1', None), ('mshk3', None), ('mshk7', None),
                                        ('wave16', None), ('ot32-psi', None), ('ot16', .3),
                                        ('mrotor', None), ('jadvect', None), ('mshk1-2d', None)])
def test_capture_matches_eager_and_stops_in_queued_batch(case, sigma):
    c = replace(configuration(case, sigma), maxSteps=6)
    wp.init()
    with forkedStream({}, 'whole step'):
        native, control = build(c), build(c)
        assert isinstance(native.state, BaseParticleState) and isinstance(native, BaseSystem)
        assert isinstance(native.rates, BaseSystemUpdate)
        pointers = [t.data_ptr() for _, t in tensors(native)]
        graph = SPMHDGraph(native, c)
        for _ in range(6):
            advance(control, c)
        old = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode('error')
            for _ in range(9):
                graph.step()
        finally:
            torch.cuda.set_sync_debug_mode(old)
        assert graph.launches == 9 and int(native.step[0]) == 6
        assert native.finished[0] and not native.running[0]
        assert not native.decision[16]
        assert [t.data_ptr() for _, t in tensors(native)] == pointers
        for (key, actual), (_, expected) in zip(tensors(native), tensors(control), strict=True):
            assert actual.is_cuda
            torch.testing.assert_close(actual, expected, rtol=0., atol=0., msg=key)


def test_overflow_sets_device_status_and_blocks_advance():
    c = configuration('ot16')
    s = sampleSPMHD(c)
    system = initializeSPMHD(s, c, maxSupport=6*c.psep, neighborsPerParticle=2)
    graph = SPMHDGraph(system, c)
    graph.step()
    assert not system.running[0] and not system.step[0]
    assert system.decision[16] and system.decision[18]


def test_failed_primitive_solve_stops_startup(monkeypatch):
    from warpSPH.modules.spmhd.density import SPMHDDensity
    from warpSPH.modules.spmhd.neighbors import SUPPORT_EXCEEDED

    refresh = SPMHDDensity.refresh
    calls = 0

    def failFirst(self, state, rates):
        nonlocal calls
        adjacency = refresh(self, state, rates)
        if calls == 0:
            self.status.fill_(NOT_CONVERGED)
            self.neighbors.status.fill_(SUPPORT_EXCEEDED)
        calls += 1
        return adjacency

    monkeypatch.setattr(SPMHDDensity, 'refresh', failFirst)
    system = build(configuration('ot16'))
    assert calls == 2 and not system.running[0] and system.decision[16]
    assert system.decision[17] == NOT_CONVERGED
    assert system.decision[18] == SUPPORT_EXCEEDED


def test_changed_configuration_requires_reinitialization():
    config = configuration('ot16')
    system = build(config)
    changed = replace(config, courantFactor=.15)
    with pytest.raises(ValueError, match='configuration'):
        SPMHDGraph(system, changed)
    with pytest.raises(ValueError, match='configuration'):
        advance(system, changed)


def test_rhs_prepares_stage_without_advancing_or_consuming_the_clock():
    from warpSPH.schemes.experimental.spmhd import spmhdStep
    config = configuration('ot16')
    wp.init()
    with forkedStream({}, 'stage fixture'):
        system = build(config)
        advance(system, config)
        before = {k: v.clone() for k, v in tensors(system)}
        stage = system.initializeNewState(schemeConfig=config)
        rates, neighbors, prepared = spmhdStep(stage, system.dt, schemeConfig=config)
        assert rates is system.workspace.stageRates and rates is not system.rates
        assert neighbors is system.adjacency and prepared is stage.state
        assert torch.isfinite(rates.dvdt).all()
        for key, value in tensors(system):
            torch.testing.assert_close(value, before[key], rtol=0., atol=0., msg=key)
