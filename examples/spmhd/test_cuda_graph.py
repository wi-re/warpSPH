"""Whole-step graph checks against an independently enqueued Warp step."""
from dataclasses import fields, replace

import pytest
import torch
import warp as wp
from warpSPHCore import get_torch_precision

from decks import configuration
from warpSPH.initializers.spmhd import buildSPMHD as build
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
                                        ('mshk3-ar-s1', None), ('jadvect-ar-s2', None),
                                        ('mstable-ar-s3', None), ('munstable', None), ('eq01-perturbed-f6', None),
                                        ('wave16', None), ('ot32-psi', None), ('ot16', .3),
                                        ('fast16', None), ('slow16', None), ('fast22', None),
                                        ('alfven16', None), ('seed16', None), ('seed16', 0.), ('seed16', 1.),
                                        ('ohmic32-high', None), ('sheet32', None), ('sheet64-long-noar-f2', None),
                                        ('kh32', None), ('contact32', None), ('mrotor', None), ('blast32', None),
                                        ('jadvect', None), ('mshk1-2d', None)])
def test_capture_matches_eager_and_stops_in_queued_batch(case, sigma):
    c = replace(configuration(case, sigma), maxSteps=6)
    wp.init()
    with forkedStream({}, 'whole step'):
        native, control = build(c), build(c)
        assert isinstance(native.state, BaseParticleState) and isinstance(native, BaseSystem)
        assert isinstance(native.rates, BaseSystemUpdate)
        pointers = [t.data_ptr() for _, t in tensors(native)]
        graph = SPMHDGraph(native, c)
        subUlp = c.phantom and c.tolh < torch.finfo(native.t.dtype).eps
        for _ in range(0 if subUlp else 6):
            advance(control, c)
        old = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode('error')
            for _ in range(9):
                graph.step()
        finally:
            torch.cuda.set_sync_debug_mode(old)
        if subUlp:
            # The archived fast16/22 tolerances are sub-ULP in FP32. An
            # unsuccessful startup must leave every queued replay inert.
            assert native.decision[17] == NOT_CONVERGED and not native.running[0]
            assert not native.step[0] and not control.step[0] and not control.running[0]
            return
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


@pytest.mark.parametrize('case', ['fast16', 'slow22'])
def test_bounded_candidates_match_exact_rows_on_cuda(case):
    c = configuration(case)
    if c.tolh < torch.finfo(get_torch_precision()).eps:
        c = configuration('fast32')  # Archived fast deck with FP32-resolvable tolh.
    with forkedStream({}, 'volume neighbor comparison'):
        reference = build(c, boundedCandidates=False)
        actual = build(c, boundedCandidates=True)
        for _ in range(3):
            advance(actual, c)
            advance(reference, c)
        assert actual.running[0] and reference.running[0]
        for (key, value), (_, expected) in zip(tensors(actual), tensors(reference), strict=True):
            torch.testing.assert_close(value, expected, rtol=0., atol=0., msg=key)


def test_phantom_first_step_and_velocity_iteration_guard():
    c = configuration('slow16')
    with forkedStream({}, 'Phantom velocity corrector'):
        system = build(c)
        assert float(system.dt[0]) == pytest.approx(.01217687467531651, rel=2.e-5)
        # Supply a large predictor discrepancy that requires a second pass in
        # the release. The restricted wave path must stop on device.
        clock = system.workspace.clock
        clock.evaluate(system.t + system.dt, system.state.velocities + 1.)
        clock.observe()
        assert system.decision[16] and not system.running[0]
