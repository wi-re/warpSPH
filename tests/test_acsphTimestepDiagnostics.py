"""Tests protect source clamp semantics and keep diagnostics out of clock choice."""
import math
import pytest
from scripts.acsph_reference.timestep_diagnostics import compare_recorded_timestep, source_timestep_estimate

P=dict(h=.0015,nu=.0001608375,cfl=.4,min_dt=1e-5,max_dt=.01)


def test_signed_component_reduction_can_miss_fast_negative_particle():
    report=compare_recorded_timestep(.0002,.0002,4.,[1.,0.],**P)
    assert report['trueMaxEstimate']['raw']==pytest.approx(.00015)
    assert report['sourceLikeEstimate']['raw']==pytest.approx(.0006)
    assert report['sourceLikeEstimate']['rampLimited']==pytest.approx(.00024)


def test_components_from_different_particles_can_overestimate_speed():
    report=compare_recorded_timestep(.00015,.0002,4.,[3.,4.],**P)
    assert report['sourceLikeSpeedOnSameState']==5.
    assert report['sourceLikeEstimate']['raw']==pytest.approx(.00012)


def test_bdf_shrink_floor_can_exceed_raw_cfl_estimate():
    estimate=source_timestep_estimate(20.,.0002,**P)
    assert estimate['raw']==pytest.approx(.00003)
    assert estimate['rampLimited']==pytest.approx(.00016)


def test_source_absolute_clamp_precedes_ratio_clamp():
    # Source permits a transitional result below min_dt while ramping startup.
    estimate=source_timestep_estimate(1.,1e-6,**P)
    assert estimate['rampLimited']==pytest.approx(1.2e-6)


def test_first_historical_discrepancy_is_reported_without_failure_classification():
    dt=.00018070054350114014
    report=compare_recorded_timestep(dt,.00018071700517029832,3.320420265197754,
        [3.320420265197754,.0023856463376432657],**P)
    assert report['replayedDt']==dt
    assert report['relativeExcessOverTrueEstimate']==pytest.approx(2.9109557231e-6)
    assert 'outcome' not in report and 'stop' not in report


@pytest.mark.parametrize('speed',[math.nan,math.inf,-1.])
def test_bad_diagnostic_input_is_explicit(speed):
    with pytest.raises(ValueError):source_timestep_estimate(speed,.0002,**P)


def test_matched_dispatch_uses_fluid_speed_and_nominal_support_length():
    import torch
    from types import SimpleNamespace as NS
    from warpSPH.modules.timestep.artificialCompressible import computeTimestep
    state=NS(velocities=torch.tensor([[-4.,0.],[1.,0.],[100.,0.]]),kinds=torch.tensor([0,0,2]))
    config=NS(adaptiveDt=True,dx=.00075,n_h=4.,minDt=1e-5,maxDt=.01)
    params=NS(acParams=NS(referenceModel='dyngpusph-static-2d',cflT=.4,nu=.0001608375),dt_viscosityConstraint=True)
    system=NS(state=state,dtPrev=.0002)
    assert computeTimestep(system,config,params)==pytest.approx(.00016)
    # The next accepted/remapped field replaces the earlier velocity field.
    state.velocities=torch.tensor([[-8.,0.],[1.,0.],[100.,0.]])
    system.dtPrev=.0001
    assert computeTimestep(system,config,params)==pytest.approx(.00008)


def test_disabled_adaptivity_keeps_explicit_replay_dt():
    from types import SimpleNamespace as NS
    from warpSPH.modules.timestep.artificialCompressible import computeTimestep
    assert computeTimestep(None,NS(adaptiveDt=False),None,dt=.00018070054350114014)==.00018070054350114014
