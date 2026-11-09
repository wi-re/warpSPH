"""Algebraic balance of the isolated point-implicit coefficient and placement controls."""
from types import SimpleNamespace
import numpy as np
import pytest
from warpSPH.modules.artificialCompressible.referenceExecution.point_implicit import point_implicit_factors

TABLEAU=SimpleNamespace(a=np.array([[0.,0.,0.],[1.,0.,0.],[.25,.25,0.]]),b=np.array([1/6,1/6,2/3]))

@pytest.mark.parametrize('ratio',[.8,1.,1.2])
@pytest.mark.parametrize('warmup',[.5,1.])
def test_weightedStagesSolveDestinationBdfSource(ratio,warmup):
    dt=ratio*.003;previous=.003;alpha=(2*dt+previous)/((dt+previous)*dt);tau=warmup*dt/2
    f,g=point_implicit_factors(TABLEAU,tau,dt,alpha,'row-implicit')
    initial=1.7;older=.9;old=1.1;history=-(dt+previous)/(dt*previous)*old+dt/((dt+previous)*previous)*older
    spatial=np.array([1.2,-.7,2.1])
    # Reconstruct the implicit equations directly, independently of the factor.
    # The frozen source is alpha*initial+history; each destination is unknown.
    for weights,factor in [(TABLEAU.a[s],f[s]) for s in range(3)]+[(TABLEAU.b,g[0])]:
        residual=spatial-alpha*initial-history
        destination=initial+factor*tau*float(weights@residual)
        reconstructed=initial+tau*float(weights@(spatial-alpha*destination-history))
        assert destination==pytest.approx(reconstructed,abs=1e-14)
    assert g==[g[0]]*3


def test_fixedStepFullUpdateMatchesMidpointPaperFactorAndNoneIsUnscaled():
    dt=.004;tau=.001
    _,g=point_implicit_factors(TABLEAU,tau,dt,1.5/dt,'row-implicit')
    assert g[0]==pytest.approx(2*dt/(2*dt+3*tau))
    assert point_implicit_factors(TABLEAU,tau,dt,1.5/dt,'none')==([1.]*3,[1.]*3)
    # Different physical-step ratios must affect the factor even at the same tau/dt.
    _,variable=point_implicit_factors(TABLEAU,tau,dt,(2*dt+.003)/((dt+.003)*dt),'row-implicit')
    assert variable!=g


def test_invalidTimeAndUnknownPoliciesAreRejected():
    for dtau,dt,alpha in [(0.,1.,1.),(1.,0.,1.),(1.,1.,float('nan'))]:
        with pytest.raises(ValueError):point_implicit_factors(TABLEAU,dtau,dt,alpha,'row-implicit')
    with pytest.raises(ValueError):point_implicit_factors(TABLEAU,1.,1.,1.,'unknown')


@pytest.mark.parametrize('ratio',[.8,1.,1.2])
def test_coefficientOnlyUsesActualBdfButRetainsSourcePlacement(ratio):
    dt=ratio*.004;old_dt=.004;tau=dt/4
    alpha=(2*dt+old_dt)/((dt+old_dt)*dt)
    f,g=point_implicit_factors(TABLEAU,tau,dt,alpha,'source-bdf')
    # For a scalar source with one destination weight, reconstruct Eq45.
    # This checks the coefficient, without claiming that source b placement
    # is a complete general-RK implicit discretization.
    initial=1.3;force=-.7;history=.2
    for weight,factor in zip(TABLEAU.b,f):
        destination=initial+float(weight)*tau*factor*(force-alpha*initial-history)
        assert destination==pytest.approx(initial+float(weight)*tau*(force-alpha*destination-history),abs=1e-14)
    assert f==g
    # Coefficient-only mode keeps the source's unequal final slope factors.
    assert g[0]!=g[-1]


def test_literalTypoRepairAndBdfCoefficientAgreeOnlyForFixedBdf2():
    dt=.004;tau=.001
    literal=point_implicit_factors(TABLEAU,tau,dt,1.5/dt,'source-3over2')
    variable=point_implicit_factors(TABLEAU,tau,dt,1.5/dt,'source-bdf')
    assert literal[0]==pytest.approx(variable[0])
    bdf1=point_implicit_factors(TABLEAU,tau,dt,1/dt,'source-bdf')
    assert bdf1[0]!=literal[0]
    assert literal[0]==pytest.approx([16/17,16/17,4/5])


def test_placementOnlyRetainsSourceLeadingCoefficient():
    dt=.004;tau=.001
    placement=point_implicit_factors(TABLEAU,tau,dt,1.5/dt,'row-source')
    assert placement==point_implicit_factors(TABLEAU,tau,dt,1/dt,'row-implicit')
    assert placement!=point_implicit_factors(TABLEAU,tau,dt,1.5/dt,'row-implicit')
