"""Native shifting preserves reference pair laws, regularization and row identity."""
from dataclasses import replace
import os
import pytest
import torch
import warpSPHCore as sph
from warpSPHCore import CRKState
from warpSPH.modules.shifting.wp_deltaShiftRaw import computeDeltaShiftRawWarp
from warpSPH.modules.shifting.wp_michelUChar import computeUCharWarp
from warpSPH.sample.wp_deltaShift import computeDeltaShiftWarp
from warpSPH.modules.shifting.wp_implicitShifting import computeShiftingPairTerms

DEVICE=os.environ.get('WARPSPH_TEST_DEVICE','cpu')
DTYPE=sph.get_torch_precision()


def fixture(dim,n=9):
    gen=torch.Generator().manual_seed(614+dim)
    rnd=lambda shape:torch.rand(shape,generator=gen,dtype=DTYPE).to(DEVICE)
    x=rnd((n,dim));h=.55+.1*rnd((n,))
    state=sph.ParticleState(x,h,torch.full_like(h,.001),torch.zeros(n,device=DEVICE,dtype=torch.int32),1+.1*rnd((n,)))
    state.velocities=.1*(rnd((n,dim))-.5)
    domain=sph.DomainDescription(x.new_zeros(dim),x.new_ones(dim),torch.ones(dim,device=DEVICE,dtype=torch.bool),dim)
    counts=torch.full((n,),n,device=DEVICE,dtype=torch.int32)
    offsets=torch.arange(n,device=DEVICE,dtype=sph.get_torch_offset_dtype())*n
    j=torch.arange(n,device=DEVICE,dtype=sph.get_torch_index_dtype()).repeat(n)
    i=torch.arange(n,device=DEVICE,dtype=sph.get_torch_index_dtype()).repeat_interleave(n)
    adj=sph.AdjacencyList(i,j,counts,offsets,n,n,numEdges=n*n)
    return state,domain,adj,rnd


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('kernel',[sph.KernelFunctions.Wendland2,sph.KernelFunctions.Wendland4,sph.KernelFunctions.B7])
def test_raw_and_sampling_shift_corrections(monkeypatch,dim,kernel):
    state,domain,adj,rnd=fixture(dim);n=len(state.supports)
    state.kinds[3]=1;adj.numNeighbors[2]=0
    props=sph.OperationProperties(kernel=kernel,supportMode=sph.SupportScheme.KernelMeanSymmetric,
        operationMode=sph.OperationDirection.FluidToFluid)
    correction=CRKState(1+.01*rnd((n,)),.01*rnd((n,dim)),.01*rnd((n,dim)),.01*rnd((n,dim,dim)))
    L=torch.eye(dim,device=DEVICE,dtype=DTYPE).expand(n,-1,-1).contiguous()+.01*rnd((n,dim,dim))
    volumes=.01+rnd((n,))
    common=dict(queryParticles=state,operationProperties=props,domain=domain,adjacency=adj,
        crkState=correction,renormalizationState=L,queryVolumes=volumes,referenceVolumes=volumes)
    results=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        results.append((computeDeltaShiftRawWarp(**common,R=.2,n=4,W0=1.3),
            *(computeDeltaShiftWarp(**common,R=.2,n=4,CFL=.1,computeMach=False,c_max=.1,rho0=1.,dx=.01,volumeWeighted=weighted) for weighted in (False,True))))
    tol=3e-5 if DTYPE==torch.float32 else 3e-11
    for actual,expected in zip(results[1],results[0]):
        torch.testing.assert_close(actual,expected,rtol=tol,atol=tol)
        assert torch.isfinite(actual).all() and torch.count_nonzero(actual[2:4])==0


@pytest.mark.parametrize('dim',[1,2,3])
def test_characteristic_velocity_has_independent_maximum_oracle(monkeypatch,dim):
    state,domain,adj,_=fixture(dim)
    props=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2,supportMode=sph.SupportScheme.Gather,
        operationMode=sph.OperationDirection.TrueAllToToAll)
    dx=state.positions[:,None]-state.positions[None];dx=torch.remainder(dx+.5,1)-.5
    radius=dx.norm(dim=2)
    dv=state.velocities[None]-state.velocities[:,None]
    values=((dv*dx).sum(2)/(radius+1e-14*state.supports[:,None])).abs()
    valid=(radius<state.supports[:,None])&~torch.eye(len(radius),device=DEVICE,dtype=torch.bool)
    expected=torch.where(valid,values,torch.zeros_like(values)).max(1).values
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        actual=computeUCharWarp(state,props,domain,adjacency=adj,queryVelocities=state.velocities)
        torch.testing.assert_close(actual,expected,rtol=3e-6 if DTYPE==torch.float32 else 2e-12,atol=3e-7 if DTYPE==torch.float32 else 2e-13)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('kernel',[sph.KernelFunctions.Wendland2,sph.KernelFunctions.B7])
def test_implicit_pairs_keep_origin_and_regularized_hessian(monkeypatch,dim,kernel):
    state,domain,adj,_=fixture(dim)
    state.positions[0]=0;state.positions[1]=0
    state.positions[2]=0;state.positions[2,0]=1e-9 if DTYPE==torch.float32 else 1e-17
    results=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        results.append(computeShiftingPairTerms(state,domain,kernel,adj))
    tol=3e-4 if DTYPE==torch.float32 else 3e-11
    for actual,expected in zip(results[1],results[0]):
        torch.testing.assert_close(actual,expected,rtol=tol,atol=tol)
        assert torch.isfinite(actual).all()


@pytest.mark.parametrize('chunks',[1,2,4])
def test_owned_shift_and_maximum_keep_global_row_identity(monkeypatch,chunks):
    from warpSPHCore.radiusSearch import RowChunkPolicy,buildChunkedVerletList
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    state,domain,_,_=fixture(2,n=16)
    from warpSPHCore.radiusSearch.native import radiusSearch
    flat=radiusSearch(state,domain,mode=sph.SupportScheme.SuperSymmetric,backend='native')
    chunked=buildChunkedVerletList(state,domain,policy=RowChunkPolicy(edgeBudget=65536,maxRows=16//chunks),
        verletScale=1.,supportMode=sph.SupportScheme.SuperSymmetric,storeI=False)
    props=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland4,supportMode=sph.SupportScheme.Gather)
    def evaluate(adj):
        return computeDeltaShiftRawWarp(state,props,domain,.2,4,1.,adjacency=adj),computeUCharWarp(state,props,domain,adjacency=adj,queryVelocities=state.velocities)
    expected=evaluate(flat);actual=evaluate(chunked)
    for a,b in zip(actual,expected):torch.testing.assert_close(a,b,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)


def test_sampling_scaling_stays_in_controller_and_products_are_native(monkeypatch):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    state,domain,adj,_=fixture(2);props=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2)
    common=dict(queryParticles=state,operationProperties=props,domain=domain,adjacency=adj,rho0=1.,dx=.02)
    a=computeDeltaShiftWarp(**common,CFL=.1,computeMach=False,c_max=.2)
    b=computeDeltaShiftWarp(**common,CFL=.9,computeMach=True,c_max=100.)
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    state.positions.requires_grad_()
    y=computeDeltaShiftWarp(**common,CFL=.1,computeMach=False,c_max=.2)
    g,=torch.autograd.grad(y.sum(),state.positions);assert g.isfinite().all()
    direction=state.positions.detach().cos()*.001
    with torch.autograd.forward_ad.dual_level():
        dual=replace(state,positions=torch.autograd.forward_ad.make_dual(state.positions,direction))
        j=torch.autograd.forward_ad.unpack_dual(computeDeltaShiftWarp(**{**common,'queryParticles':dual},CFL=.1,computeMach=False,c_max=.2)).tangent
    from _liu_contract import close
    assert j is not None and j.isfinite().all();close(j.sum(),(g*direction).sum())
