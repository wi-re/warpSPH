"""Shared CompSPH pair laws, predictor heating and conservative compatible work."""
from dataclasses import replace
import os,math
import pytest
import torch
import warpSPHCore as sph
from test_nativeCRKOperators import fixture
from warpSPH.modules.compSPH.accel import computeCompSPHAccelWarp
from warpSPH.modules.compSPH.dudt import computeCompSPHdudtWarp
from warpSPH.modules.compSPH.native.nt_comp import _launch

DTYPE=sph.get_torch_precision()
DEVICE=os.environ.get("WARPSPH_TEST_DEVICE","cpu")


def call(ctx,e,heating=False):
    c=ctx.corrections
    args=dict(queryParticles=ctx.query,operationProperties=ctx.properties,domain=ctx.domain,
        conductivityParams=e['conductivityParams'],
        **{k:e[k] for k in ('queryEnergies','referenceEnergies','queryVelocities','referenceVelocities',
            'queryCs','referenceCs','queryAlphas','referenceAlphas','queryPressures','referencePressures')},
        queryVolumes=c.volumes[0],referenceVolumes=c.volumes[1],adjacency=ctx.adjacency,
        referenceParticles=ctx.reference,crkState=c.crk,gradHState=c.gradH,renormalizationState=c.renorm)
    if heating:return computeCompSPHdudtWarp(**args)
    return computeCompSPHAccelWarp(**args,returnDudt=True,retainPairs=e['retainPairs'])


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('term',range(15))
def test_all_pi_models_force_pair_and_predictor_parity(monkeypatch,dim,term):
    ctx,e=fixture(dim,DTYPE)
    p=e['conductivityParams'];p.viscosityTerm=term;p.C_l=.8;p.C_q=1.2;p.correctXi=term%2==0;p.monaghanSwitch=term%3==0
    p.betaMode=term%2;p.scaleBeta=term%3==1;p.riemannSolver=term%6
    n=len(ctx.query.supports);nr=len(ctx.reference.supports)
    ctx.corrections.gradH=sph.GradHState(torch.linspace(.8,1.2,n,device=ctx.query.positions.device,dtype=DTYPE),
        torch.linspace(.9,1.3,nr,device=ctx.query.positions.device,dtype=DTYPE))
    if term%3:
        ctx.corrections.renorm=sph.RenormalizationState(torch.eye(dim,device=ctx.query.positions.device,dtype=DTYPE).repeat(n,1,1)*1.1)
    else:ctx.corrections.crk=None;ctx.corrections.volumes=(None,None)
    out=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        out.append((*call(ctx,e),call(ctx,e,True)))
    tolerance=3e-5 if DTYPE==torch.float32 else 3e-11
    for actual,expected in zip(out[1],out[0]):torch.testing.assert_close(actual,expected,rtol=tolerance,atol=tolerance)
    # Force predictor always retains gather heating, independently of mean-gradient force.
    gather=replace(ctx,properties=replace(ctx.properties,supportMode=sph.SupportScheme.Gather))
    torch.testing.assert_close(call(gather,e)[3],call(gather,e,True),rtol=tolerance,atol=tolerance)


@pytest.mark.parametrize('solver',range(6))
def test_riemann_viscosity_solver_selection(monkeypatch,solver):
    ctx,e=fixture(2,DTYPE);e['conductivityParams'].viscosityTerm=13;e['conductivityParams'].riemannSolver=solver
    outputs=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend);outputs.append(call(ctx,e))
    for a,b in zip(*outputs):torch.testing.assert_close(a,b,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)


@pytest.mark.parametrize('widths',[(torch.int32,torch.int32),(torch.int64,torch.int32),(torch.int32,torch.int64),(torch.int64,torch.int64)])
def test_csr_widths_and_masking(monkeypatch,widths):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    ctx,e=fixture(2,torch.float64,widths=widths);e['retainPairs']=False
    baseline=call(ctx,e)[0]
    ctx.adjacency.paddedJ=torch.cat((ctx.adjacency.paddedJ.new_full((5,),-1),ctx.adjacency.paddedJ))
    ctx.adjacency.edgeOffsets+=5;ctx.adjacency.numNeighbors[2]=0;ctx.query.kinds[3]=1
    ctx=replace(ctx,properties=replace(ctx.properties,operationMode=sph.OperationDirection.FluidToFluid))
    actual=call(ctx,e)[0];baseline[2:4]=0
    torch.testing.assert_close(actual,baseline,rtol=0,atol=0)


def test_regularized_momentum_balance_has_independent_pair_oracle(monkeypatch):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    ctx,e=fixture(2,torch.float64,equal=True);e['retainPairs']=False
    ctx.corrections.crk=None;ctx.corrections.volumes=(None,None)
    acceleration=call(ctx,e)[0];q=ctx.query;mass=q.masses
    # Preserve the existing query-support regularizer, including its tiny
    # antisymmetry defect for unequal supports. The retained zero-residual
    # probe misses 3e-12 on both Warp/native; this oracle includes that law.
    dx=q.positions[:,None]-q.positions[None]
    dx=torch.remainder(dx+.5,1)-.5;r=dx.norm(dim=-1)
    h=q.supports;rho=q.densities;v=e['queryVelocities'];p=e['conductivityParams']
    def gradient(h):return (-20*(7/math.pi)*(1-r/h).clamp_min(0)**3/h**4)[...,None]*dx
    g=.5*(gradient(h[:,None])+gradient(h[None,:]))
    ux=((v[:,None]-v[None,:])*dx).sum(-1)
    hb=.5*(h[:,None]+h[None,:]);rb=.5*(rho[:,None]+rho[None,:])
    cb=.5*(e['queryCs'][:,None]+e['queryCs'][None,:]);alpha=.5*(e['queryAlphas'][:,None]+e['queryAlphas'][None,:])
    scale=hb/(r+1e-14*hb);mu=ux/(r+1e-14*hb)*scale
    pi=rho[None,:]/rb*(alpha*p.C_l*cb-alpha*p.C_q*mu)*scale
    pressure=e['queryPressures']/rho.square()
    ap=-(pressure[:,None]+pressure[None,:])[...,None]*g*mass[None,:,None]
    av=-.5*(pi*(rb/rho[:,None])+pi*(rb/rho[None,:]))[...,None]*g*(mass/rho)[None,:,None]*(-ux/(r+1e-14*h[:,None]))[...,None]
    expected=(ap+av).sum(1)
    torch.testing.assert_close(acceleration,expected,rtol=3e-14,atol=3e-12)
    torch.testing.assert_close((mass[:,None]*acceleration).sum(0),(mass[:,None]*expected).sum(0),rtol=0,atol=3e-12)


def test_shared_work_retained_replay_energy_and_native_derivatives(monkeypatch):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    ctx,e=fixture(2,torch.float64,equal=True);e['retainPairs']=False
    ctx.corrections.crk=None;ctx.corrections.volumes=(None,None)
    acceleration=call(ctx,e)[0];mass=ctx.query.masses
    half=e['queryVelocities']+.001*acceleration
    work=half.new_empty((ctx.adjacency.paddedJ.numel(),2))
    e.update(half=half,finalHalf=half,dt=half.new_tensor([.002]),gamma=5/3,weight=.7,add=False,reduce=False,work=work,rowStart=0)
    _launch(ctx,e,1);stored=work.clone();e['add']=True;_launch(ctx,e,1)
    torch.testing.assert_close(work,2*stored,rtol=0,atol=0)
    e['reduce']=True;rate=_launch(ctx,e,1)
    manual=((half[ctx.adjacency.paddedJ.long()]-half.repeat_interleave(7,0))*stored).sum(-1).reshape(7,7).sum(-1)
    torch.testing.assert_close(rate,manual,rtol=2e-15,atol=2e-14)
    torch.testing.assert_close((rate*mass).sum(),-.7*(half*acceleration*mass[:,None]).sum(),rtol=3e-14,atol=3e-12)
    ctx.query.positions.requires_grad_()
    gradient,=torch.autograd.grad(call(ctx,e)[0].sum(),ctx.query.positions)
    assert gradient.isfinite().all() and gradient.count_nonzero()
    with pytest.raises(NotImplementedError,match='forward-only'):_launch(ctx,e,1)


@pytest.mark.parametrize('chunks',[1,2,4])
def test_owned_rows_keep_global_reference_and_work_addressing(monkeypatch,chunks):
    from warpSPHCore.radiusSearch import RowChunkPolicy,buildChunkedVerletList
    from warpSPHCore.radiusSearch.native import radiusSearch
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    ctx,e=fixture(2,DTYPE,equal=True);e['retainPairs']=False
    ctx.corrections.crk=None;ctx.corrections.volumes=(None,None)
    ctx=replace(ctx,adjacency=radiusSearch(ctx.query,ctx.domain,mode=sph.SupportScheme.SuperSymmetric,backend='native'))
    flat=call(ctx,e)
    chunked=buildChunkedVerletList(ctx.query,ctx.domain,policy=RowChunkPolicy(edgeBudget=65536,maxRows=(7+chunks-1)//chunks),
        verletScale=1.,supportMode=sph.SupportScheme.SuperSymmetric,storeI=False)
    actual=call(replace(ctx,adjacency=chunked),e)
    tolerance=3e-5 if DTYPE==torch.float32 else 3e-11
    for k in (0,3):torch.testing.assert_close(actual[k],flat[k],rtol=tolerance,atol=tolerance)


@pytest.mark.parametrize('chunks',[1,2,4])
def test_native_accepted_steps_keep_stage_energy_and_order(monkeypatch,chunks):
    import math
    from warpSPH.runner import RunConfiguration
    from warpSPH.cases.compressible.drivenTurbulence import drivenTurbulenceCase as case
    from warpSPHCore.radiusSearch import buildChunkedVerletList,RowChunkPolicy
    from warpSPH.evaluation import canonical_view
    device=os.environ.get('WARPSPH_TEST_DEVICE','cpu')
    def configuration():
        return RunConfiguration('drivenTurbulence',simulation=dict(device=device,dim=2,nx=8,
            nSteps=2,maxDt=.0002,plot=False,video=False,store=False,storeMode='trajectory',progress=False,show=False,quiet=True),
            params=dict(accelerationRMS=.1),solver=dict(scheme='CompSPH'))
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','warp');a=configuration().run(case)
    def build(ctx):
        system=case.buildSystem(ctx);n=len(system.state.positions)
        system.adjacency=buildChunkedVerletList(system.state,ctx.config.domain,
            policy=RowChunkPolicy(edgeBudget=100000,maxRows=math.ceil(n/chunks),
                bytesPerEdge=4+2*system.state.positions.element_size(),maxElementsPerEdge=1),
            verletScale=ctx.config.verletScale,supportMode=sph.SupportScheme.SuperSymmetric)
        return system
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native');b=configuration().run(replace(case,buildSystem=build))
    assert not a.diverged and not b.diverged
    aa=canonical_view(a.state,include_adjacency=False)[0].state;bb=canonical_view(b.state,include_adjacency=False)[0].state
    for name in ('UIDs','positions','velocities','supports','densities','internalEnergies'):
        torch.testing.assert_close(getattr(aa,name),getattr(bb,name),rtol=3e-6,atol=3e-7)
    assert abs(b.trajectory[-1]['relativeEnergyBudgetResidual'])<2e-6


@pytest.mark.skipif(DEVICE!='cuda',reason='Select WARPSPH_TEST_DEVICE=cuda')
def test_caller_stream_and_graph_replay(monkeypatch):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        ctx,e=fixture(3,torch.float64);e['retainPairs']=False
        expected=call(ctx,e)
    torch.cuda.current_stream().wait_stream(stream)
    for k in (0,3):assert torch.isfinite(expected[k]).all()
    with torch.cuda.stream(stream):
        for _ in range(3):call(ctx,e)
    stream.synchronize();graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=call(ctx,e)
    e['queryVelocities'].add_(.01);graph.replay();fresh=call(ctx,e)
    for k in (0,3):torch.testing.assert_close(captured[k],fresh[k],rtol=0,atol=0)
