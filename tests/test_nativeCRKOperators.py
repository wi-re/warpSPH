"""Independent equations, retained/direct work, CSR widths and native dispatch."""
from dataclasses import replace
import importlib
import math
import os
import pytest
import torch
from warpSPHCore import (ParticleState, DomainDescription, CRKState, AdjacencyList,
    OperationProperties, KernelFunctions, OperationDirection, SupportScheme,
    SPHContext, Corrections, get_torch_precision, get_torch_index_dtype, get_torch_offset_dtype)
from warpSPH.configurations.crkSPH import CRKViscosity
from warpSPH.modules.dissipation import DiffusionParameters
from warpSPH.modules.crk.accel import computeCrkSPHAccelWarp
from warpSPH.modules.crk.native.nt_accel import _launch

DEVICE = os.environ.get('WARPSPH_TEST_DEVICE', 'cpu')


def fixture(dim, dtype, equal=False, widths=None):
    widths = widths or (get_torch_index_dtype(), get_torch_offset_dtype())
    g = torch.Generator(device=DEVICE).manual_seed(18+dim)
    def rand(*shape):
        return torch.rand(*shape, device=DEVICE, dtype=dtype, generator=g)
    n, nr = 7, 7 if equal else 11
    def state(size):
        return ParticleState(rand(size, dim), .8+.5*rand(size), .4+rand(size),
            torch.zeros(size, dtype=torch.int32, device=DEVICE), .6+rand(size))
    q = state(n)
    r = q if equal else state(nr)
    domain = DomainDescription(torch.zeros(dim, device=DEVICE, dtype=dtype),
        torch.ones(dim, device=DEVICE, dtype=dtype), torch.ones(dim, device=DEVICE, dtype=torch.bool), dim)
    def correction(size):
        return CRKState(.8+rand(size), .1*rand(size, dim), .05*rand(size, dim), .03*rand(size, dim, dim))
    qc = correction(n)
    rc = qc if equal else correction(nr)
    qv = .1+rand(n)
    rv = qv if equal else .1+rand(nr)
    v = rand(n,dim)-.5
    j = rand(n,dim,dim)-.5
    P = .2+rand(n)
    cs = 1+rand(n)
    alpha = rand(n)
    e = dict(queryVelocities=v, referenceVelocities=v if equal else rand(nr,dim)-.5,
        queryVelocityTensor=j, referenceVelocityTensor=j if equal else rand(nr,dim,dim)-.5,
        queryEnergies=rand(n), referenceEnergies=rand(nr), individualCs=True,
        queryCs=cs, referenceCs=cs if equal else 1+rand(nr), viscositySwitch=True,
        queryAlphas=alpha, referenceAlphas=alpha if equal else rand(nr), explicitPressure=True,
        queryPressures=P, referencePressures=P if equal else .2+rand(nr),
        conductivityParams=DiffusionParameters(), crkViscosityParams=CRKViscosity(),
        calculateDudt=True, retainPairs=True)
    av, crk = e['conductivityParams'], e['crkViscosityParams']
    av.C_l=.8; av.C_q=1.2
    crk.eta_crit=.25; crk.eta_fold=.05
    crk.forceVanLeerOff=True
    ids = torch.arange(nr,device=DEVICE,dtype=widths[0]).repeat(n)
    adjacency = AdjacencyList(None,ids,torch.full((n,),nr,device=DEVICE,dtype=torch.int32),
        torch.arange(n,device=DEVICE,dtype=widths[1])*nr,n,nr,numEdges=n*nr)
    ctx = SPHContext(q, OperationProperties(kernel=KernelFunctions.Wendland2,
        supportMode=SupportScheme.KernelMeanSymmetric), domain, adjacency, r,
        Corrections(volumes=(qv,rv),crk=(qc,rc)))
    return ctx,e


def force(ctx,e,backend):
    c=ctx.corrections
    return computeCrkSPHAccelWarp(ctx.query,ctx.properties,ctx.domain,
        e['conductivityParams'],e['crkViscosityParams'],e['queryVelocityTensor'],e['referenceVelocityTensor'],
        **{k:e[k] for k in ('queryEnergies','referenceEnergies','queryVelocities','referenceVelocities',
            'queryCs','referenceCs','queryAlphas','referenceAlphas','queryPressures','referencePressures')},
        queryVolumes=c.volumes[0],referenceVolumes=c.volumes[1],adjacency=ctx.adjacency,
        referenceParticles=ctx.reference,crkState=c.crk,returnDudt=True,retainPairs=e['retainPairs'],backend=backend)


def oracle(ctx,e):
    q,r=ctx.query,ctx.reference
    dim=q.positions.shape[1]
    dx=q.positions[:,None,:]-r.positions[None,:,:]
    dx=dx-torch.floor(dx+.5)
    radius=dx.norm(dim=-1)
    qi,rj=ctx.corrections.crk
    def gradient(c,delta,h):
        z=radius/h
        C=[1.25,7/math.pi,21/(2*math.pi)][dim-1]
        v=(1-z).clamp_min(0)
        power=3 if dim==1 else 4
        w=C*v**power*(1+power*z)/h**dim
        radial=-C*power*(power+1)*v**(power-1)/h**(dim+2)
        radial=torch.where(z<=1,radial,0)
        p=1+(c.B[:,None,:]*delta).sum(-1)
        return c.A[:,None,None]*w[...,None]*c.B[:,None,:]+(c.A[:,None]*p*radial)[...,None]*delta+            (p*w)[...,None]*c.gradA[:,None,:]+(c.A[:,None]*w)[...,None]*torch.einsum('ndc,nmc->nmd',c.gradB,delta)
    gq=gradient(qi,dx,r.supports[None,:])
    # Reference corrections become the query axis of this separate calculation.
    # Same helper with transposed radius, evaluated explicitly.
    rev=-dx.transpose(0,1); rad=radius.T
    z=rad/q.supports[None,:]; v=(1-z).clamp_min(0); power=3 if dim==1 else 4
    C=[1.25,7/math.pi,21/(2*math.pi)][dim-1]
    w=C*v**power*(1+power*z)/q.supports[None,:]**dim
    rr=-C*power*(power+1)*v**(power-1)/q.supports[None,:]**(dim+2)
    rr=torch.where(z<=1,rr,0); poly=1+(rj.B[:,None,:]*rev).sum(-1)
    gr=rj.A[:,None,None]*w[...,None]*rj.B[:,None,:]+(rj.A[:,None]*poly*rr)[...,None]*rev+        (poly*w)[...,None]*rj.gradA[:,None,:]+(rj.A[:,None]*w)[...,None]*torch.einsum('ndc,nmc->nmd',rj.gradB,rev)
    grad=.5*(gq-gr.transpose(0,1))
    dv=e['queryVelocities'][:,None,:]-e['referenceVelocities'][None,:,:]
    ux=(dv*dx).sum(-1)
    av=e['conductivityParams']
    # Wendland2 smoothing-length scales, independently pinned.
    scale=float(e['crkViscosityParams'].viscosityKernelScale)
    if scale<=0:
        scales={1:1.620185,2:1.897367,3:1.936492}
        # Read the public constant in a tiny Warp-free way from core's native table
        # below; these values are independently pinned in this test.
        scale=scales[dim]
    def Q(h,rho,cs,alpha):
        h=h/scale
        mu=torch.minimum(torch.zeros_like(ux),h*ux/(radius**2+.01*h**2))
        beta=av.C_q if av.betaMode==1 else av.C_q*alpha
        if av.betaMode!=1 and av.scaleBeta:beta=beta*(alpha*av.C_l)
        return rho*(-alpha*av.C_l*cs*mu+beta*mu**2)
    Qi=Q(q.supports[:,None],q.densities[:,None],e['queryCs'][:,None],e['queryAlphas'][:,None])
    Qj=Q(r.supports[None,:],r.densities[None,:],e['referenceCs'][None,:],e['referenceAlphas'][None,:])
    weight=ctx.corrections.volumes[0][:,None]*ctx.corrections.volumes[1][None,:]
    Pi,Pj=e['queryPressures'][:,None],e['referencePressures'][None,:]
    ap=-(Pi+Pj)[...,None]*grad*weight[...,None]/q.masses[:,None,None]
    avv=-(Qi+Qj)[...,None]*grad*weight[...,None]/q.masses[:,None,None]
    dot=(dv*grad).sum(-1)
    heat=(Pj+.5*(Qi+Qj))*dot*weight/q.masses[:,None]
    return (ap+avv).sum(1),ap.flatten(0,1),avv.flatten(0,1),heat.sum(1)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_independent_force_and_raw_heating(dim,dtype):
    ctx,e=fixture(dim,dtype)
    actual=force(ctx,e,'native')
    for x,y in zip(actual,oracle(ctx,e)):
        torch.testing.assert_close(x,y,rtol=3e-5 if dtype==torch.float32 else 2e-12,
                                   atol=3e-5 if dtype==torch.float32 else 2e-12)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('limiter',range(7))
def test_warp_parity_options_and_retained_pairs(dim,limiter):
    ctx,e=fixture(dim,get_torch_precision())
    p=e['crkViscosityParams'];p.forceVanLeerOff=False;p.limiterType=limiter
    p.meanVolumeWeights=limiter%2==1;p.oneSidedWork=limiter%3==1
    p.viscosityKernelScale=2.1 if limiter%2 else 0
    e['conductivityParams'].betaMode=limiter%2
    e['conductivityParams'].scaleBeta=limiter%3==0
    for a,b in zip(force(ctx,e,'native'),force(ctx,e,'warp')):
        torch.testing.assert_close(a,b,rtol=3e-5 if a.dtype==torch.float32 else 2e-12,atol=3e-5 if a.dtype==torch.float32 else 2e-12)


@pytest.mark.parametrize('ids,offsets',[(torch.int32,torch.int32),(torch.int32,torch.int64),
                                      (torch.int64,torch.int32),(torch.int64,torch.int64)])
def test_widths_masks_empty_rows_and_unused_prefix(ids,offsets):
    ctx,e=fixture(2,torch.float64,widths=(ids,offsets))
    reference=force(ctx,e,'native')[0]
    adj=ctx.adjacency
    adj.paddedJ=torch.cat((adj.paddedJ.new_full((5,),-1),adj.paddedJ))
    adj.edgeOffsets+=5
    adj.numNeighbors[2]=0
    q=ctx.query;q.kinds[3]=1
    ctx=replace(ctx,properties=replace(ctx.properties,operationMode=OperationDirection.FluidToFluid))
    actual=force(ctx,e,'native')[0]
    reference[2:4]=0
    torch.testing.assert_close(actual,reference,rtol=0,atol=0)


def test_shared_work_storage_replay_and_conservation():
    ctx,e=fixture(2,torch.float64,equal=True)
    e['retainPairs']=False
    acceleration=force(ctx,e,'native')[0]
    momentum=(ctx.query.masses[:,None]*acceleration).sum(0)
    torch.testing.assert_close(momentum,torch.zeros_like(momentum),rtol=0,atol=3e-12)
    half=e['queryVelocities']+.001*acceleration
    work=torch.empty_like(ctx.adjacency.paddedJ,dtype=half.dtype)[:,None].expand(-1,2).clone()
    e.update(half=half,finalHalf=half,dt=half.new_tensor([.002]),gamma=5/3,weight=.7,add=False,
        reduce=False,work=work,rowStart=0,materialTable=half.new_empty(0),
        queryMaterials=ctx.query.kinds,referenceMaterials=ctx.query.kinds)
    _launch(ctx,e,work=True)
    stored=work.clone()
    e['add']=True
    _launch(ctx,e,work=True)
    torch.testing.assert_close(work,2*stored,rtol=0,atol=0)
    e['reduce']=True
    rate=_launch(ctx,e,work=True)
    manual=((half[ctx.adjacency.paddedJ.long()]-half.repeat_interleave(7,0))*stored).sum(-1).reshape(7,7).sum(-1)
    torch.testing.assert_close(rate,manual,rtol=2e-15,atol=2e-14)
    # Entropy partitions pair with f_ji=1-f_ij: thermal power cancels kinetic power.
    torch.testing.assert_close((rate*ctx.query.masses).sum(),
        -.7*(half*acceleration*ctx.query.masses[:,None]).sum(),rtol=3e-14,atol=3e-12)


def test_native_derivatives_reject_instead_of_falling_back():
    ctx,e=fixture(2,torch.float64)
    ctx.query.positions.requires_grad_()
    with pytest.raises(NotImplementedError,match='forward-only'):
        force(ctx,e,'native')
    with torch.no_grad():
        force(ctx,e,'native')
    ctx.query.positions=ctx.query.positions.detach()
    with torch.autograd.forward_ad.dual_level():
        ctx.query.positions=torch.autograd.forward_ad.make_dual(ctx.query.positions,torch.ones_like(ctx.query.positions))
        with pytest.raises(NotImplementedError,match='forward-mode'):
            force(ctx,e,'native')


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_fused_terms_against_shared_torch_equations(dim,dtype):
    from warpSPH.modules.crk.native.nt_terms import compute_terms
    from warpSPHCore.crk import computeCRKTermsWarp
    torch.manual_seed(43)
    n=19
    def rand(*shape):return torch.randn(*shape,device=DEVICE,dtype=dtype)
    a=rand(n,dim,dim)
    m2=a@a.mT+2*torch.eye(dim,device=DEVICE,dtype=dtype)
    counts=torch.full((n,),12,device=DEVICE,dtype=torch.int32)
    counts[0]=1;m2[1]=0
    fields=(4+rand(n).abs(),.3*rand(n,dim),m2,.2*rand(n,dim),.2*rand(n,dim,dim),.2*rand(n,dim,dim,dim),counts)
    actual=compute_terms(*fields)
    expected=computeCRKTermsWarp(*fields,torch.ones(n,device=DEVICE,dtype=dtype))
    for a,b in zip(actual,expected):
        torch.testing.assert_close(a,b,rtol=2e3*torch.finfo(dtype).eps,atol=2e3*torch.finfo(dtype).eps)
        assert torch.isfinite(a).all()
    assert actual[0][0]==1 and actual[0][1]==1
    for value in actual[1:]:assert torch.count_nonzero(value[:2])==0


@pytest.mark.parametrize('chunks',[1,2,4])
def test_native_accepted_steps_and_chunk_work_match_warp(monkeypatch,chunks):
    from warpSPH.runner import RunConfiguration
    from warpSPH.cases.compressible.drivenTurbulence import drivenTurbulenceCase as case
    from warpSPHCore.radiusSearch import buildChunkedVerletList, RowChunkPolicy
    from warpSPH.evaluation import canonical_view
    def configuration():
        return RunConfiguration('drivenTurbulence',simulation=dict(device=DEVICE,dim=2,nx=8,
            nSteps=2,maxDt=.0002,plot=False,video=False,store=False,storeMode='trajectory',progress=False,show=False,quiet=True),
            params=dict(accelerationRMS=.1),solver=dict(scheme='CRKSPH'))
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','warp')
    a=configuration().run(case)
    def build(ctx):
        system=case.buildSystem(ctx)
        n=len(system.state.positions)
        system.adjacency=buildChunkedVerletList(system.state,ctx.config.domain,
            policy=RowChunkPolicy(edgeBudget=100000,maxRows=math.ceil(n/chunks),
                bytesPerEdge=4+2*system.state.positions.element_size(),maxElementsPerEdge=1),
            verletScale=ctx.config.verletScale,supportMode=SupportScheme.SuperSymmetric)
        return system
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    b=configuration().run(replace(case,buildSystem=build))
    assert not a.diverged and not b.diverged
    aa=canonical_view(a.state,include_adjacency=False)[0].state
    bb=canonical_view(b.state,include_adjacency=False)[0].state
    for name in ('UIDs','positions','velocities','supports','densities','internalEnergies'):
        torch.testing.assert_close(getattr(aa,name),getattr(bb,name),rtol=3e-6,atol=3e-7)
    assert abs(b.trajectory[-1]['relativeEnergyBudgetResidual'])<2e-6


@pytest.mark.parametrize('scheme',range(6))
def test_expanded_partition_matches_warp(monkeypatch,scheme):
    from warpSPH.modules.compSPH.balance import computeCompSPHBalanceTermWarp
    from warpSPH.enumTypes import EnergyScheme
    ctx,e=fixture(2,get_torch_precision())
    _,ap,av,_=force(ctx,e,'warp')
    def evaluate():
        return computeCompSPHBalanceTermWarp(ctx.query,ctx.properties,ctx.domain,EnergyScheme(scheme),.002,5/3,ap,av,
            queryEnergies=e['queryEnergies'],referenceEnergies=e['referenceEnergies'],
            queryVelocities=e['queryVelocities'],referenceVelocities=e['referenceVelocities'],
            queryPressures=e['queryPressures'],referencePressures=e['referencePressures'],
            adjacency=ctx.adjacency,referenceParticles=ctx.reference)
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','warp');expected=evaluate()
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native');actual=evaluate()
    torch.testing.assert_close(actual,expected,rtol=3e-5,atol=3e-5)


@pytest.mark.parametrize('separation',[0.,.5])
def test_coincident_and_half_periodic_pair_geometry(separation):
    ctx,e=fixture(2,get_torch_precision())
    ctx.query.positions[0]=0
    ctx.reference.positions[0]=separation
    for a,b in zip(force(ctx,e,'native'),force(ctx,e,'warp')):
        torch.testing.assert_close(a,b,rtol=3e-5 if a.dtype==torch.float32 else 2e-12,atol=3e-5 if a.dtype==torch.float32 else 2e-12)


@pytest.mark.parametrize('dim', [1, 2, 3])
def test_periodic_close_pair_preserves_force_and_compatible_work(dim):
    """A sub-half-box-ulp pair retains both opposite displacements.

    Differentiate Wendland C2 independently, retaining the normalization floor
    in force, raw heating and recomputed compatible work. Legacy wrapping erased
    the forward displacement and halved this pair's pressure force.
    """
    dtype = get_torch_precision()
    ctx, e = fixture(dim, dtype, equal=True)
    delta = 2.**(-25 if dtype == torch.float32 else -54)
    h = 2*delta
    q = ctx.query
    q.positions.fill_(.125)
    q.positions[:2, 0] = q.positions.new_tensor([.25+delta, .25])
    q.supports.fill_(h)
    q.masses.fill_(1)
    q.densities.fill_(1)
    ctx.corrections.volumes[0].fill_(h**(dim/2))
    c = ctx.corrections.crk[0]
    c.A.fill_(1)
    for value in (c.B, c.gradA, c.gradB):
        value.zero_()
    e['queryPressures'].fill_(1)
    e['queryVelocities'].zero_()
    e['queryVelocities'][0, 0] = .01
    e['queryVelocityTensor'].zero_()
    e['conductivityParams'].C_l = e['conductivityParams'].C_q = 0
    n = len(q.positions)
    ids = torch.tensor([1, 0], device=DEVICE, dtype=get_torch_index_dtype())
    counts = torch.zeros(n, device=DEVICE, dtype=torch.int32)
    counts[:2] = 1
    offsets = torch.full((n,), 2, device=DEVICE, dtype=get_torch_offset_dtype())
    offsets[:2] = offsets.new_tensor([0, 1])
    ctx = replace(ctx, adjacency=AdjacencyList(None, ids, counts, offsets, n, n, numEdges=2))

    # Both directional gradients contribute: q=1/2 and the normalization
    # x/max(|x|, eps) is +/-delta/eps.
    C = (1.25, 7/math.pi, 21/(2*math.pi))[dim-1]
    power = 3 if dim == 1 else 4
    epsilon = 1e-7 if dtype == torch.float32 else 1e-15
    volume = float(ctx.corrections.volumes[0][0])
    magnitude = 2*C*power*(power+1)*.5**power/h**(dim+1)*delta/epsilon*volume**2
    expected = torch.zeros_like(e['queryVelocities'])
    expected[:2, 0] = expected.new_tensor([magnitude, -magnitude])
    heating = torch.zeros_like(q.masses)
    heating[:2] = -.5*float(e['queryVelocities'][0, 0])*magnitude
    tolerance = 3e-5 if dtype == torch.float32 else 2e-12
    for backend in ('warp', 'native'):
        acceleration, pressure, viscosity, rate = force(ctx, e, backend)
        torch.testing.assert_close(acceleration, expected, rtol=tolerance, atol=tolerance)
        torch.testing.assert_close(pressure, expected[:2], rtol=tolerance, atol=tolerance)
        torch.testing.assert_close(viscosity, torch.zeros_like(viscosity), rtol=0, atol=0)
        torch.testing.assert_close(rate, heating, rtol=tolerance, atol=tolerance)

    work = expected.new_empty((2, dim))
    e.update(half=e['queryVelocities'], finalHalf=e['queryVelocities'],
             dt=q.masses.new_tensor([.002]), gamma=5/3, weight=1., add=False,
             reduce=False, work=work, rowStart=0, materialTable=q.masses.new_empty(0),
             queryMaterials=q.kinds, referenceMaterials=q.kinds)
    _launch(ctx, e, work=True)
    torch.testing.assert_close(work, .5*expected[:2], rtol=tolerance, atol=tolerance)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA device unavailable')
def test_native_force_nondefault_stream_and_graph_replay():
    if DEVICE!='cuda':pytest.skip('Select WARPSPH_TEST_DEVICE=cuda')
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        ctx,e=fixture(3,torch.float64)
        e['crkViscosityParams'].forceVanLeerOff=False
        e['crkViscosityParams'].monotonePairVelocity=True
        expected=force(ctx,e,'native')
    torch.cuda.current_stream().wait_stream(stream)
    for value in expected:assert torch.isfinite(value).all()
    # Warm compilation and allocation paths before capture.
    with torch.cuda.stream(stream):
        for _ in range(3):force(ctx,e,'native')
    stream.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=force(ctx,e,'native')
    e['queryVelocities'].add_(.01)
    graph.replay()
    fresh=force(ctx,e,'native')
    for a,b in zip(captured,fresh):torch.testing.assert_close(a,b,rtol=0,atol=0)


@pytest.mark.parametrize('expanding',[True,False])
def test_bounded_crk_viscosity_keeps_sampled_pair_work_dissipative(expanding):
    ctx,e=fixture(2,get_torch_precision(),equal=True);q=ctx.query
    q.positions.zero_();q.positions[:2,0]=q.positions.new_tensor([.125,.375])
    q.supports.fill_(1);q.masses.fill_(1);q.densities.fill_(1);q.kinds.zero_()
    ctx.corrections.volumes[0].fill_(1)
    correction=ctx.corrections.crk[0];correction.A.fill_(1)
    for value in (correction.B,correction.gradA,correction.gradB):value.zero_()
    e['queryPressures'].zero_();e['queryCs'].fill_(2);e['queryAlphas'].fill_(1)
    e['queryVelocities'].zero_();e['queryVelocityTensor'].zero_()
    e['queryVelocities'][:2,0]=q.positions.new_tensor([-1.,1.]if expanding else[1.,-1.])
    e['queryVelocityTensor'][:2,0,0]=16. if expanding else -4.
    av=e['conductivityParams'];av.C_l=1.;av.C_q=0.
    p=e['crkViscosityParams'];p.forceVanLeerOff=False;p.forceVanLeerOn=False
    p.enableVanLeerLimiter=True;p.enableCRKLimiter=False
    n=len(q.supports);counts=torch.zeros(n,device=DEVICE,dtype=torch.int32);counts[:2]=1
    offsets=torch.full((n,),2,device=DEVICE,dtype=get_torch_offset_dtype());offsets[:2]=offsets.new_tensor([0,1])
    ctx=replace(ctx,adjacency=AdjacencyList(None,torch.tensor([1,0],device=DEVICE,dtype=get_torch_index_dtype()),
        counts,offsets,n,n,numEdges=2))
    tolerance=3e-5 if q.positions.dtype==torch.float32 else 3e-12
    for backend in ('warp','native'):
        p.monotonePairVelocity=False;old=force(ctx,e,backend)
        p.monotonePairVelocity=True;bounded=force(ctx,e,backend)
        acceleration,_,_,heating=bounded
        if expanding:
            assert old[0].abs().sum()>0 and old[3][:2].max()<0,'control must expose anti-dissipative reconstruction'
            torch.testing.assert_close(acceleration,torch.zeros_like(acceleration),rtol=0,atol=0)
            torch.testing.assert_close(heating,torch.zeros_like(heating),rtol=0,atol=0)
        else:
            assert heating.sum()>0,'the compressing control must retain active viscous heating'
            for a,b in zip(old,bounded):torch.testing.assert_close(a,b,rtol=0,atol=0)
        torch.testing.assert_close((q.masses[:,None]*acceleration).sum(0),acceleration.new_zeros(2),rtol=0,atol=tolerance)
        power=(q.masses[:,None]*e['queryVelocities']*acceleration).sum()+(q.masses*heating).sum()
        torch.testing.assert_close(power,power.new_zeros(()),rtol=0,atol=tolerance)
