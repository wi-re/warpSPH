"""Godunov/Gaussian/Inutsuka equations, pair reconstruction and global row roles."""
from dataclasses import replace
import math
import pytest,torch
import warpSPHCore as sph
from test_nativeCRKOperators import fixture
from warpSPH.modules.godunov import computeGodunovWarp,computeGaussianDensityWarp,computeInutsukaWarp
from warpSPH.configurations.moduleConfigurations.diffusionParameters import DiffusionParameters
DTYPE=sph.get_torch_precision()

def prepare(dim,dtype=DTYPE,widths=None):
    ctx,e=fixture(dim,dtype,equal=True,widths=widths)
    return replace(ctx,corrections=sph.Corrections()),e

def calls(ctx,e,solver=0,limiter=1,order=2):
    q=ctx.query;dim=ctx.domain.dim
    p=DiffusionParameters();p.riemannSolver=solver;p.stateLimiter=limiter;p.riemannReconstruction=True;p.cubicVolume=True
    p.reconstructionEtaCrit=.2;p.reconstructionEtaFold=.1;p.shockSwitchC=.5;p.timeCentredEnergy=True
    h=q.supports/3.;G=torch.stack((q.positions*.07,q.positions*.13),1).contiguous()
    common=dict(queryParticles=q,operationProperties=ctx.properties,domain=ctx.domain,adjacency=ctx.adjacency)
    grad,rho=computeGaussianDensityWarp(**common,gaussianH=h)
    kwargs=dict(params=p,gamma=1.4,order=order,queryVelocities=e['queryVelocities'],queryPressures=e['queryPressures'],
        queryVelocityTensor=e['queryVelocityTensor'],queryStateGradients=G,queryAccelerations=e['queryVelocities']*.2,halfDt=.01)
    gs=computeGodunovWarp(**common,**kwargs)
    p.stateLimiter=max(1,limiter)
    # Inutsuka consumes the Gaussian density paired with this same gradient.
    ins=computeInutsukaWarp(**(common|{'queryParticles':replace(q,densities=rho)}),**kwargs,gradRho=grad,gaussianH=h,cubic=True)
    return grad,rho,*gs,*ins

@pytest.mark.parametrize('solver',range(6))
@pytest.mark.parametrize('limiter',range(4))
def test_solvers_and_reconstruction_warp_parity(monkeypatch,solver,limiter):
    ctx,e=prepare(2);ctx.query.kinds[5:]=1
    out=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend);out.append(calls(ctx,e,solver,limiter))
    for a,b in zip(*out):torch.testing.assert_close(a,b,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)

@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('order',[1,2])
def test_dimensions_and_order(monkeypatch,dim,order):
    ctx,e=prepare(dim);out=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend);out.append(calls(ctx,e,2,2,order))
    for a,b in zip(*out):torch.testing.assert_close(a,b,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)

@pytest.mark.parametrize('dim',[1,2,3])
def test_independent_truncated_gaussian_equation(monkeypatch,dim):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native');ctx,e=prepare(dim);q=ctx.query;h=q.supports/3
    dx=q.positions[:,None]-q.positions[None];dx=torch.remainder(dx+.5,1)-.5;r2=dx.square().sum(-1)
    width=math.sqrt(2)*h;hi=width[:,None];hj=width[None]
    def gaussian(h):return torch.where(r2<9*h*h,(math.pi*h*h)**(-dim/2)*torch.exp(-r2/(h*h)),0)
    wi,wj=gaussian(hi),gaussian(hj)
    rho=(.5*q.masses[None]*(wi+wj)).sum(1)
    grad=(-.5*q.masses[None,:,None]*(2*wi/(hi*hi)+2*wj/(hj*hj))[...,None]*dx).sum(1)
    a,b=calls(ctx,e)[:2]
    torch.testing.assert_close(a,grad,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)
    torch.testing.assert_close(b,rho,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)

@pytest.mark.parametrize('chunks',[1,2,4])
def test_owned_gaussian_and_energy_fields(monkeypatch,chunks):
    from warpSPHCore.radiusSearch import buildChunkedVerletList,RowChunkPolicy
    from warpSPHCore.radiusSearch.native import radiusSearch
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native');ctx,e=prepare(2)
    ctx=replace(ctx,adjacency=radiusSearch(ctx.query,ctx.domain,mode=sph.SupportScheme.SuperSymmetric,backend='native'))
    expected=calls(ctx,e);adj=buildChunkedVerletList(ctx.query,ctx.domain,policy=RowChunkPolicy(edgeBudget=65536,maxRows=math.ceil(7/chunks)),verletScale=1.,supportMode=sph.SupportScheme.SuperSymmetric,storeI=False)
    for a,b in zip(calls(replace(ctx,adjacency=adj),e),expected):torch.testing.assert_close(a,b,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)

@pytest.mark.parametrize('widths',[(torch.int32,torch.int64),(torch.int64,torch.int32)])
def test_csr_prefix_and_derivative_products(monkeypatch,widths):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native');ctx,e=prepare(2,DTYPE,widths)
    expected=calls(ctx,e);adj=ctx.adjacency;adj.paddedJ=torch.cat((adj.paddedJ.new_full((5,),-1),adj.paddedJ));adj.edgeOffsets+=5
    for a,b in zip(calls(ctx,e),expected):torch.testing.assert_close(a,b,rtol=0,atol=0)
    output=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend);output.append(calls(replace(ctx,adjacency=None),e))
    for a,b in zip(*output):torch.testing.assert_close(a,b,rtol=4e-5 if DTYPE==torch.float32 else 5e-10,atol=4e-5 if DTYPE==torch.float32 else 5e-10)
    ctx.query.positions.requires_grad_();grad=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend);control=replace(ctx,adjacency=replace(adj,paddedJ=adj.paddedJ.to(sph.get_torch_index_dtype()),edgeOffsets=adj.edgeOffsets.to(sph.get_torch_offset_dtype()))) if backend=='warp' else ctx;y=calls(control,e);grad.append(torch.autograd.grad(tuple(y),ctx.query.positions,tuple(torch.ones_like(x) for x in y))[0])
    torch.testing.assert_close(*grad,rtol=4e-5 if DTYPE==torch.float32 else 5e-10,atol=4e-5 if DTYPE==torch.float32 else 5e-10)


@pytest.mark.parametrize('solver',range(6))
@pytest.mark.parametrize('order',[1,2])
def test_force_and_thermal_work_do_not_lose_pair_signal_in_bulk_frame(monkeypatch,solver,order):
    """An exactly representable uniform boost must not erase star-state work."""
    ctx,e=prepare(2);q=ctx.query
    q.kinds.zero_();q.densities.fill_(1)
    p=DiffusionParameters();p.riemannSolver=solver;p.stateLimiter=1
    p.riemannReconstruction=True;p.cubicVolume=True;p.reconstructionEtaCrit=.2;p.reconstructionEtaFold=.1
    h=q.supports/3.;G=torch.stack((q.positions*.07,q.positions*.13),1).contiguous()
    base=dict(queryParticles=q,operationProperties=ctx.properties,domain=ctx.domain,adjacency=ctx.adjacency)
    # All sampled velocities are identical in both frames, so the boost adds
    # no input-quantization uncertainty. The unchanged Jacobians exercise
    # small reconstructed increments at order two.
    boost=2.**(20 if DTYPE==torch.float32 else 45)
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        grad,rho=computeGaussianDensityWarp(**base,gaussianH=h)
        outputs=[]
        for velocity in (torch.zeros_like(q.positions),torch.full_like(q.positions,boost)):
            kwargs=dict(params=p,gamma=1.4,order=order,queryVelocities=velocity,
                queryPressures=e['queryPressures'],queryVelocityTensor=e['queryVelocityTensor'],
                queryStateGradients=G)
            gs=computeGodunovWarp(**base,**kwargs)
            ins=computeInutsukaWarp(**(base|{'queryParticles':replace(q,densities=rho)}),
                **kwargs,gradRho=grad,gaussianH=h,cubic=True)
            outputs.append((*gs,*ins))
        assert outputs[0][1].abs().max()>0 and outputs[0][3].abs().max()>0
        tolerance=3e-5 if DTYPE==torch.float32 else 3e-11
        for a,b in zip(*outputs):
            torch.testing.assert_close(a,b,rtol=tolerance,atol=tolerance)


def test_inutsuka_pair_moments_remain_finite_in_small_length_units(monkeypatch):
    ctx,e=prepare(1);q=ctx.query
    p=DiffusionParameters();p.riemannSolver=0;p.stateLimiter=1
    p.riemannReconstruction=True;p.cubicVolume=True
    scale=2.**(-250 if DTYPE==torch.float64 else -35)
    h=q.supports/3.;G=torch.stack((q.positions*.07,q.positions*.13),1).contiguous()
    results=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        pair=[]
        for length in (1.,scale):
            state=replace(q,positions=q.positions*length,supports=q.supports*length,masses=q.masses*length)
            domain=replace(ctx.domain,min=ctx.domain.min*length,max=ctx.domain.max*length)
            common=dict(queryParticles=state,operationProperties=ctx.properties,domain=domain,adjacency=ctx.adjacency)
            # Prescribed same-sign axis derivatives keep the cubic branch
            # active; a Gaussian sum can legitimately choose its linear fallback.
            grad=torch.full_like(q.positions,.1)/length
            out=computeInutsukaWarp(**common,
                params=p,gamma=1.4,order=2,queryVelocities=e['queryVelocities'],queryPressures=e['queryPressures'],
                queryVelocityTensor=e['queryVelocityTensor']/length,queryStateGradients=G/length,
                gradRho=grad,gaussianH=h*length,cubic=True)
            pair.append(tuple(v*length for v in out))
        tolerance=6e-5 if DTYPE==torch.float32 else 3e-11
        for a,b in zip(*pair):
            assert torch.isfinite(b).all()
            torch.testing.assert_close(a,b,rtol=tolerance,atol=tolerance)
        results.append(pair[1])
    for a,b in zip(*results):torch.testing.assert_close(a,b,rtol=tolerance,atol=tolerance)


@pytest.mark.parametrize('cubic',[False,True])
def test_coincident_distinct_particles_have_zero_inutsuka_pair_gradient(monkeypatch,cubic):
    ctx,e=prepare(2);q=ctx.query;q.positions.fill_(.25)
    p=DiffusionParameters();p.riemannSolver=0;p.stateLimiter=1;p.cubicVolume=cubic
    h=q.supports/3.;G=torch.stack((q.positions*.07,q.positions*.13),1).contiguous()
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        common=dict(queryParticles=q,operationProperties=ctx.properties,domain=ctx.domain,adjacency=ctx.adjacency)
        grad,rho=computeGaussianDensityWarp(**common,gaussianH=h)
        result=computeInutsukaWarp(**common,params=p,gamma=1.4,order=2,
            queryVelocities=e['queryVelocities'],queryPressures=e['queryPressures'],
            queryVelocityTensor=e['queryVelocityTensor'],queryStateGradients=G,
            gradRho=grad,gaussianH=h,cubic=cubic)
        for value in result:torch.testing.assert_close(value,torch.zeros_like(value),rtol=0,atol=0)
