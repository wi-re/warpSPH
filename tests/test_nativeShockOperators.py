"""Native shock operator family preserves masks, maximum and distinct pair policies."""
from dataclasses import replace
import math,os
import pytest,torch
import warpSPHCore as sph
from test_nativeCRKOperators import fixture
from warpSPH.modules.shockCapturing.wp_computeM import computeMWarp
from warpSPH.modules.shockCapturing.wp_vsig import computeVsigWarp
from warpSPH.modules.shockCapturing.ReadHayfield2012.kernels import computeReadHayfieldVmaxWarp,computeReadHayfieldEntropyDissipationWarp
from warpSPH.modules.shockCapturing.Wadsley2017.kernels import wadsleyPoint,wadsleyNeighbourMean

DEVICE=os.environ.get('WARPSPH_TEST_DEVICE','cpu');DTYPE=sph.get_torch_precision()


def calls(ctx,e):
    c=ctx.corrections
    common=dict(queryParticles=ctx.query,operationProperties=ctx.properties,domain=ctx.domain,
        adjacency=ctx.adjacency,referenceParticles=ctx.reference)
    velocity={k:e[k] for k in ('queryVelocities','referenceVelocities','queryCs','referenceCs')}
    return (computeMWarp(**common,queryVolumes=c.volumes[0],referenceVolumes=c.volumes[1],crkState=c.crk,renormalizationState=c.renorm),
        computeVsigWarp(**common,**velocity),computeReadHayfieldVmaxWarp(**common,**velocity),
        computeReadHayfieldEntropyDissipationWarp(**common,**velocity,gamma=1.4,
            queryAlphas=e['queryAlphas'],referenceAlphas=e['referenceAlphas'],queryPressures=e['queryPressures'],referencePressures=e['referencePressures'],
            queryEntropies=e['queryEnergies'],referenceEntropies=e['referenceEnergies']))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('kernel',[sph.KernelFunctions.Wendland2,sph.KernelFunctions.B7])
def test_matrix_signal_and_entropy_warp_parity(monkeypatch,dim,kernel):
    ctx,e=fixture(dim,DTYPE);ctx=replace(ctx,properties=replace(ctx.properties,kernel=kernel))
    ctx.query.kinds[3]=1;ctx.reference.kinds[4]=1;ctx.adjacency.numNeighbors[2]=0
    ctx=replace(ctx,properties=replace(ctx.properties,operationMode=sph.OperationDirection.FluidToFluid))
    outputs=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend);outputs.append(calls(ctx,e))
    for a,b in zip(*outputs):torch.testing.assert_close(a,b,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)
    assert outputs[1][1][2:4].count_nonzero()==0
    # Read/Hayfield returns query sound speed for empty and masked query rows.
    torch.testing.assert_close(outputs[1][2][2:4],e['queryCs'][2:4],rtol=0,atol=0)


@pytest.mark.parametrize('dim',[1,2,3])
def test_matrix_reuses_covariance_when_correction_policies_agree(monkeypatch,dim):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    ctx,e=fixture(dim,DTYPE);ctx.corrections=sph.Corrections()
    actual=calls(ctx,e)[0]
    from warpSPHCore.coreOperations.native.wrapper import sphOperation
    expected=-sphOperation(ctx.query,replace(ctx.properties,operation=sph.WarpOperation.Covariance),ctx.domain,
        adjacency=ctx.adjacency,referenceParticles=ctx.reference,backend='native')
    torch.testing.assert_close(actual,expected,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)


@pytest.mark.parametrize('dim',[1,2,3])
def test_wadsley_point_and_mean_have_independent_torch_equations(monkeypatch,dim):
    ctx,e=fixture(dim,DTYPE,equal=True);q=ctx.query;V=e['queryVelocityTensor'];grad=e['queryVelocities'].clone();grad[0]=0
    gn=grad.norm(dim=-1,keepdim=True);normal=torch.where(gn>0,grad/gn.clamp_min(torch.finfo(DTYPE).tiny),0)
    trace=V.diagonal(dim1=1,dim2=2).sum(1)
    dvdn=torch.einsum('ni,nij,nj->n',normal,V,normal)
    D=trace if dim==1 else dim/(dim-1)*(dvdn+(-trace).clamp_min(0)/dim)
    T=(.5*(V+V.transpose(1,2))).square().sum((1,2)).sqrt();ratio=torch.where(T>0,D/T.clamp_min(torch.finfo(DTYPE).tiny),0)
    dx=q.positions[:,None]-q.positions[None];dx=dx-torch.round(dx)
    z=dx.norm(dim=-1)/q.supports[:,None];weight=(1-z**4).clamp_min(0)*q.masses[None]
    expected=(weight*ratio[None]).sum(1)/weight.sum(1).clamp_min(torch.finfo(DTYPE).tiny);expected=expected.clamp(-1,1)
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        actual=wadsleyPoint(V,grad)
        for a,b in zip(actual,(D,T,ratio,normal)):torch.testing.assert_close(a,b,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)
        torch.testing.assert_close(wadsleyNeighbourMean(q,ratio,ctx.adjacency,ctx.domain),expected,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)


@pytest.mark.parametrize('chunks',[1,2,4])
def test_owned_rows_preserve_global_self_identity_and_maximum(monkeypatch,chunks):
    from warpSPHCore.radiusSearch import buildChunkedVerletList,RowChunkPolicy
    from warpSPHCore.radiusSearch.native import radiusSearch
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    ctx,e=fixture(2,DTYPE,equal=True);ctx.corrections=sph.Corrections()
    ctx=replace(ctx,adjacency=radiusSearch(ctx.query,ctx.domain,mode=sph.SupportScheme.SuperSymmetric,backend='native'))
    expected=calls(ctx,e);ratio=e['queryEnergies'];mean=wadsleyNeighbourMean(ctx.query,ratio,ctx.adjacency,ctx.domain)
    chunks=buildChunkedVerletList(ctx.query,ctx.domain,policy=RowChunkPolicy(edgeBudget=65536,maxRows=math.ceil(7/chunks)),verletScale=1.,supportMode=sph.SupportScheme.SuperSymmetric,storeI=False)
    for a,b in zip(calls(replace(ctx,adjacency=chunks),e),expected):torch.testing.assert_close(a,b,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)
    torch.testing.assert_close(wadsleyNeighbourMean(ctx.query,ratio,chunks,ctx.domain),mean,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)


def test_default_sound_and_explicit_derivative_contract(monkeypatch):
    ctx,e=fixture(2,DTYPE);monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    common=dict(queryParticles=ctx.query,operationProperties=ctx.properties,domain=ctx.domain,adjacency=ctx.adjacency,referenceParticles=ctx.reference,
        queryVelocities=e['queryVelocities'],referenceVelocities=e['referenceVelocities'])
    no_sound=computeVsigWarp(**common)
    ones=computeVsigWarp(**common,queryCs=torch.ones_like(ctx.query.supports),referenceCs=torch.ones_like(ctx.reference.supports))
    torch.testing.assert_close(no_sound,ones,rtol=0,atol=0)
    ctx.query.positions.requires_grad_()
    signal=computeVsigWarp(**common)
    gradient,=torch.autograd.grad(signal.sum(),ctx.query.positions)
    assert torch.isfinite(gradient).all()
