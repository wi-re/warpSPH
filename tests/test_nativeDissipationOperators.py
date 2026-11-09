"""Shared native Pi laws, reconstruction, viscosity, conjugate heating and conduction."""
from dataclasses import replace
import math,os
import pytest,torch
import warpSPHCore as sph
from test_nativeCRKOperators import fixture
from warpSPH.modules.dissipation.wp_diffusion import computeViscosityWarp
from warpSPH.modules.dissipation.wp_dissipation import computeThermalDissipationWarp
from warpSPH.modules.dissipation.wp_conductivity import computeConductivityWarp

DTYPE=sph.get_torch_precision()
DEVICE=os.environ.get('WARPSPH_TEST_DEVICE','cpu')


def call(ctx,e,mode=0):
    c=ctx.corrections;p=e['conductivityParams']
    args=dict(queryParticles=ctx.query,operationProperties=ctx.properties,domain=ctx.domain,
        **{k:e[k] for k in ('queryVelocities','referenceVelocities','queryCs','referenceCs','queryAlphas','referenceAlphas','queryPressures','referencePressures')},
        queryVolumes=c.volumes[0],referenceVolumes=c.volumes[1],adjacency=ctx.adjacency,referenceParticles=ctx.reference,
        crkState=c.crk,renormalizationState=c.renorm)
    if mode!=0:args.update(queryEnergies=e['queryEnergies'],referenceEnergies=e['referenceEnergies'])
    if mode!=2:args.update(**{k:e.get(k) for k in ('queryVelocityTensor','referenceVelocityTensor','queryBalsara','referenceBalsara','queryStateGradients','referenceStateGradients')})
    args['viscosityParams' if mode==0 else 'conductivityParams']=p
    return (computeViscosityWarp,computeThermalDissipationWarp,computeConductivityWarp)[mode](**args)


def prepare(dim):
    ctx,e=fixture(dim,DTYPE)
    q=ctx.query;r=ctx.reference;n=len(q.supports);nr=len(r.supports)
    e['queryBalsara']=torch.linspace(0,.8,n,device=DEVICE,dtype=DTYPE);e['referenceBalsara']=torch.linspace(.1,.9,nr,device=DEVICE,dtype=DTYPE)
    e['queryStateGradients']=e['queryVelocityTensor'][:,0,:].unsqueeze(1).repeat(1,2,1).contiguous()
    e['referenceStateGradients']=e['referenceVelocityTensor'][:,0,:].unsqueeze(1).repeat(1,2,1).contiguous()
    p=e['conductivityParams'];p.reconstructionEtaCrit=.25;p.reconstructionEtaFold=.05;p.reconstructionBalsaraPower=2
    p.Cu_l=.7;p.Cu_q=.9;p.thermalConductivity=1.
    return ctx,e


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('term',range(15))
def test_all_viscosity_heating_and_conductivity_models(monkeypatch,dim,term):
    ctx,e=prepare(dim);p=e['conductivityParams']
    p.viscosityTerm=term;p.thermalConductivityTerm=term;p.betaMode=term%2;p.scaleBeta=term%3==0
    p.correctXi=term%2==0;p.monaghanSwitch=term%3==1;p.riemannSolver=term%6
    if term%3:ctx.corrections.crk=None;ctx.corrections.volumes=(None,None)
    else:ctx.corrections.renorm=sph.RenormalizationState(torch.eye(dim,device=DEVICE,dtype=DTYPE).repeat(len(ctx.query.supports),1,1)*1.1)
    outputs=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend);outputs.append([call(ctx,e,k) for k in range(3)])
    for a,b in zip(*outputs):torch.testing.assert_close(a,b,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)


@pytest.mark.parametrize('policy',range(5))
@pytest.mark.parametrize('limiter',range(7))
def test_reconstruction_and_pair_limiters(monkeypatch,policy,limiter):
    ctx,e=prepare(2);p=e['conductivityParams'];p.viscosityTerm=13 if limiter%2 else 7;p.riemannSolver=limiter%6
    p.velocityPairPolicy=policy;p.limiterType=limiter;p.balsaraPairLimiter=limiter%3==0;p.riemannReconstruction=limiter%2==1
    out=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend);out.append([call(ctx,e,k) for k in (0,1)])
    for a,b in zip(*out):torch.testing.assert_close(a,b,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)


def test_two_particle_signal_viscosity_and_conjugate_heat_oracle(monkeypatch):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    ctx,e=prepare(2);q=ctx.query
    q.positions=q.positions.new_tensor([[.125,0.],[.375,0.]])
    q.supports=q.supports.new_ones(2);q.masses=q.masses.new_ones(2);q.densities=q.densities.new_ones(2);q.kinds=q.kinds.new_zeros(2)
    ctx=replace(ctx,reference=q,corrections=sph.Corrections(),domain=replace(ctx.domain,periodic=ctx.domain.periodic.new_zeros(2)))
    ctx.adjacency=sph.AdjacencyList(None,torch.tensor([0,1,0,1],device=DEVICE,dtype=sph.get_torch_index_dtype()),
        torch.tensor([2,2],device=DEVICE,dtype=torch.int32),torch.tensor([0,2],device=DEVICE,dtype=sph.get_torch_offset_dtype()),2,2,numEdges=4)
    for prefix in ('query','reference'):
        e[prefix+'Velocities']=q.positions.new_tensor([[1.,0.],[-1.,0.]])
        e[prefix+'Cs']=q.supports.new_full((2,),2.);e[prefix+'Alphas']=q.supports.new_ones(2);e[prefix+'Pressures']=q.supports.new_ones(2);e[prefix+'Energies']=q.supports.new_ones(2)
    p=e['conductivityParams'];p.viscosityTerm=7;p.C_l=1;p.C_q=0;p.monaghanSwitch=True
    acceleration=call(ctx,e);heat=call(ctx,e,1)
    # Wendland2 2D: C=7/pi, k'=-20 q (1-q)^3. Pi=2 and |dv.n|=2.
    gradient=20*(7/math.pi)*.25*(1-.25)**3
    expected=q.positions.new_tensor([[-4*gradient,0.],[4*gradient,0.]])
    tolerance=3e-6 if DTYPE==torch.float32 else 3e-12
    torch.testing.assert_close(acceleration,expected,rtol=tolerance,atol=tolerance)
    torch.testing.assert_close(heat,heat.new_full((2,),4*gradient),rtol=tolerance,atol=tolerance)
    # The legacy Laplacian regularizer gives heat/force = (r/(r+eps*h))^2.
    # Its tiny energy residual is part of the preserved pair law, not zero.
    regularization=.25/(.25+1e-14)
    expected_residual=heat.new_tensor(8*gradient*(regularization**3-regularization))
    torch.testing.assert_close((e['queryVelocities']*acceleration).sum()+heat.sum(),expected_residual,rtol=0,atol=tolerance)


@pytest.mark.parametrize('chunks',[1,2,4])
def test_owned_rows_match_flat(monkeypatch,chunks):
    from warpSPHCore.radiusSearch import RowChunkPolicy,buildChunkedVerletList
    from warpSPHCore.radiusSearch.native import radiusSearch
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    ctx,e=prepare(2);ctx=replace(ctx,reference=ctx.query);ctx.corrections.crk=None;ctx.corrections.volumes=(None,None)
    for key in list(e):
        if key.startswith('reference') and 'query'+key[9:] in e:e[key]=e['query'+key[9:]]
    p=e['conductivityParams'];p.viscosityTerm=13;p.velocityPairPolicy=3;p.balsaraPairLimiter=True;p.riemannReconstruction=True
    ctx=replace(ctx,adjacency=radiusSearch(ctx.query,ctx.domain,mode=sph.SupportScheme.SuperSymmetric,backend='native'))
    expected=[call(ctx,e,k) for k in range(3)]
    chunked=buildChunkedVerletList(ctx.query,ctx.domain,policy=RowChunkPolicy(edgeBudget=65536,maxRows=(7+chunks-1)//chunks),
        verletScale=1.,supportMode=sph.SupportScheme.SuperSymmetric,storeI=False)
    for mode in range(3):torch.testing.assert_close(call(replace(ctx,adjacency=chunked),e,mode),expected[mode],rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)
    # Local reverse/forward products are qualified by the dedicated viscosity,
    # heating and conduction AD suites; this fixture compares primal row ownership.


def test_unused_riemann_reconstruction_never_reads_dummy_gradients(monkeypatch):
    ctx,e=prepare(2);e['conductivityParams'].riemannReconstruction=True
    e['queryStateGradients']=None;e['referenceStateGradients']=None
    outputs=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend);outputs.append([call(ctx,e,k) for k in (0,1)])
    for a,b in zip(*outputs):torch.testing.assert_close(a,b,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)


@pytest.mark.parametrize('scale', [0., .25, .5, 1., 2.])
def test_conduction_scale_matches_pair_oracle_and_conserves_heat(monkeypatch, scale):
    ctx,e=prepare(2);q=ctx.query
    q.positions=q.positions.new_tensor([[.125,0.],[.375,0.]])
    q.supports=q.supports.new_ones(2);q.masses=q.masses.new_ones(2)
    q.densities=q.densities.new_ones(2);q.kinds=q.kinds.new_zeros(2)
    ctx=replace(ctx,reference=q,corrections=sph.Corrections(),
        domain=replace(ctx.domain,periodic=ctx.domain.periodic.new_zeros(2)))
    ctx.adjacency=sph.AdjacencyList(None,torch.tensor([0,1,0,1],device=DEVICE,dtype=sph.get_torch_index_dtype()),
        torch.tensor([2,2],device=DEVICE,dtype=torch.int32),
        torch.tensor([0,2],device=DEVICE,dtype=sph.get_torch_offset_dtype()),2,2,numEdges=4)
    for prefix in ('query','reference'):
        e[prefix+'Velocities']=q.positions.new_zeros((2,2))
        e[prefix+'Cs']=q.supports.new_full((2,),2.)
        e[prefix+'Alphas']=q.supports.new_ones(2)
        e[prefix+'Pressures']=q.supports.new_ones(2)
        e[prefix+'Energies']=q.supports.new_tensor([1.,2.])
    p=e['conductivityParams'];p.thermalConductivity=scale
    p.thermalConductivityTerm=7;p.Cu_l=.7;p.Cu_q=0.
    gradient=20*(7/math.pi)*.25*(1-.25)**3
    expected=q.supports.new_tensor([.7*gradient*scale,-.7*gradient*scale])
    tolerance=3e-6 if DTYPE==torch.float32 else 3e-12
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        actual=call(ctx,e,2)
        torch.testing.assert_close(actual,expected,rtol=tolerance,atol=tolerance)
        torch.testing.assert_close((q.masses*actual).sum(),actual.new_zeros(()),rtol=0,atol=tolerance)
        if scale:
            assert actual.abs().sum()>0, 'The conduction oracle must exercise active heat exchange'


@pytest.mark.parametrize('backend', ['warp', 'native'])
@pytest.mark.parametrize('bulk', [1., 1000., 1e6])
def test_moving_frame_reconstruction_matches_pair_force_and_heat_oracle(monkeypatch, backend, bulk):
    """Use the exact stored jump, without subtracting reconstructed bulk speeds."""
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS', backend)
    ctx,e=prepare(2);q=ctx.query
    q.positions=q.positions.new_tensor([[.125,0.],[.375,0.]])
    q.supports=q.supports.new_ones(2);q.masses=q.masses.new_ones(2)
    q.densities=q.densities.new_ones(2);q.kinds=q.kinds.new_zeros(2)
    ctx=replace(ctx,reference=q,corrections=sph.Corrections(),
        domain=replace(ctx.domain,periodic=ctx.domain.periodic.new_zeros(2)))
    ctx.adjacency=sph.AdjacencyList(None,torch.tensor([1,0],device=DEVICE,dtype=sph.get_torch_index_dtype()),
        torch.ones(2,device=DEVICE,dtype=torch.int32),
        torch.arange(2,device=DEVICE,dtype=sph.get_torch_offset_dtype()),2,2,numEdges=2)
    velocity=q.positions.new_tensor([[bulk+.0625,0.],[bulk,0.]])
    jacobian=q.positions.new_zeros((2,2,2));jacobian[:,0,0]=-.24
    for prefix in ('query','reference'):
        e[prefix+'Velocities']=velocity;e[prefix+'VelocityTensor']=jacobian
        e[prefix+'Cs']=q.supports.new_full((2,),2.)
        e[prefix+'Alphas']=q.supports.new_ones(2)
        e[prefix+'Pressures']=q.supports.new_ones(2)
        e[prefix+'Energies']=q.supports.new_ones(2)
    p=e['conductivityParams'];p.velocityPairPolicy=1;p.viscosityTerm=7
    p.C_l=1.;p.C_q=0.;p.monaghanSwitch=True
    # Wendland2 2D and exact arithmetic on the stored velocity/Jacobian values.
    raw=float(velocity[0,0])-float(velocity[1,0])
    reconstructed=raw+.25*float(jacobian[0,0,0])
    gradient=20*(7/math.pi)*.25*(1-.25)**3
    acceleration=call(ctx,e,0);heat=call(ctx,e,1)
    expected=q.positions.new_tensor([[-2*gradient*reconstructed,0.],
                                     [2*gradient*reconstructed,0.]])
    tolerance=3e-6 if DTYPE==torch.float32 else 3e-12
    torch.testing.assert_close(acceleration,expected,rtol=tolerance,atol=0)
    torch.testing.assert_close(heat,heat.new_full((2,),gradient*reconstructed*raw),
                               rtol=tolerance,atol=0)
    torch.testing.assert_close(acceleration.sum(0),expected.new_zeros(2),rtol=0,atol=tolerance)
    # Evaluate kinetic power in the relative frame, avoiding cancellation of
    # two huge bulk-frame powers in the independent conservation calculation.
    torch.testing.assert_close(raw*acceleration[0,0]+heat.sum(),heat.new_zeros(()),
                               rtol=0,atol=tolerance)


@pytest.mark.parametrize('backend', ['warp','native'])
def test_large_finite_midpoint_corrections_do_not_overflow_the_pair_sum(monkeypatch,backend):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
    ctx,e=prepare(2);q=ctx.query
    q.positions=q.positions.new_tensor([[0.,0.],[1.,0.]])
    q.supports=q.supports.new_full((2,),2.);q.masses=q.masses.new_ones(2)
    density=1e20 if DTYPE==torch.float32 else 1e280
    q.densities=q.densities.new_full((2,),density);q.kinds=q.kinds.new_zeros(2)
    ctx=replace(ctx,reference=q,corrections=sph.Corrections(),
        domain=replace(ctx.domain,periodic=ctx.domain.periodic.new_zeros(2)))
    ctx.adjacency=sph.AdjacencyList(None,torch.tensor([1,0],device=DEVICE,dtype=sph.get_torch_index_dtype()),
        torch.ones(2,device=DEVICE,dtype=torch.int32),
        torch.arange(2,device=DEVICE,dtype=sph.get_torch_offset_dtype()),2,2,numEdges=2)
    jacobian=q.positions.new_zeros((2,2,2));jacobian[:,0,0]=.75*torch.finfo(DTYPE).max
    for prefix in ('query','reference'):
        e[prefix+'Velocities']=q.positions.new_zeros((2,2));e[prefix+'VelocityTensor']=jacobian
        e[prefix+'Cs']=q.supports.new_full((2,),2.);e[prefix+'Alphas']=q.supports.new_ones(2)
        e[prefix+'Pressures']=q.supports.new_ones(2);e[prefix+'Energies']=q.supports.new_ones(2)
    p=e['conductivityParams'];p.velocityPairPolicy=1;p.viscosityTerm=7;p.C_l=1.;p.C_q=0.;p.monaghanSwitch=True
    gradient=20*(7/math.pi)*.5*(1-.5)**3/2**3
    strength=float(jacobian[0,0,0])/float(q.densities[0])
    expected=q.positions.new_tensor([[-2*gradient*strength,0.],[2*gradient*strength,0.]])
    tolerance=3e-6 if DTYPE==torch.float32 else 3e-12
    actual=call(ctx,e,0)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual,expected,rtol=tolerance,atol=0)
