"""PESPH conservative force and conjugate thermal-work products."""
from dataclasses import replace
from types import SimpleNamespace
import math,os
import pytest,torch
import warpSPHCore as sph
from warpSPH.modules.pesph.operators import _FORCE,computePressureForce,computePressureSums
from warpSPH.modules.pesph.native.nt_pesph import native_spec
from warpSPHCore.autograd.operator_spec import launchOperator
from warpSPH.enumTypes import PESPHVariant
from test_nativePesphSumsAD import case as sum_case,compare,bars
from _liu_contract import close


def case(dim=2,alias=False):
    ctx,v,sum_run=sum_case(dim,alias);data=(ctx.query.positions*.07,ctx.reference.positions*.09,ctx.query.masses*.6,ctx.reference.masses*.4,ctx.query.masses*.03,ctx.reference.masses*.02)
    v=(*v,*(x.detach().clone().requires_grad_() for x in data))
    def run(values,backend='native',adjacency='fixture',properties=None,public=False,row_start=0):
        q,r,d=sum_run.states(values);a=ctx.adjacency if isinstance(adjacency,str) else adjacency
        if backend=='warp' and isinstance(a,sph.AdjacencyList):a=replace(a,paddedJ=a.paddedJ.to(sph.get_torch_index_dtype()),edgeOffsets=a.edgeOffsets.to(sph.get_torch_offset_dtype()))
        props=ctx.properties if properties is None else properties
        if public:
            assert alias
            q.velocities=values[27];pressure=SimpleNamespace(weights=values[25],pressureFactors=values[29],gradH=values[31])
            old=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
            try:return computePressureForce(q,pressure,SimpleNamespace(domain=d,kernel=props.kernel,n_h=props.n_h,calibrateNormalization=props.calibrateNormalization),a)
            finally:
                if old is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
                else:os.environ['WARPSPH_FRONTEND_OPERATORS']=old
        context=replace(ctx,query=q,reference=r,domain=d,properties=props,adjacency=a,corrections=sph.Corrections())
        return launchOperator(native_spec(_FORCE,1) if backend=='native' else _FORCE,context,queryVelocities=values[27],referenceVelocities=values[27] if alias else values[28],queryWeights=values[25],referenceWeights=values[25] if alias else values[26],queryFactors=values[29],referenceFactors=values[29] if alias else values[30],queryGradH=values[31],referenceGradH=values[31] if alias else values[32],rowStart=row_start)
    run.states=sum_run.states
    return ctx,v,run


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('alias',[False,True])
def test_scalar_weighted_reverse_and_jvp(dim,alias):
    ctx,v,run=case(dim,alias);compare(v,run)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('alias',[False,True])
def test_actual_reverse_forward_gradcheck(dim,alias):
    ctx,v,run=case(dim,alias)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True,atol=4e-5,rtol=1e-3)


@pytest.mark.parametrize('dim',[1,2,3])
def test_actual_public_reverse_forward_gradcheck(dim):
    ctx,v,run=case(dim,True)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x,public=True),v,fast_mode=True,check_forward_ad=True,atol=4e-5,rtol=1e-3)


@pytest.mark.parametrize('dim',[1,2,3])
def test_independent_cubic_pair_force_work_equation(dim):
    ctx,v,run=case(dim);ctx.domain.periodic.zero_();adj=ctx.adjacency;adj.numNeighbors.zero_();adj.numNeighbors[0]=1;adj.paddedJ[0]=1
    props=replace(ctx.properties,kernel=sph.KernelFunctions.CubicSpline)
    def expected(values):
        dx=values[0][0]-values[1][1];r=dx.norm();C=(8/3,80/(7*math.pi),16/math.pi)[dim-1]
        def gradient(h):
            q=r/h;dk=-3*(1-q).clamp(0,1)**2+12*(.5-q).clamp(0,1)**2
            return (dx/r)*(C*dk/h**(dim+1))
        gi,gj=gradient(values[2][0]),gradient(values[3][1]);left=values[25][0]*values[29][0]/values[4][0]*(values[26][1]-values[31][0]);right=values[26][1]*values[30][1]/values[4][0]*(values[25][0]-values[32][1])
        accel=-(left*gi+right*gj);work=left*((values[27][0]-values[28][1])*gi).sum()
        return torch.cat((accel[None],torch.zeros_like(values[0][1:]))),torch.cat((work[None],torch.zeros_like(values[2][1:])))
    compare(v,run,properties=props,independent=expected)


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
def test_all_kernel_products(kernel):
    ctx,v,run=case(1+list(sph.KernelFunctions).index(kernel)%3);compare(v,run,properties=replace(ctx.properties,kernel=kernel))


@pytest.mark.parametrize('support',list(sph.SupportScheme))
@pytest.mark.parametrize('dim',[1,2,3])
def test_same_support_wrapper_products(support,dim):
    ctx,v,run=case(dim);compare(v,run,properties=replace(ctx.properties,supportMode=support))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('implicit',[False,True])
def test_reference_grid_candidates_reverse_and_jvp(dim,implicit):
    from warpSPHCore.radiusSearch import buildCompactHashMap
    ctx,v,run=case(dim);grid=None if implicit else buildCompactHashMap(v[0].detach(),v[1].detach(),v[2].detach(),v[3].detach(),ctx.domain.periodic,ctx.domain,mode=ctx.properties.supportMode)
    compare(v,run,adjacency=grid)


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
@pytest.mark.parametrize('separation',[0.,1e-16,.5,1.,1.0001])
def test_force_kernel_boundary_and_zero_adjoint_reverse(kernel,separation):
    ctx,v,run=case(1);ctx.domain.periodic.zero_();a=ctx.adjacency;a.numNeighbors.zero_();a.numNeighbors[0]=1;a.paddedJ[0]=1
    with torch.no_grad():v[0].zero_();v[1].fill_(separation);v[2].fill_(1);v[3].fill_(1)
    props=replace(ctx.properties,kernel=kernel)
    for seed_kind in ('ones','zero','weighted','acceleration','work'):
        x,y=run(v,properties=props),run(v,backend='warp',properties=props)
        seed=tuple(torch.zeros_like(z) if seed_kind=='zero' or (seed_kind=='acceleration' and k==1) or (seed_kind=='work' and k==0) else torch.linspace(-.2,.8,z.numel(),device=z.device,dtype=z.dtype).reshape_as(z) if seed_kind=='weighted' else torch.ones_like(z) for k,z in enumerate(x))
        for k,(a,b) in enumerate(zip((*x,*bars(x,v,seed)),(*y,*bars(y,v,seed)))):
            try:close(a,b)
            except AssertionError as e:raise AssertionError(f'{kernel}/{separation}/{seed_kind} role {k}: {e}') from e


@pytest.mark.parametrize('branch',['zero_mass','zero_weight','zero_factor','negative_support','nan_support','zero_support','inf_factor','unused_inf_mass','empty'])
@pytest.mark.parametrize('dim',[1,2,3])
def test_zero_signed_and_singular_factors(branch,dim):
    ctx,v,run=case(dim)
    with torch.no_grad():
        if branch=='zero_mass':v[4].zero_()
        if branch=='zero_weight':v[25].zero_();v[26].zero_()
        if branch=='zero_factor':v[29].zero_();v[30].zero_()
        if branch=='negative_support':v[2].neg_();v[3].neg_()
        if branch=='nan_support':v[2].fill_(float('nan'))
        if branch=='zero_support':v[2].zero_()
        if branch=='inf_factor':v[29].fill_(float('inf'))
        if branch=='unused_inf_mass':v[5].fill_(float('inf'))
        if branch=='empty':ctx.adjacency.numNeighbors.zero_()
    for mode in ('ones','weighted','zero','acceleration','work'):
        x,y=run(v),run(v,backend='warp');seed=tuple(torch.zeros_like(z) if mode=='zero' or (mode=='acceleration' and k==1) or (mode=='work' and k==0) else torch.linspace(-.2,.8,z.numel(),device=z.device,dtype=z.dtype).reshape_as(z) if mode=='weighted' else torch.ones_like(z) for k,z in enumerate(x))
        for k,(a,b) in enumerate(zip((*x,*bars(x,v,seed)),(*y,*bars(y,v,seed)))):
            try:close(a,b)
            except AssertionError as e:raise AssertionError(f'{branch}/{dim}/{mode} role {k}: {e}') from e


@pytest.mark.parametrize('calibration',[False,True])
@pytest.mark.parametrize('direction',[sph.OperationDirection.FluidToFluid,sph.OperationDirection.BoundaryToFluid,sph.OperationDirection.TrueAllToToAll])
def test_ignored_kind_masks_and_applied_calibration(calibration,direction):
    ctx,v,run=case();ctx.query.kinds[3:]=1;ctx.reference.kinds[4:]=1
    compare(v,run,properties=replace(ctx.properties,calibrateNormalization=calibration,n_h=1.6,operationMode=direction))


@pytest.mark.parametrize('row_start',[2,4])
def test_owned_global_self_identity_reverse_and_jvp(row_start):
    ctx,v,run=case();compare(v,run,row_start=row_start)
    assert not torch.equal(run(v)[0],run(v,row_start=row_start)[0])


@pytest.mark.parametrize('widths',[(torch.int32,torch.int64),(torch.int64,torch.int32)])
def test_sparse_strided_deterministic_topology_and_float_guards(widths):
    ctx,v,run=case();a=ctx.adjacency;a.paddedJ=a.paddedJ.to(widths[0]);a.edgeOffsets=a.edgeOffsets.to(widths[1]);a.numNeighbors[2]=0;a.paddedJ[1]=a.paddedJ[2]
    def strided(x):
        z=torch.empty((*x.shape,2),device=x.device,dtype=x.dtype);z[...,0]=x.detach();return z[...,0].requires_grad_()
    v=tuple(strided(x) for x in v);compare(v,run)
    old=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True);out=[]
        for _ in range(3):
            y=run(v);out.append(bars(y,v,tuple(torch.ones_like(x) for x in y)))
        for x,y in zip(out[0],out[-1]):torch.testing.assert_close(x,y,rtol=0,atol=0)
    finally:torch.use_deterministic_algorithms(old)
    y=run(v);a.paddedJ=a.paddedJ.clone()
    with pytest.raises(RuntimeError,match='topology changed'):torch.autograd.grad(y[0].sum(),v,allow_unused=True)
    y=run(v)
    with torch.no_grad():v[29].add_(.01)
    with pytest.raises(RuntimeError,match='modified by an inplace'):torch.autograd.grad(y[0].sum(),v,allow_unused=True)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('grid',[False,True])
def test_capture_primal_reverse_and_jvp(dim,grid,capture_without_device_gc):
    if os.environ.get('WARPSPH_TEST_DEVICE','cpu')!='cuda':pytest.skip('CUDA execution contract')
    ctx,v,run=case(dim);kw={}
    if grid:
        from warpSPHCore.radiusSearch import buildCompactHashMap
        kw['adjacency']=buildCompactHashMap(v[0].detach(),v[1].detach(),v[2].detach(),v[3].detach(),ctx.domain.periodic,ctx.domain,mode=ctx.properties.supportMode)
    t=tuple(x.detach().cos()*.001 for x in v)
    def outputs():
        y=run(v,**kw);g=bars(y,v,tuple(torch.ones_like(x) for x in y))
        with torch.autograd.forward_ad.dual_level():j=tuple(torch.autograd.forward_ad.unpack_dual(x).tangent for x in run(tuple(torch.autograd.forward_ad.make_dual(x,d) for x,d in zip(v,t)),**kw))
        return *y,*g,*j
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):outputs()
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=outputs()
    with torch.no_grad():v[29].mul_(1.02);v[27].add_(.01)
    graph.replay();torch.cuda.synchronize()
    for x,y in zip(captured,outputs()):close(x,y)


@pytest.mark.parametrize('variant',list(PESPHVariant))
@pytest.mark.parametrize('adaptive',[False,True])
def test_public_authoritative_pressure_and_force_composition(variant,adaptive):
    from warpSPH.modules.pesph.thermodynamics import closePressure,pressureWeights
    ctx,v,run=case(alias=True)
    def composed(values,backend='native'):
        q,_,d=run.states(values);q.velocities=values[27]
        config=SimpleNamespace(domain=d,kernel=ctx.properties.kernel,n_h=ctx.properties.n_h,calibrateNormalization=False)
        authoritative=SimpleNamespace(masses=values[4],velocities=values[27],entropies=values[25],totalEnergies=values[25]+values[4]*.8)
        weight=pressureWeights(authoritative,variant,1.4)
        old=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:
            sums=computePressureSums(q,config,weight,ctx.adjacency);pressure=closePressure(q,sums,weight,variant,1.4,adaptive=adaptive)
            return computePressureForce(q,pressure,config,ctx.adjacency)
        finally:
            if old is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=old
    compare(v,composed)


@pytest.mark.parametrize('dim',[1,2,3])
def test_pair_momentum_and_conjugate_work_conservation(dim):
    ctx,v,run=case(dim,True);acc,work=run(v,public=True);mass=v[4];velocity=v[27]
    close((mass[:,None]*acc).sum(0),torch.zeros_like(acc[0]));energy=(mass*(work+(velocity*acc).sum(1))).sum();close(energy,energy.new_zeros(()))
    for g in bars((energy,),v,(torch.ones_like(energy),)):close(g,torch.zeros_like(g))


def test_unused_density_reference_mass_and_corrections_nan():
    ctx,v,run=case()
    with torch.no_grad():
        for k in (5,6,7,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24):v[k].fill_(float('nan'))
    compare(v,run)


@pytest.mark.parametrize('implicit',[False,True])
def test_empty_populations_and_inference(implicit):
    ctx,v,run=case(alias=True);a=run(v)
    with torch.inference_mode():
        for x,y in zip(a,run(v)):close(x,y)
    ctx.query.kinds=ctx.query.kinds[:0];ctx.reference.kinds=ctx.reference.kinds[:0];v=tuple(x if k in (8,9) else x[:0] for k,x in enumerate(v));empty=sph.AdjacencyList(None,ctx.adjacency.paddedJ[:0],ctx.adjacency.numNeighbors[:0],ctx.adjacency.edgeOffsets[:0],0,0,numEdges=0)
    y=run(v,adjacency=None if implicit else empty,public=True);assert [tuple(x.shape) for x in y]==[(0,ctx.domain.dim),(0,)]
    assert all(not g.count_nonzero() for g in bars(y,v,tuple(torch.ones_like(x) for x in y)))


@pytest.mark.parametrize('chunks',[1,2,4])
def test_owned_row_public_force_preserves_primal(chunks):
    from warpSPHCore.radiusSearch import buildChunkedVerletList,RowChunkPolicy
    ctx,v,run=case(alias=True);v=tuple(x.detach() for x in v);q,_,d=run.states(v)
    a=buildChunkedVerletList(q,d,policy=RowChunkPolicy(edgeBudget=65536,maxRows=math.ceil(len(q.positions)/chunks)),verletScale=1.,supportMode=sph.SupportScheme.SuperSymmetric,storeI=False)
    for x,y in zip(run(v,adjacency=a,public=True),run(v,public=True)):close(x,y)


def test_frozen_grid_candidate_omissions_are_preserved():
    from warpSPHCore.radiusSearch import buildCompactHashMap
    ctx,v,run=case(1);ctx.domain.periodic.zero_()
    with torch.no_grad():
        v[0].zero_();v[1].fill_(1.2);v[1][0]=0.;v[1][1]=.500001;v[2].fill_(.5);v[3].fill_(.5);v[9].fill_(3);v[25].fill_(1);v[26].zero_();v[26][1]=1.;v[26][2]=1.;v[29].fill_(1);v[30].zero_();v[31].zero_();v[32].zero_()
        grid=buildCompactHashMap(v[0].detach(),v[1].detach(),v[2].detach(),v[3].detach(),ctx.domain.periodic,replace(ctx.domain,min=v[8],max=v[9]),mode=ctx.properties.supportMode)
        v[2].fill_(1.8)
    compare(v,run,adjacency=grid)
    y=run(v,backend='warp',adjacency=grid);seed=torch.zeros_like(y[0]);seed[0]=1;g=bars((y[0],),v,(seed,))[26]
    assert g[1].abs()>0 and g[2]==0
    assert not torch.equal(y[0][0],run(v,backend='warp')[0][0])


@pytest.mark.parametrize('dim',[1,3])
def test_exact_uniform_bulk_frame_keeps_force_work_and_reverse(dim):
    ctx,v,run=case(dim,True)
    with torch.no_grad():v[27].zero_()
    compare(v,run,public=True);y=run(v,public=True);g=bars(y,v,tuple(torch.ones_like(x) for x in y))
    with torch.no_grad():v[27].fill_(2.**(20 if v[0].dtype==torch.float32 else 45))
    compare(v,run,public=True);z=run(v,public=True);h=bars(z,v,tuple(torch.ones_like(x) for x in z))
    for a,b in zip((*y,*g),(*z,*h)):torch.testing.assert_close(a,b,rtol=0,atol=0,equal_nan=True)


def test_efficient_zero_cotangents():
    ctx,v,run=case();y=run(v);seed=tuple(torch._efficientzerotensor(x.shape,device=x.device,dtype=x.dtype) for x in y)
    assert all(not g.count_nonzero() for g in bars(y,v,seed))
