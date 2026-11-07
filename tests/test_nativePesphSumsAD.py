"""PESPH number/pressure/mass sums and their support-derivative products."""
from dataclasses import fields,replace
from types import SimpleNamespace
import math,os
import pytest,torch
import warpSPHCore as sph
from warpSPH.modules.pesph.operators import _SUMS,computePressureSums
from warpSPH.modules.pesph.native.nt_pesph import native_spec
from warpSPHCore.autograd.operator_spec import launchOperator
from test_nativeGaussianDensityAD import case as geometry_case
from test_nativeDeltaDensityAD import bars as _all_bars
from _liu_contract import close
from warpSPH.enumTypes import PESPHVariant


def bars(outputs,values,seeds):
    live=[(x,b) for x,b in zip(outputs,seeds) if x.requires_grad]
    return _all_bars(tuple(x for x,b in live),values,tuple(b for x,b in live)) if live else tuple(torch.zeros_like(x) for x in values)

def tangent(output):
    value,direction=torch.autograd.forward_ad.unpack_dual(output)
    return torch.zeros_like(value) if direction is None else direction


def case(dim=2,alias=False):
    ctx,v,states,_=geometry_case(dim,alias)
    v=(*v,(ctx.query.masses*.8).detach().requires_grad_(),(ctx.reference.masses*.9).detach().requires_grad_())
    def run(values,backend='native',adjacency='fixture',properties=None,public=False):
        q,r,d=states(values);a=ctx.adjacency if isinstance(adjacency,str) else adjacency
        if backend=='warp' and isinstance(a,sph.AdjacencyList):a=replace(a,paddedJ=a.paddedJ.to(sph.get_torch_index_dtype()),edgeOffsets=a.edgeOffsets.to(sph.get_torch_offset_dtype()))
        props=ctx.properties if properties is None else properties;w=values[25] if alias else values[26]
        if public:
            assert alias
            old=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
            try:
                y=computePressureSums(q,SimpleNamespace(domain=d,kernel=props.kernel,n_h=props.n_h,calibrateNormalization=props.calibrateNormalization),w,a)
                return tuple(getattr(y,f.name) for f in fields(y))
            finally:
                if old is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
                else:os.environ['WARPSPH_FRONTEND_OPERATORS']=old
        context=replace(ctx,query=q,reference=r,domain=d,properties=props,adjacency=a,corrections=sph.Corrections())
        return launchOperator(native_spec(_SUMS,0) if backend=='native' else _SUMS,context,weights=w)
    run.states=states
    return ctx,v,run


def compare(v,run,independent=None,finite=True,**kw):
    for weighted in (False,True):
        a=run(v,**kw);b=run(v,backend='warp',**kw)
        for x,y in zip(a,b):close(x,y)
        seed=tuple(torch.linspace(-.2,.8,x.numel(),device=x.device,dtype=x.dtype).reshape_as(x) if weighted else torch.ones_like(x) for x in a)
        ga,gb=bars(a,v,seed),bars(b,v,seed)
        for k,(x,y) in enumerate(zip(ga,gb)):
            try:close(x,y)
            except AssertionError as e:raise AssertionError(f'gradient role {k}: {e}') from e
        if finite:assert all(torch.isfinite(x).all() for x in (*a,*ga,*gb))
        if independent is not None:
            z=independent(v)
            for x,y in zip(a,z):close(x,y)
            for x,y in zip(ga,bars(z,v,seed)):close(x,y)
        t=tuple(x.detach().nan_to_num().cos()*(k+1)*.001 for k,x in enumerate(v))
        with torch.autograd.forward_ad.dual_level():j=tuple(tangent(x) for x in run(tuple(torch.autograd.forward_ad.make_dual(x,d) for x,d in zip(v,t)),**kw))
        if finite:close(sum((x*s).sum() for x,s in zip(j,seed)),sum((x*d).sum() for x,d in zip(ga,t)))


def cubic_equation(v,ctx,alias):
    x,rx,h,rh,qm,rm,qr,rr,lo,hi=v[:10];weight=v[25] if alias else v[26]
    if alias:rx=x;rm=qm
    dx=x[:,None]-rx[None];length=hi-lo;dx=torch.where(ctx.domain.periodic,dx-torch.floor(dx/length+.5).detach()*length,dx);r=dx.norm(dim=-1);H=h[:,None];q=r/H
    k=(1-q).clamp(0,1)**3-4*(.5-q).clamp(0,1)**3;dk=-3*(1-q).clamp(0,1)**2+12*(.5-q).clamp(0,1)**2
    C=(8/3,80/(7*math.pi),16/math.pi)[ctx.domain.dim-1];W=C*k/H**ctx.domain.dim;dW=-C*(ctx.domain.dim*k+q*dk)/H**(ctx.domain.dim+1)
    mask=torch.zeros_like(W)
    for i in range(len(x)):
        start=int(ctx.adjacency.edgeOffsets[i]);count=int(ctx.adjacency.numNeighbors[i]);mask[i].index_add_(0,ctx.adjacency.paddedJ[start:start+count].long(),torch.ones(count,device=x.device,dtype=x.dtype))
    return tuple((y*mask).sum(1) for y in (W,W*weight[None],dW,dW*weight[None],W*rm[None]))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('alias',[False,True])
def test_scalar_weighted_reverse_jvp_and_independent_cubic_equation(dim,alias):
    ctx,v,run=case(dim,alias);props=replace(ctx.properties,kernel=sph.KernelFunctions.CubicSpline)
    compare(v,run,properties=props,independent=lambda values:cubic_equation(values,ctx,alias))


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


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
def test_all_kernel_value_and_support_derivative_products(kernel):
    ctx,v,run=case(1+list(sph.KernelFunctions).index(kernel)%3);compare(v,run,properties=replace(ctx.properties,kernel=kernel))


@pytest.mark.parametrize('support',list(sph.SupportScheme))
@pytest.mark.parametrize('dim',[1,2,3])
def test_same_query_support_arguments_preserve_wrapper_arithmetic(support,dim):
    ctx,v,run=case(dim);compare(v,run,properties=replace(ctx.properties,supportMode=support))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('implicit',[False,True])
def test_reference_grid_candidates_reverse_and_jvp(dim,implicit):
    from warpSPHCore.radiusSearch import buildCompactHashMap
    ctx,v,run=case(dim);grid=None if implicit else buildCompactHashMap(v[0].detach(),v[1].detach(),v[2].detach(),v[3].detach(),ctx.domain.periodic,ctx.domain,mode=ctx.properties.supportMode)
    compare(v,run,adjacency=grid)


@pytest.mark.parametrize('calibration',[False,True])
@pytest.mark.parametrize('direction',[sph.OperationDirection.FluidToFluid,sph.OperationDirection.BoundaryToFluid,sph.OperationDirection.TrueAllToToAll])
def test_kind_masks_are_ignored_and_normalization_applies_to_all_sums(calibration,direction):
    ctx,v,run=case();ctx.query.kinds[3:]=1;ctx.reference.kinds[4:]=1
    compare(v,run,properties=replace(ctx.properties,calibrateNormalization=calibration,n_h=1.6,operationMode=direction))


@pytest.mark.parametrize('widths',[(torch.int32,torch.int64),(torch.int64,torch.int32)])
def test_sparse_strided_deterministic_topology_and_float_guards(widths):
    ctx,v,run=case();a=ctx.adjacency;a.paddedJ=a.paddedJ.to(widths[0]);a.edgeOffsets=a.edgeOffsets.to(widths[1]);a.numNeighbors[2]=0;a.paddedJ[1]=a.paddedJ[2]
    def strided(x):
        s=torch.empty((*x.shape,2),device=x.device,dtype=x.dtype);s[...,0]=x.detach();return s[...,0].requires_grad_()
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
    with torch.no_grad():v[26].mul_(1.1)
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
        with torch.autograd.forward_ad.dual_level():j=tuple(tangent(x) for x in run(tuple(torch.autograd.forward_ad.make_dual(x,d) for x,d in zip(v,t)),**kw))
        return *y,*g,*j
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):outputs()
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=outputs()
    with torch.no_grad():v[26].mul_(1.02);v[2].mul_(.99)
    graph.replay();torch.cuda.synchronize()
    for x,y in zip(captured,outputs()):close(x,y)


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
@pytest.mark.parametrize('separation',[0.,1e-16,.5,1.,1.0001])
def test_kernel_boundary_and_zero_adjoint_reverse(kernel,separation):
    ctx,v,run=case(1);ctx.domain.periodic.zero_();a=ctx.adjacency;a.numNeighbors.zero_();a.numNeighbors[0]=1;a.paddedJ[0]=1
    with torch.no_grad():v[0].zero_();v[1].fill_(separation);v[2].fill_(1)
    props=replace(ctx.properties,kernel=kernel)
    for seed_kind in ('ones','zero','weighted','derivative','value'):
        a=run(v,properties=props);b=run(v,backend='warp',properties=props)
        seed=tuple(torch.zeros_like(x) if seed_kind=='zero' or (seed_kind=='derivative' and k not in (2,3)) or (seed_kind=='value' and k in (2,3)) else torch.linspace(-.2,.8,x.numel(),device=x.device,dtype=x.dtype) if seed_kind=='weighted' else torch.ones_like(x) for k,x in enumerate(a))
        for k,(x,y) in enumerate(zip((*a,*bars(a,v,seed)),(*b,*bars(b,v,seed)))):
            try:close(x,y)
            except AssertionError as e:raise AssertionError(f'{kernel}/{separation}/{seed_kind} role {k}: {e}') from e


@pytest.mark.parametrize('branch',['negative_support','zero_support','nan_support','inf_support','zero_weights','inf_weights','inf_mass','empty'])
def test_signed_and_singular_factors_and_empty_rows(branch):
    ctx,v,run=case(1)
    with torch.no_grad():
        if branch=='negative_support':v[2].neg_()
        if branch=='zero_support':v[2].zero_()
        if branch=='nan_support':v[2].fill_(float('nan'))
        if branch=='inf_support':v[2].fill_(float('inf'))
        if branch=='zero_weights':v[26].zero_()
        if branch=='inf_weights':v[26].fill_(float('inf'))
        if branch=='inf_mass':v[5].fill_(float('inf'))
        if branch=='empty':ctx.adjacency.numNeighbors.zero_()
    for zero in (False,True):
        a,b=run(v),run(v,backend='warp');seed=tuple(torch.zeros_like(x) if zero else torch.ones_like(x) for x in a)
        for k,(x,y) in enumerate(zip((*a,*bars(a,v,seed)),(*b,*bars(b,v,seed)))):
            try:close(x,y)
            except AssertionError as e:raise AssertionError(f'{branch}/{zero} role {k}: {e}') from e


def test_unused_reference_support_density_and_query_mass_nan():
    ctx,v,run=case()
    with torch.no_grad():
        for k in (3,4,6,7,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25):v[k].fill_(float('nan'))
    compare(v,run)


@pytest.mark.parametrize('implicit',[False,True])
def test_empty_populations_and_inference(implicit):
    ctx,v,run=case(alias=True);a=run(v)
    with torch.inference_mode():
        for x,y in zip(a,run(v)):close(x,y)
    ctx.query.kinds=ctx.query.kinds[:0];ctx.reference.kinds=ctx.reference.kinds[:0]
    v=tuple(x if k in (8,9) else x[:0] for k,x in enumerate(v));empty=sph.AdjacencyList(None,ctx.adjacency.paddedJ[:0],ctx.adjacency.numNeighbors[:0],ctx.adjacency.edgeOffsets[:0],0,0,numEdges=0)
    y=run(v,adjacency=None if implicit else empty,public=True);assert all(tuple(x.shape)==(0,) for x in y)
    assert all(not g.count_nonzero() for g in bars(y,v,tuple(torch.ones_like(x) for x in y)))


@pytest.mark.parametrize('variant',list(PESPHVariant))
@pytest.mark.parametrize('adaptive',[False,True])
def test_authoritative_weight_and_pressure_closure_composition(variant,adaptive):
    from warpSPH.modules.pesph.thermodynamics import PressureSums,closePressure,pressureWeights
    ctx,v,run=case(alias=True)
    def composed(values,backend='native'):
        q,_,_=run.states(values)
        authoritative=SimpleNamespace(masses=values[4],velocities=values[0]*.07,entropies=values[25],totalEnergies=values[25]+values[4]*.8)
        weight=pressureWeights(authoritative,variant,1.4);inputs=(*values[:25],weight,*values[26:]);sums=PressureSums(*run(inputs,backend=backend,public=True))
        pressure=closePressure(q,sums,weight,variant,1.4,adaptive=adaptive)
        return pressure.pressures,pressure.pressureFactors,pressure.gradH,pressure.thermodynamicDensity,pressure.internalEnergies,pressure.soundspeeds,sums.massDensity
    compare(v,composed)


@pytest.mark.parametrize('chunks',[1,2,4])
def test_owned_row_public_sums_preserve_primal(chunks):
    from warpSPHCore.radiusSearch import buildChunkedVerletList,RowChunkPolicy
    ctx,v,run=case(alias=True);v=tuple(x.detach() for x in v);q,_,d=run.states(v)
    a=buildChunkedVerletList(q,d,policy=RowChunkPolicy(edgeBudget=65536,maxRows=math.ceil(len(q.positions)/chunks)),verletScale=1.,supportMode=sph.SupportScheme.SuperSymmetric,storeI=False)
    for x,y in zip(run(v,adjacency=a,public=True),run(v,public=True)):close(x,y)


def test_frozen_grid_candidate_omissions_are_preserved():
    from warpSPHCore.radiusSearch import buildCompactHashMap
    ctx,v,run=case(1);ctx.domain.periodic.zero_()
    with torch.no_grad():
        v[0].zero_();v[1].fill_(1.2);v[1][0]=0.;v[1][1]=.500001;v[2].fill_(.5);v[3].fill_(.5);v[9].fill_(3);v[26].zero_();v[26][1]=1.;v[26][2]=1.
        grid=buildCompactHashMap(v[0].detach(),v[1].detach(),v[2].detach(),v[3].detach(),ctx.domain.periodic,replace(ctx.domain,min=v[8],max=v[9]),mode=ctx.properties.supportMode)
        v[2].fill_(1.8)
    compare(v,run,adjacency=grid)
    y=run(v,backend='warp',adjacency=grid);g=bars(y[1],v,torch.ones_like(y[1]))[26]
    assert g[1]>0 and g[2]==0 and bool((y[1]<run(v,backend='warp')[1]).all())


@pytest.mark.parametrize('branch',['mean_support','mean_value'])
def test_symmetric_wrapper_overflow_is_not_cancelled(branch):
    ctx,v,run=case(1);ctx.domain.periodic.zero_();a=ctx.adjacency;a.numNeighbors.zero_();a.numNeighbors[0]=1;a.paddedJ[0]=1
    limit=torch.finfo(v[0].dtype).max
    with torch.no_grad():
        v[0].zero_();v[1].fill_(1 if branch=='mean_support' else 0)
        v[2].fill_(limit*.75 if branch=='mean_support' else 1.25/(limit*.6))
    gather=replace(ctx.properties,supportMode=sph.SupportScheme.Gather)
    mode=sph.SupportScheme.MeanSymmetric if branch=='mean_support' else sph.SupportScheme.KernelMeanSymmetric
    props=replace(ctx.properties,supportMode=mode)
    ordinary=run(v,backend='warp',properties=gather)[0][0];expected=run(v,backend='warp',properties=props)[0][0]
    if branch=='mean_support':assert ordinary>0 and expected==0
    elif bool(torch.isfinite(ordinary)):assert torch.isposinf(expected)
    for zero in (False,True):
        x,y=run(v,properties=props),run(v,backend='warp',properties=props);seed=tuple(torch.zeros_like(t) if zero else torch.ones_like(t) for t in x)
        for a,b in zip((*x,*bars(x,v,seed)),(*y,*bars(y,v,seed))):close(a,b)
