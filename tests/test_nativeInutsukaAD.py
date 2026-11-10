"""Inutsuka convolved-volume reconstructed force and thermal-work products."""
from dataclasses import replace
import math,os
import pytest,torch
import warpSPHCore as sph
from warpSPHCore._backend import BACKEND

scalar_input = float if BACKEND == 'native' else sph.scalar_t
from warpSPH.modules.godunov.wp_inutsuka import _INUTSUKA,computeInutsukaWarp,computeGaussianDensityWarp
from warpSPH.modules.godunov.native.nt_godunov import native_spec
from warpSPHCore.autograd.operator_spec import launchOperator
from warpSPH.configurations.moduleConfigurations.diffusionParameters import DiffusionParameters
from test_nativeGaussianDensityAD import case as geometry_case
from test_nativeDeltaDensityAD import bars
from _liu_contract import close


def case(dim=2,alias=False,solver=0,limiter=1,order=2,cubic=True,clamp=True,provided=True):
    ctx,v,states,_=geometry_case(dim,alias,provided);q,r=ctx.query,ctx.reference
    # Keep active separations away from under-resolved coincident interpolation axes.
    with torch.no_grad():
        v[0].copy_(torch.linspace(.1,.9,len(q.positions)*dim,device=v[0].device,dtype=v[0].dtype).reshape_as(v[0]))
        v[1].copy_(torch.linspace(.13,.86,len(r.positions)*dim,device=v[0].device,dtype=v[0].dtype).reshape_as(v[1]))
    data=(q.positions*.09,r.positions*.07,q.densities*1.1,r.densities*.9,
          torch.eye(dim,device=v[0].device,dtype=v[0].dtype).expand(len(q.positions),-1,-1)*.07,
          torch.eye(dim,device=v[0].device,dtype=v[0].dtype).expand(len(r.positions),-1,-1)*.06,
          torch.stack((q.positions*.04,q.positions*.09),1),torch.stack((r.positions*.03,r.positions*.08),1),q.positions*.02,q.positions*.07,r.positions*.06)
    v=(*v,*(x.detach().clone().requires_grad_() for x in data));p=DiffusionParameters();p.riemannSolver=solver;p.stateLimiter=limiter;p.cubicVolume=cubic;p.interfaceClamp=clamp;p.shockSwitchC=.5;p.timeCentredEnergy=True
    def run(values,backend='native',adjacency='fixture',properties=None,public=False,halfdt=.01,params=None,row_start=0):
        q,r,d=states(values);a=ctx.adjacency if isinstance(adjacency,str) else adjacency
        if backend=='warp' and isinstance(a,sph.AdjacencyList):a=replace(a,paddedJ=a.paddedJ.to(sph.get_torch_index_dtype()),edgeOffsets=a.edgeOffsets.to(sph.get_torch_offset_dtype()))
        props=ctx.properties if properties is None else properties;param=p if params is None else params
        h=values[10] if provided else values[2]/3;rh=(values[10] if alias else values[11]) if provided else (values[2] if alias else values[3])/3
        if public:
            assert alias
            old=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
            try:return computeInutsukaWarp(q,props,d,param,1.4,values[34],order=order,cubic=cubic,adjacency=a,queryVelocities=values[25],queryPressures=values[27],queryVelocityTensor=values[29],queryStateGradients=values[31],queryAccelerations=values[33],halfDt=halfdt,gaussianH=values[10] if provided else None)
            finally:
                if old is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
                else:os.environ['WARPSPH_FRONTEND_OPERATORS']=old
        extras=dict(params=param,gamma=scalar_input(1.4),order=order,cubic=cubic,halfDt=scalar_input(halfdt),queryVelocities=values[25],referenceVelocities=values[25] if alias else values[26],queryPressures=values[27],referencePressures=values[27] if alias else values[28],queryVelocityTensor=values[29],referenceVelocityTensor=values[29] if alias else values[30],queryStateGradients=values[31],referenceStateGradients=values[31] if alias else values[32],queryAccelerations=values[33],queryGaussianH=h,referenceGaussianH=rh,queryGradRho=values[34],referenceGradRho=values[34] if alias else values[35],rowStart=row_start)
        return launchOperator(native_spec(_INUTSUKA,2) if backend=='native' else _INUTSUKA,replace(ctx,query=q,reference=r,domain=d,properties=props,adjacency=a,corrections=sph.Corrections()),**extras)
    return ctx,p,v,run


def compare(v,run,query_reduction=None,**kw):
    for weighted in (False,True):
        a=run(v,**kw);b=run(v,backend='warp',**kw)
        for x,y in zip(a,b):close(x,y)
        seed=tuple(torch.linspace(-.2,.8,x.numel(),device=x.device,dtype=x.dtype).reshape_as(x) if weighted else torch.ones_like(x) for x in a)
        ga=bars(a,v,seed);gb=bars(b,v,seed)
        for k,(x,y) in enumerate(zip(ga,gb)):
            try:close(x,y)
            except AssertionError as e:
                if k==0 and query_reduction is not None and not weighted:query_reduction(ga[0],gb[0],seed)
                else:raise AssertionError(f'gradient role {k}: {e}') from e
        assert all(torch.isfinite(x).all() for x in (*a,*ga,*gb))
        t=tuple(x.detach().nan_to_num().cos()*(k+1)*.0001 for k,x in enumerate(v))
        with torch.autograd.forward_ad.dual_level():j=tuple(torch.autograd.forward_ad.unpack_dual(x).tangent for x in run(tuple(torch.autograd.forward_ad.make_dual(x,d) for x,d in zip(v,t)),**kw))
        close(sum((x*s).sum() for x,s in zip(j,seed)),sum((x*d).sum() for x,d in zip(ga,t)))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('alias',[False,True])
@pytest.mark.parametrize('provided',[False,True])
def test_scalar_weighted_reverse_and_jvp(dim,alias,provided):
    ctx,p,v,run=case(dim,alias,provided=provided);compare(v,run)


@pytest.mark.parametrize('solver',range(6))
@pytest.mark.parametrize('limiter',[1,2,3])
@pytest.mark.parametrize('order',[1,2])
@pytest.mark.parametrize('cubic',[False,True])
@pytest.mark.parametrize('clamp',[False,True])
def test_volume_interface_reconstruction_and_riemann_products(solver,limiter,order,cubic,clamp):
    ctx,p,v,run=case(1+solver%3,solver=solver,limiter=limiter,order=order,cubic=cubic,clamp=clamp);compare(v,run)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('cubic',[False,True])
def test_actual_reverse_forward_gradcheck(dim,cubic):
    ctx,p,v,run=case(dim,cubic=cubic);p.shockSwitchC=0
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    # A separated pair avoids tiny-axis cubic moments dominating a fast finite difference.
    ctx.adjacency.numNeighbors.zero_();ctx.adjacency.numNeighbors[0]=1;ctx.adjacency.paddedJ[0]=1
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True,atol=4e-5,rtol=1e-3)


@pytest.mark.parametrize('dim',[1,2,3])
def test_actual_public_alias_reverse_forward_gradcheck(dim):
    ctx,p,v,run=case(dim,True);p.shockSwitchC=0
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    # A separated pair avoids tiny-axis cubic moments dominating a fast finite difference.
    ctx.adjacency.numNeighbors.zero_();ctx.adjacency.numNeighbors[0]=1;ctx.adjacency.paddedJ[0]=1
    assert torch.autograd.gradcheck(lambda *x:run(x,public=True),v,fast_mode=True,check_forward_ad=True,atol=4e-5,rtol=1e-3)


@pytest.mark.parametrize('dim',[1,2,3])
def test_independent_linear_volume_acoustic_pair(dim):
    ctx,p,v,run=case(dim,False,order=1,cubic=False);ctx.domain.periodic.zero_();a=ctx.adjacency;a.numNeighbors.zero_();a.numNeighbors[0]=1;a.paddedJ[0]=1
    x=v[0][0]-v[1][1];r=x.norm();n=x/(r+1e-14*v[2][0]);hi,hj=v[10][0],v[11][1];vi,vj=1/v[6][0],1/v[7][1]
    mean=(vi+vj)/2;slope=(vi-vj)/r
    def term(h):return v[5][1]*(2*math.pi*h*h)**(-dim/2)*torch.exp(-r*r/(2*h*h))*(mean*mean+slope*slope*h*h/4)/h
    zi=(1.4*v[27][0]*v[6][0]).sqrt();zj=(1.4*v[28][1]*v[7][1]).sqrt();u=((v[26][1]-v[25][0])*n).sum()
    pressure=((zi*v[28][1]+zj*v[27][0]+zj*zi*u)/(zj+zi)).clamp_min(0);velocity=(zj*u+v[28][1]-v[27][0])/(zj+zi)
    force=pressure*(term(hi)*x/hi+term(hj)*x/hj);work=pressure*(velocity-.01*(v[33][0]*n).sum())*(term(hi)*r/hi+term(hj)*r/hj)
    out=run(v);expected=(torch.cat((force[None],torch.zeros_like(out[0][1:]))),torch.cat((work[None],torch.zeros_like(out[1][1:]))))
    for x,y in zip(out,expected):close(x,y)
    for x,y in zip(bars(out,v,tuple(torch.ones_like(x) for x in out)),bars(expected,v,tuple(torch.ones_like(x) for x in out))):close(x,y)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('implicit',[False,True])
def test_grid_candidate_reverse_and_jvp(dim,implicit):
    from warpSPHCore.radiusSearch import buildCompactHashMap
    ctx,p,v,run=case(dim);grid=None if implicit else buildCompactHashMap(v[0].detach(),v[1].detach(),v[2].detach(),v[3].detach(),ctx.domain.periodic,ctx.domain,mode=ctx.properties.supportMode)
    oracle=None
    if dim==3 and v[0].dtype==torch.float32 and v[0].device.type=='cpu':
        from _inutsuka_grid_reduction import assert_query_reduction
        oracle=lambda a,b,seed:assert_query_reduction(ctx,v,run,seed,a,b,p)
    compare(v,run,adjacency=grid,query_reduction=oracle)


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
def test_kernel_support_calibration_are_ignored(kernel):
    ctx,p,v,run=case(1+list(sph.KernelFunctions).index(kernel)%3);props=replace(ctx.properties,kernel=kernel,calibrateNormalization=False,n_h=1.6,supportMode=list(sph.SupportScheme)[list(sph.KernelFunctions).index(kernel)%len(sph.SupportScheme)])
    oracle=None
    if ctx.domain.dim==3 and v[0].dtype==torch.float32 and v[0].device.type=='cpu':
        from _inutsuka_grid_reduction import assert_query_reduction
        oracle=lambda a,b,seed:assert_query_reduction(ctx,v,run,seed,a,b,p)
    compare(v,run,properties=props,query_reduction=oracle)


@pytest.mark.parametrize('branch',['self','coincident','outside','cutoff','zero_mass','zero_gradient','opposed_gradient','compression','rarefaction','empty','negative_width'])
@pytest.mark.parametrize('solver',range(6))
def test_pair_skips_volume_sign_and_shock_branches(branch,solver):
    ctx,p,v,run=case(1,solver=solver,limiter=1+solver%3)
    with torch.no_grad():
        if branch=='self':ctx.adjacency.numNeighbors.fill_(1);ctx.adjacency.paddedJ[ctx.adjacency.edgeOffsets.long()]=torch.arange(len(v[0]),device=v[0].device,dtype=ctx.adjacency.paddedJ.dtype)
        if branch=='coincident':v[0].fill_(.2);v[1].fill_(.2)
        if branch=='outside':v[10].fill_(.0001);v[11].fill_(.0001)
        if branch=='cutoff':
            ctx.domain.periodic.zero_();v[0].zero_();v[1].fill_(1);v[10].fill_(1/math.sqrt(18));v[11].fill_(1/math.sqrt(18))
        if branch=='zero_mass':v[5].zero_()
        if branch=='zero_gradient':v[34].zero_();v[35].zero_()
        if branch=='opposed_gradient':v[35].neg_()
        if branch=='compression':v[25].copy_(-v[0]*20);v[26].copy_(-v[1]*20)
        if branch=='rarefaction':v[25].copy_(v[0]*20);v[26].copy_(v[1]*20);p.shockSwitchC=0
        if branch=='empty':ctx.adjacency.numNeighbors.zero_()
        if branch=='negative_width':v[10].neg_();v[11].neg_()
    compare(v,run)


@pytest.mark.parametrize('branch',['zero_width','nan_width','inf_mass','zero_density','negative_pressure'])
@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('order',[1,2])
def test_singular_and_zero_adjoint_reverse_categories(branch,dim,order):
    ctx,p,v,run=case(dim,order=order);p.shockSwitchC=0
    with torch.no_grad():
        if branch=='zero_width':v[10].zero_()
        if branch=='nan_width':v[10].fill_(float('nan'))
        if branch=='inf_mass':v[5].fill_(float('inf'))
        if branch=='zero_density':v[6].zero_()
        if branch=='negative_pressure':v[27].fill_(-1)
    for seed_kind in ('ones','weighted','zero','acceleration','work'):
        a=run(v);b=run(v,backend='warp')
        seed=tuple(torch.zeros_like(x) if seed_kind=='zero' or (seed_kind=='acceleration' and k==1) or (seed_kind=='work' and k==0) else torch.linspace(-.2,.8,x.numel(),device=x.device,dtype=x.dtype).reshape_as(x) if seed_kind=='weighted' else torch.ones_like(x) for k,x in enumerate(a))
        for k,(x,y) in enumerate(zip((*a,*bars(a,v,seed)),(*b,*bars(b,v,seed)))):
            try:close(x,y)
            except AssertionError as e:raise AssertionError(f'{branch}/{seed_kind} role {k}: {e}') from e


@pytest.mark.parametrize('provided',[False,True])
def test_public_gradient_replacement_and_width_defaults(provided):
    ctx,p,v,run=case(2,True,provided=provided);compare(v,run,public=True)
    y=run(v,public=True);g=bars(y,v,tuple(torch.ones_like(x) for x in y));assert not g[31][:,0].count_nonzero() and g[34].abs().max()>0


@pytest.mark.parametrize('halfdt',[0.,.01,-.01])
@pytest.mark.parametrize('centred',[False,True])
def test_time_centred_energy_gates(halfdt,centred):
    ctx,p,v,run=case();p.timeCentredEnergy=centred
    if not centred or halfdt<=0:
        with torch.no_grad():v[33].fill_(float('nan'))
    compare(v,run,halfdt=halfdt)


@pytest.mark.parametrize('widths',[(torch.int32,torch.int64),(torch.int64,torch.int32)])
def test_sparse_strided_deterministic_topology_and_float_guards(widths):
    ctx,p,v,run=case();a=ctx.adjacency;a.paddedJ=a.paddedJ.to(widths[0]);a.edgeOffsets=a.edgeOffsets.to(widths[1]);a.numNeighbors[2]=0;a.paddedJ[1]=a.paddedJ[2]
    def strided(x):
        s=torch.empty((*x.shape,2),device=x.device,dtype=x.dtype);s[...,0]=x.detach();return s[...,0].requires_grad_()
    v=tuple(strided(x) for x in v);compare(v,run)
    old=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True);g=[]
        for _ in range(3):
            y=run(v);g.append(bars(y,v,tuple(torch.ones_like(x) for x in y)))
        for x,y in zip(g[0],g[-1]):torch.testing.assert_close(x,y,rtol=0,atol=0)
    finally:torch.use_deterministic_algorithms(old)
    y=run(v);a.paddedJ=a.paddedJ.clone()
    with pytest.raises(RuntimeError,match='topology changed'):torch.autograd.grad(y[0].sum(),v,allow_unused=True)
    y=run(v)
    with torch.no_grad():v[34].add_(.01)
    with pytest.raises(RuntimeError,match='modified by an inplace'):torch.autograd.grad(y[0].sum(),v,allow_unused=True)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('grid',[False,True])
def test_capture_primal_reverse_and_jvp(dim,grid,capture_without_device_gc):
    if os.environ.get('WARPSPH_TEST_DEVICE','cpu')!='cuda':pytest.skip('CUDA execution contract')
    ctx,p,v,run=case(dim);kw={}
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
    with torch.no_grad():v[27].mul_(1.02);v[34].add_(.01)
    graph.replay();torch.cuda.synchronize()
    for x,y in zip(captured,outputs()):close(x,y)


def test_gaussian_density_feedback_and_first_pass_acceleration_composition():
    ctx,p,v,run=case(1,True)
    def composed(values,backend):
        q,_,domain=geometry_case(1,True)[2](values[:25])
        old=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:grad,rho=computeGaussianDensityWarp(q,ctx.properties,domain,adjacency=ctx.adjacency,gaussianH=values[10])
        finally:
            if old is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=old
        inputs=list(values);inputs[6]=rho;inputs[34]=grad;p.timeCentredEnergy=False;acc,_=run(inputs,backend=backend,public=True);p.timeCentredEnergy=True;inputs[33]=acc
        return run(inputs,backend=backend,public=True)
    compare(v,lambda values,backend='native':composed(values,backend))


@pytest.mark.parametrize('direction',[sph.OperationDirection.FluidToFluid,sph.OperationDirection.BoundaryToFluid,sph.OperationDirection.TrueAllToToAll])
def test_kind_masks_and_unused_nan_inputs(direction):
    ctx,p,v,run=case(order=1);ctx.query.kinds[3:]=1;ctx.reference.kinds[4:]=1
    with torch.no_grad():
        for k in (4,12,13,14,15,16,17,18,19,20,21,22,23,24,29,30,31,32):v[k].fill_(float('nan'))
    compare(v,run,properties=replace(ctx.properties,operationMode=direction))


def test_grid_keeps_reference_candidates_and_tail_omission():
    from warpSPHCore.radiusSearch import buildCompactHashMap
    ctx,p,v,run=case(1,order=1,cubic=False);ctx.domain.periodic.zero_()
    with torch.no_grad():
        v[0].zero_();v[1].fill_(1.2);v[1][0]=0.;v[1][1]=.500001;v[2].fill_(.5);v[3].fill_(.5);v[9].fill_(3);v[10].fill_(.8);v[11].fill_(.8);v[5].zero_();v[5][1]=1.;v[5][2]=1.;v[25].zero_();v[26].zero_();v[6].fill_(1);v[7].fill_(1);v[27].fill_(1);v[28].fill_(1)
    with torch.no_grad():grid=buildCompactHashMap(v[0].detach(),v[1].detach(),v[2].detach(),v[3].detach(),ctx.domain.periodic,replace(ctx.domain,min=v[8],max=v[9]),mode=ctx.properties.supportMode)
    compare(v,run,adjacency=grid)
    y=run(v,backend='warp',adjacency=grid);g=bars(y[0],v,torch.ones_like(y[0]))[5]
    assert g[1].abs()>0 and g[2]==0
    assert not torch.allclose(y[0],run(v,backend='warp')[0])


@pytest.mark.parametrize('implicit',[False,True])
def test_empty_population_and_inference(implicit):
    ctx,p,v,run=case(alias=True);a=run(v)
    with torch.inference_mode():
        for x,y in zip(a,run(v)):close(x,y)
    ctx.query.kinds=ctx.query.kinds[:0];ctx.reference.kinds=ctx.reference.kinds[:0]
    v=tuple(x if k in (8,9) else x[:0] for k,x in enumerate(v));empty=sph.AdjacencyList(None,ctx.adjacency.paddedJ[:0],ctx.adjacency.numNeighbors[:0],ctx.adjacency.edgeOffsets[:0],0,0,numEdges=0)
    y=run(v,adjacency=None if implicit else empty,public=True);assert [tuple(t.shape) for t in y]==[(0,ctx.domain.dim),(0,)]
    assert all(not g.count_nonzero() for g in bars(y,v,tuple(torch.ones_like(t) for t in y)))


def test_efficient_zero_and_frozen_parameters():
    ctx,p,v,run=case();y=run(v);p.cubicVolume=False;p.stateLimiter=3
    seed=tuple(torch._efficientzerotensor(x.shape,device=x.device,dtype=x.dtype) for x in y)
    assert all(not g.count_nonzero() for g in bars(y,v,seed))
    compare(v,run)


def test_public_pair_ratio_restriction_remains_reference_policy():
    ctx,p,v,run=case(alias=True);p.stateLimiter=0
    for backend in ('native','warp'):
        with pytest.raises(ValueError,match='1D limiter'):run(v,backend=backend,public=True)


@pytest.mark.parametrize('row_start',[2,4])
def test_owned_global_self_identity_reverse_jvp(row_start):
    ctx,p,v,run=case();compare(v,run,row_start=row_start)
    assert not torch.equal(run(v)[0],run(v,row_start=row_start)[0])
