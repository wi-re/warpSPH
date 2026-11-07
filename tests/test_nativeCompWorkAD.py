"""CompSPH direct compatible returned-rate AD and ancillary work stores products."""
from dataclasses import replace
from copy import deepcopy
import os
import pytest,torch
import warpSPHCore as sph
from warpSPH.modules.compSPH.work import _SPEC
from warpSPH.modules.compSPH.native.nt_comp import native_spec
from warpSPHCore.autograd.operator_spec import launchOperator
from test_nativeHeatingAD import case as heating_case
from test_nativeCompForceAD import equation as force_equation
from test_nativeDeltaDensityAD import bars,geometry
from _liu_contract import close


def case(dim=2,alias=False,correction='all',term=7,kernel=None,pressure=True,sounds=True,alphas=True):
    ctx,v,states,base=heating_case(dim,alias,correction,term,kernel,pressure=pressure,sounds=sounds,alphas=alphas);rc=ctx.corrections.crk[1]
    extras=(torch.linspace(.8,1.2,len(v[2]),device=v[0].device,dtype=v[0].dtype),torch.linspace(.9,1.3,len(v[3]),device=v[0].device,dtype=v[0].dtype),rc.A,rc.B,rc.gradA,rc.gradB)
    v=(*v,*(x.detach().clone().requires_grad_() for x in extras));nr=len(v[3]);D=dim;capacity=ctx.adjacency.paddedJ.numel()
    half=(torch.arange(nr*D,device=v[0].device,dtype=v[0].dtype).reshape(nr,D)*.17).sin()+.1
    final=(torch.arange(nr*D,device=v[0].device,dtype=v[0].dtype).reshape(nr,D)*.23).cos()-.2
    extra=(half,final,v[0].new_tensor([.002]),v[0].new_full((capacity,D),.13))
    v=(*v,*(x.detach().clone().requires_grad_() for x in extra));p=deepcopy(base.parameters)
    def run(values,backend='native',adjacency='fixture',properties=None,parameters=None,reduce=True,add=False,weight=.7,gamma=5/3,row_start=None,work=None):
        q,r,d=states(values);a=ctx.adjacency if isinstance(adjacency,str) else adjacency
        if backend=='warp' and isinstance(a,sph.AdjacencyList):a=replace(a,paddedJ=a.paddedJ.to(sph.get_torch_index_dtype()),edgeOffsets=a.edgeOffsets.to(sph.get_torch_offset_dtype()))
        qc=ctx.corrections.crk[0];left=replace(qc,A=values[18],B=values[19],gradA=values[20],gradB=values[21]);right=replace(rc,A=values[38],B=values[39],gradA=values[40],gradB=values[41]);c=(left,right) if correction in ('crk','all') else None
        volume=correction in ('volume','all');renorm=values[22] if correction in ('renorm','all') else None
        omega=(values[36],values[36] if alias else values[37]) if correction in ('omega','all') else None
        old=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:
            cctx=replace(ctx,query=q,reference=r,domain=d,adjacency=a,properties=ctx.properties if properties is None else properties,
                corrections=sph.Corrections(volumes=(values[16],values[16] if alias else values[17]) if volume else (None,None),crk=c,renorm=renorm,gradH=omega))
            y=launchOperator(native_spec(_SPEC,1) if backend=='native' else _SPEC,cctx,
                queryEnergies=values[14],referenceEnergies=values[14] if alias else values[15],queryVelocities=values[8],referenceVelocities=values[8] if alias else values[9],
                queryCs=values[24] if sounds else values[0].new_empty(1),referenceCs=(values[24] if alias else values[25]) if sounds else values[0].new_empty(1),individualCs=sounds,
                queryAlphas=values[26] if alphas else values[0].new_empty(1),referenceAlphas=(values[26] if alias else values[27]) if alphas else values[0].new_empty(1),viscositySwitch=alphas,
                queryPressures=values[28],referencePressures=values[28] if alias else values[29],explicitPressure=pressure,
                conductivityParams=p if parameters is None else parameters,calculateDudt=False,retainPairs=False,
                half=values[42],finalHalf=values[43],dt=values[44],gamma=sph.scalar_t(gamma),weight=sph.scalar_t(weight),add=add,reduce=reduce,work=values[45] if work is None else work,rowStart=(0 if alias else 2) if row_start is None else row_start)
            return y
        finally:
            if old is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=old
    run.parameters=p;run.context=ctx;run.alias=alias;run.states=states
    return ctx,v,states,run



def equation(v,ctx,alias=False,correction='all',p=None,reduce=True,weight=.7,gamma=5/3,row_start=None):
    _,pp,pv=force_equation(v[:42],ctx,alias,correction,p,heating=False);start=(0 if alias else 2) if row_start is None else row_start
    rows=[];cols=[];edges=[]
    for i in range(len(v[0])):
        begin=int(ctx.adjacency.edgeOffsets[i]);count=int(ctx.adjacency.numNeighbors[i]);rows.extend([i]*count);cols.extend(ctx.adjacency.paddedJ[begin:begin+count].tolist());edges.extend(range(begin,begin+count))
    I=torch.tensor(rows,device=v[0].device,dtype=torch.long);J=torch.tensor(cols,device=v[0].device,dtype=torch.long);E=torch.tensor(edges,device=v[0].device,dtype=torch.long)
    pair=pp[E]+pv[E];estimated=v[4][I]*((v[42][J]-v[42][I+start])*pair).sum(-1)*v[44][0]
    si=v[28][I]/v[6][I].pow(gamma);sj=(v[28] if alias else v[29])[J]/(v[6] if alias else v[7])[J].pow(gamma)
    lo=torch.minimum(si.abs(),sj.abs());hi=torch.maximum(si.abs(),sj.abs());same=(si-sj).abs()==0
    low=((estimated>=0)&(si>=sj))|((estimated<0)&(si<sj));high=((estimated>=0)&(si<sj))|((estimated<0)&(si>=sj))
    fraction=torch.where((~same)&low,lo/(lo+hi+1e-14),torch.where((~same)&(~low)&high,hi/(lo+hi+1e-14),.5)).clamp(0,1)
    weighted=weight*(fraction[:,None]*pair)
    if not reduce:return torch.zeros_like(v[2])+v[0].unsqueeze(0)[:0].sum()
    energy=((v[43][J]-v[43][I+start])*weighted).sum(-1)
    return torch.zeros_like(v[2]).index_add(0,I,energy)


def compare(v,run,independent=None,**kwargs):
    for weighted in (False,True):
        a=run(v,**kwargs);b=run(v,backend='warp',**kwargs);close(a,b);seed=torch.linspace(-.2,.8,a.numel(),device=a.device,dtype=a.dtype).reshape(a.shape) if weighted else torch.ones_like(a)
        ga=bars(a,v,seed);gb=bars(b,v,seed)
        for k,(x,y) in enumerate(zip(ga,gb)):
            try:close(x,y)
            except AssertionError as error:raise AssertionError(f'gradient role {k}: {error}') from error
        assert all(torch.isfinite(x).all() for x in (*ga,*gb,a,b))
        if independent is not None:
            iv=tuple(x.detach().double().requires_grad_() for x in v) if v[0].dtype==torch.float32 else v;z=independent(iv);close(a,z.to(a.dtype));gz=bars(z,iv,seed.to(z.dtype))
            for x,y in zip(ga,gz):close(x,y.to(x.dtype))
        direction=tuple(x.detach().cos()*(k+1)*.001 for k,x in enumerate(v))
        with torch.autograd.forward_ad.dual_level():tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction)),**kwargs)).tangent
        close((tangent*seed).sum(),sum((g*t).sum() for g,t in zip(ga,direction)))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('alias',[False,True])
def test_scalar_weighted_reverse_jvp_and_aliases(dim,alias):
    ctx,v,states,run=case(dim,alias);compare(v,run,independent=lambda x:equation(x,ctx,alias,p=run.parameters))



@pytest.mark.parametrize('term',range(15))
@pytest.mark.parametrize('correction',['raw','volume','crk','renorm','omega','all'])
def test_all_pi_models_and_corrections(term,correction):
    ctx,v,states,run=case(1+term%3,correction=correction,term=term);p=run.parameters;p.betaMode=term%2;p.scaleBeta=term%3==0;p.correctXi=term%2==0;p.riemannSolver=term%6;p.monaghanSwitch=term%2==1
    independent=(lambda x:equation(x,ctx,correction=correction,p=p)) if term not in (2,9,12,13,14) else None
    compare(v,run,independent=independent)

@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('term',[0,7,13])
def test_actual_reduced_rate_reverse_forward_gradcheck(dim,term):
    ctx,v,states,run=case(dim,term=term)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True,atol=3e-5,rtol=1e-3)

@pytest.mark.parametrize('dim',[1,2,3])
def test_actual_alias_reverse_forward_gradcheck(dim):
    ctx,v,states,run=case(dim,alias=True,correction='raw')
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True,atol=3e-5,rtol=1e-3)

@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
def test_all_kernel_products(kernel):
    ctx,v,states,run=case(1+list(sph.KernelFunctions).index(kernel)%3,kernel=kernel);compare(v,run)

@pytest.mark.parametrize('support',list(sph.SupportScheme))
def test_force_support_policy_remains_mean(support):
    ctx,v,states,run=case();props=replace(ctx.properties,supportMode=support);close(run(v),run(v,properties=props));compare(v,run,properties=props)

@pytest.mark.parametrize('direction',list(sph.OperationDirection))
@pytest.mark.parametrize('calibration',[False,True])
def test_work_ignores_kind_masks_but_honors_calibration(direction,calibration):
    ctx,v,states,run=case();ctx.query.kinds[1]=1;ctx.reference.kinds[3]=1;props=replace(ctx.properties,operationMode=direction,calibrateNormalization=calibration,n_h=1.3);compare(v,run,properties=props)

@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('add',[False,True])
def test_ancillary_work_stores_are_outside_returned_rate_ad(dim,add):
    ctx,v,states,run=case(dim);a=tuple(x.detach().clone().requires_grad_() for x in v);b=tuple(x.detach().clone().requires_grad_() for x in v)
    ya=run(a,reduce=False,add=add);yb=run(b,backend='warp',reduce=False,add=add)
    close(ya,yb);close(a[45],b[45]);assert not ya.count_nonzero() and a[45].is_leaf
    for x,y in zip(bars(ya,a,torch.ones_like(ya)),bars(yb,b,torch.ones_like(yb))):close(x,y);assert not x.count_nonzero()
    # The mutated input still has its original Torch leaf identity. Its sum
    # has no returned-rate graph back to positions, matching the Warp wrapper.
    gx,gw=torch.autograd.grad(a[45].sum(),(a[0],a[45]),allow_unused=True);assert gx is None;close(gw,torch.ones_like(gw))
    compare(v,run,reduce=False,add=add)

@pytest.mark.parametrize('dim',[1,2,3])
def test_capture_primal_reverse_and_jvp(dim,capture_without_device_gc):
    if os.environ.get('WARPSPH_TEST_DEVICE','cpu')!='cuda':pytest.skip('CUDA execution contract')
    ctx,v,states,run=case(dim);direction=tuple(x.detach().cos()*(k+1)*.001 for k,x in enumerate(v))
    def outputs():
        y=run(v);g=bars(y,v,torch.ones_like(y))
        with torch.autograd.forward_ad.dual_level():tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,d) for x,d in zip(v,direction)))).tangent
        return y,*g,tangent
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):outputs()
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=outputs()
    with torch.no_grad():v[8].mul_(1.02);v[43].mul_(1.01)
    graph.replay();torch.cuda.synchronize()
    for x,y in zip(captured,outputs()):close(x,y)

@pytest.mark.parametrize('widths',[(torch.int32,torch.int64),(torch.int64,torch.int32)])
def test_sparse_strided_deterministic_and_topology(widths):
    ctx,v,states,run=case();a=ctx.adjacency;a.paddedJ=torch.cat((a.paddedJ.new_full((3,),-1),a.paddedJ)).to(widths[0]);a.edgeOffsets=a.edgeOffsets.to(widths[1])+3;a.numNeighbors[2]=0;a.paddedJ[4]=a.paddedJ[5]
    def strided(x):
        z=torch.empty((*x.shape,2),device=x.device,dtype=x.dtype);z[...,0]=x.detach();return z[...,0].requires_grad_()
    v=tuple(strided(x) if k!=45 else x for k,x in enumerate(v));compare(v,run);old=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True);g=[bars(run(v),v,torch.ones_like(v[2])) for _ in range(3)]
        for x,y in zip(g[0],g[-1]):torch.testing.assert_close(x,y,rtol=0,atol=0)
    finally:torch.use_deterministic_algorithms(old)
    y=run(v);a.paddedJ=a.paddedJ.clone()
    with pytest.raises(RuntimeError,match='topology changed'):torch.autograd.grad(y.sum(),v,allow_unused=True)


def test_unused_inputs_zero_seed_and_float_version_guard():
    ctx,v,states,run=case();y=run(v);g=bars(y,v,torch._efficientzerotensor(y.shape,device=y.device,dtype=y.dtype));assert all(not x.count_nonzero() for x in g)
    g=bars(run(v),v,torch.ones_like(y))
    for k in (4,10,11,14,15,16,23,30,31,32,33,34,35,38,39,40,41,42,44,45):assert not g[k].count_nonzero()
    with torch.no_grad():v[14].fill_(float('nan'));v[15].fill_(float('nan'));v[45].fill_(float('nan'))
    for backend in ('native','warp'):close(run(v,backend=backend),y)
    y=run(v)
    with torch.no_grad():v[43].add_(.01)
    with pytest.raises(RuntimeError,match='modified by an inplace operation'):torch.autograd.grad(y.sum(),v,allow_unused=True)

@pytest.mark.parametrize('solver',range(6))
@pytest.mark.parametrize('term',[12,13,14])
def test_riemann_solvers(solver,term):
    ctx,v,states,run=case(2,term=term);run.parameters.riemannSolver=solver;compare(v,run)


@pytest.mark.parametrize('term',[9,13])
@pytest.mark.parametrize('sounds',[False,True])
@pytest.mark.parametrize('alphas',[False,True])
def test_synthesized_pi_pressure_keeps_force_partition_pressures(term,sounds,alphas):
    ctx,v,states,run=case(2,term=term,pressure=False,sounds=sounds,alphas=alphas);compare(v,run)



def branch_case(branch,term=7,correction='raw'):
    from test_nativeCompForceAD import branch_case as force_branch
    source,base,states,_=force_branch(branch,term,correction);target,v,_,run=case(2,correction=correction,term=term)
    target.query.kinds.copy_(source.query.kinds);target.reference.kinds.copy_(source.reference.kinds);target.domain.periodic.copy_(source.domain.periodic);target.properties=source.properties
    for name in ('paddedJ','edgeOffsets','numNeighbors'):setattr(target.adjacency,name,getattr(source.adjacency,name))
    return target,(*base,*v[42:]),states,run


def reverse_categories(v,run,**kwargs):
    close(run(v,**kwargs),run(v,backend='warp',**kwargs))
    for constant in (1.,0.):
        a=run(v,**kwargs);b=run(v,backend='warp',**kwargs);seed=torch.full_like(a,constant)
        for k,(x,y) in enumerate(zip(bars(a,v,seed),bars(b,v,seed))):
            try:
                close(x,y);assert torch.equal(x.isnan(),y.isnan()) and torch.equal(torch.isposinf(x),torch.isposinf(y)) and torch.equal(torch.isneginf(x),torch.isneginf(y))
            except AssertionError as error:raise AssertionError(f'singular role {k}: {error}') from error


@pytest.mark.parametrize('branch',['empty','masked','reference_masked','coincident','cutoff','outside','receding','zero_mu','zero_velocity','zero_alpha','zero_pressure','zero_volume'])
@pytest.mark.parametrize('monaghan',[False,True])
def test_zero_factors_monaghan_and_live_pressure_branches(branch,monaghan):
    ctx,v,states,run=branch_case(branch,correction='volume' if branch=='zero_volume' else 'raw');run.parameters.monaghanSwitch=monaghan;compare(v,run)
    y=run(v)
    if branch in ('empty','coincident','cutoff','outside'):assert not y.count_nonzero()
    if branch in ('masked','reference_masked'):assert y.count_nonzero()
    if branch=='zero_volume':assert bars(y,v,torch.ones_like(y))[17].count_nonzero()


@pytest.mark.parametrize('branch',['final_equal','half_equal','zero_dt','negative_dt','zero_query_mass','zero_reference_mass','zero_weight','negative_weight'])
def test_work_partition_zero_and_signed_factors(branch):
    ctx,v,states,run=branch_case('approaching');kwargs={}
    with torch.no_grad():
        if branch=='final_equal':v[43].zero_()
        if branch=='half_equal':v[42].zero_()
        if branch=='zero_dt':v[44].zero_()
        if branch=='negative_dt':v[44].neg_()
        if branch=='zero_query_mass':v[4].zero_()
        if branch=='zero_reference_mass':v[5].zero_()
    if branch=='zero_weight':kwargs['weight']=0.
    if branch=='negative_weight':kwargs['weight']=-.7
    compare(v,run,**kwargs);y=run(v,**kwargs)
    if branch in ('final_equal','zero_reference_mass','zero_weight'):assert not y.count_nonzero()
    if branch=='final_equal':assert bars(y,v,torch.ones_like(y))[43].count_nonzero()
    if branch=='zero_reference_mass':assert bars(y,v,torch.ones_like(y))[5].count_nonzero()


@pytest.mark.parametrize('entropy',['query_low','reference_low','equal','query_zero','reference_zero','negative_query','negative_reference'])
@pytest.mark.parametrize('sign',[-1,1])
def test_entropy_partition_branch_derivatives(entropy,sign):
    ctx,v,states,run=branch_case('approaching')
    with torch.no_grad():
        v[6].fill_(1);v[7].fill_(1);v[28].fill_(1);v[29].fill_(2);v[42].zero_();v[42][1,0]=sign
        if entropy=='query_low':v[28].fill_(.3)
        if entropy=='reference_low':v[29].fill_(.3)
        if entropy=='equal':v[29].fill_(1)
        if entropy=='query_zero':v[28].zero_()
        if entropy=='reference_zero':v[29].zero_()
        if entropy=='negative_query':v[28].fill_(-1)
        if entropy=='negative_reference':v[29].fill_(-2)
    compare(v,run)


@pytest.mark.parametrize('branch',['zero_query_density','zero_reference_density','zero_mean_density','zero_query_omega','zero_reference_omega','outside_infinite_volume','receding_nan_sound'])
@pytest.mark.parametrize('reduce',[False,True])
def test_singular_reduced_and_ancillary_reverse_categories(branch,reduce):
    ctx,v,states,run=branch_case('receding' if branch=='receding_nan_sound' else 'approaching',correction='all')
    with torch.no_grad():
        if branch=='zero_query_density':v[6].zero_()
        if branch=='zero_reference_density':v[7].zero_()
        if branch=='zero_mean_density':v[7].fill_(-1)
        if branch=='zero_query_omega':v[36].zero_()
        if branch=='zero_reference_omega':v[37].zero_()
        if branch=='outside_infinite_volume':v[1][:,0]=1.2;v[17].fill_(float('inf'))
        if branch=='receding_nan_sound':v[24].fill_(float('nan'));run.parameters.monaghanSwitch=True
    reverse_categories(v,run,reduce=reduce)


@pytest.mark.parametrize('scenario',[(sph.KernelFunctions.Wendland2,0.),(sph.KernelFunctions.CubicSpline,1e-16),(sph.KernelFunctions.ViscosityKernel,0.),(sph.KernelFunctions.AdhesionKernel,1.),(sph.KernelFunctions.ViscosityKernel,1.2)])
def test_kernel_boundary_reverse_categories(scenario):
    kernel,separation=scenario;ctx,v,states,run=branch_case('approaching',correction='all');ctx.properties=replace(ctx.properties,kernel=kernel)
    with torch.no_grad():v[0].zero_();v[1].zero_();v[1][:,0]=separation
    reverse_categories(v,run)


@pytest.mark.parametrize('solver',range(6))
@pytest.mark.parametrize('density',['zero_query','zero_mean'])
def test_riemann_density_correction_singular_and_zero_branches(solver,density):
    ctx,v,states,run=branch_case('approaching',term=13,correction='all');run.parameters.riemannSolver=solver
    with torch.no_grad():
        if density=='zero_query':v[6].zero_()
        else:v[7].fill_(-1)
    reverse_categories(v,run)


def test_padding_empty_rows_and_ignored_masks_preserve_work_storage():
    ctx,v,states,run=case();a=ctx.adjacency;a.paddedJ=torch.cat((a.paddedJ.new_full((3,),-1),a.paddedJ,a.paddedJ.new_full((2,),-1)));a.edgeOffsets+=3;a.numNeighbors[2]=0;ctx.query.kinds.fill_(1);ctx.reference.kinds.fill_(1)
    buffers=[v[0].new_full((a.paddedJ.numel(),ctx.domain.dim),.13) for _ in range(2)]
    for backend,work in zip(('native','warp'),buffers):
        y=run(v,backend=backend,reduce=False,work=work,properties=replace(ctx.properties,operationMode=sph.OperationDirection.FluidToFluid));assert not y.count_nonzero()
        assert torch.equal(work[:3],torch.full_like(work[:3],.13)) and torch.equal(work[-2:],torch.full_like(work[-2:],.13))
        start=int(a.edgeOffsets[2]);assert torch.equal(work[start:start+11],torch.full_like(work[start:start+11],.13))
    close(*buffers);assert not torch.equal(buffers[0][3],torch.full_like(buffers[0][3],.13))
    for start in (-1,len(v[3])-len(v[0])+1):
        with pytest.raises(RuntimeError,match='row range'):run(v,row_start=start)
    wrong=list(v);wrong[5]=v[5][:-1]
    with pytest.raises(RuntimeError,match='reference masses'):run(tuple(wrong))


def test_public_replay_rate_composition_and_routing_guard():
    from types import SimpleNamespace
    from warpSPH.modules.compSPH.work import accumulateCompWork,useRecomputedWork
    from warpSPH.modules.compSPH.pairWork import PairWork
    from warpSPH.enumTypes import EnergyScheme
    ctx,v,states,run=case(alias=True,correction='raw')
    def evaluate(values,backend='native'):
        q,r,d=states(values);q.velocities=values[8];q.internalEnergies=values[14];q.soundspeeds=values[24];q.alphas=values[26];q.pressures=values[28]
        dt=values[44][0];pw=PairWork(weights=(.7,),halfVelocity=values[43]+dt*values[8]);system=SimpleNamespace(pairWork=pw)
        cfg=SimpleNamespace(kernel=ctx.properties.kernel,domain=d);scheme=SimpleNamespace(diffusionParams=run.parameters,gamma=5/3,compatibleEnergy=True,energyScheme=EnergyScheme.CRK)
        assert not useRecomputedWork(system,q,scheme,None,0)
        old=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:accumulateCompWork(system,q,SimpleNamespace(dvdt=q.velocities.cos()),cfg,scheme,ctx.adjacency,None,0,dt)
        finally:
            if old is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=old
        return values[14]+dt*pw.deltaU
    compare(v,evaluate)


def test_selected_monaghan_forward_stays_finite_with_unused_nan_sound():
    ctx,v,states,run=branch_case('receding');run.parameters.monaghanSwitch=True
    with torch.no_grad():v[24].fill_(float('nan'))
    reverse_categories(v,run);directions=tuple(torch.ones_like(x)*.001 for x in v)
    with torch.autograd.forward_ad.dual_level():tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,directions)))).tangent
    assert tangent.isfinite().all() and tangent.count_nonzero()


def test_empty_populations_have_zero_returned_rate_products():
    ctx,v,states,run=case();q,r,d=states(v)
    def empty(st):return replace(st,positions=st.positions[:0],supports=st.supports[:0],masses=st.masses[:0],densities=st.densities[:0],kinds=st.kinds[:0])
    q,r=empty(q),empty(r);a=sph.AdjacencyList(None,ctx.adjacency.paddedJ[:0],ctx.adjacency.numNeighbors[:0],ctx.adjacency.edgeOffsets[:0],0,0,numEdges=0)
    c=replace(ctx,query=q,reference=r,domain=d,adjacency=a,corrections=sph.Corrections())
    y=launchOperator(native_spec(_SPEC,1),c,queryVelocities=v[8][:0],referenceVelocities=v[9][:0],queryEnergies=v[14][:0],referenceEnergies=v[15][:0],individualCs=True,queryCs=v[24][:0],referenceCs=v[25][:0],viscositySwitch=True,queryAlphas=v[26][:0],referenceAlphas=v[27][:0],explicitPressure=True,queryPressures=v[28][:0],referencePressures=v[29][:0],conductivityParams=run.parameters,calculateDudt=False,retainPairs=False,half=v[42][:0],finalHalf=v[43][:0],dt=v[44],gamma=sph.scalar_t(5/3),weight=sph.scalar_t(.7),add=False,reduce=True,work=v[45],rowStart=0)
    assert y.shape==(0,) and all(not g.count_nonzero() for g in bars(y,v,torch.ones_like(y)))


@pytest.mark.parametrize('dim',[1,2,3])
def test_capture_ancillary_overwrite_primal_reverse_and_jvp(dim,capture_without_device_gc):
    if os.environ.get('WARPSPH_TEST_DEVICE','cpu')!='cuda':pytest.skip('CUDA execution contract')
    ctx,v,states,run=case(dim);direction=tuple(x.detach().cos()*(k+1)*.001 for k,x in enumerate(v))
    def outputs():
        y=run(v,reduce=False);g=bars(y,v,torch.ones_like(y))
        with torch.autograd.forward_ad.dual_level():tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,d) for x,d in zip(v,direction)),reduce=False)).tangent
        return y,*g,tangent,v[45].clone()
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):outputs()
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=outputs()
    before=v[45].clone()
    with torch.no_grad():v[8].mul_(1.02)
    graph.replay();torch.cuda.synchronize();assert not torch.equal(v[45],before)
    for x,y in zip(captured,outputs()):close(x,y)
