"""Conjugate-heating products through Pi and raw/reconstructed velocity factors."""
from dataclasses import replace
from copy import deepcopy
import os
import pytest,torch
import warpSPHCore as sph
from warpSPH.modules.dissipation.wp_dissipation import computeThermalDissipationWarp
from test_nativeConductivityAD import case as conduction_case
from test_nativeDeltaDensityAD import bars,geometry
from test_nativeCRKOperators import fixture
from _liu_contract import close


def case(dim=2,alias=False,correction='all',term=7,kernel=None,policy=0,limiter=0,reconstruct=False,balsara=False,pressure=True,sounds=True,alphas=True):
    ctx,v,states,base=conduction_case(dim,alias,correction,term,kernel,pressure,sounds,alphas);_,e=fixture(dim,sph.get_torch_precision(),equal=alias)
    extra=(e['queryVelocityTensor'],e['referenceVelocityTensor'],torch.linspace(.1,.7,len(v[2]),device=v[0].device,dtype=v[0].dtype),torch.linspace(.2,.8,len(v[3]),device=v[0].device,dtype=v[0].dtype),
        torch.stack((e['queryVelocityTensor'][:,0],e['queryVelocityTensor'][:,0]*.7),1),torch.stack((e['referenceVelocityTensor'][:,0],e['referenceVelocityTensor'][:,0]*.7),1))
    v=(*v,*(x.detach().clone().requires_grad_() for x in extra));p=deepcopy(base.parameters);p.viscosityTerm=term;p.velocityPairPolicy=policy;p.limiterType=limiter;p.riemannReconstruction=reconstruct;p.balsaraPairLimiter=balsara
    p.reconstructionEtaCrit=.25;p.reconstructionEtaFold=.08;p.reconstructionBalsaraPower=1.7;p.monaghanSwitch=False
    def run(values,backend='native',adjacency='fixture',properties=None,parameters=None):
        q,r,d=states(values);a=ctx.adjacency if isinstance(adjacency,str) else adjacency
        if backend=='warp' and isinstance(a,sph.AdjacencyList):a=replace(a,paddedJ=a.paddedJ.to(sph.get_torch_index_dtype()),edgeOffsets=a.edgeOffsets.to(sph.get_torch_offset_dtype()))
        qc=ctx.corrections.crk[0];c=replace(qc,A=values[18],B=values[19],gradA=values[20],gradB=values[21]) if correction in ('crk','all') else None
        volume=correction in ('volume','all');renorm=values[22] if correction in ('renorm','all') else None
        old=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:return computeThermalDissipationWarp(q,ctx.properties if properties is None else properties,d,p if parameters is None else parameters,
            queryEnergies=values[14],referenceEnergies=values[14] if alias else values[15],queryVelocities=values[8],referenceVelocities=values[8] if alias else values[9],queryCs=values[24] if sounds else None,referenceCs=(values[24] if alias else values[25]) if sounds else None,
            queryAlphas=values[26] if alphas else None,referenceAlphas=(values[26] if alias else values[27]) if alphas else None,
            queryPressures=values[28] if pressure else None,referencePressures=(values[28] if alias else values[29]) if pressure else None,
            queryVelocityTensor=values[30],referenceVelocityTensor=values[30] if alias else values[31],queryBalsara=values[32],referenceBalsara=values[32] if alias else values[33],
            queryStateGradients=values[34],referenceStateGradients=values[34] if alias else values[35],
            adjacency=a,referenceParticles=r,queryVolumes=values[16] if volume else None,referenceVolumes=(values[16] if alias else values[17]) if volume else None,crkState=c,renormalizationState=renorm)
        finally:
            if old is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=old
    run.parameters=p
    return ctx,v,states,run


def equation(v,ctx,alias=False,correction='all',p=None):
    dx,r,g,volume,rho,rrho=geometry(v[:24],ctx,alias,correction);dv=v[8][:,None]-(v[8] if alias else v[9])[None]
    if p.velocityPairPolicy==1:dv=dv-.5*(torch.einsum('ncd,njd->njc',v[30],dx)+torch.einsum('jcd,njd->njc',v[30] if alias else v[31],dx))
    assert p.velocityPairPolicy in (0,1)
    ux=(dv*dx).sum(-1);h=v[2][:,None];hj=(v[2] if alias else v[3])[None];hb=.5*(h+hj);rhobar=.5*(rho[:,None]+rrho[None]);ci=v[24][:,None];cj=(v[24] if alias else v[25])[None];alpha=.5*(v[26][:,None]+(v[26] if alias else v[27])[None])
    linear=alpha*p.C_l;quadratic=p.C_q if p.betaMode==1 else alpha*p.C_q
    if p.betaMode!=1 and p.scaleBeta:quadratic=quadratic*linear
    w=ux/(r+1e-14*hb);factor=hb/(float(sph.sphKernel_xi(ctx.properties.kernel.value,ctx.domain.dim)) if p.correctXi else 1)/(r+1e-14*hb)
    term=p.viscosityTerm
    if term in (0,3,10,11):signal=(linear*(ci if term==3 else .5*(ci+cj))-quadratic*w*factor)*factor
    elif term==1:signal=linear*.5*(ci+cj)*factor
    elif term in (4,7):signal=linear*.5*(ci+cj)-quadratic*w
    elif term==5:signal=(ci*ci+quadratic*w*w).sqrt()+(cj*cj+quadratic*w*w).sqrt()-w
    elif term==6:signal=linear*.5*(ci+cj)-.75*quadratic*w
    elif term==8:signal=linear*.5*(ci+cj)-.5*quadratic*w
    else:raise ValueError(term)
    pi=rrho[None]/(rho[:,None] if term==11 else rhobar)*signal
    if p.monaghanSwitch:pi=torch.where(ux>0,torch.zeros_like(pi),pi)
    if p.balsaraPairLimiter:pi=pi*.5*(v[32][:,None]+(v[32] if alias else v[33])[None])
    raw=(((v[8] if alias else v[9])[None]-v[8][:,None])*dx).sum(-1)/(r+1e-14*h)
    speeds=(-ux)/(r+1e-14*h)*raw if p.velocityPairPolicy else raw*raw
    value=-.5*volume*pi*speeds*(g*dx/(r+1e-14*h)[...,None]).sum(-1);topology=torch.zeros_like(r,dtype=torch.bool)
    for i in range(len(v[0])):
        begin=int(ctx.adjacency.edgeOffsets[i]);count=int(ctx.adjacency.numNeighbors[i]);topology[i,ctx.adjacency.paddedJ[begin:begin+count].long()]=True
    return torch.where(topology,value,0).sum(1)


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
@pytest.mark.parametrize('correction',['raw','volume','crk','renorm','all'])
def test_all_viscosity_laws_and_corrections(term,correction):
    ctx,v,states,run=case(1+term%3,correction=correction,term=term);p=run.parameters;p.betaMode=term%2;p.scaleBeta=term%3==0;p.correctXi=term%2==0;p.riemannSolver=term%6;p.monaghanSwitch=term%2==1
    independent=(lambda x:equation(x,ctx,correction=correction,p=p)) if term not in (2,9,12,13,14) else None
    compare(v,run,independent=independent)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('policy',[0,1,3])
def test_actual_reverse_forward_gradcheck(dim,policy):
    ctx,v,states,run=case(dim,policy=policy,balsara=True)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True,atol=3e-5,rtol=1e-3)


@pytest.mark.parametrize('policy',range(5))
@pytest.mark.parametrize('limiter',range(7))
@pytest.mark.parametrize('balsara',[False,True])
def test_reconstruction_policies_limiters_and_pair_factors(policy,limiter,balsara):
    ctx,v,states,run=case(1+limiter%3,policy=policy,limiter=limiter,balsara=balsara);compare(v,run)


@pytest.mark.parametrize('solver',range(6))
@pytest.mark.parametrize('reconstruct',[False,True])
def test_riemann_reconstructed_states(solver,reconstruct):
    ctx,v,states,run=case(1+solver%3,term=13,policy=3,reconstruct=reconstruct);run.parameters.riemannSolver=solver;compare(v,run)


@pytest.mark.parametrize('widths',[(torch.int32,torch.int64),(torch.int64,torch.int32)])
def test_sparse_strided_deterministic_and_metadata(widths):
    ctx,v,states,run=case();a=ctx.adjacency;a.paddedJ=torch.cat((a.paddedJ.new_full((3,),-1),a.paddedJ)).to(widths[0]);a.edgeOffsets=a.edgeOffsets.to(widths[1])+3;a.numNeighbors[2]=0;a.paddedJ[4]=a.paddedJ[5]
    def strided(x):
        z=torch.empty((*x.shape,2),device=x.device,dtype=x.dtype);z[...,0]=x.detach();return z[...,0].requires_grad_()
    v=tuple(strided(x) for x in v);compare(v,run);old=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True);g=[bars(run(v),v,torch.ones_like(v[2])) for _ in range(3)]
        for x,y in zip(g[0],g[-1]):torch.testing.assert_close(x,y,rtol=0,atol=0)
    finally:torch.use_deterministic_algorithms(old)
    y=run(v);a.paddedJ=a.paddedJ.clone()
    with pytest.raises(RuntimeError,match='topology changed'):torch.autograd.grad(y.sum(),v,allow_unused=True)


@pytest.mark.parametrize('dim',[1,2,3])
def test_fixed_prebuilt_and_implicit_grid_products(dim):
    from warpSPHCore.radiusSearch import buildCompactHashMap
    ctx,v,states,run=case(dim);q,r,d=states(v)
    with torch.no_grad():grid=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode)
    compare(v,run,adjacency=grid);compare(v,run,adjacency=None)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('grid',[False,True])
def test_capture_primal_reverse_and_jvp(dim,grid,capture_without_device_gc):
    if os.environ.get('WARPSPH_TEST_DEVICE','cpu')!='cuda':pytest.skip('CUDA execution contract')
    ctx,v,states,run=case(dim)
    if grid:
        from warpSPHCore.radiusSearch import buildCompactHashMap
        q,r,d=states(v)
        with torch.no_grad():fixed=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode)
        original=run;run=lambda values:original(values,adjacency=fixed)
    direction=tuple(x.detach().cos()*(k+1)*.001 for k,x in enumerate(v))
    def outputs():
        y=run(v);g=bars(y,v,torch.ones_like(y))
        with torch.autograd.forward_ad.dual_level():tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction)))).tangent
        return y,*g,tangent
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):outputs()
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=outputs()
    with torch.no_grad():v[8].mul_(1.02);v[10].add_(.03)
    graph.replay();torch.cuda.synchronize()
    for x,y in zip(captured,outputs()):close(x,y)






@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
def test_all_kernel_products(kernel):
    ctx,v,states,run=case(1+list(sph.KernelFunctions).index(kernel)%3,kernel=kernel);compare(v,run)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('support',list(sph.SupportScheme))
def test_support_policies_independent_equation(dim,support):
    ctx,v,states,run=case(dim);ctx.properties=replace(ctx.properties,supportMode=support);compare(v,run,independent=lambda x:equation(x,ctx,p=run.parameters))


@pytest.mark.parametrize('direction',list(sph.OperationDirection))
@pytest.mark.parametrize('calibration',[False,True])
def test_kind_masks_and_normalization(direction,calibration):
    ctx,v,states,run=case(2);ctx.query.kinds[::2]=1;ctx.reference.kinds[::3]=1
    props=replace(ctx.properties,operationMode=direction,calibrateNormalization=calibration,n_h=1.3,positiveDivergence=True)
    compare(v,run,properties=props)



def branch_case(branch,term=7,correction='raw',policy=0):
    ctx,v,states,run=case(2,correction=correction,term=term,policy=policy);ctx.domain.periodic.zero_();a=ctx.adjacency
    with torch.no_grad():
        v[0].zero_();v[1].zero_();v[1][:,0]=.25;v[2].fill_(1);v[3].fill_(1);v[6].fill_(1);v[7].fill_(2);v[8].zero_();v[9].zero_();v[8][:,0]=1
        v[24].fill_(2);v[25].fill_(2);v[26].fill_(1);v[27].fill_(1);v[28].fill_(1);v[29].fill_(2);v[30].fill_(.3);v[31].fill_(.3);v[32].fill_(.2);v[33].fill_(.2)
        a.numNeighbors.zero_();a.numNeighbors[0]=1;a.paddedJ[0]=1
        if branch=='empty':a.numNeighbors.zero_()
        if branch=='masked':ctx.query.kinds[0]=1;ctx.properties=replace(ctx.properties,operationMode=sph.OperationDirection.FluidToFluid)
        if branch=='reference_masked':ctx.reference.kinds[1]=1;ctx.properties=replace(ctx.properties,operationMode=sph.OperationDirection.FluidToFluid)
        if branch=='coincident':v[1][1].zero_()
        if branch=='cutoff':v[1][:,0]=1
        if branch=='outside':v[1][:,0]=1.2
        if branch=='receding':v[8][:,0]=-1
        if branch=='zero_mu':v[8].zero_();v[8][:,1]=1
        if branch=='zero_velocity':v[8].zero_()
        if branch=='zero_alpha':v[26].zero_();v[27].zero_()
        if branch=='zero_pressure':v[29].fill_(1)
        if branch=='zero_volume':v[17].zero_()
    return ctx,v,states,run


@pytest.mark.parametrize('branch',['empty','masked','reference_masked','coincident','cutoff','outside','receding','zero_mu','zero_velocity','zero_alpha','zero_pressure','zero_volume'])
@pytest.mark.parametrize('monaghan',[False,True])
def test_monaghan_gates_and_live_zero_factors(branch,monaghan):
    ctx,v,states,run=branch_case(branch,correction='volume' if branch=='zero_volume' else 'raw');run.parameters.monaghanSwitch=monaghan;compare(v,run)
    y=run(v);g=bars(y,v,torch.ones_like(y))
    if branch in ('empty','masked','reference_masked','coincident','cutoff','outside','zero_mu','zero_velocity','zero_volume') or branch=='receding' and monaghan:assert not y.count_nonzero()
    if branch=='zero_mu':assert not g[0].count_nonzero()
    if branch=='zero_volume':assert g[17].count_nonzero()


def reverse_categories(v,run):
    a=run(v);b=run(v,backend='warp');close(a,b)
    for seed in (torch.ones_like(a),torch.zeros_like(a)):
        ga=bars(run(v),v,seed);gb=bars(run(v,backend='warp'),v,seed)
        for k,(x,y) in enumerate(zip(ga,gb)):
            try:
                close(x,y);assert torch.equal(x.isnan(),y.isnan()) and torch.equal(torch.isposinf(x),torch.isposinf(y)) and torch.equal(torch.isneginf(x),torch.isneginf(y))
            except AssertionError as error:raise AssertionError(f'singular role {k}: {error}') from error


@pytest.mark.parametrize('branch',['zero_query_density','zero_reference_density','zero_mean_density','negative_root','outside_infinite_volume','receding_nan_sound'])
def test_singular_and_masked_arithmetic_categories(branch):
    ctx,v,states,run=branch_case('receding' if branch=='receding_nan_sound' else 'approaching',term=9 if branch=='negative_root' else 7,correction='volume')
    with torch.no_grad():
        if branch=='zero_query_density':v[6].zero_()
        if branch=='zero_reference_density':v[7].zero_()
        if branch=='zero_mean_density':v[7].fill_(-1)
        if branch=='negative_root':v[6].fill_(-3)
        if branch=='outside_infinite_volume':v[1][:,0]=1.2;v[17].fill_(float('inf'))
        if branch=='receding_nan_sound':v[24].fill_(float('nan'));run.parameters.monaghanSwitch=True
    reverse_categories(v,run)


@pytest.mark.parametrize('solver',range(6))
@pytest.mark.parametrize('singular',[False,True])
def test_riemann_zero_jump_and_singular_reverse(solver,singular):
    ctx,v,states,run=branch_case('approaching' if singular else 'zero_velocity',term=13,correction='volume');run.parameters.riemannSolver=solver
    if singular:
        with torch.no_grad():v[6].zero_()
        reverse_categories(v,run)
    else:compare(v,run)


def test_zero_seed_unused_roles_and_float_version_guard():
    ctx,v,states,run=case();y=run(v);g=bars(y,v,torch._efficientzerotensor(y.shape,device=y.device,dtype=y.dtype));assert all(not x.count_nonzero() for x in g)
    g=bars(run(v),v,torch.ones_like(y))
    for k in (4,10,11,14,15,16,23,28,29,30,31,32,33,34,35):assert not g[k].count_nonzero()
    y=run(v)
    with torch.no_grad():v[18].add_(.01)
    with pytest.raises(RuntimeError,match='modified by an inplace operation'):torch.autograd.grad(y.sum(),v,allow_unused=True)


@pytest.mark.parametrize('dim',[1,2,3])
def test_linear_reconstruction_independent_equation(dim):
    ctx,v,states,run=case(dim,policy=1,balsara=True);compare(v,run,independent=lambda x:equation(x,ctx,p=run.parameters))


@pytest.mark.parametrize('pressure',[False,True])
@pytest.mark.parametrize('sounds',[False,True])
@pytest.mark.parametrize('alphas',[False,True])
@pytest.mark.parametrize('term',[9,13])
def test_optional_fields_and_synthesized_pressure(pressure,sounds,alphas,term):
    ctx,v,states,run=case(2,term=term,pressure=pressure,sounds=sounds,alphas=alphas);compare(v,run)


@pytest.mark.parametrize('scenario',[(sph.KernelFunctions.Wendland2,0.),(sph.KernelFunctions.CubicSpline,1e-16),(sph.KernelFunctions.ViscosityKernel,0.),(sph.KernelFunctions.AdhesionKernel,1.),(sph.KernelFunctions.ViscosityKernel,1.2)])
def test_kernel_boundary_reverse_categories(scenario):
    kernel,separation=scenario;ctx,v,states,run=branch_case('approaching',correction='all');ctx.properties=replace(ctx.properties,kernel=kernel)
    with torch.no_grad():v[0].zero_();v[1].zero_();v[1][:,0]=separation
    reverse_categories(v,run)


def test_monaghan_poisoned_reverse_and_selected_forward_map():
    ctx,v,states,run=branch_case('receding',correction='volume');run.parameters.monaghanSwitch=True
    with torch.no_grad():v[24].fill_(float('nan'))
    reverse_categories(v,run)
    with torch.autograd.forward_ad.dual_level():
        values=list(v);values[24]=torch.autograd.forward_ad.make_dual(v[24],torch.ones_like(v[24]));tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(values))).tangent
    assert tangent.isfinite().all() and not tangent.count_nonzero()


def test_heating_sound_speed_feedback_composition():
    ctx,v,states,run=case(2,policy=3,balsara=True)
    def evaluate(values,backend):
        first=run(values,backend=backend);updated=list(values);updated[24]=(values[24]*values[24]+.001*first).sqrt();second=run(tuple(updated),backend=backend)
        return first,values[14]+.001*(first+second)
    a=evaluate(v,'native');b=evaluate(v,'warp')
    for x,y in zip(a,b):close(x,y)
    seed=tuple(torch.linspace(-.2,.8,x.numel(),device=x.device,dtype=x.dtype).reshape(x.shape) for x in a);ga=bars(a,v,seed);gb=bars(b,v,seed)
    for x,y in zip(ga,gb):close(x,y)
    direction=tuple(x.detach().cos()*(k+1)*.001 for k,x in enumerate(v))
    with torch.autograd.forward_ad.dual_level():tangent=tuple(torch.autograd.forward_ad.unpack_dual(x).tangent for x in evaluate(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction)),'native'))
    close(sum((s*t).sum() for s,t in zip(seed,tangent)),sum((g*t).sum() for g,t in zip(ga,direction)))


def test_empty_populations_have_zero_products():
    ctx,v,states,run=case();q,r,d=states(v)
    def empty(st):return replace(st,positions=st.positions[:0],supports=st.supports[:0],masses=st.masses[:0],densities=st.densities[:0],kinds=st.kinds[:0])
    q,r=empty(q),empty(r);adj=sph.AdjacencyList(None,ctx.adjacency.paddedJ[:0],ctx.adjacency.numNeighbors[:0],ctx.adjacency.edgeOffsets[:0],0,0,numEdges=0)
    y=computeThermalDissipationWarp(q,ctx.properties,d,run.parameters,adjacency=adj,referenceParticles=r,queryVelocities=v[8][:0],referenceVelocities=v[9][:0],queryEnergies=v[14][:0],referenceEnergies=v[15][:0])
    assert y.shape==(0,);assert all(not g.count_nonzero() for g in bars(y,v,torch.ones_like(y)))


@pytest.mark.parametrize('dim',[1,2,3])
def test_actual_reconstructed_state_reverse_forward_gradcheck(dim):
    ctx,v,states,run=case(dim,term=13,policy=3,reconstruct=True,balsara=True);run.parameters.riemannSolver=dim-1
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True,atol=3e-5,rtol=1e-3)


@pytest.mark.parametrize('branch',['zero_slopes','tiny_slopes','opposed','tie','zero_balsara','coincident','taper_threshold','outside_support'])
@pytest.mark.parametrize('limiter',[0,5])
def test_reconstruction_guarded_zero_and_tie(branch,limiter):
    ctx,v,states,run=branch_case('approaching',policy=3);p=run.parameters;p.limiterType=limiter;p.reconstructionBalsaraPower=.5
    with torch.no_grad():
        if branch=='zero_slopes':v[30].zero_();v[31].zero_()
        if branch=='tiny_slopes':v[30].fill_(1e-32);v[31].fill_(1e-32)
        if branch=='opposed':v[31].neg_()
        if branch=='tie':v[30].fill_(1);v[31].fill_(1)
        if branch=='zero_balsara':v[32].zero_();v[33].zero_()
        if branch=='coincident':v[1][1].zero_()
        if branch=='taper_threshold':p.reconstructionEtaCrit=.25
        if branch=='outside_support':v[2].fill_(.01);v[3].fill_(.01)
    compare(v,run)



def test_energy_fields_are_validated_but_have_zero_products():
    ctx,v,states,run=case();a=run(v);g=bars(a,v,torch.ones_like(a));assert not g[14].count_nonzero() and not g[15].count_nonzero()
    with torch.no_grad():v[14].fill_(float('nan'));v[15].fill_(float('nan'))
    for backend in ('native','warp'):
        y=run(v,backend=backend);close(a,y);assert y.isfinite().all()
        grad=bars(y,v,torch.ones_like(y));assert not grad[14].count_nonzero() and not grad[15].count_nonzero()
    with torch.autograd.forward_ad.dual_level():
        values=list(v);values[14]=torch.autograd.forward_ad.make_dual(v[14],torch.ones_like(v[14]));tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(values))).tangent
    assert tangent.isfinite().all() and not tangent.count_nonzero()
    values=list(v);values[15]=values[15][:-1]
    with pytest.raises(RuntimeError,match='field shape'):run(tuple(values))


def test_reconstructed_branch_does_not_use_overflowed_raw_square():
    ctx,v,states,run=case(1,policy=1,correction='raw');ctx.domain.periodic.zero_();v=[x.detach() for x in v]
    magnitude=2.**(100 if v[0].dtype==torch.float32 else 600)
    with torch.no_grad():
        v[0].zero_();v[1].fill_(.25);v[2].fill_(1);v[3].fill_(1);v[8].zero_();v[9].fill_(.25*magnitude);v[30].fill_(magnitude);v[31].fill_(magnitude)
        ctx.adjacency.numNeighbors.zero_();ctx.adjacency.numNeighbors[0]=1;ctx.adjacency.paddedJ[0]=1
    assert torch.isinf(v[9][1,0].square());v[8].requires_grad_();v[9].requires_grad_();values=tuple(v)
    a=run(values);b=run(values,backend='warp');close(a,b);assert a.isfinite().all() and not a.count_nonzero()
    ga=torch.autograd.grad(a.sum(),(v[8],v[9]));gb=torch.autograd.grad(b.sum(),(v[8],v[9]))
    for x,y in zip(ga,gb):close(x,y);assert x.isfinite().all() and x.count_nonzero()
    with torch.autograd.forward_ad.dual_level():
        directed=list(values);directed[8]=torch.autograd.forward_ad.make_dual(v[8],torch.ones_like(v[8]));tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(directed))).tangent
    assert tangent.isfinite().all() and tangent.count_nonzero();close(tangent.sum(),ga[0].sum())
