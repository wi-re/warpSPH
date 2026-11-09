"""CompSPH standalone configured-support heating products."""
from dataclasses import replace
from copy import deepcopy
import os
import pytest,torch
import warpSPHCore as sph
from warpSPH.modules.compSPH.dudt import computeCompSPHdudtWarp
from test_nativeHeatingAD import case as heating_case
from test_nativeDeltaDensityAD import bars,geometry
from _liu_contract import close


def case(dim=2,alias=False,correction='all',term=7,kernel=None,pressure=True,sounds=True,alphas=True):
    ctx,v,states,base=heating_case(dim,alias,correction,term,kernel,pressure=pressure,sounds=sounds,alphas=alphas);rc=ctx.corrections.crk[1]
    extras=(torch.linspace(.8,1.2,len(v[2]),device=v[0].device,dtype=v[0].dtype),torch.linspace(.9,1.3,len(v[3]),device=v[0].device,dtype=v[0].dtype),rc.A,rc.B,rc.gradA,rc.gradB)
    v=(*v,*(x.detach().clone().requires_grad_() for x in extras));p=deepcopy(base.parameters)
    def run(values,backend='native',adjacency='fixture',properties=None,parameters=None):
        q,r,d=states(values);a=ctx.adjacency if isinstance(adjacency,str) else adjacency
        if backend=='warp' and isinstance(a,sph.AdjacencyList):a=replace(a,paddedJ=a.paddedJ.to(sph.get_torch_index_dtype()),edgeOffsets=a.edgeOffsets.to(sph.get_torch_offset_dtype()))
        qc=ctx.corrections.crk[0];left=replace(qc,A=values[18],B=values[19],gradA=values[20],gradB=values[21]);right=replace(rc,A=values[38],B=values[39],gradA=values[40],gradB=values[41]);c=(left,right) if correction in ('crk','all') else None
        volume=correction in ('volume','all');renorm=values[22] if correction in ('renorm','all') else None
        omega=(values[36],values[36] if alias else values[37]) if correction in ('omega','all') else None
        old=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:
            y=computeCompSPHdudtWarp(q,ctx.properties if properties is None else properties,d,p if parameters is None else parameters,
                queryEnergies=values[14],referenceEnergies=values[14] if alias else values[15],queryVelocities=values[8],referenceVelocities=values[8] if alias else values[9],
                queryCs=values[24] if sounds else None,referenceCs=(values[24] if alias else values[25]) if sounds else None,queryAlphas=values[26] if alphas else None,referenceAlphas=(values[26] if alias else values[27]) if alphas else None,
                queryPressures=values[28] if pressure else None,referencePressures=(values[28] if alias else values[29]) if pressure else None,
                adjacency=a,referenceParticles=r,queryVolumes=values[16] if volume else None,referenceVolumes=(values[16] if alias else values[17]) if volume else None,crkState=c,renormalizationState=renorm,gradHState=omega)
            return y
        finally:
            if old is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=old
    run.parameters=p
    return ctx,v,states,run


def equation(v,ctx,alias=False,correction='all',p=None):
    dx,r,g,volume,rho,rrho=geometry(v[:24],ctx,alias,correction)
    vi=v[8][:,None];vj=(v[8] if alias else v[9])[None];ux=((vi-vj)*dx).sum(-1);h=v[2][:,None];hj=(v[2] if alias else v[3])[None];hb=.5*(h+hj);rhobar=.5*(rho[:,None]+rrho[None]);ci=v[24][:,None];cj=(v[24] if alias else v[25])[None]
    alpha=.5*(v[26][:,None]+(v[26] if alias else v[27])[None]);linear=alpha*p.C_l;quadratic=p.C_q if p.betaMode==1 else alpha*p.C_q
    if p.betaMode!=1 and p.scaleBeta:quadratic=quadratic*linear
    w=ux/(r+1e-14*hb);factor=hb/(float(sph.sphKernel_xi(ctx.properties.kernel.value,ctx.domain.dim)) if p.correctXi else 1)/(r+1e-14*hb)
    def pi(use_j):
        ownrho=rrho[None] if use_j else rho[:,None];ownc=cj if use_j else ci;term=p.viscosityTerm
        if term in (0,3,10,11):signal=(linear*(ownc if term==3 else .5*(ci+cj))-quadratic*w*factor)*factor
        elif term==1:signal=linear*.5*(ci+cj)*factor
        elif term in (4,7):signal=linear*.5*(ci+cj)-quadratic*w
        elif term==5:signal=(ci*ci+quadratic*w*w).sqrt()+(cj*cj+quadratic*w*w).sqrt()-w
        elif term==6:signal=linear*.5*(ci+cj)-.75*quadratic*w
        elif term==8:signal=linear*.5*(ci+cj)-.5*quadratic*w
        else:raise ValueError(term)
        value=rrho[None]/(ownrho if term==11 else rhobar)*signal
        return torch.where(ux>0,torch.zeros_like(value),value) if p.monaghanSwitch else value
    pii=pi(False)*(rhobar/rho[:,None]);pij=pi(True)*(rhobar/rrho[None]);qi=v[28][:,None]/rho[:,None].square();qj=(v[28] if alias else v[29])[None]/rrho[None].square()
    if correction in ('omega','all'):qi=qi/v[36][:,None];qj=qj/(v[36] if alias else v[37])[None]
    mass=(v[4] if alias else v[5])[None];mu=-ux/(r+1e-14*h)
    dot=((vj-vi)*g).sum(-1);rate=-volume*qi*rrho[None]*dot-.5*volume*pii*mu*dot
    n=len(v[0]);rows=[];cols=[];edges=[]
    for i in range(n):
        begin=int(ctx.adjacency.edgeOffsets[i]);count=int(ctx.adjacency.numNeighbors[i]);rows.extend([i]*count);cols.extend(ctx.adjacency.paddedJ[begin:begin+count].tolist());edges.extend(range(begin,begin+count))
    I=torch.tensor(rows,device=rate.device,dtype=torch.long);J=torch.tensor(cols,device=rate.device,dtype=torch.long)
    return torch.zeros_like(v[2]).index_add(0,I,rate[I,J])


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
def test_actual_reverse_forward_gradcheck(dim,term):
    ctx,v,states,run=case(dim,term=term)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True,atol=3e-5,rtol=1e-3)

@pytest.mark.parametrize('dim',[1,2,3])
def test_actual_scatter_alias_reverse_forward_gradcheck(dim):
    ctx,v,states,run=case(dim,alias=True,correction='raw');ctx.properties=replace(ctx.properties,supportMode=sph.SupportScheme.Scatter)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True,atol=3e-5,rtol=1e-3)

@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
def test_all_kernel_products(kernel):
    ctx,v,states,run=case(1+list(sph.KernelFunctions).index(kernel)%3,kernel=kernel);compare(v,run)

@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('support',list(sph.SupportScheme))
def test_support_policies_and_independent_equation(dim,support):
    ctx,v,states,run=case(dim);ctx.properties=replace(ctx.properties,supportMode=support);compare(v,run,independent=lambda x:equation(x,ctx,p=run.parameters))

@pytest.mark.parametrize('direction',list(sph.OperationDirection))
@pytest.mark.parametrize('calibration',[False,True])
def test_kind_masks_and_normalization(direction,calibration):
    ctx,v,states,run=case();ctx.query.kinds[1]=1;ctx.reference.kinds[3]=1;props=replace(ctx.properties,operationMode=direction,calibrateNormalization=calibration,n_h=1.3,positiveDivergence=True);compare(v,run,properties=props)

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
    with torch.no_grad():v[8].mul_(1.02);v[28].mul_(1.01)
    graph.replay();torch.cuda.synchronize()
    for x,y in zip(captured,outputs()):close(x,y)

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


def test_unused_energies_reference_crk_and_reference_omega():
    ctx,v,states,run=case();y=run(v);compare(v,run)
    for backend in ('native','warp'):
        g=bars(run(v,backend=backend),v,torch.ones_like(y))
        for k in (4,14,15,16,30,31,32,33,34,35,37,38,39,40,41):assert not g[k].count_nonzero()
    with torch.no_grad():
        for k in (14,15,37):v[k].fill_(float('nan'))
    for backend in ('native','warp'):close(run(v,backend=backend),y)
    reverse_categories(v,run)


def test_float_version_guard_and_inherited_adjacency_metadata():
    ctx,v,states,run=case();y=run(v)
    with torch.no_grad():v[18].add_(.01)
    with pytest.raises(RuntimeError,match='modified by an inplace operation'):torch.autograd.grad(y.sum(),v,allow_unused=True)
    for backend in ('native','warp'):
        with pytest.raises(ValueError,match='requires an adjacency'):run(v,backend=backend,adjacency=None)
    for bad in (v[5][:-1],v[5].to(torch.int32)):
        values=list(v);values[5]=bad
        with pytest.raises(RuntimeError,match='reference masses'):run(tuple(values))


def reverse_categories(v,run,**kwargs):
    close(run(v,**kwargs),run(v,backend='warp',**kwargs))
    for constant in (1.,0.):
        a=run(v,**kwargs);b=run(v,backend='warp',**kwargs);seed=torch.full_like(a,constant)
        for k,(x,y) in enumerate(zip(bars(a,v,seed),bars(b,v,seed))):
            try:
                close(x,y);assert torch.equal(x.isnan(),y.isnan()) and torch.equal(torch.isposinf(x),torch.isposinf(y)) and torch.equal(torch.isneginf(x),torch.isneginf(y))
            except AssertionError as error:raise AssertionError(f'singular role {k}: {error}') from error


def branch_case(branch,term=7,correction='raw'):
    from test_nativeCompForceAD import branch_case as force_branch
    ctx,v,states,_=force_branch(branch,term,correction)
    # Reuse the controlled values/topology; the new closure keeps its own
    # context, so copy the branch fixture's mutations into that context.
    target,_,_,run=case(2,correction=correction,term=term)
    target.query.kinds.copy_(ctx.query.kinds);target.reference.kinds.copy_(ctx.reference.kinds);target.domain.periodic.copy_(ctx.domain.periodic);target.properties=ctx.properties
    for name in ('paddedJ','edgeOffsets','numNeighbors'):setattr(target.adjacency,name,getattr(ctx.adjacency,name))
    return target,v,states,run

@pytest.mark.parametrize('branch',['empty','masked','reference_masked','coincident','cutoff','outside','receding','zero_mu','zero_velocity','zero_alpha','zero_pressure','zero_volume'])
@pytest.mark.parametrize('monaghan',[False,True])
def test_zero_factors_monaghan_and_live_pressure_branches(branch,monaghan):
    ctx,v,states,run=branch_case(branch,correction='volume' if branch=='zero_volume' else 'raw');run.parameters.monaghanSwitch=monaghan;compare(v,run)
    y=run(v)
    if branch in ('empty','masked','reference_masked','coincident','cutoff','outside','zero_mu','zero_velocity','zero_volume'):assert not y.count_nonzero()
    if branch=='zero_volume':assert bars(y,v,torch.ones_like(y))[17].count_nonzero()
    if branch=='zero_pressure':assert bars(y,v,torch.ones_like(y))[28].count_nonzero()

@pytest.mark.parametrize('branch',['zero_query_density','zero_reference_density','zero_mean_density','zero_query_omega','zero_reference_omega','outside_infinite_volume','receding_nan_sound'])
def test_singular_unused_fallback_and_reference_pressure_categories(branch):
    ctx,v,states,run=branch_case('receding' if branch=='receding_nan_sound' else 'approaching',correction='all')
    with torch.no_grad():
        if branch=='zero_query_density':v[6].zero_()
        if branch=='zero_reference_density':v[7].zero_()
        if branch=='zero_mean_density':v[7].fill_(-1)
        if branch=='zero_query_omega':v[36].zero_()
        if branch=='zero_reference_omega':v[37].zero_()
        if branch=='outside_infinite_volume':v[1][:,0]=1.2;v[17].fill_(float('inf'))
        if branch=='receding_nan_sound':v[24].fill_(float('nan'));run.parameters.monaghanSwitch=True
    reverse_categories(v,run)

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

@pytest.mark.parametrize('pressure',[False,True])
@pytest.mark.parametrize('sounds',[False,True])
@pytest.mark.parametrize('alphas',[False,True])
@pytest.mark.parametrize('term',[9,13])
def test_optional_fields_and_synthesized_pressure(pressure,sounds,alphas,term):
    ctx,v,states,run=case(2,term=term,pressure=pressure,sounds=sounds,alphas=alphas);compare(v,run)


def test_public_heating_pressure_feedback():
    ctx,v,states,run=case()
    def evaluate(values,backend='native'):
        h=run(values,backend=backend);updated=list(values);updated[28]=values[28]+.0001*values[6].square()*h
        k=run(tuple(updated),backend=backend);return values[14]+.0001*(h+k)
    compare(v,evaluate)


def test_gather_matches_force_predictor_and_other_supports_differ():
    from test_nativeCompForceAD import case as force_case
    ctx,v,states,run=case();force_ctx,_,_,force=force_case();ctx.properties=replace(ctx.properties,supportMode=sph.SupportScheme.Gather)
    # Identical fixture generation is deterministic. Use one common set of
    # values for both public consumers and shared edge ownership.
    force_ctx.adjacency=ctx.adjacency
    for backend in ('native','warp'):
        close(run(v,backend=backend),force(v,backend=backend)[3])
    gather=run(v);scatter=run(v,properties=replace(ctx.properties,supportMode=sph.SupportScheme.Scatter));assert not torch.allclose(gather,scatter,rtol=1e-4,atol=1e-6)



def test_public_state_adapter_feedback_and_empty_population():
    from types import SimpleNamespace
    from warpSPH.modules.compSPH.operators import computeCompSPHdudt
    ctx,v,states,run=case(alias=True,correction='raw')
    def adapter(values,backend='native'):
        q,r,d=states(values);q.velocities=values[8];q.internalEnergies=values[14];q.soundspeeds=values[24];q.alphas=values[26];q.pressures=values[28]
        cfg=SimpleNamespace(kernel=ctx.properties.kernel,domain=d);scheme=SimpleNamespace(diffusionParams=run.parameters)
        old=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:return computeCompSPHdudt(q,cfg,scheme,ctx.adjacency,values[36])
        finally:
            if old is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=old
    compare(v,adapter)
    q,r,d=states(v)
    def empty(st):return replace(st,positions=st.positions[:0],supports=st.supports[:0],masses=st.masses[:0],densities=st.densities[:0],kinds=st.kinds[:0])
    q,r=empty(q),empty(r);adj=sph.AdjacencyList(None,ctx.adjacency.paddedJ[:0],ctx.adjacency.numNeighbors[:0],ctx.adjacency.edgeOffsets[:0],0,0,numEdges=0)
    y=computeCompSPHdudtWarp(q,ctx.properties,d,run.parameters,adjacency=adj,referenceParticles=r,queryEnergies=v[14][:0],referenceEnergies=v[15][:0],queryVelocities=v[8][:0],referenceVelocities=v[9][:0])
    assert y.shape==(0,) and all(not g.count_nonzero() for g in bars(y,v,torch.ones_like(y)))


def test_efficient_zero_seed_and_selected_monaghan_forward():
    ctx,v,states,run=case();y=run(v);g=bars(y,v,torch._efficientzerotensor(y.shape,device=y.device,dtype=y.dtype));assert all(not x.count_nonzero() for x in g)
    ctx,v,states,run=branch_case('receding');run.parameters.monaghanSwitch=True
    with torch.no_grad():v[28].zero_();v[24].fill_(float('nan'))
    close(run(v),torch.zeros_like(v[2]));reverse_categories(v,run)
    directions=tuple(torch.ones_like(x)*.001 for x in v)
    with torch.autograd.forward_ad.dual_level():tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,directions)))).tangent
    # Only pressure, which is live at P=0, contributes to the selected map.
    assert tangent.isfinite().all() and tangent.count_nonzero()


@pytest.mark.parametrize('solver',range(6))
@pytest.mark.parametrize('term',[12,13,14])
@pytest.mark.parametrize('zero_jump',[False,True])
def test_riemann_solvers_and_zero_velocity_jump(solver,term,zero_jump):
    ctx,v,states,run=case(2,term=term);run.parameters.riemannSolver=solver
    if zero_jump:
        with torch.no_grad():v[8].zero_();v[9].zero_()
    compare(v,run)


@pytest.mark.parametrize('zero',['density','omega'])
def test_query_pressure_reverse_is_aggregated_before_singular_division(zero):
    ctx,v,states,run=branch_case('approaching',correction='all')
    # Empty rows still reverse the query pressure calculation. In the live row,
    # one zero-speed pair must not add a spurious 0/0 to the aggregate bar.
    a=ctx.adjacency;a.numNeighbors[0]=2;a.paddedJ[1]=2
    with torch.no_grad():
        v[9][2].copy_(v[8][0])
        if zero=='density':v[6].zero_()
        else:v[36].zero_()
    reverse_categories(v,run)


@pytest.mark.parametrize('chunks',[1,2,4])
def test_owned_rows_heating_primal(chunks,monkeypatch):
    from warpSPHCore.radiusSearch import RowChunkPolicy,buildChunkedVerletList
    from warpSPHCore.radiusSearch.native import radiusSearch
    from test_nativeCompOperators import call
    from test_nativeCRKOperators import fixture
    ctx,e=fixture(2,sph.get_torch_precision(),equal=True);ctx.corrections.crk=None;ctx.corrections.volumes=(None,None)
    ctx=replace(ctx,adjacency=radiusSearch(ctx.query,ctx.domain,mode=sph.SupportScheme.SuperSymmetric,backend='native'));monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    flat=call(ctx,e,heating=True)
    chunked=buildChunkedVerletList(ctx.query,ctx.domain,policy=RowChunkPolicy(edgeBudget=65536,maxRows=(7+chunks-1)//chunks),verletScale=1.,supportMode=sph.SupportScheme.SuperSymmetric,storeI=False)
    close(call(replace(ctx,adjacency=chunked),e,heating=True),flat)


@pytest.mark.parametrize('lanes',[1,2,4,32])
@pytest.mark.parametrize('zero',['density','omega'])
def test_reference_lane_pressure_replay_and_forward_snapshot(lanes,zero):
    from warpSPHCore.autograd import lanes as policy
    ctx,v,states,run=branch_case('approaching',correction='all');previous=policy._override
    with torch.no_grad():v[6 if zero=='density' else 36].zero_()
    try:
        policy.setNeighborLanes(lanes);reverse_categories(v,run)
        a=run(v);b=run(v,backend='warp');policy.setNeighborLanes(32 if lanes==1 else 1)
        for x,y in zip(bars(a,v,torch.ones_like(a)),bars(b,v,torch.ones_like(b))):close(x,y)
    finally:policy.setNeighborLanes(previous)


@pytest.mark.parametrize('correction',['raw','renorm','omega'])
@pytest.mark.parametrize('term',[3,10])
def test_inferred_volume_heating_has_no_reference_density_sensitivity(correction,term):
    """Mass-based work is invariant to rho_j; explicit volume keeps its VJP."""
    ctx,v,_,run=case(1+term%3,correction=correction,term=term)
    y=run(v);g=bars(y,v,torch.ones_like(y))
    torch.testing.assert_close(g[7],torch.zeros_like(g[7]),rtol=0,atol=0 if v[0].dtype==torch.float32 else 5e-10)
    direction=tuple(torch.ones_like(x) if k==7 else torch.zeros_like(x) for k,x in enumerate(v))
    with torch.autograd.forward_ad.dual_level():
        tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,d) for x,d in zip(v,direction)))).tangent
    torch.testing.assert_close(tangent,torch.zeros_like(tangent),rtol=0,atol=0 if v[0].dtype==torch.float32 else 5e-10)
    # Numerically identical volume values represent a different independent
    # input: rho_j must remain differentiable when that volume is supplied.
    _,explicit,_,volume_run=case(1+term%3,correction='volume',term=term)
    explicit=list(explicit);explicit[17]=(explicit[5]/explicit[7]).detach().requires_grad_()
    explicit=tuple(explicit);z=volume_run(explicit)
    assert bars(z,explicit,torch.ones_like(z))[7].abs().max()>1e-3


@pytest.mark.parametrize('branch',['zero_query_density','zero_reference_density','zero_mean_density','zero_query_omega','zero_reference_omega','nan_sound'])
def test_inferred_volume_stabilization_preserves_singular_replay(branch):
    ctx,v,_,run=branch_case('approaching',term=3,correction='omega')
    with torch.no_grad():
        if branch=='zero_query_density':v[6].zero_()
        elif branch=='zero_reference_density':v[7].zero_()
        elif branch=='zero_mean_density':v[7].fill_(-1)
        elif branch=='zero_query_omega':v[36].zero_()
        elif branch=='zero_reference_omega':v[37].zero_()
        else:v[24].fill_(float('nan'))
    reverse_categories(v,run)
