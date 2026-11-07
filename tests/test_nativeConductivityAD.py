"""Thermal-conductivity products and inherited reference branch semantics."""
from dataclasses import replace
from copy import deepcopy
import os
import pytest,torch
import warpSPHCore as sph
from warpSPH.modules.dissipation.wp_conductivity import computeConductivityWarp
from test_nativeDeltaDensityAD import case as density_case,bars,geometry
from test_nativeCRKOperators import fixture
from _liu_contract import close


def case(dim=2,alias=False,correction='all',term=7,kernel=None,pressure=True,sounds=True,alphas=True):
    ctx,v,states,_=density_case(dim,alias,correction,kernel=kernel);_,extras=fixture(dim,sph.get_torch_precision(),equal=alias)
    v=(*v,*(extras[k].detach().clone().requires_grad_() for k in ('queryCs','referenceCs','queryAlphas','referenceAlphas','queryPressures','referencePressures')))
    p=deepcopy(extras['conductivityParams']);p.c_s=1.8;p.Cu_l=.7;p.Cu_q=.9;p.thermalConductivity=.8;p.thermalConductivityTerm=term
    def run(values,backend='native',adjacency='fixture',properties=None,parameters=None,explicit=None,reference_pressure_only=False):
        q,r,d=states(values);a=ctx.adjacency if isinstance(adjacency,str) else adjacency
        if backend=='warp' and isinstance(a,sph.AdjacencyList):a=replace(a,paddedJ=a.paddedJ.to(sph.get_torch_index_dtype()),edgeOffsets=a.edgeOffsets.to(sph.get_torch_offset_dtype()))
        qc=ctx.corrections.crk[0];c=replace(qc,A=values[18],B=values[19],gradA=values[20],gradB=values[21]) if correction in ('crk','all') else None
        volume=correction in ('volume','all');renorm=values[22] if correction in ('renorm','all') else None
        present=pressure if explicit is None else explicit
        old=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:return computeConductivityWarp(q,ctx.properties if properties is None else properties,d,p if parameters is None else parameters,
            queryEnergies=values[14],referenceEnergies=values[14] if alias else values[15],queryVelocities=values[8],referenceVelocities=values[8] if alias else values[9],
            queryCs=values[24] if sounds else None,referenceCs=(values[24] if alias else values[25]) if sounds else None,
            queryAlphas=values[26] if alphas else None,referenceAlphas=(values[26] if alias else values[27]) if alphas else None,
            queryPressures=values[28] if present else None,referencePressures=(values[28] if alias else values[29]) if present or reference_pressure_only else None,
            adjacency=a,referenceParticles=r,queryVolumes=values[16] if volume else None,referenceVolumes=(values[16] if alias else values[17]) if volume else None,crkState=c,renormalizationState=renorm)
        finally:
            if old is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=old
    run.parameters=p
    return ctx,v,states,run


def equation(v,ctx,alias=False,correction='all',term=7,pressure=True,sounds=True,alphas=True,p=None):
    dx,r,g,volume,rho,rrho=geometry(v[:24],ctx,alias,correction);dv=v[8][:,None]-(v[8] if alias else v[9])[None];ux=(dv*dx).sum(-1)
    hi=v[2][:,None];hj=(v[2] if alias else v[3])[None];h=.5*(hi+hj);rhobar=.5*(rho[:,None]+rrho[None])
    ci=v[24][:,None] if sounds else p.c_s;cj=(v[24] if alias else v[25])[None] if sounds else p.c_s;c=.5*(ci+cj)
    alpha=.5*(v[26][:,None]+(v[26] if alias else v[27])[None]) if alphas else 1
    linear=alpha*p.Cu_l;quadratic=p.Cu_q if p.betaMode==1 else alpha*p.Cu_q
    if p.betaMode!=1 and p.scaleBeta:quadratic=quadratic*linear
    w=ux/(r+1e-14*h);factor=h/(float(sph.sphKernel_xi(ctx.properties.kernel.value,ctx.domain.dim)) if p.correctXi else 1)/(r+1e-14*h)
    Pi=v[28][:,None] if pressure else rho[:,None]*ci*ci;Pj=(v[28] if alias else v[29])[None] if pressure else rrho[None]*cj*cj
    if term in (0,3,10,11):signal=linear*(ci if term==3 else c)-quadratic*w*factor;signal=signal*factor
    elif term==1:signal=linear*c*factor
    elif term in (4,7):signal=linear*c-quadratic*w
    elif term==5:signal=(ci*ci+quadratic*w*w).sqrt()+(cj*cj+quadratic*w*w).sqrt()-w
    elif term==6:signal=linear*c-.75*quadratic*w
    elif term==8:signal=linear*c-.5*quadratic*w
    elif term==9:signal=linear*((Pi-Pj).abs()/(rhobar+1e-14*h)).sqrt()
    elif term==14:signal=2*linear*(ci+cj-3*w).clamp_min(0)*torch.where(Pi+Pj>0,(Pi-Pj).abs()/(Pi+Pj),0)
    else:raise ValueError(term)
    value=rrho[None]/(rho[:,None] if term==11 else rhobar)*signal
    ui=v[14][:,None] if pressure else 0;uj=(v[14] if alias else v[15])[None];lap=(g*dx/(r+1e-14*hi)[...,None]).sum(-1)
    topology=torch.zeros_like(r,dtype=torch.bool)
    for i in range(len(v[0])):
        begin=int(ctx.adjacency.edgeOffsets[i]);count=int(ctx.adjacency.numNeighbors[i]);topology[i,ctx.adjacency.paddedJ[begin:begin+count].long()]=True
    return torch.where(topology,-.5*volume*value*(uj-ui)*lap,0).sum(1)*p.thermalConductivity


def compare(v,run,independent=None,**kwargs):
    for weighted in (False,True):
        a=run(v,**kwargs);b=run(v,backend='warp',**kwargs);close(a,b);seed=torch.linspace(-.2,.8,len(a),device=a.device,dtype=a.dtype) if weighted else torch.ones_like(a)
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
def test_all_thermal_laws_and_corrections(term,correction):
    ctx,v,states,run=case(1+term%3,correction=correction,term=term);p=run.parameters;p.betaMode=term%2;p.scaleBeta=term%3==0;p.correctXi=term%2==0;p.riemannSolver=term%6
    independent=(lambda x:equation(x,ctx,correction=correction,term=term,p=p)) if term not in (2,12,13) else None
    compare(v,run,independent=independent)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('term',[7,9,13])
def test_actual_reverse_forward_gradcheck(dim,term):
    ctx,v,states,run=case(dim,term=term)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True,atol=3e-5,rtol=1e-3)


@pytest.mark.parametrize('solver',range(6))
def test_riemann_thermal_signal_solvers(solver):
    ctx,v,states,run=case(1+solver%3,term=13);run.parameters.riemannSolver=solver;compare(v,run)


@pytest.mark.parametrize('pressure',[False,True])
@pytest.mark.parametrize('sounds',[False,True])
@pytest.mark.parametrize('alphas',[False,True])
@pytest.mark.parametrize('term',[0,5,9,14])
def test_optional_fields_and_synthesized_pressure(pressure,sounds,alphas,term):
    ctx,v,states,run=case(2,term=term,pressure=pressure,sounds=sounds,alphas=alphas)
    compare(v,run,independent=lambda x:equation(x,ctx,term=term,pressure=pressure,sounds=sounds,alphas=alphas,p=run.parameters))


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


def test_zero_seed_unused_roles_and_float_version_guard():
    ctx,v,states,run=case();y=run(v);g=bars(y,v,torch._efficientzerotensor(y.shape,device=y.device,dtype=y.dtype));assert all(not x.count_nonzero() for x in g)
    g=bars(run(v),v,torch.ones_like(y))
    for k in (4,5,10,11,16,23,28,29):assert not g[k].count_nonzero()
    y=run(v)
    with torch.no_grad():v[18].add_(.01)
    with pytest.raises(RuntimeError,match='modified by an inplace operation'):torch.autograd.grad(y.sum(),v,allow_unused=True)


def test_query_energy_pressure_gate_and_reference_pressure_only():
    ctx,v,states,run=case(2,pressure=False,term=9);compare(v,run,reference_pressure_only=True)
    g=bars(run(v),v,torch.ones_like(v[2]));assert not g[14].count_nonzero() and g[15].count_nonzero()
    with torch.no_grad():v[14].fill_(float('nan'));v[28].fill_(float('nan'));v[29].fill_(float('nan'))
    for backend in ('native','warp'):assert run(v,backend=backend,reference_pressure_only=True).isfinite().all()


def test_zero_conductivity_early_return_has_inherited_detached_zero(monkeypatch):
    ctx,v,states,run=case();q,r,d=states(v);run.parameters.thermalConductivity=0
    from warpSPH.modules.dissipation.native import nt_rates
    monkeypatch.setattr(nt_rates,'_conduction',lambda *a:pytest.fail('disabled conductivity dispatched'))
    y=computeConductivityWarp(q,ctx.properties,d,run.parameters,queryEnergies=None,queryVelocities=None)
    assert not y.requires_grad and not y.count_nonzero()
    with torch.autograd.forward_ad.dual_level():
        q=replace(q,densities=torch.autograd.forward_ad.make_dual(q.densities,torch.ones_like(q.densities)))
        assert torch.autograd.forward_ad.unpack_dual(computeConductivityWarp(q,ctx.properties,d,run.parameters)).tangent is None


def test_unused_reconstruction_and_monaghan_controls():
    ctx,v,states,run=case();a=run(v);p=deepcopy(run.parameters);p.velocityPairPolicy=3;p.riemannReconstruction=True;p.balsaraPairLimiter=True;p.monaghanSwitch=not p.monaghanSwitch
    close(a,run(v,parameters=p));compare(v,run,parameters=p)


def test_energy_feedback_composition():
    ctx,v,states,run=case(2)
    def evaluate(values,backend):
        first=run(values,backend=backend);updated=list(values);updated[14]=values[14]+.001*first;second=run(tuple(updated),backend=backend)
        return first,values[14]+.001*(first+second)
    a=evaluate(v,'native');b=evaluate(v,'warp')
    for x,y in zip(a,b):close(x,y)
    seed=tuple(torch.linspace(-.2,.8,x.numel(),device=x.device,dtype=x.dtype).reshape(x.shape) for x in a)
    ga=bars(a,v,seed);gb=bars(b,v,seed)
    for x,y in zip(ga,gb):close(x,y)
    direction=tuple(x.detach().cos()*(k+1)*.001 for k,x in enumerate(v))
    with torch.autograd.forward_ad.dual_level():tangent=tuple(torch.autograd.forward_ad.unpack_dual(x).tangent for x in evaluate(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction)),'native'))
    close(sum((s*t).sum() for s,t in zip(seed,tangent)),sum((g*t).sum() for g,t in zip(ga,direction)))


def branch_case(branch,term=7,correction='raw'):
    ctx,v,states,run=case(2,correction=correction,term=term);ctx.domain.periodic.zero_();a=ctx.adjacency
    with torch.no_grad():
        v[0].zero_();v[1].zero_();v[1][:,0]=.25;v[2].fill_(1);v[3].fill_(1);v[6].fill_(1);v[7].fill_(2);v[8].zero_();v[9].zero_();v[8][:,0]=1
        v[14].fill_(1);v[15].fill_(2);v[24].fill_(2);v[25].fill_(2);v[26].fill_(1);v[27].fill_(1);v[28].fill_(1);v[29].fill_(2)
        a.numNeighbors.zero_();a.numNeighbors[0]=1;a.paddedJ[0]=1
        if branch=='empty':a.numNeighbors.zero_()
        if branch=='masked':ctx.query.kinds[0]=1;ctx.properties=replace(ctx.properties,operationMode=sph.OperationDirection.FluidToFluid)
        if branch=='reference_masked':ctx.reference.kinds[1]=1;ctx.properties=replace(ctx.properties,operationMode=sph.OperationDirection.FluidToFluid)
        if branch=='coincident':v[1][1].zero_()
        if branch=='cutoff':v[1][:,0]=1
        if branch=='outside':v[1][:,0]=1.2
        if branch=='receding':v[8][:,0]=-1
        if branch=='zero_mu':v[8].zero_();v[8][:,1]=1
        if branch=='zero_energy':v[15].fill_(1)
        if branch=='zero_pressure':v[29].fill_(1)
        if branch=='zero_alpha':v[26].zero_();v[27].zero_()
        if branch=='zero_volume':v[17].zero_()
    return ctx,v,states,run


@pytest.mark.parametrize('branch',['empty','masked','reference_masked','coincident','cutoff','outside','receding','zero_mu','zero_energy','zero_pressure','zero_alpha','zero_volume'])
@pytest.mark.parametrize('term',[7,9,12,14])
def test_branch_boundaries_and_live_zero_factors(branch,term):
    ctx,v,states,run=branch_case(branch,term,correction='volume' if branch=='zero_volume' else 'raw');compare(v,run)
    y=run(v);g=bars(y,v,torch.ones_like(y))
    if branch in ('empty','masked','reference_masked','coincident','cutoff','outside','zero_energy','zero_volume') or branch=='zero_pressure' and term in (9,14):assert not y.count_nonzero()
    if branch=='zero_energy':assert g[15].count_nonzero()
    if branch=='zero_volume':assert g[17].count_nonzero()
    if branch=='zero_pressure' and term==9:assert not g[28].count_nonzero() and not g[29].count_nonzero()


def reverse_categories(v,run):
    a=run(v);b=run(v,backend='warp');close(a,b)
    for seed in (torch.ones_like(a),torch.zeros_like(a)):
        ga=bars(run(v),v,seed);gb=bars(run(v,backend='warp'),v,seed)
        for k,(x,y) in enumerate(zip(ga,gb)):
            try:
                close(x,y);assert torch.equal(x.isnan(),y.isnan()) and torch.equal(torch.isposinf(x),torch.isposinf(y)) and torch.equal(torch.isneginf(x),torch.isneginf(y))
            except AssertionError as error:raise AssertionError(f'singular role {k}: {error}') from error


@pytest.mark.parametrize('branch',['zero_query_density','zero_reference_density','zero_mean_density','negative_root','unused_nan_velocity','outside_infinite_volume'])
def test_singular_and_unused_arithmetic_categories(branch):
    term=9 if branch in ('negative_root','unused_nan_velocity') else 7
    ctx,v,states,run=branch_case('approaching',term,correction='volume')
    with torch.no_grad():
        if branch=='zero_query_density':v[6].zero_()
        if branch=='zero_reference_density':v[7].zero_()
        if branch=='zero_mean_density':v[7].fill_(-1)
        if branch=='negative_root':v[6].fill_(-3)
        if branch=='unused_nan_velocity':v[8].fill_(float('nan'))
        if branch=='outside_infinite_volume':v[1][:,0]=1.2;v[17].fill_(float('inf'))
    reverse_categories(v,run)


@pytest.mark.parametrize('kernel',[sph.KernelFunctions.Wendland2,sph.KernelFunctions.Poly6,sph.KernelFunctions.CubicSpline,sph.KernelFunctions.QuarticSpline,sph.KernelFunctions.Spiky])
@pytest.mark.parametrize('boundary',['coincident','cutoff'])
def test_kernel_boundary_reverse_categories(kernel,boundary):
    ctx,v,states,run=branch_case(boundary);props=replace(ctx.properties,kernel=kernel);original=run
    reverse_categories(v,lambda values,backend='native':original(values,backend,properties=props))


def test_empty_populations_have_zero_products():
    ctx,v,states,run=case();q,r,d=states(v)
    def empty(st):return replace(st,positions=st.positions[:0],supports=st.supports[:0],masses=st.masses[:0],densities=st.densities[:0],kinds=st.kinds[:0])
    q,r=empty(q),empty(r);adj=sph.AdjacencyList(None,ctx.adjacency.paddedJ[:0],ctx.adjacency.numNeighbors[:0],ctx.adjacency.edgeOffsets[:0],0,0,numEdges=0)
    y=computeConductivityWarp(q,ctx.properties,d,run.parameters,adjacency=adj,referenceParticles=r,queryVelocities=v[8][:0],referenceVelocities=v[9][:0],queryEnergies=v[14][:0],referenceEnergies=v[15][:0])
    assert y.shape==(0,);assert all(not g.count_nonzero() for g in bars(y,v,torch.ones_like(y)))


@pytest.mark.parametrize('term',[0,5,12])
@pytest.mark.parametrize('beta',[0,1])
@pytest.mark.parametrize('scaled',[False,True])
@pytest.mark.parametrize('xi',[False,True])
def test_coefficient_policies(term,beta,scaled,xi):
    ctx,v,states,run=case(2,term=term);p=run.parameters;p.betaMode=beta;p.scaleBeta=scaled;p.correctXi=xi;compare(v,run)


@pytest.mark.parametrize('solver',range(6))
def test_riemann_zero_velocity_jump(solver):
    ctx,v,states,run=branch_case('zero_mu',term=13);run.parameters.riemannSolver=solver
    with torch.no_grad():v[8].zero_();v[9].zero_()
    compare(v,run);assert not run(v).count_nonzero()


def test_supplied_volume_fallback_reverse_and_selected_jvp():
    ctx,v,states,run=branch_case('approaching',correction='volume')
    with torch.no_grad():v[7].zero_()
    reverse_categories(v,run)
    with torch.autograd.forward_ad.dual_level():
        values=list(v);values[7]=torch.autograd.forward_ad.make_dual(v[7],torch.ones_like(v[7]));tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(values))).tangent
    assert tangent.isfinite().all() and tangent.count_nonzero()


def test_resident_optional_state_matches_explicit_fields():
    ctx,v,states,run=case();q,r,d=states(v);a=run(v)
    for state,vel,energy,cs,alpha,P in ((q,8,14,24,26,28),(r,9,15,25,27,29)):
        state.velocities=v[vel];state.internalEnergies=v[energy];state.soundspeeds=v[cs];state.alphas=v[alpha];state.pressures=v[P]
    qc=ctx.corrections.crk[0];crk=replace(qc,A=v[18],B=v[19],gradA=v[20],gradB=v[21])
    y=computeConductivityWarp(q,ctx.properties,d,run.parameters,referenceParticles=r,adjacency=ctx.adjacency,queryVolumes=v[16],referenceVolumes=v[17],crkState=crk,renormalizationState=v[22]);close(a,y)
    for x,z in zip(bars(a,v,torch.ones_like(a)),bars(y,v,torch.ones_like(y))):close(x,z)


@pytest.mark.parametrize('solver',range(6))
def test_riemann_singular_reverse_categories(solver):
    ctx,v,states,run=branch_case('approaching',term=13,correction='volume');run.parameters.riemannSolver=solver
    with torch.no_grad():v[6].zero_()
    reverse_categories(v,run)
