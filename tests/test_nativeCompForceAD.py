"""CompSPH force, retained pair outputs and gather predictor products."""
from dataclasses import replace
from copy import deepcopy
import os
import pytest,torch
import warpSPHCore as sph
from warpSPH.modules.compSPH.accel import computeCompSPHAccelWarp
from test_nativeHeatingAD import case as heating_case
from test_nativeDeltaDensityAD import bars,geometry
from _liu_contract import close


def case(dim=2,alias=False,correction='all',term=7,kernel=None,pressure=True,sounds=True,alphas=True):
    ctx,v,states,base=heating_case(dim,alias,correction,term,kernel,pressure=pressure,sounds=sounds,alphas=alphas);rc=ctx.corrections.crk[1]
    extras=(torch.linspace(.8,1.2,len(v[2]),device=v[0].device,dtype=v[0].dtype),torch.linspace(.9,1.3,len(v[3]),device=v[0].device,dtype=v[0].dtype),rc.A,rc.B,rc.gradA,rc.gradB)
    v=(*v,*(x.detach().clone().requires_grad_() for x in extras));p=deepcopy(base.parameters)
    def run(values,backend='native',adjacency='fixture',properties=None,parameters=None,heating=True,retain=True,scratch=False):
        q,r,d=states(values);a=ctx.adjacency if isinstance(adjacency,str) else adjacency
        if backend=='warp' and isinstance(a,sph.AdjacencyList):a=replace(a,paddedJ=a.paddedJ.to(sph.get_torch_index_dtype()),edgeOffsets=a.edgeOffsets.to(sph.get_torch_offset_dtype()))
        qc=ctx.corrections.crk[0];left=replace(qc,A=values[18],B=values[19],gradA=values[20],gradB=values[21]);right=replace(rc,A=values[38],B=values[39],gradA=values[40],gradB=values[41]);c=(left,right) if correction in ('crk','all') else None
        volume=correction in ('volume','all');renorm=values[22] if correction in ('renorm','all') else None
        omega=(values[36],values[36] if alias else values[37]) if correction in ('omega','all') else None
        old=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:
            y=computeCompSPHAccelWarp(q,ctx.properties if properties is None else properties,d,p if parameters is None else parameters,
                queryEnergies=values[14],referenceEnergies=values[14] if alias else values[15],queryVelocities=values[8],referenceVelocities=values[8] if alias else values[9],
                queryCs=values[24] if sounds else None,referenceCs=(values[24] if alias else values[25]) if sounds else None,queryAlphas=values[26] if alphas else None,referenceAlphas=(values[26] if alias else values[27]) if alphas else None,
                queryPressures=values[28] if pressure else None,referencePressures=(values[28] if alias else values[29]) if pressure else None,
                adjacency=a,referenceParticles=r,queryVolumes=values[16] if volume else None,referenceVolumes=(values[16] if alias else values[17]) if volume else None,crkState=c,renormalizationState=renorm,gradHState=omega,returnDudt=heating,retainPairs=retain)
            return y if retain or scratch else (y[0],y[3]) if heating else (y[0],)
        finally:
            if old is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=old
    run.parameters=p;run.roundoff=(ctx,alias,correction,pressure,sounds,alphas,p)
    return ctx,v,states,run


def equation(v,ctx,alias=False,correction='all',p=None,heating=True,retain=True):
    gather=replace(ctx,properties=replace(ctx.properties,supportMode=sph.SupportScheme.Gather));scatter=replace(ctx,properties=replace(ctx.properties,supportMode=sph.SupportScheme.Scatter))
    dx,r,gi,volume,rho,rrho=geometry(v[:24],gather,alias,correction);_,_,gj,_,_,_=geometry(v[:24],scatter,alias,correction);gm=.5*(gi+gj)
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
    ap=-(qi[...,None]*gm+qj[...,None]*gm)*mass[...,None];av=-.5*(pii[...,None]*gm+pij[...,None]*gm)*volume[...,None]*mu[...,None]
    dot=((vj-vi)*gi).sum(-1);rate=-volume*qi*rrho[None]*dot-.5*volume*pii*mu*dot if heating else torch.zeros_like(r)
    n=len(v[0]);rows=[];cols=[];edges=[]
    for i in range(n):
        begin=int(ctx.adjacency.edgeOffsets[i]);count=int(ctx.adjacency.numNeighbors[i]);rows.extend([i]*count);cols.extend(ctx.adjacency.paddedJ[begin:begin+count].tolist());edges.extend(range(begin,begin+count))
    I=torch.tensor(rows,device=ap.device,dtype=torch.long);J=torch.tensor(cols,device=ap.device,dtype=torch.long);E=torch.tensor(edges,device=ap.device,dtype=torch.long);capacity=ctx.adjacency.paddedJ.numel()
    pairp=ap[I,J];pairv=av[I,J];accel=torch.zeros_like(v[0]).index_add(0,I,pairp+pairv);heat=torch.zeros_like(v[2]).index_add(0,I,rate[I,J])
    if not retain:return (accel,heat) if heating else (accel,)
    pp=torch.zeros((capacity,ctx.domain.dim),device=ap.device,dtype=ap.dtype).index_copy(0,E,pairp);pv=torch.zeros_like(pp).index_copy(0,E,pairv)
    return (accel,pp,pv,heat) if heating else (accel,pp,pv)


def compare(v,run,independent=None,**kwargs):
    config=getattr(run,'roundoff',None)
    bounded=(config is not None and not kwargs and v[0].dtype==torch.float32 and config[0].domain.dim==3 and config[0].properties.kernel.value==42
        and not config[0].properties.calibrateNormalization and config[1:6]==(False,'all',True,True,True) and config[6].viscosityTerm==7)
    for weighted in (False,True):
        a=run(v,**kwargs);b=run(v,backend='warp',**kwargs)
        for x,y in zip(a,b):close(x,y)
        seed=tuple(torch.linspace(-.2,.8,x.numel(),device=x.device,dtype=x.dtype).reshape(x.shape) if weighted else torch.ones_like(x) for x in a)
        ga=bars(a,v,seed);gb=bars(b,v,seed)
        for k,(x,y) in enumerate(zip(ga,gb)):
            if bounded and k==3:continue
            try:close(x,y)
            except AssertionError as error:raise AssertionError(f'gradient role {k}: {error}') from error
        assert all(x.isfinite().all() for x in (*a,*b,*ga,*gb))
        if bounded:
            from _comp_force_adhesion_interval import assert_support_products
            center,bound,budget=assert_support_products(v,config[0],seed,config[6],ga[3],gb[3])
            missed=(ga[3]-gb[3]).abs()>4e-5*(1+gb[3].abs())
            # A dropped support derivative must still fail at every component
            # whose direct comparison requires the conditioned bound.
            if missed.any():assert bool((center[missed].abs()>bound[missed]).all())
            iv=tuple(x.detach().double().requires_grad_() for x in v);parameters=deepcopy(config[6])
            parameters.C_l=float(v[0].new_tensor(parameters.C_l).cpu());parameters.C_q=float(v[0].new_tensor(parameters.C_q).cpu())
            z=run(iv,parameters=parameters);gz=bars(z,iv,tuple(t.double() for t in seed))[3]
            # C_d is a frozen FP32 constant in the interval computation.
            scale=.007/float(v[0].new_tensor(.007).cpu())
            torch.testing.assert_close(gz,center*scale,rtol=5e-10,atol=5e-10)
        if independent is not None:
            iv=tuple(x.detach().double().requires_grad_() for x in v) if v[0].dtype==torch.float32 else v;z=independent(iv)
            for x,y in zip(a,z):close(x,y.to(x.dtype))
            gz=bars(z,iv,tuple(s.to(z[0].dtype) for s in seed))
            for k,(x,y) in enumerate(zip(ga,gz)):
                try:close(x,y.to(x.dtype))
                except AssertionError as error:raise AssertionError(f'independent role {k}: {error}') from error
        direction=tuple(x.detach().cos()*(k+1)*.001 for k,x in enumerate(v))
        with torch.autograd.forward_ad.dual_level():tangent=tuple(torch.autograd.forward_ad.unpack_dual(x).tangent for x in run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction)),**kwargs))
        close(sum((t*s).sum() for t,s in zip(tangent,seed)),sum((g*t).sum() for g,t in zip(ga,direction)))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('alias',[False,True])
@pytest.mark.parametrize('heating',[False,True])
def test_scalar_weighted_all_outputs_reverse_jvp_and_aliases(dim,alias,heating):
    ctx,v,states,run=case(dim,alias);compare(v,run,independent=lambda x:equation(x,ctx,alias,p=run.parameters,heating=heating),heating=heating)


@pytest.mark.parametrize('term',range(15))
@pytest.mark.parametrize('correction',['raw','volume','crk','renorm','omega','all'])
def test_all_pi_models_and_corrections(term,correction):
    ctx,v,states,run=case(1+term%3,correction=correction,term=term);p=run.parameters;p.betaMode=term%2;p.scaleBeta=term%3==0;p.correctXi=term%2==0;p.riemannSolver=term%6;p.monaghanSwitch=term%2==1
    independent=(lambda x:equation(x,ctx,correction=correction,p=p)) if term not in (2,9,12,13,14) else None
    compare(v,run,independent=independent)


@pytest.mark.parametrize('term,correction',[(11,'raw'),(11,'renorm'),(1,'crk')])
def test_conditioned_warp_force_pullback_has_independent_accuracy(term,correction):
    # Native/reference agreement alone hid a reference-side FP32 error after
    # cancellation of large pair cotangents. Check Warp against the equation
    # directly, at the same rounded inputs and unchanged tolerance.
    ctx,v,_,run=case(1+term%3,term=term,correction=correction)
    if v[0].dtype!=torch.float32:pytest.skip('FP32 intermediate-precision regression')
    p=run.parameters;p.betaMode=term%2;p.scaleBeta=term%3==0;p.correctXi=term%2==0;p.riemannSolver=term%6;p.monaghanSwitch=term%2==1
    for weighted in (False,True):
        y=run(v,backend='warp');iv=tuple(x.detach().double().requires_grad_() for x in v)
        z=equation(iv,ctx,correction=correction,p=p)
        seed=tuple(torch.linspace(-.2,.8,t.numel(),device=t.device,dtype=t.dtype).reshape(t.shape) if weighted else torch.ones_like(t) for t in y)
        for actual,expected in zip(bars(y,v,seed),bars(z,iv,tuple(t.double() for t in seed))):close(actual,expected.to(actual.dtype))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('term',[1,11])
def test_inverse_radius_force_native_products_in_all_dimensions(dim,term):
    # This independent path also runs in an installation with no Warp package.
    ctx,v,_,run=case(dim,term=term,correction='all')
    for weighted in (False,True):
        y=run(v);iv=tuple(x.detach().double().requires_grad_() for x in v) if v[0].dtype==torch.float32 else v
        z=equation(iv,ctx,p=run.parameters)
        for actual,expected in zip(y,z):close(actual,expected.to(actual.dtype))
        seed=tuple(torch.linspace(-.2,.8,t.numel(),device=t.device,dtype=t.dtype).reshape(t.shape) if weighted else torch.ones_like(t) for t in y)
        gy=bars(y,v,seed);gz=bars(z,iv,tuple(t.to(z[0].dtype) for t in seed))
        for actual,expected in zip(gy,gz):close(actual,expected.to(actual.dtype))
        direction=tuple(x.detach().cos()*(k+1)*.001 for k,x in enumerate(v))
        with torch.autograd.forward_ad.dual_level():
            tangent=tuple(torch.autograd.forward_ad.unpack_dual(t).tangent for t in run(tuple(torch.autograd.forward_ad.make_dual(x,d) for x,d in zip(v,direction))))
        close(sum((t*b).sum() for t,b in zip(tangent,seed)),sum((g*d).sum() for g,d in zip(gy,direction)))


def test_inverse_radius_force_native_products_near_origin_threshold():
    ctx,v,_,run=case(3,term=11,correction='raw')
    if v[0].dtype!=torch.float32:pytest.skip('FP32 threshold-rounding regression')
    ctx.domain.periodic.zero_();a=ctx.adjacency
    displacement=v[0].new_tensor([9.325096471002325e-6,-6.011327400301525e-7,3.561069206625689e-6])
    # The stored FP32 and wider norms straddle the declared q<epsilon branch.
    assert displacement.norm()/100>=displacement.new_tensor(1e-7)
    assert displacement.double().norm()/100<1e-7
    with torch.no_grad():
        v[0].zero_();v[1].zero_();v[1][1]=-displacement
        v[2].fill_(100);v[3].fill_(100);v[4].fill_(1);v[5].fill_(1);v[6].fill_(1);v[7].fill_(1)
        v[8].zero_();v[9].zero_();v[8][:,0]=1
        v[24].fill_(1);v[25].fill_(1);v[26].fill_(1);v[27].fill_(1);v[28].zero_();v[29].zero_()
        a.numNeighbors.zero_();a.numNeighbors[0]=1;a.paddedJ[0]=1
    run.parameters.monaghanSwitch=False
    y=run(v);z=equation(v,ctx,correction='raw',p=run.parameters)
    gy=bars(y,v,tuple(torch.ones_like(t) for t in y));gz=bars(z,v,tuple(torch.ones_like(t) for t in z))
    # Use the FP32 declared Hessian here: the FP64 equation intentionally
    # selects the other side of this non-smooth regularization threshold.
    for role in (0,1):close(gy[role],gz[role])


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('term',[0,7,13])
def test_actual_all_output_reverse_forward_gradcheck(dim,term):
    ctx,v,states,run=case(dim,term=term)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True,atol=3e-5,rtol=1e-3)


@pytest.mark.parametrize('output',range(4))
def test_each_output_has_its_own_cotangent(output):
    ctx,v,states,run=case();a=run(v)[output];b=run(v,backend='warp')[output];seed=torch.linspace(-.2,.8,a.numel(),device=a.device,dtype=a.dtype).reshape(a.shape)
    for x,y in zip(bars(a,v,seed),bars(b,v,seed)):close(x,y)


@pytest.mark.parametrize('heating',[False,True])
def test_unretained_scratch_does_not_contribute_to_products(heating):
    ctx,v,states,run=case();compare(v,run,heating=heating,retain=False,independent=lambda x:equation(x,ctx,p=run.parameters,heating=heating,retain=False))
    y=run(v,heating=heating,retain=False,scratch=True);g=bars((y[1],y[2]),v,(torch.ones_like(y[1]),torch.ones_like(y[2])));assert all(not x.count_nonzero() for x in g)


@pytest.mark.parametrize('widths',[(torch.int32,torch.int64),(torch.int64,torch.int32)])
def test_sparse_strided_deterministic_and_metadata(widths):
    ctx,v,states,run=case();a=ctx.adjacency;a.paddedJ=torch.cat((a.paddedJ.new_full((3,),-1),a.paddedJ)).to(widths[0]);a.edgeOffsets=a.edgeOffsets.to(widths[1])+3;a.numNeighbors[2]=0;a.paddedJ[4]=a.paddedJ[5]
    def strided(x):
        z=torch.empty((*x.shape,2),device=x.device,dtype=x.dtype);z[...,0]=x.detach();return z[...,0].requires_grad_()
    v=tuple(strided(x) for x in v);compare(v,run,retain=False);old=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True);g=[bars(run(v,retain=False),v,(torch.ones_like(v[0]),torch.ones_like(v[2]))) for _ in range(3)]
        for x,y in zip(g[0],g[-1]):torch.testing.assert_close(x,y,rtol=0,atol=0)
    finally:torch.use_deterministic_algorithms(old)
    y=run(v,retain=False);a.paddedJ=a.paddedJ.clone()
    with pytest.raises(RuntimeError,match='topology changed'):torch.autograd.grad(sum(t.sum() for t in y),v,allow_unused=True)


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
def test_all_kernel_products(kernel):
    ctx,v,states,run=case(1+list(sph.KernelFunctions).index(kernel)%3,kernel=kernel);compare(v,run)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('support',list(sph.SupportScheme))
def test_support_policies_preserve_mean_force_and_gather_predictor(dim,support):
    ctx,v,states,run=case(dim);ctx.properties=replace(ctx.properties,supportMode=support);compare(v,run,independent=lambda x:equation(x,ctx,p=run.parameters))


@pytest.mark.parametrize('direction',list(sph.OperationDirection))
@pytest.mark.parametrize('calibration',[False,True])
def test_kind_masks_and_normalization(direction,calibration):
    ctx,v,states,run=case(2);ctx.query.kinds[::2]=1;ctx.reference.kinds[::3]=1
    props=replace(ctx.properties,operationMode=direction,calibrateNormalization=calibration,n_h=1.3,positiveDivergence=True);compare(v,run,properties=props,retain=False)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('retain',[False,True])
@pytest.mark.parametrize('term',[7,1,11])
def test_capture_primal_reverse_and_jvp(dim,retain,term,capture_without_device_gc):
    if os.environ.get('WARPSPH_TEST_DEVICE','cpu')!='cuda':pytest.skip('CUDA execution contract')
    ctx,v,states,run=case(dim,term=term);direction=tuple(x.detach().cos()*(k+1)*.001 for k,x in enumerate(v))
    def outputs():
        y=run(v,retain=retain);g=bars(y,v,tuple(torch.ones_like(t) for t in y))
        with torch.autograd.forward_ad.dual_level():tangent=tuple(torch.autograd.forward_ad.unpack_dual(t).tangent for t in run(tuple(torch.autograd.forward_ad.make_dual(x,d) for x,d in zip(v,direction)),retain=retain))
        return *y,*g,*tangent
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):outputs()
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=outputs()
    with torch.no_grad():v[8].mul_(1.02);v[28].mul_(1.01)
    graph.replay();torch.cuda.synchronize()
    for x,y in zip(captured,outputs()):close(x,y)


def test_unused_roles_nan_energies_zero_seed_and_float_version_guard():
    ctx,v,states,run=case();y=run(v);g=bars(y,v,tuple(torch._efficientzerotensor(t.shape,device=t.device,dtype=t.dtype) for t in y));assert all(not x.count_nonzero() for x in g)
    g=bars(run(v),v,tuple(torch.ones_like(t) for t in y))
    for k in (4,10,11,14,15,16,23,30,31,32,33,34,35,38,39,40,41):assert not g[k].count_nonzero()
    with torch.no_grad():v[14].fill_(float('nan'));v[15].fill_(float('nan'))
    for backend in ('native','warp'):
        z=run(v,backend=backend)
        for x,t in zip(y,z):close(x,t)
        grad=bars(z,v,tuple(torch.ones_like(t) for t in z));assert not grad[14].count_nonzero() and not grad[15].count_nonzero()
    z=run(v)
    with torch.no_grad():v[18].add_(.01)
    with pytest.raises(RuntimeError,match='modified by an inplace operation'):torch.autograd.grad(z[0].sum(),v,allow_unused=True)


@pytest.mark.parametrize('dim',[1,2,3])
def test_actual_alias_unretained_reverse_forward_gradcheck(dim):
    ctx,v,states,run=case(dim,alias=True,correction='raw')
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x,retain=False),v,fast_mode=True,check_forward_ad=True,atol=3e-5,rtol=1e-3)


def test_inherited_csr_requirement_and_mass_metadata():
    ctx,v,states,run=case()
    for backend in ('native','warp'):
        with pytest.raises(ValueError,match='requires an adjacency'):run(v,backend=backend,adjacency=None)
    for bad in (v[5][:-1],v[5].to(torch.int32)):
        values=list(v);values[5]=bad
        with pytest.raises(RuntimeError,match='reference masses'):run(tuple(values))


def branch_case(branch,term=7,correction='raw'):
    ctx,v,states,run=case(2,correction=correction,term=term);ctx.domain.periodic.zero_();a=ctx.adjacency
    with torch.no_grad():
        v[0].zero_();v[1].zero_();v[1][:,0]=.25;v[2].fill_(1);v[3].fill_(1);v[4].fill_(1);v[5].fill_(1);v[6].fill_(1);v[7].fill_(2);v[8].zero_();v[9].zero_();v[8][:,0]=1
        v[24].fill_(2);v[25].fill_(2);v[26].fill_(1);v[27].fill_(1);v[28].fill_(1);v[29].fill_(2);v[36].fill_(1);v[37].fill_(1)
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
        if branch=='zero_pressure':v[28].zero_();v[29].zero_()
        if branch=='zero_volume':v[17].zero_()
    return ctx,v,states,run


@pytest.mark.parametrize('branch',['empty','masked','reference_masked','coincident','cutoff','outside','receding','zero_mu','zero_velocity','zero_alpha','zero_pressure','zero_volume'])
@pytest.mark.parametrize('monaghan',[False,True])
def test_zero_factors_monaghan_and_live_pressure_branches(branch,monaghan):
    ctx,v,states,run=branch_case(branch,correction='volume' if branch=='zero_volume' else 'raw');run.parameters.monaghanSwitch=monaghan;compare(v,run,retain=False)
    y=run(v,retain=False)
    if branch in ('empty','masked','reference_masked','coincident','cutoff','outside'):assert all(not x.count_nonzero() for x in y)
    if branch in ('zero_mu','zero_velocity'):assert not y[1].count_nonzero() and y[0].count_nonzero()
    if branch=='zero_volume':
        assert y[0].count_nonzero() and not y[1].count_nonzero();g=bars(y,v,tuple(torch.ones_like(t) for t in y));assert g[17].count_nonzero()
    if branch=='zero_pressure':
        pair=run(v)[1];g=bars(pair,v,torch.ones_like(pair));assert g[28].count_nonzero() and g[29].count_nonzero()


def reverse_categories(v,run,**kwargs):
    a=run(v,**kwargs);b=run(v,backend='warp',**kwargs)
    for x,y in zip(a,b):close(x,y)
    seeds=[tuple(torch.full_like(t,constant) for t in a) for constant in (1.,0.)]
    seeds.extend(tuple(torch.ones_like(t) if k==selected else torch.zeros_like(t) for k,t in enumerate(a)) for selected in range(len(a)))
    for seed in seeds:
        ga=bars(run(v,**kwargs),v,seed);gb=bars(run(v,backend='warp',**kwargs),v,seed)
        for k,(x,y) in enumerate(zip(ga,gb)):
            try:
                close(x,y);assert torch.equal(x.isnan(),y.isnan()) and torch.equal(torch.isposinf(x),torch.isposinf(y)) and torch.equal(torch.isneginf(x),torch.isneginf(y))
            except AssertionError as error:raise AssertionError(f'singular role {k}: {error}') from error


@pytest.mark.parametrize('branch',['zero_query_density','zero_reference_density','zero_mean_density','zero_query_omega','zero_reference_omega','outside_infinite_volume','receding_nan_sound'])
def test_singular_vector_and_unused_fallback_categories(branch):
    ctx,v,states,run=branch_case('receding' if branch=='receding_nan_sound' else 'approaching',correction='all')
    with torch.no_grad():
        if branch=='zero_query_density':v[6].zero_()
        if branch=='zero_reference_density':v[7].zero_()
        if branch=='zero_mean_density':v[7].fill_(-1)
        if branch=='zero_query_omega':v[36].zero_()
        if branch=='zero_reference_omega':v[37].zero_()
        if branch=='outside_infinite_volume':v[1][:,0]=1.2;v[17].fill_(float('inf'))
        if branch=='receding_nan_sound':v[24].fill_(float('nan'));run.parameters.monaghanSwitch=True
    reverse_categories(v,run,retain=False)


@pytest.mark.parametrize('scenario',[(sph.KernelFunctions.Wendland2,0.),(sph.KernelFunctions.CubicSpline,1e-16),(sph.KernelFunctions.ViscosityKernel,0.),(sph.KernelFunctions.AdhesionKernel,1.),(sph.KernelFunctions.ViscosityKernel,1.2)])
def test_kernel_boundary_reverse_categories(scenario):
    kernel,separation=scenario;ctx,v,states,run=branch_case('approaching',correction='all');ctx.properties=replace(ctx.properties,kernel=kernel)
    with torch.no_grad():v[0].zero_();v[1].zero_();v[1][:,0]=separation
    reverse_categories(v,run,retain=False)


def test_retained_padding_and_masked_edge_cotangents_are_ignored():
    ctx,v,states,run=case();a=ctx.adjacency;a.paddedJ=torch.cat((a.paddedJ.new_full((3,),-1),a.paddedJ));a.edgeOffsets+=3;a.numNeighbors[2]=0;ctx.query.kinds[1]=1;ctx.reference.kinds[3]=1;ctx.properties=replace(ctx.properties,operationMode=sph.OperationDirection.FluidToFluid)
    live=[]
    for i in range(len(v[0])):
        if ctx.query.kinds[i]:continue
        for e in range(int(a.edgeOffsets[i]),int(a.edgeOffsets[i]+a.numNeighbors[i])):
            if not ctx.reference.kinds[int(a.paddedJ[e])]:live.append(e)
    index=torch.tensor(live,device=v[0].device,dtype=torch.long)
    def selected(values,backend='native'):
        y=run(values,backend=backend);return y[0],y[1][index],y[2][index],y[3]
    compare(v,selected)
    for backend in ('native','warp'):
        y=run(v,backend=backend);seed=[]
        for t in y[1:3]:
            b=torch.ones_like(t);b[index]=0;seed.append(b)
        assert all(not g.count_nonzero() for g in bars((y[1],y[2]),v,tuple(seed)))


def test_force_predictor_feedback_composition():
    ctx,v,states,run=case()
    def evaluate(values,backend='native'):
        a,h=run(values,backend=backend,retain=False);updated=list(values);updated[8]=values[8]+.0001*a;updated[28]=values[28]+.0001*values[6].square()*h
        b,k=run(tuple(updated),backend=backend,retain=False);return a,h,values[8]+.0001*(a+b),values[14]+.0001*(h+k)
    compare(v,evaluate)


@pytest.mark.parametrize('pressure',[False,True])
@pytest.mark.parametrize('sounds',[False,True])
@pytest.mark.parametrize('alphas',[False,True])
@pytest.mark.parametrize('term',[9,13])
def test_optional_fields_and_synthesized_pressure(pressure,sounds,alphas,term):
    ctx,v,states,run=case(2,term=term,pressure=pressure,sounds=sounds,alphas=alphas);compare(v,run)


def test_comp_force_ignores_reconstruction_configuration():
    ctx,v,states,run=case(term=13);p=deepcopy(run.parameters);p.velocityPairPolicy=3;p.riemannReconstruction=True;p.balsaraPairLimiter=True
    a=run(v);b=run(v,parameters=p)
    for x,y in zip(a,b):close(x,y)
    compare(v,run,parameters=p)


def test_empty_populations_have_zero_products():
    ctx,v,states,run=case();q,r,d=states(v)
    def empty(st):return replace(st,positions=st.positions[:0],supports=st.supports[:0],masses=st.masses[:0],densities=st.densities[:0],kinds=st.kinds[:0])
    q,r=empty(q),empty(r);adj=sph.AdjacencyList(None,ctx.adjacency.paddedJ[:0],ctx.adjacency.numNeighbors[:0],ctx.adjacency.edgeOffsets[:0],0,0,numEdges=0)
    y=computeCompSPHAccelWarp(q,ctx.properties,d,run.parameters,adjacency=adj,referenceParticles=r,queryEnergies=v[14][:0],referenceEnergies=v[15][:0],queryVelocities=v[8][:0],referenceVelocities=v[9][:0],returnDudt=True,retainPairs=True)
    assert [tuple(t.shape) for t in y]==[(0,ctx.domain.dim),(0,ctx.domain.dim),(0,ctx.domain.dim),(0,)];assert all(not g.count_nonzero() for g in bars(y,v,tuple(torch.ones_like(t) for t in y)))


@pytest.mark.parametrize('solver',range(6))
@pytest.mark.parametrize('density',['zero_query','zero_mean'])
def test_riemann_density_correction_singular_and_zero_branches(solver,density):
    ctx,v,states,run=branch_case('approaching',term=13,correction='all');run.parameters.riemannSolver=solver
    with torch.no_grad():
        if density=='zero_query':v[6].zero_()
        else:v[7].fill_(-1)
    reverse_categories(v,run,retain=False)


@pytest.mark.parametrize('term,correction,role',[(10,'raw',1),(3,'omega',2)])
def test_cancelling_force_products_use_independent_reference(term,correction,role):
    """Qualify the CPU pullback without requiring a Warp installation."""
    if os.environ.get('WARPSPH_TEST_DEVICE','cpu')!='cpu':
        pytest.skip('CPU force accumulation qualification')
    ctx,v,_,run=case(1+term%3,correction=correction,term=term)
    p=run.parameters;p.betaMode=term%2;p.scaleBeta=term%3==0
    p.correctXi=term%2==0;p.riemannSolver=term%6;p.monaghanSwitch=term%2==1
    # Freeze the configured scalar coefficients before the independent double
    # evaluation, so its target differs only in evaluation precision.
    target=deepcopy(p)
    for name in ('C_l','C_q'):
        setattr(target,name,float(v[0].new_tensor(getattr(p,name)).cpu()))
    iv=tuple(x.detach().double().requires_grad_() for x in v)
    for weighted in (False,True):
        a=run(v);z=equation(iv,ctx,correction=correction,p=target)
        seed=tuple(torch.linspace(-.2,.8,x.numel(),device=x.device,dtype=x.dtype).reshape(x.shape) if weighted else torch.ones_like(x) for x in a)
        actual=bars(a,v,seed)[role]
        reference=bars(z,iv,tuple(x.double() for x in seed))[role]
        close(actual,reference.to(actual.dtype))
