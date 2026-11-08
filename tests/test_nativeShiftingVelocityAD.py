"""Michel characteristic velocity: frozen strict winner and inherited search replay."""
from dataclasses import replace
import os
import pytest,torch
import warpSPHCore as sph
from warpSPH.modules.shifting.wp_michelUChar import computeUCharWarp
from test_nativeSurfaceCoverAD import case as cover_case
from _liu_contract import close


def case(dim=2,alias=False):
    ctx,v,states,_=cover_case(dim,alias)
    u=(v[0].detach().sin()*.3).requires_grad_();w=(v[1].detach().cos()*.4).requires_grad_();v=(*v,u,w)
    def run(v,backend='native',adjacency='fixture',properties=None):
        q,r,d=states(v);a=ctx.adjacency if isinstance(adjacency,str) else adjacency
        if backend=='warp' and isinstance(a,sph.AdjacencyList):a=replace(a,paddedJ=a.paddedJ.to(sph.get_torch_index_dtype()),edgeOffsets=a.edgeOffsets.to(sph.get_torch_offset_dtype()))
        prior=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:return computeUCharWarp(q,ctx.properties if properties is None else properties,d,queryVelocities=v[19],referenceVelocities=v[19] if alias else v[20],referenceParticles=r,adjacency=a,crkState=sph.CRKState(*v[10:14]),renormalizationState=v[14],gradHState=(v[15],v[16]),queryVolumes=v[17],referenceVolumes=v[18])
        finally:
            if prior is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=prior
    return ctx,v,states,run


def bars(y,v,seed):return tuple(torch.zeros_like(x) if g is None else g for x,g in zip(v,torch.autograd.grad(y,v,seed,allow_unused=True)))


def equation(v,ctx,alias=False):
    x=v[0];y=x if alias else v[1];h=v[2];hr=h if alias else v[3];u=v[19];w=u if alias else v[20];length=v[9]-v[8];result=[]
    for i in range(len(x)):
        best=x[i].reshape(-1)[:0].sum();threshold=0.
        start=int(ctx.adjacency.edgeOffsets[i]);count=int(ctx.adjacency.numNeighbors[i])
        for j in ctx.adjacency.paddedJ[start:start+count].tolist():
            if i==j:continue
            raw=x[i]-y[j];dx=torch.where(ctx.domain.periodic,raw-length*torch.floor(raw/length+.5).detach(),raw);r=dx.norm()
            mode=ctx.properties.supportMode
            support=h[i] if mode==sph.SupportScheme.Gather else hr[j] if mode==sph.SupportScheme.Scatter else (h[i]+hr[j])/2 if mode==sph.SupportScheme.MeanSymmetric else torch.fmax(h[i],hr[j])
            if bool(r>=support):continue
            value=((w[j]-u[i])*dx).sum()/(r+1e-14*h[i]);value=value.abs()
            if bool(value.detach()>threshold):best=value;threshold=float(value.detach())
        result.append(best)
    return torch.stack(result)


def compare(v,run,oracle=None,categories=False,**kw):
    for weighted in (False,True):
        a,b=run(v,**kw),run(v,backend='warp',**kw);close(a,b)
        seed=torch.linspace(.2,.9,len(a),device=a.device,dtype=a.dtype) if weighted else torch.ones_like(a)
        ga,gb=bars(a,v,seed),bars(b,v,seed)
        for k,(x,y) in enumerate(zip(ga,gb)):
            try:close(x,y)
            except AssertionError as e:raise AssertionError(f'role {k}: {e}') from e
        if oracle is not None:
            z=oracle(v);close(a,z);go=bars(z,v,seed)
            for x,y in zip(ga,go):
                if categories:close(x[torch.isfinite(x)],y[torch.isfinite(x)])
                else:close(x,y)
        else:go=ga
        t=tuple(torch.nan_to_num(x.detach()).cos()*.001*(k+1) for k,x in enumerate(v))
        with torch.autograd.forward_ad.dual_level():j=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,d) for x,d in zip(v,t)),**kw)).tangent
        if all(torch.isfinite(x).all() for x in go):close((j*seed).sum(),sum((g*d).sum() for g,d in zip(go,t)))
        if not categories:assert all(torch.isfinite(x).all() for x in (*ga,*gb))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('alias',[False,True])
def test_scalar_weighted_reverse_jvp_aliases(dim,alias):
    ctx,v,states,run=case(dim,alias);compare(v,run,oracle=lambda x:equation(x,ctx,alias))


@pytest.mark.parametrize('support',list(sph.SupportScheme))
def test_support_modes(support):
    ctx,v,states,run=case(1+list(sph.SupportScheme).index(support)%3);ctx.properties=replace(ctx.properties,supportMode=support);compare(v,run,oracle=lambda x:equation(x,ctx))


@pytest.mark.parametrize('direction',list(sph.OperationDirection))
def test_directionality_and_ignored_nonfinite_fields(direction):
    ctx,v,states,run=case();ctx.query.kinds.copy_(torch.arange(7,device=v[0].device)%3);ctx.reference.kinds.copy_(torch.arange(11,device=v[0].device)%3)
    with torch.no_grad():
        for k in range(4,8):v[k].fill_(float('nan'))
        for k in range(10,19):v[k].fill_(float('nan'))
    compare(v,run,properties=replace(ctx.properties,operationMode=direction))


@pytest.mark.parametrize('dim',[1,2,3])
def test_actual_reverse_forward_gradcheck(dim):
    ctx,v,states,run=case(dim)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True)


BRANCHES=['tie','zero','negative','nan_loser','nan_only','inf_loser','outside_infinite','self','cutoff','inside','coincident','near','empty','zero_h','negative_h','nan_h','nan_x','inf_x']
@pytest.mark.parametrize('branch',BRANCHES)
def test_winner_guards_and_zero_seed(branch):
    ctx,v,states,run=case(1+BRANCHES.index(branch)%3);ctx.domain.periodic.zero_();adj=ctx.adjacency
    with torch.no_grad():
        v[0].zero_();v[1].zero_();v[1][:,0]=-.25;v[1][2,0]=.25;v[2].fill_(1);v[3].fill_(1);v[19].zero_();v[20].zero_();v[20][:,0]=1
        adj.numNeighbors.zero_();adj.numNeighbors[0]=2;adj.paddedJ[:2]=adj.paddedJ.new_tensor([1,2])
        if branch=='zero':v[20].zero_()
        if branch=='negative':v[20].neg_()
        if branch in ('nan_loser','nan_only'):v[20][1]=float('nan')
        if branch=='nan_only':adj.numNeighbors[0]=1
        if branch=='inf_loser':v[20][1]=float('inf')
        if branch=='outside_infinite':v[1][1,0]=float('inf')
        if branch=='self':adj.numNeighbors[0]=1;adj.paddedJ[0]=0;v[1][0,0]=.2
        if branch in ('cutoff','inside'):adj.numNeighbors[0]=1;v[1][1,0]=1. if branch=='cutoff' else torch.nextafter(v[0].new_tensor(1),v[0].new_tensor(0))
        if branch in ('coincident','near'):adj.numNeighbors[0]=1;v[1][1,0]=0. if branch=='coincident' else 1e-16
        if branch=='empty':adj.numNeighbors.zero_()
        if branch in ('zero_h','negative_h','nan_h'):v[2].fill_({'zero_h':0.,'negative_h':-1.,'nan_h':float('nan')}[branch]);v[3].copy_(v[2][0].expand_as(v[3]))
        if branch in ('nan_x','inf_x'):v[1][1,0]=float('nan') if branch=='nan_x' else float('inf')
    compare(v,run,oracle=lambda x:equation(x,ctx),categories=branch in ('nan_loser','nan_only','inf_loser','nan_h','nan_x'))
    y=run(v);seed=torch._efficientzerotensor(y.shape,device=y.device,dtype=y.dtype)
    for x,z in zip(bars(y,v,seed),bars(run(v,backend='warp'),v,seed)):close(x,z)
    if branch=='tie':
        g=bars(run(v),v,torch.ones_like(y));close(g[20][1,0],y.new_tensor(1));assert not g[20][2].count_nonzero()


@pytest.mark.parametrize('widths',[(torch.int32,torch.int64),(torch.int64,torch.int32)])
def test_sparse_strided_deterministic_and_metadata_guards(widths):
    ctx,v,states,run=case();a=ctx.adjacency;a.paddedJ=torch.cat((a.paddedJ.new_full((3,),-1),a.paddedJ)).to(widths[0]);a.edgeOffsets=a.edgeOffsets.to(widths[1])+3;a.numNeighbors[2]=0;a.paddedJ[4]=a.paddedJ[5]
    def strided(x):
        z=torch.empty((*x.shape,2),device=x.device,dtype=x.dtype);z[...,0]=x.detach();return z[...,0].requires_grad_()
    v=tuple(strided(x) for x in v);compare(v,run,oracle=lambda x:equation(x,ctx))
    old=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True);values=[bars(run(v),v,torch.ones_like(v[2])) for _ in range(3)]
        for x,y in zip(values[0],values[-1]):torch.testing.assert_close(x,y,rtol=0,atol=0)
    finally:torch.use_deterministic_algorithms(old)
    y=run(v);a.paddedJ=a.paddedJ.clone()
    with pytest.raises(RuntimeError,match='topology changed'):torch.autograd.grad(y.sum(),v,allow_unused=True)
    y=run(v)
    with torch.no_grad():v[19].add_(.01)
    with pytest.raises(RuntimeError,match='modified by an inplace'):torch.autograd.grad(y.sum(),v,allow_unused=True)


@pytest.mark.parametrize('dim',[1,2,3])
def test_prebuilt_and_implicit_grid_products(dim):
    from warpSPHCore.radiusSearch import buildCompactHashMap
    ctx,v,states,run=case(dim);q,r,d=states(v)
    grid=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode)
    compare(v,run,adjacency=grid);compare(v,run,adjacency=None)


@pytest.mark.parametrize('dim',[2,3])
@pytest.mark.parametrize('grid',[False,True])
def test_capture_primal_reverse_and_jvp(dim,grid,capture_without_device_gc):
    if os.environ.get('WARPSPH_TEST_DEVICE','cpu')!='cuda':pytest.skip('CUDA execution contract')
    ctx,v,states,run=case(dim)
    if grid:
        from warpSPHCore.radiusSearch import buildCompactHashMap
        q,r,d=states(v)
        # Freeze construction too: retaining a default-stream constructor graph
        # pins leaf accumulators even when the borrowed arrays are detached.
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
    with torch.no_grad():v[19].mul_(1.02);v[20].add_(.03)
    graph.replay();torch.cuda.synchronize()
    for x,y in zip(captured,outputs()):close(x,y)



@pytest.mark.parametrize('kernel',[sph.KernelFunctions.Wendland2,sph.KernelFunctions.B7,sph.KernelFunctions.ViscosityKernel])
def test_kernel_ignored_and_valid_normalization(kernel,monkeypatch):
    import importlib
    monkeypatch.setattr(importlib.import_module('warpSPHCore.util.latticeDensity'),'latticeDensityFactor',lambda *a,**kw:1.37)
    monkeypatch.setattr(importlib.import_module('warpSPHCore.autograd.arg_extract'),'latticeDensityFactor',lambda *a,**kw:1.37)
    ctx,v,states,run=case();compare(v,run,properties=replace(ctx.properties,kernel=kernel,calibrateNormalization=True,n_h=1.3))


@pytest.mark.parametrize('factor',[0.,float('nan'),float('inf')])
def test_invalid_normalization_rejected(factor,monkeypatch):
    import importlib
    monkeypatch.setattr(importlib.import_module('warpSPHCore.util.latticeDensity'),'latticeDensityFactor',lambda *a,**kw:factor)
    monkeypatch.setattr(importlib.import_module('warpSPHCore.autograd.arg_extract'),'latticeDensityFactor',lambda *a,**kw:factor)
    ctx,v,states,run=case()
    for backend in ('native','warp'):
        with pytest.raises(ValueError,match='finite and positive'):run(v,backend,properties=replace(ctx.properties,calibrateNormalization=True,n_h=1.3))


def test_first_order_and_float_guards():
    ctx,v,states,run=case();g=torch.autograd.grad(run(v).sum(),v,create_graph=True,allow_unused=True);assert all(x is None or not x.requires_grad for x in g)
    bad=list(v);bad[0]=bad[0].to(torch.float16)
    with pytest.raises((ValueError,TypeError,RuntimeError),match='float32|float64|dtype'):run(tuple(bad))


def test_actual_wendland_calibration_is_ignored():
    ctx,v,states,run=case();compare(v,run,oracle=lambda v:equation(v,ctx),properties=replace(ctx.properties,calibrateNormalization=True,n_h=1.3))




def test_saved_geometry_version_and_mixed_product_guard():
    ctx,v,states,run=case();y=run(v)
    with torch.no_grad():v[0].add_(.001)
    with pytest.raises(RuntimeError,match='modified by an inplace'):torch.autograd.grad(y.sum(),v,allow_unused=True)
    with torch.autograd.forward_ad.dual_level():
        values=list(v);values[0]=torch.autograd.forward_ad.make_dual(v[0],torch.ones_like(v[0])*.001);y=run(tuple(values))
        with pytest.raises(NotImplementedError,match='first-order'):torch.autograd.grad(y.sum(),v,allow_unused=True)



@pytest.mark.parametrize('row_start',[1,3,6])
def test_direct_owned_global_self_reverse_and_jvp(row_start):
    from warpSPH.modules.shifting.native.nt_shift import _velocity
    ctx,v,states,public=case()
    def run(values,backend='native'):
        if backend=='warp':return public(values,'warp')[row_start:]
        q,r,d=states(values);q=replace(q,positions=q.positions[row_start:],supports=q.supports[row_start:],masses=q.masses[row_start:],densities=q.densities[row_start:],kinds=q.kinds[row_start:]);a=ctx.adjacency;a=replace(a,edgeOffsets=a.edgeOffsets[row_start:],numNeighbors=a.numNeighbors[row_start:],numRows=len(q.supports))
        return _velocity(sph.SPHContext(q,ctx.properties,d,a,r,sph.Corrections()),dict(rowStart=row_start,queryVelocities=values[19][row_start:],referenceVelocities=values[20]))
    compare(v,run)


@pytest.mark.parametrize('winding',[False,True])
def test_periodic_zero_winding_nan_tangents_and_real_bounds(winding):
    ctx,v,states,run=case();ctx.domain.periodic.fill_(True)
    with torch.no_grad():
        v[0].fill_(.2);v[1].fill_(.4 if not winding else .9);v[19].zero_();v[20].fill_(1.);v[2].fill_(2);v[3].fill_(2)
    compare(v,run,oracle=lambda x:equation(x,ctx))
    if not winding:
        directions=[torch.zeros_like(x) for x in v];directions[8].fill_(float('nan'));directions[9].fill_(float('nan'))
        with torch.autograd.forward_ad.dual_level():j=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,directions)))).tangent
        assert j is not None and not j.count_nonzero()


def test_state_velocity_fallback_and_empty_populations(monkeypatch):
    ctx,v,states,run=case(alias=True);q,r,d=states(v);q.velocities=v[19]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        close(computeUCharWarp(q,ctx.properties,d,adjacency=ctx.adjacency),run(v,backend))
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    def empty(st):return replace(st,positions=st.positions[:0],supports=st.supports[:0],masses=st.masses[:0],densities=st.densities[:0],kinds=st.kinds[:0])
    q,r=empty(q),empty(r);a=ctx.adjacency;adj=sph.AdjacencyList(None,a.paddedJ[:0],a.numNeighbors[:0],a.edgeOffsets[:0],0,0,numEdges=0)
    y=computeUCharWarp(q,ctx.properties,d,adjacency=adj,referenceParticles=r,queryVelocities=v[19][:0],referenceVelocities=v[20][:0]);assert y.shape==(0,)
    assert all(not g.count_nonzero() for g in bars(y,v,torch.ones_like(y)))


@pytest.mark.parametrize('dim',[2,3])
def test_public_michel_velocity_composition_with_frozen_gradient(dim,monkeypatch):
    from types import SimpleNamespace
    from warpSPH.modules.shifting import michel
    ctx,v,states,raw=case(dim,alias=True)
    gradient=torch.ones_like(v[0]);gradient[::2]*=100
    monkeypatch.setattr(michel,'computeDeltaShiftWarp',lambda *a,**kw:gradient)
    import warpSPH.modules.analyticBoundary as walls
    monkeypatch.setattr(walls,'resolveWall',lambda *a,**kw:None)
    cfg=SimpleNamespace(dx=.1,kernel=ctx.properties.kernel)
    scheme=SimpleNamespace(fluid=SimpleNamespace(restDensity=1.),shiftProperties=SimpleNamespace(iterations=1))
    def run(values,backend='native'):
        q,r,d=states(values);q.velocities=values[19]
        prior=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:
            delta,_,velocity=michel.computeMichelShift(q,cfg,scheme,d,ctx.adjacency,.2,.01,returnVelocity=True)
            return delta.sum(-1)+velocity.sum(-1)
        finally:
            if prior is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=prior
    compare(v,run)


def test_frozen_grid_omissions_keep_candidate_scope():
    from warpSPHCore.radiusSearch import buildCompactHashMap
    ctx,v,states,run=case();ctx.domain.periodic.zero_();ctx.properties=replace(ctx.properties,supportMode=sph.SupportScheme.Gather)
    with torch.no_grad():
        v[0].zero_();v[1].fill_(1.2);v[1][0].zero_();v[1][1,0]=.500001;v[1][1,1]=.1;v[2].fill_(.5);v[3].fill_(.5);v[9].fill_(3);v[19].zero_();v[20].fill_(100.);v[20][1].fill_(1.)
        q,r,d=states(v);grid=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode);v[2].fill_(2.)
    compare(v,run,adjacency=grid);y=run(v,backend='warp',adjacency=grid);seed=torch.zeros_like(y);seed[0]=1;g=bars(y,v,seed)[20]
    assert g[1].abs().max()>0 and not g[2].count_nonzero()
    assert not torch.equal(run(v,backend='warp')[0],run(v,backend='warp',adjacency=grid)[0])
