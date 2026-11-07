"""Barecasco cover: frozen support gates, vector division and geometry products."""
from dataclasses import replace
import os
import pytest,torch
import warpSPHCore as sph
from test_nativeCRKOperators import fixture
from _liu_contract import close
from warpSPH.modules.surfaceDetection.wp_barecascoCover import computeBarecascoCoverWarp as cover


def case(dim=2,alias=False):
    ctx,_=fixture(dim,sph.get_torch_precision(),equal=alias);q,r=ctx.query,ctx.reference;c=ctx.corrections.crk[0]
    values=tuple(x.detach().clone().requires_grad_() for x in (q.positions,r.positions,q.supports,r.supports,q.masses,r.masses,q.densities,r.densities,ctx.domain.min,ctx.domain.max,c.A,c.B,c.gradA,c.gradB,torch.eye(dim,device=q.positions.device,dtype=q.positions.dtype).repeat(len(q.supports),1,1),q.supports*.7,r.supports*.8,*ctx.corrections.volumes))
    def states(v):
        q=replace(ctx.query,positions=v[0],supports=v[2],masses=v[4],densities=v[6]);r=q if alias else replace(ctx.reference,positions=v[1],supports=v[3],masses=v[5],densities=v[7])
        return q,r,replace(ctx.domain,min=v[8],max=v[9])
    def run(v,backend='native',adjacency='fixture',properties=None):
        q,r,domain=states(v);a=ctx.adjacency if isinstance(adjacency,str) else adjacency
        if backend=='warp' and isinstance(a,sph.AdjacencyList):a=replace(a,paddedJ=a.paddedJ.to(sph.get_torch_index_dtype()),edgeOffsets=a.edgeOffsets.to(sph.get_torch_offset_dtype()))
        old=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:return cover(q,ctx.properties if properties is None else properties,domain,adjacency=a,referenceParticles=r,crkState=sph.CRKState(*v[10:14]),renormalizationState=v[14],gradHState=(v[15],v[16]),queryVolumes=v[17],referenceVolumes=v[18])
        finally:
            if old is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=old
    return ctx,values,states,run


def bars(y,v,seed):return tuple(torch.zeros_like(x) if g is None else g for x,g in zip(v,torch.autograd.grad(y,v,seed,allow_unused=True)))


def equation(v,ctx,alias=False):
    x,y,h,g=v[:4];y=x if alias else y;g=h if alias else g;length=v[9]-v[8];result=[]
    for i in range(len(x)):
        total=x[i]*0
        start=int(ctx.adjacency.edgeOffsets[i]);count=int(ctx.adjacency.numNeighbors[i])
        for j in ctx.adjacency.paddedJ[start:start+count].tolist():
            dx=x[i]-y[j];dx=torch.where(ctx.domain.periodic,dx-torch.floor(dx/length+.5).detach()*length,dx);r=dx.norm()
            mode=ctx.properties.supportMode;support=h[i] if mode==sph.SupportScheme.Gather else g[j] if mode==sph.SupportScheme.Scatter else (h[i]+g[j])*.5 if mode==sph.SupportScheme.MeanSymmetric else torch.maximum(h[i],g[j])
            if i==j or bool(r>support):continue
            total=total+dx/r.clamp_min(1e-30)
        result.append(total)
    return torch.stack(result)


def compare(v,run,oracle=None,categories=False,forward_oracle=None,oracle_reverse=True,**kw):
    for weighted in (False,True):
        a,b=run(v,**kw),run(v,backend='warp',**kw);close(a,b)
        seed=torch.linspace(.2,.9,a.numel(),device=a.device,dtype=a.dtype).reshape(a.shape) if weighted else torch.ones_like(a)
        ga,gb=bars(a,v,seed),bars(b,v,seed)
        for x,y in zip(ga,gb):
            close(x,y)
            if categories:
                assert torch.equal(x.isnan(),y.isnan()) and torch.equal(torch.isposinf(x),torch.isposinf(y)) and torch.equal(torch.isneginf(x),torch.isneginf(y))
        if oracle is not None:
            z=oracle(v);close(a,z)
            if oracle_reverse:
                for x,y in zip(ga,bars(z,v,seed)):close(x,y)
        direction=tuple(torch.nan_to_num(x.detach()).cos()*(k+1)*.001 for k,x in enumerate(v))
        with torch.autograd.forward_ad.dual_level():tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction)),**kw)).tangent
        if forward_oracle is not None:close(tangent,forward_oracle(direction))
        elif all(torch.isfinite(x).all() for x in ga):close((tangent*seed).sum(),sum((g*t).sum() for g,t in zip(ga,direction)))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('alias',[False,True])
def test_scalar_weighted_reverse_jvp_and_aliases(dim,alias):
    ctx,v,states,run=case(dim,alias);compare(v,run,lambda v:equation(v,ctx,alias),oracle_reverse=dim!=1)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('alias',[False,True])
def test_actual_reverse_forward_gradcheck(dim,alias):
    ctx,v,states,run=case(dim,alias)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True)


@pytest.mark.parametrize('support',list(sph.SupportScheme))
@pytest.mark.parametrize('dim',[1,2,3])
def test_support_modes_and_independent_equation(support,dim):
    ctx,v,states,run=case(dim);ctx.properties=replace(ctx.properties,supportMode=support);compare(v,run,lambda v:equation(v,ctx))


@pytest.mark.parametrize('direction',list(sph.OperationDirection))
def test_directionality_and_kind_masks(direction):
    ctx,v,states,run=case();ctx.properties=replace(ctx.properties,operationMode=direction);ctx.query.kinds.copy_(torch.arange(7,device=v[0].device)%3);ctx.reference.kinds.copy_(torch.arange(11,device=v[0].device)%3);compare(v,run)


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
def test_kernel_and_calibration_are_ignored(kernel,monkeypatch):
    # The reference host calibration evaluator cannot call several Warp-only
    # laws. An explicit finite normalization proves this unused value is ignored.
    import importlib
    calibration=importlib.import_module('warpSPHCore.util.latticeDensity')
    monkeypatch.setattr(calibration,'latticeDensityFactor',lambda *a,**kw:1.37)
    extraction=importlib.import_module('warpSPHCore.autograd.arg_extract')
    monkeypatch.setattr(extraction,'latticeDensityFactor',lambda *a,**kw:1.37)
    ctx,v,states,run=case(1+list(sph.KernelFunctions).index(kernel)%3);ctx.properties=replace(ctx.properties,kernel=kernel,calibrateNormalization=True,n_h=1.23);compare(v,run,lambda v:equation(v,ctx))


@pytest.mark.parametrize('branch',['coincident','below_floor','at_floor','above_floor','near','cutoff','outside','self','empty','zero_h','negative_h','nan_h','nan_x','inf_x'])
@pytest.mark.parametrize('dim',[1,2,3])
def test_boundary_floor_and_nonfinite_reverse(branch,dim):
    ctx,v,states,run=case(dim);ctx.domain.periodic.zero_()
    with torch.no_grad():
        v[0].zero_();v[1].zero_();v[2].fill_(1);v[3].fill_(1);a=ctx.adjacency;a.numNeighbors.zero_();a.numNeighbors[0]=1;a.paddedJ[0]=1
        distance={'coincident':0.,'below_floor':.5e-30,'at_floor':1e-30,'above_floor':2e-30,'near':1e-16,'cutoff':1.,'outside':1.01,'self':.2,'empty':.2,'zero_h':.2,'negative_h':.2,'nan_h':.2,'nan_x':float('nan'),'inf_x':float('inf')}[branch];v[1][1,0]=distance
        if branch=='self':a.paddedJ[0]=0;v[1][0,0]=.2
        if branch=='empty':a.numNeighbors.zero_()
        if branch in ('zero_h','negative_h','nan_h'):v[2].fill_({'zero_h':0.,'negative_h':-1.,'nan_h':float('nan')}[branch]);v[3].copy_(v[2][0].expand_as(v[3]))
    def stable_forward(direction):
        # Independent closed-form selected normalization Jacobian; the inherited
        # reverse has cancellation residuals for radial tiny-distance seeds.
        dx=v[0][0]-v[1][1];length=torch.dot(dx,dx).sqrt();dd=direction[0][0]-direction[1][1];answer=torch.zeros_like(v[0]);u=dx/length if bool(length>1e-30) else torch.zeros_like(dx);answer[0]=(dd-u*torch.dot(u,dd))/length.clamp_min(1e-30);return answer
    compare(v,run,categories=True,forward_oracle=stable_forward if branch in ('above_floor','near') else None)
    for seed in (torch.zeros_like(v[0]),torch.ones_like(v[0])):
        ga,gb=bars(run(v),v,seed),bars(run(v,backend='warp'),v,seed)
        for x,y in zip(ga,gb):close(x,y)


@pytest.mark.parametrize('widths',[(torch.int32,torch.int64),(torch.int64,torch.int32)])
def test_sparse_strided_deterministic_and_topology(widths):
    ctx,v,states,run=case();a=ctx.adjacency;a.paddedJ=torch.cat((a.paddedJ.new_full((3,),-1),a.paddedJ)).to(widths[0]);a.edgeOffsets=a.edgeOffsets.to(widths[1])+3;a.numNeighbors[2]=0;a.paddedJ[4]=a.paddedJ[5]
    def strided(x):
        z=torch.empty((*x.shape,2),device=x.device,dtype=x.dtype);z[...,0]=x.detach();return z[...,0].requires_grad_()
    v=tuple(strided(x) for x in v);compare(v,run,lambda v:equation(v,ctx));old=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True);g=[bars(run(v),v,torch.ones_like(v[0])) for _ in range(2)]
        for x,y in zip(*g):torch.testing.assert_close(x,y,rtol=0,atol=0)
    finally:torch.use_deterministic_algorithms(old)
    y=run(v);a.paddedJ=a.paddedJ.clone()
    with pytest.raises(RuntimeError,match='topology changed'):torch.autograd.grad(y.sum(),v,allow_unused=True)


@pytest.mark.parametrize('dim',[1,2,3])
def test_supplied_and_implicit_grid_products(dim):
    from warpSPHCore.radiusSearch import buildCompactHashMap
    ctx,v,states,run=case(dim);q,r,d=states(v)
    with torch.no_grad():grid=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode)
    compare(v,run,adjacency=grid);compare(v,run,adjacency=None)


def test_ignored_metadata_and_efficient_zero_seed():
    ctx,v,states,run=case();expected=run(v)
    with torch.no_grad():
        for k in (4,5,6,7,*range(10,19)):v[k].fill_(float('nan'))
    close(run(v),expected)
    g=bars(run(v),v,torch._efficientzerotensor(expected.shape,device=expected.device,dtype=expected.dtype));assert all(not x.count_nonzero() for x in g)
    g=bars(run(v),v,torch.ones_like(expected));assert all(not g[k].count_nonzero() for k in (2,3,4,5,6,7,*range(10,19)))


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
    direction=tuple(x.detach().cos()*.001 for x in v)
    def outputs():
        y=run(v);g=bars(y,v,torch.ones_like(y))
        with torch.autograd.forward_ad.dual_level():tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction)))).tangent
        return y,*g,tangent
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):outputs()
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=outputs()
    with torch.no_grad():v[0].add_(.0001)
    graph.replay();torch.cuda.synchronize()
    for x,y in zip(captured,outputs()):close(x,y)


def test_first_order_and_float_guards():
    ctx,v,states,run=case();g=torch.autograd.grad(run(v).sum(),v,create_graph=True,allow_unused=True);assert all(x is None or not x.requires_grad for x in g)
    bad=list(v);bad[0]=bad[0].to(torch.float16)
    with pytest.raises((ValueError,TypeError,RuntimeError),match='float32|float64|dtype'):run(tuple(bad))


def test_actual_wendland_calibration_is_ignored():
    ctx,v,states,run=case();compare(v,run,lambda v:equation(v,ctx),properties=replace(ctx.properties,calibrateNormalization=True,n_h=1.3))


@pytest.mark.parametrize('dim',[1,2,3])
def test_public_normal_composition_reverse_and_jvp(dim):
    ctx,v,states,run=normal_case(dim)
    def normal(values,**kw):return -torch.nn.functional.normalize(run(values,**kw),dim=-1)
    compare(v,normal,lambda v:-torch.nn.functional.normalize(equation(v,ctx),dim=-1))


@pytest.mark.parametrize('dim',[1,2,3])
def test_actual_public_normal_gradcheck(dim):
    ctx,v,states,run=normal_case(dim)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:-torch.nn.functional.normalize(run(x),dim=-1),v,fast_mode=True,check_forward_ad=True)


def test_frozen_grid_candidate_omissions():
    from warpSPHCore.radiusSearch import buildCompactHashMap
    ctx,v,states,run=case(2);ctx.domain.periodic.zero_()
    with torch.no_grad():
        v[0].zero_();v[1].fill_(1.2);v[1][0].zero_();v[1][1,0]=.500001;v[1][1,1]=.1;v[2].fill_(.5);v[3].fill_(.5);v[9].fill_(3)
        q,r,d=states(v);grid=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode);v[2].fill_(2.)
    compare(v,run,adjacency=grid);y=run(v,backend='warp',adjacency=grid);seed=torch.zeros_like(y);seed[0]=1;g=bars(y,v,seed)[1]
    assert g[1].abs().max()>0 and not g[2].count_nonzero()
    assert not torch.equal(run(v,backend='warp')[0],run(v,backend='warp',adjacency=grid)[0])


@pytest.mark.parametrize('row_start',[1,3])
def test_direct_owned_global_self_reverse_and_jvp(row_start):
    from warpSPH.modules.surfaceDetection.native.nt_surface import _cover
    ctx,v,states,public=case();reference=public
    def run(values,backend='native'):
        # The reference uses local i==j; relabel CSR references and query-row
        # ownership explicitly by comparing an owned native slice to full rows.
        if backend=='warp':return reference(values,backend='warp')[row_start:]
        q,r,d=states(values);q=replace(q,positions=q.positions[row_start:],supports=q.supports[row_start:],masses=q.masses[row_start:],densities=q.densities[row_start:],kinds=q.kinds[row_start:]);a=ctx.adjacency;a=replace(a,edgeOffsets=a.edgeOffsets[row_start:],numNeighbors=a.numNeighbors[row_start:],numRows=len(q.supports))
        return _cover(sph.SPHContext(q,ctx.properties,d,a,r,sph.Corrections()),dict(rowStart=row_start))
    compare(v,run)


def test_saved_geometry_version_and_mixed_product_guard():
    ctx,v,states,run=case();y=run(v)
    with torch.no_grad():v[0].add_(.001)
    with pytest.raises(RuntimeError,match='modified by an inplace'):torch.autograd.grad(y.sum(),v,allow_unused=True)
    with torch.autograd.forward_ad.dual_level():
        values=list(v);values[0]=torch.autograd.forward_ad.make_dual(v[0],torch.ones_like(v[0])*.001);y=run(tuple(values))
        with pytest.raises(NotImplementedError,match='first-order'):torch.autograd.grad(y.sum(),v,allow_unused=True)


def normal_case(dim):
    ctx,v,states,run=case(dim)
    if dim==1:
        # Stay away from a zero cover vector: normalization's 1e-12 floor
        # otherwise magnifies the inherited radial reverse rounding residual.
        ctx.domain.periodic.zero_()
        with torch.no_grad():v[0][:,0]=torch.linspace(-.2,.2,len(v[0]),device=v[0].device,dtype=v[0].dtype);v[1][:,0]=torch.linspace(.7,1.3,len(v[1]),device=v[1].device,dtype=v[1].dtype);v[2].fill_(3);v[3].fill_(3)
    return ctx,v,states,run


def test_zero_cover_normal_floor_retains_reference_reverse():
    # The original 1D fixture includes a zero cover row. Normalization's floor
    # amplifies the reference's radial cancellation residual; preserve its VJP.
    ctx,v,states,run=case(1)
    for weighted in (False,True):
        a=-torch.nn.functional.normalize(run(v),dim=-1);b=-torch.nn.functional.normalize(run(v,backend='warp'),dim=-1);close(a,b)
        seed=torch.linspace(.2,.9,a.numel(),device=a.device,dtype=a.dtype).reshape_as(a) if weighted else torch.ones_like(a)
        for x,y in zip(bars(a,v,seed),bars(b,v,seed)):close(x,y)
