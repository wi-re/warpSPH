"""CRK force and compatible-rate derivative contracts on fixed supplied CSR."""
from dataclasses import replace
import os
import pytest
import torch
from warpSPHCore import (AdjacencyList, CRKState, RenormalizationState, get_torch_precision,
    KernelFunctions, OperationDirection, launchOperator, get_torch_index_dtype, get_torch_offset_dtype, scalar_t)
from warpSPH.modules.crk.accel import _CRK_ACCEL
from warpSPH.modules.crk.work import _SPEC as WORK_SPEC
from warpSPH.modules.crk.native.nt_accel import force_spec, work_spec
from warpSPH.modules.eos.materials import uniformMaterialTable
from test_nativeCRKOperators import fixture, force, oracle, DEVICE

EXTRAS = ('queryVelocities','referenceVelocities','queryVelocityTensor','referenceVelocityTensor',
          'queryCs','referenceCs','queryAlphas','referenceAlphas','queryPressures','referencePressures',
          'queryEnergies','referenceEnergies')


def call(ctx, e, backend, work=False):
    if backend=='warp':
        a=ctx.adjacency
        ctx=replace(ctx,adjacency=AdjacencyList(None,a.paddedJ.to(get_torch_index_dtype()),a.numNeighbors,
            a.edgeOffsets.to(get_torch_offset_dtype()),a.numRows,a.numCols,numEdges=a.numEdges))
    if work:
        spec = WORK_SPEC
        e = dict(e, materialTable=e.get('materialTable',ctx.query.positions.new_empty(0))
                 if backend=='native' else uniformMaterialTable(DEVICE))
        if backend=='native': spec=work_spec(spec)
        else:e=dict(e,gamma=scalar_t(e['gamma']),weight=scalar_t(e['weight']))
    else:
        spec=force_spec(_CRK_ACCEL) if backend=='native' else _CRK_ACCEL
    return launchOperator(spec,ctx,**e)


def problem(dim=2,work=False,renorm=False,dtype=None):
    ctx,e=fixture(dim,dtype or get_torch_precision())
    if renorm:
        L=torch.arange(len(ctx.query.positions)*dim*dim,device=DEVICE,dtype=ctx.query.positions.dtype).reshape(-1,dim,dim)
        ctx=replace(ctx,corrections=replace(ctx.corrections,
            renorm=RenormalizationState(torch.eye(dim,device=DEVICE,dtype=L.dtype)+.001*L)))
    if work:
        half=e['referenceVelocities'].clone()+.17
        e.update(half=half,finalHalf=half*.9+.1,dt=half.new_tensor([.002]),gamma=5/3,
            weight=.7,add=False,reduce=True,work=half.new_zeros((ctx.adjacency.paddedJ.numel(),dim)),
            rowStart=2,queryMaterials=ctx.query.kinds,referenceMaterials=ctx.reference.kinds)
    return ctx,e


def packed(ctx,e,work=False):
    q,r=ctx.query,ctx.reference
    flat=[q.positions,r.positions,q.supports,r.supports,q.masses,r.masses,q.densities,r.densities,
          ctx.domain.min,ctx.domain.max,*ctx.corrections.volumes]
    for c in ctx.corrections.crk:flat.extend((c.A,c.B,c.gradA,c.gradB))
    flat.extend(e[k] for k in EXTRAS)
    has_L=ctx.corrections.renorm is not None
    if has_L:flat.append(ctx.corrections.renorm.renormalizationMatrices)
    if work:flat.extend(e[k] for k in ('half','finalHalf','dt','work'))
    flat=tuple(x.detach().requires_grad_() for x in flat)
    def unpack(values):
        q=replace(ctx.query,positions=values[0],supports=values[2],masses=values[4],densities=values[6])
        r=replace(ctx.reference,positions=values[1],supports=values[3],masses=values[5],densities=values[7])
        c=replace(ctx.corrections,volumes=tuple(values[10:12]),crk=(CRKState(*values[12:16]),CRKState(*values[16:20])))
        if has_L:c=replace(c,renorm=RenormalizationState(values[32]))
        new_e=dict(e,**dict(zip(EXTRAS,values[20:32])))
        if work:new_e.update(zip(('half','finalHalf','dt','work'),values[33 if has_L else 32:]))
        return replace(ctx,query=q,reference=r,domain=replace(ctx.domain,min=values[8],max=values[9]),corrections=c),new_e
    def fn(backend):
        def evaluate(*values):
            c,f=unpack(values)
            result=call(c,f,backend,work)
            return (result,) if work else result
        return evaluate
    return flat,fn,unpack


def bars_for(outputs):
    return tuple(torch.sin(torch.arange(y.numel(),device=y.device,dtype=y.dtype)+.3).reshape(y.shape) for y in outputs)


def tolerance(dtype):
    return dict(rtol=7e-4 if dtype==torch.float32 else 2e-10,
                atol=7e-4 if dtype==torch.float32 else 2e-10,equal_nan=True)


def check_products(ctx,e,work=False):
    x,fn,_=packed(ctx,e,work)
    actual,expected=fn('native')(*x),fn('warp')(*x)
    bars=bars_for(actual)
    for a,b in zip(actual,expected):torch.testing.assert_close(a,b,**tolerance(a.dtype))
    ga=torch.autograd.grad(actual,x,bars,retain_graph=True)
    gb=torch.autograd.grad(expected,x,bars)
    for i,(a,b) in enumerate(zip(ga,gb)):
        torch.testing.assert_close(a,b,**tolerance(a.dtype),msg=lambda msg:f'input {i}: {msg}')
    directions=tuple(torch.cos(v.detach()+.2+.13*i)*.02 for i,v in enumerate(x))
    _,jvp=torch.func.jvp(fn('native'),tuple(v.detach() for v in x),directions)
    lhs=sum((t*b).sum() for t,b in zip(jvp,bars))
    rhs=sum((g*d).sum() for g,d in zip(ga,directions))
    torch.testing.assert_close(lhs,rhs,**tolerance(lhs.dtype))
    return ga


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('limiter',range(7))
@pytest.mark.parametrize('work',[False,True])
def test_all_inputs_vjp_and_joint_jvp(dim,limiter,work):
    ctx,e=problem(dim,work,renorm=True)
    p=e['crkViscosityParams'];p.forceVanLeerOff=False;p.limiterType=limiter
    p.meanVolumeWeights=limiter%2==1;p.oneSidedWork=limiter%3==1
    p.monotonePairVelocity=limiter%2==1
    p.viscosityKernelScale=2.1 if limiter%2 else 0
    e['conductivityParams'].betaMode=limiter%2
    e['conductivityParams'].scaleBeta=limiter%3==0
    check_products(ctx,e,work)


@pytest.mark.parametrize('output',range(4))
def test_each_force_output_has_its_own_vjp(output):
    ctx,e=problem();x,fn,_=packed(ctx,e)
    a,b=fn('native')(*x)[output],fn('warp')(*x)[output]
    bar=bars_for((a,))[0]
    for ga,gb in zip(torch.autograd.grad(a,x,bar),torch.autograd.grad(b,x,bar)):
        torch.testing.assert_close(ga,gb,**tolerance(a.dtype))


@pytest.mark.parametrize('kernel',[KernelFunctions.Wendland2,KernelFunctions.CubicSpline,KernelFunctions.Gaussian])
@pytest.mark.parametrize('work',[False,True])
def test_kernels_normalization_and_irrelevant_positive_divergence(kernel,work):
    ctx,e=problem(2,work)
    ctx=replace(ctx,properties=replace(ctx.properties,kernel=kernel,calibrateNormalization=kernel!=KernelFunctions.Gaussian,n_h=2.,positiveDivergence=True))
    check_products(ctx,e,work)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('separation',[0.,.5,2.**-25])
def test_custom_kernel_adjoint_at_coincidence_wrap_cut_and_near_origin(dim,separation):
    ctx,e=problem(dim)
    if separation==2.**-25 and ctx.query.positions.dtype==torch.float64:separation=2.**-54
    ctx.query.positions[0]=0;ctx.reference.positions[0]=separation
    e['crkViscosityParams'].forceVanLeerOff=False
    check_products(ctx,e)


@pytest.mark.parametrize('work',[False,True])
def test_noncontiguous_fields_masks_empty_rows_and_csr_widths(work):
    for index_dtype,offset_dtype in ((torch.int32,torch.int32),(torch.int32,torch.int64),
                                    (torch.int64,torch.int32),(torch.int64,torch.int64)):
        ctx,e=problem(2,work)
        # Scatter edge cotangents only at the true global CSR edge addresses.
        a=ctx.adjacency
        a.paddedJ=torch.cat((a.paddedJ.new_full((3,),-1),a.paddedJ,a.paddedJ.new_full((4,),-1))).to(index_dtype)
        a.edgeOffsets=(a.edgeOffsets+3).to(offset_dtype);a.numNeighbors[1]=0
        ctx.query.kinds[2]=1;ctx.reference.kinds[3]=1
        ctx=replace(ctx,properties=replace(ctx.properties,operationMode=OperationDirection.FluidToFluid))
        e['retainPairs']=False
        e['queryVelocities']=e['queryVelocities'].T.contiguous().T
        # Ignore the uninitialized, unreturned ABI scratch when retain=False.
        x,fn,_=packed(ctx,e,work)
        def selected(backend):
            def f(*v):
                y=fn(backend)(*v);return y if work else (y[0],y[3])
            return f
        a,b=selected('native')(*x),selected('warp')(*x);bars=bars_for(a)
        for ga,gb in zip(torch.autograd.grad(a,x,bars),torch.autograd.grad(b,x,bars)):
            torch.testing.assert_close(ga,gb,**tolerance(ga.dtype))
        _,t=torch.func.jvp(selected('native'),tuple(v.detach() for v in x),tuple(torch.ones_like(v)*.001 for v in x))
        assert all(torch.isfinite(v).all() for v in t)


@pytest.mark.parametrize('work',[False,True])
def test_first_order_scope_is_established_from_reference(work):
    ctx,e=problem(work=work);x,fn,_=packed(ctx,e,work)
    ref=fn('warp')(*x)[0]
    assert not torch.autograd.grad(ref.sum(),x[0],create_graph=True)[0].requires_grad
    with torch.autograd.forward_ad.dual_level():
        dual=torch.autograd.forward_ad.make_dual(x[0].detach(),torch.ones_like(x[0]))
        with pytest.raises(NotImplementedError,match='no JVPSpec'):
            fn('warp')(dual,*x[1:])
    grad=torch.autograd.grad(fn('native')(*x)[0].sum(),x[0],create_graph=True)[0]
    with pytest.raises(NotImplementedError,match='first-order'):
        torch.autograd.grad(grad.sum(),x[0])


@pytest.mark.parametrize('add',[False,True])
def test_nonreducing_work_buffer_is_ancillary_and_rate_derivatives_are_zero(add):
    ctx,e=problem(work=True);e.update(reduce=False,add=add)
    x,fn,unpack=packed(ctx,e,True)
    for backend in ('native','warp'):
        _,fresh=unpack(x);fresh['work'].data.fill_(.2)
        rate=fn(backend)(*x)[0]
        assert rate.count_nonzero()==0
        for g in torch.autograd.grad(rate.sum(),x):assert g.count_nonzero()==0
    _,t=torch.func.jvp(fn('native'),tuple(v.detach() for v in x),tuple(torch.ones_like(v) for v in x))
    assert t[0].count_nonzero()==0


def test_independent_force_equations_vjp_and_forward_finite_differences():
    ctx,e=problem(2,dtype=torch.float64);x,fn,unpack=packed(ctx,e)
    def independent(*values):
        c,f=unpack(values);return oracle(c,f)
    a,b=fn('native')(*x),independent(*x);bars=bars_for(a)
    for ga,gb in zip(torch.autograd.grad(a,x,bars,allow_unused=True),torch.autograd.grad(b,x,bars,allow_unused=True)):
        if gb is not None:torch.testing.assert_close(ga,gb,rtol=3e-9,atol=3e-9)
    values=tuple(v.detach() for v in x);d=tuple(torch.cos(v)*.01 for v in values)
    _,t=torch.func.jvp(fn('native'),values,d)
    step=1e-5
    plus=fn('native')(*(v+step*dv for v,dv in zip(values,d)))
    minus=fn('native')(*(v-step*dv for v,dv in zip(values,d)))
    for jt,a,b in zip(t,plus,minus):torch.testing.assert_close(jt,(a-b)/(2*step),rtol=3e-7,atol=3e-7)


def test_modern_batching_jacobians_empty_batches_and_classic_forward_ad():
    ctx,e=problem(1,dtype=torch.float64);x,fn,_=packed(ctx,e)
    def f(z):return fn('native')(z,*x[1:])[0]
    value=x[0].detach();direction=torch.sin(value)
    _,jvp=torch.func.jvp(f,(value,),(direction,))
    with torch.autograd.forward_ad.dual_level():
        dual=torch.autograd.forward_ad.make_dual(value,direction)
        classic=torch.autograd.forward_ad.unpack_dual(f(dual)).tangent
    torch.testing.assert_close(jvp,classic)
    torch.testing.assert_close(torch.func.jacrev(f)(value),torch.func.jacfwd(f)(value))
    batch=torch.stack((value,value+.013))
    torch.testing.assert_close(torch.vmap(f)(batch),torch.stack([f(v) for v in batch]))
    empty=batch[:0].clone().requires_grad_()
    output=torch.vmap(f)(empty)
    assert output.shape==(0,*f(value).shape)
    assert torch.autograd.grad(output.sum(),empty)[0].shape==empty.shape


def test_aliases_unused_only_fields_and_no_grad_inference():
    ctx,e=fixture(2,get_torch_precision(),equal=True)
    inputs=(ctx.query.positions,ctx.query.supports,ctx.query.masses,e['queryVelocities'])
    for v in inputs:v.requires_grad_()
    a,b=force(ctx,e,'native'),force(ctx,e,'warp')
    bars=bars_for(a)
    for ga,gb in zip(torch.autograd.grad(a,inputs,bars),torch.autograd.grad(b,inputs,bars)):
        torch.testing.assert_close(ga,gb,**tolerance(ga.dtype))
    with torch.no_grad():assert not force(ctx,e,'native')[0].requires_grad
    ctx,e=problem();unused=e['queryEnergies'].requires_grad_()
    for backend in ('native','warp'):
        g=torch.autograd.grad(call(ctx,e,backend)[0].sum(),unused)[0]
        assert g.count_nonzero()==0


@pytest.mark.parametrize('mutate',['positions','supports','neighbors','offsets'])
def test_saved_input_mutation_is_detected(mutate):
    ctx,e=problem();ctx.query.positions.requires_grad_();y=call(ctx,e,'native')[0]
    with torch.no_grad():
        if mutate=='positions':ctx.query.positions.add_(.01)
        elif mutate=='supports':ctx.reference.supports.add_(.01)
        elif mutate=='neighbors':ctx.adjacency.paddedJ[0]=1
        else:ctx.adjacency.edgeOffsets[0]=0
    with pytest.raises(RuntimeError,match='modified by an inplace operation'):y.sum().backward()


def test_products_are_native_and_deterministic_without_warp(monkeypatch):
    from warpSPH.modules.crk.native import nt_accel_ad
    import warp as wp
    build=nt_accel_ad.build;extension=build();calls=[]
    class Proxy:
        def crk_force(self,*args):calls.append('primal');return extension.crk_force(*args)
        def crk_force_product(self,*args):calls.append('product');return extension.crk_force_product(*args)
    monkeypatch.setattr(nt_accel_ad,'build',lambda:Proxy())
    def forbidden(*args,**kwargs):raise AssertionError('Warp launch in native CRK')
    monkeypatch.setattr(wp,'launch',forbidden)
    ctx,e=problem();x,fn,_=packed(ctx,e)
    with torch.backends.cudnn.flags(enabled=False):
        old=torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            results=[torch.autograd.grad(fn('native')(*x)[0].sum(),x) for _ in range(2)]
            for a,b in zip(*results):torch.testing.assert_close(a,b,rtol=0,atol=0,equal_nan=True)
            torch.func.jvp(fn('native'),tuple(v.detach() for v in x),tuple(torch.ones_like(v) for v in x))
        finally:torch.use_deterministic_algorithms(old)
    assert calls.count('product')==3


@pytest.mark.skipif(DEVICE!='cuda',reason='Select WARPSPH_TEST_DEVICE=cuda')
def test_products_caller_stream_and_graph_replay(capture_without_device_gc):
    ctx,e=problem(work=True);x,fn,_=packed(ctx,e,True)
    f=fn('native');stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            y=f(*x)[0];torch.autograd.grad(y.sum(),x)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            y=f(*x)[0];grad=torch.autograd.grad(y.sum(),x)
    stream.synchronize()
    with torch.no_grad():x[20].add_(.017)
    graph.replay();torch.cuda.current_stream().wait_stream(stream)
    fresh=torch.autograd.grad(f(*x)[0].sum(),x)
    for a,b in zip(grad,fresh):torch.testing.assert_close(a,b,**tolerance(a.dtype))


@pytest.mark.parametrize('kernel',list(KernelFunctions))
def test_all_kernel_families_vjp_and_jvp(kernel):
    ctx,e=problem(2)
    ctx=replace(ctx,properties=replace(ctx.properties,kernel=kernel))
    check_products(ctx,e)


@pytest.mark.parametrize('work',[False,True])
def test_optional_constants_limiter_overrides_and_disabled_heating(work):
    for variant in range(3):
        ctx,e=problem(2,work)
        e['calculateDudt']=False
        e['individualCs']=False;e['viscositySwitch']=False
        e['explicitPressure']=variant!=2
        p=e['crkViscosityParams']
        p.forceVanLeerOff=variant==0;p.forceVanLeerOn=variant==1
        p.enableVanLeerLimiter=variant!=2;p.enableCRKLimiter=variant!=1
        check_products(ctx,e,work)


def test_force_half_velocity_compatible_rate_composition():
    ctx,e=fixture(2,get_torch_precision(),equal=True)
    e['retainPairs']=False
    x,fn,unpack=packed(ctx,e)
    def step(backend):
        def evaluate(*values):
            c,f=unpack(values)
            acceleration=call(c,f,backend)[0]
            half=f['queryVelocities']+.001*acceleration
            f.update(half=half,finalHalf=half,dt=half.new_tensor([.002]),gamma=5/3,
                weight=.7,add=False,reduce=True,work=half.new_zeros((c.adjacency.paddedJ.numel(),2)),
                rowStart=0,queryMaterials=c.query.kinds,referenceMaterials=c.reference.kinds)
            return acceleration,call(c,f,backend,True)
        return evaluate
    actual,expected=step('native')(*x),step('warp')(*x);bars=bars_for(actual)
    ga=torch.autograd.grad(actual,x,bars)
    gb=torch.autograd.grad(expected,x,bars)
    for a,b in zip(ga,gb):torch.testing.assert_close(a,b,**tolerance(a.dtype))
    d=tuple(torch.cos(v)*.003 for v in x)
    _,t=torch.func.jvp(step('native'),tuple(v.detach() for v in x),d)
    torch.testing.assert_close(sum((a*b).sum() for a,b in zip(t,bars)),
        sum((a*b).sum() for a,b in zip(ga,d)),**tolerance(x[0].dtype))


def test_material_entropy_partition_matches_independent_composition():
    ctx,e=problem(2,True,dtype=torch.float64)
    x,fn,unpack=packed(ctx,e,True)
    table=x[0].new_tensor([1.4,1.4,5/3],requires_grad=True)
    qids=torch.arange(7,device=DEVICE,dtype=torch.int32)%3
    rids=torch.arange(11,device=DEVICE,dtype=torch.int32)%3
    def evaluate(*args,manual=False):
        c,f=unpack(args[:-1]);gamma=args[-1]
        f.update(materialTable=gamma,queryMaterials=qids,referenceMaterials=rids)
        if not manual:return call(c,f,'native',True)
        _,ap,av,_=call(c,f,'native')
        pair=(ap+av).reshape(7,11,2)
        gi,gj=gamma[qids.long()][:,None],gamma[rids.long()][None,:]
        si=f['queryPressures'][:,None]/c.query.densities[:,None].pow(gi)
        sj=f['referencePressures'][None,:]/c.reference.densities[None,:].pow(gj)
        estimate=c.query.masses[:,None]*((f['half'][None]-f['half'][2:9,None])*pair).sum(-1)*f['dt'][0]
        lo=torch.minimum(si.abs(),sj.abs());hi=torch.maximum(si.abs(),sj.abs())
        low=((estimate>=0)&(si>=sj))|((estimate<0)&(si<sj))
        fraction=torch.where(low,lo/(lo+hi+1e-14),hi/(lo+hi+1e-14))
        fraction=torch.where((gi!=gj)|(si==sj),.5,fraction).clamp(0,1)
        return (((f['finalHalf'][None]-f['finalHalf'][2:9,None])*pair).sum(-1)*fraction*f['weight']).sum(-1)
    args=(*x,table)
    a,b=evaluate(*args),evaluate(*args,manual=True);bar=bars_for((a,))[0]
    torch.testing.assert_close(a,b,rtol=2e-12,atol=2e-12)
    ga=torch.autograd.grad(a,args,bar)
    gb=torch.autograd.grad(b,args,bar,allow_unused=True)
    for va,vb in zip(ga,gb):
        if vb is not None:torch.testing.assert_close(va,vb,rtol=2e-9,atol=2e-9)
    directions=tuple(torch.cos(v)*.01 for v in args)
    _,ta=torch.func.jvp(evaluate,tuple(v.detach() for v in args),directions)
    _,tb=torch.func.jvp(lambda *v:evaluate(*v,manual=True),tuple(v.detach() for v in args),directions)
    torch.testing.assert_close(ta,tb,rtol=2e-10,atol=2e-10)


@pytest.mark.parametrize('population',['query','reference'])
def test_empty_population_products(population):
    ctx,e=problem(2)
    q,r=ctx.query,ctx.reference
    c=ctx.corrections
    def empty_state(s):
        return replace(s,positions=s.positions[:0],supports=s.supports[:0],masses=s.masses[:0],
            kinds=s.kinds[:0],densities=s.densities[:0])
    if population=='query':
        q=empty_state(q);volumes=(c.volumes[0][:0],c.volumes[1]);crk=(CRKState(*(v[:0] for v in (c.crk[0].A,c.crk[0].B,c.crk[0].gradA,c.crk[0].gradB))),c.crk[1])
    else:
        r=empty_state(r);volumes=(c.volumes[0],c.volumes[1][:0]);crk=(c.crk[0],CRKState(*(v[:0] for v in (c.crk[1].A,c.crk[1].B,c.crk[1].gradA,c.crk[1].gradB))))
    for name in EXTRAS:
        if name.startswith(population):e[name]=e[name][:0]
    a=ctx.adjacency;n=len(q.positions)
    adj=AdjacencyList(None,a.paddedJ[:0],a.numNeighbors.new_zeros(n),a.edgeOffsets.new_zeros(n),n,len(r.positions),numEdges=0)
    ctx=replace(ctx,query=q,reference=r,corrections=replace(c,volumes=volumes,crk=crk),adjacency=adj)
    x,fn,_=packed(ctx,e)
    y=fn('native')(*x)
    assert all(v.count_nonzero()==0 for v in y)
    assert all(v.count_nonzero()==0 for v in torch.autograd.grad(y,x,tuple(torch.ones_like(v) for v in y)))
    _,t=torch.func.jvp(fn('native'),tuple(v.detach() for v in x),tuple(torch.ones_like(v) for v in x))
    assert all(v.count_nonzero()==0 for v in t)


def test_empty_batch_of_unused_energies_has_zero_derivatives():
    ctx,e=problem(1)
    energy=e['queryEnergies']
    def f(u):return call(ctx,dict(e,queryEnergies=u),'native')[0]
    for size in (0,2):
        values=energy.expand(size,-1).clone().requires_grad_()
        y=torch.vmap(f)(values)
        g=torch.autograd.grad(y.sum(),values)[0]
        assert g.shape==values.shape and g.count_nonzero()==0


def test_gradcheck_reverse_and_forward_for_geometry_support_and_pressure():
    ctx,e=problem(1,dtype=torch.float64);x,fn,_=packed(ctx,e)
    def f(z,h,p):
        args=list(x);args[0]=z;args[2]=h;args[28]=p
        y=fn('native')(*args)
        return y[0],y[3]
    assert torch.autograd.gradcheck(f,(x[0],x[2],x[28]),check_forward_ad=True,
        rtol=2e-5,atol=2e-6)


@pytest.mark.parametrize('kernel',[KernelFunctions.Wendland2,KernelFunctions.Wendland4,
    KernelFunctions.Wendland6,KernelFunctions.CubicSpline,KernelFunctions.QuarticSpline,
    KernelFunctions.QuinticSpline,KernelFunctions.Spiky])
def test_kernel_value_upper_clamp_tie_keeps_reference_adjoint(kernel):
    ctx,e=problem(2)
    delta=2.**(-25 if ctx.query.positions.dtype==torch.float32 else -54)
    ctx.query.positions[0]=0;ctx.reference.positions[0]=0;ctx.reference.positions[0,0]=delta
    ctx=replace(ctx,properties=replace(ctx.properties,kernel=kernel))
    check_products(ctx,e)
