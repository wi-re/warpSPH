"""Unused reference-volume division replay behind the neighbor-sum gate."""
from dataclasses import replace
import os
import pytest
import torch
import warpSPHCore as sph
from _sum_contract import case as geometry_case
from _liu_contract import close
from warpSPH.modules.util.wp_sum import warpSum


def case(condition='regular',volumes='none',alias=False):
    q,r,d,p,a,v,states,_=geometry_case(2)
    with torch.no_grad():
        q.kinds.fill_(1);q.kinds[0]=0;r.kinds.zero_()
        a.numNeighbors.zero_();a.numNeighbors[0]=1;a.paddedJ[0]=1
        if condition in ('zero_density','zero_over_zero'):v[7].zero_()
        if condition=='zero_over_zero':v[5].zero_()
        if condition=='nan_mass':v[5].fill_(float('nan'))
        if condition=='inf_mass':v[5].fill_(float('inf'))
        if condition=='nan_density':v[7].fill_(float('nan'))
    p=replace(p,operationMode=sph.OperationDirection.FluidToFluid)
    if alias:v=(*v[:16],v[5])
    def run(values,backend='native'):
        qi,rj,domain=states(values)
        old=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        kwargs=dict(queryVolumes=values[14] if volumes in ('query','both') else None,referenceVolumes=values[15] if volumes in ('reference','both') else None)
        try:return warpSum(qi,p,domain,values[16],adjacency=a,referenceParticles=rj,**kwargs)
        finally:
            if old is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=old
    return q,r,a,v,run


def bars(y,v,seed):return tuple(torch.zeros_like(x) if g is None else g for x,g in zip(v,torch.autograd.grad(y,v,seed,allow_unused=True)))


@pytest.mark.parametrize('condition',['regular','zero_density','zero_over_zero','nan_mass','inf_mass','nan_density'])
@pytest.mark.parametrize('volumes',['none','both'])
def test_unused_division_reverse_and_selected_forward(condition,volumes):
    q,r,a,v,run=case(condition,volumes)
    for zero in (False,True):
        y,z=run(v),run(v,'warp');close(y,z)
        seed=torch.zeros_like(y) if zero else torch.linspace(.2,.8,len(y),device=y.device,dtype=y.dtype)
        for x,w in zip(bars(y,v,seed),bars(z,v,seed)):close(x,w)
    t=tuple(torch.ones_like(x)*.007 for x in v)
    with torch.autograd.forward_ad.dual_level():
        actual=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,d) for x,d in zip(v,t)))).tangent
    # Every admitted edge contributes only the field direction, including when
    # the unused mass/density quotient is undefined.
    expected=torch.zeros_like(v[2]);expected[0]=t[16][1];close(actual,expected)


@pytest.mark.parametrize('volumes',['query','reference'])
def test_one_sided_explicit_volume_suppresses_the_division(volumes):
    q,r,a,v,run=case('zero_density',volumes)
    for backend in ('native','warp'):
        g=bars(run(v,backend),v,torch.ones_like(v[2]));assert not g[5].count_nonzero() and not g[7].count_nonzero()


@pytest.mark.parametrize('skip',['query','reference','empty'])
def test_unvisited_singular_division_has_zero_adjoints(skip):
    q,r,a,v,run=case('zero_density')
    if skip=='query':q.kinds.fill_(1)
    elif skip=='reference':r.kinds.fill_(1)
    else:a.numNeighbors.zero_()
    for backend in ('native','warp'):
        y=run(v,backend);assert not y.count_nonzero()
        for g in bars(y,v,torch.ones_like(y)):assert not g.count_nonzero()


def test_shared_field_mass_role_and_duplicate_edges():
    q,r,a,v,run=case('zero_density',alias=True)
    a.numNeighbors[0]=2;a.paddedJ[:2].fill_(1)
    x,y=run(v),run(v,'warp');close(x,y)
    for a,b in zip(bars(x,v,torch.ones_like(x)),bars(y,v,torch.ones_like(y))):close(a,b)


def test_actual_reverse_forward_gradcheck_without_explicit_volumes():
    q,r,a,v,run=case()
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True)


@pytest.mark.gpu
def test_unused_volume_reverse_capture(capture_without_device_gc):
    q,r,a,v,run=case('zero_density')
    if v[0].device.type!='cuda':pytest.skip('CUDA capture contract')
    def evaluate():
        y=run(v);return y,*bars(y,v,torch.ones_like(y))
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):evaluate()
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):out=evaluate()
    graph.replay();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):expected=evaluate()
    torch.cuda.current_stream().wait_stream(stream)
    for x,y in zip(out,expected):close(x,y)
