"""Local FP32 VJP budgets for the conditioned CPU 3D CSR/grid fixture.

Each isolated pair must meet the unchanged 4e-5 absolute/relative contract.
Recompose both full query-position bars from those measured pair bars and bound
FP32 accumulation by gamma_n * sum(abs(pair bars)). The resulting comparison
budget is the sum of the original pair budgets plus those accumulation bounds;
it is derived from tested local products, not a new global tolerance.
"""
from dataclasses import replace
import torch
from _liu_contract import close


def assert_query_reduction(ctx,values,run,seed,native,reference,params):
    assert values[0].dtype==torch.float32 and values[0].device.type=='cpu'
    assert params.riemannSolver==0 and params.stateLimiter==1 and params.cubicVolume and params.interfaceClamp and params.timeCentredEnergy
    assert ctx.domain.dim==3 and bool(ctx.domain.periodic.all())
    assert native.shape==reference.shape==(7,3) and len(values[1])==11
    assert len(seed)==2 and bool((seed[0]==1).all()) and bool((seed[1]==1).all())
    nr=len(values[1]);n=len(values[0]);dtype=torch.float64
    sums=[torch.zeros_like(native,dtype=dtype) for _ in range(2)]
    magnitudes=[torch.zeros_like(native,dtype=dtype) for _ in range(2)]
    pair_budget=torch.zeros_like(native,dtype=dtype)
    for i in range(n):
        for j in range(nr):
            if i==j:continue
            a=ctx.adjacency
            counts=torch.zeros_like(a.numNeighbors);counts[i]=1
            single=replace(a,paddedI=None,paddedJ=a.paddedJ.new_tensor([j]),edgeOffsets=torch.zeros_like(a.edgeOffsets),numNeighbors=counts,numEdges=1)
            local=[]
            for backend in ('native','warp'):
                y=run(values,backend=backend,adjacency=single)
                local.append(torch.autograd.grad(y,values[0],seed,allow_unused=False)[0].detach())
            close(*local)
            # Nonalias populations: only row i can contribute to query i.
            for k,g in enumerate(local):
                rest=g.clone();rest[i]=0;assert not rest.count_nonzero()
                sums[k][i]+=g[i].double();magnitudes[k][i]+=g[i].double().abs()
            pair_budget[i]+=4e-5*(1+local[1][i].double().abs())
    u=2.**-24;operations=4*nr+16;gamma=operations*u/(1-operations*u)
    bounds=[gamma*z+2.**-149 for z in magnitudes]
    # For grid callers this also proves inclusion of the whole CSR pool.
    for result,total,bound in zip((native,reference),sums,bounds):
        assert bool(((result.double()-total).abs()<=bound).all()),(result,total,bound)
    budget=pair_budget+bounds[0]+bounds[1]
    mismatch=(native.double()-reference.double()).abs()>4e-5*(1+reference.double().abs())
    assert bool(mismatch.any())
    # The exception cannot accept a missing aggregate derivative.
    assert bool((budget[mismatch]<.05*reference.double().abs()[mismatch]).all())
    assert bool(((native.double()-reference.double()).abs()<=budget).all()),(native,reference,budget)
    return budget
