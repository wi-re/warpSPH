"""Independent 2D velocity products and ordinary-FP32 reduction controls."""
import math
import pytest,torch
import warpSPHCore as sph
from test_nativeDeltaViscosityAD import case,equation
from test_nativeDeltaDensityAD import bars
from test_nativePairedDensity import one_reference
from _liu_contract import close

def exact_pairs(pairs):
 return pairs.new_tensor([math.fsum(row) for row in pairs.detach().cpu().flatten(1).T.tolist()]).reshape(pairs.shape[1:])

@pytest.mark.parametrize('inviscid',[False,True])
@pytest.mark.parametrize('approach',[False,True])
@pytest.mark.parametrize('morris',[False,True])
@pytest.mark.parametrize('grid',[False,True])
def test_independent_2d_branches_products(inviscid,approach,morris,grid):
 ctx,v,states,run=case(2,correction='all',inviscid=inviscid,approach=approach,morris=morris)
 adjacency=ctx.adjacency
 if grid:
  from warpSPHCore.radiusSearch import buildCompactHashMap
  q,r,d=states(v)
  with torch.no_grad():adjacency=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode)
 y=run(v,adjacency=adjacency);seed=torch.sin(torch.arange(y.numel(),device=y.device,dtype=y.dtype).reshape_as(y)+.3)
 gradient=bars(y,v,seed)
 direction=tuple(torch.sin(torch.arange(x.numel(),device=x.device,dtype=x.dtype).reshape_as(x)+k+.4)*.001 for k,x in enumerate(v))
 with torch.autograd.forward_ad.dual_level():
  primal,jvp=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction)),adjacency=adjacency))
 close(primal,y)
 close((seed.double()*jvp.double()).sum().to(y),sum((g.double()*t.double()).sum() for g,t in zip(gradient,direction)).to(y))
 independent=lambda values:equation(values,ctx,correction='all',inviscid=inviscid,approach=approach,morris=morris)
 inputs=tuple(x.detach().double() for x in v);directions=tuple(x.double() for x in direction);close(y,independent(inputs).to(y))
 eps=1e-5;difference=(independent(tuple(x+eps*t for x,t in zip(inputs,directions)))-independent(tuple(x-eps*t for x,t in zip(inputs,directions))))/(2*eps)
 torch.testing.assert_close(jvp.double(),difference,atol=3e-5,rtol=1e-3)
 torch.testing.assert_close(sum((g.double()*t).sum() for g,t in zip(gradient,directions)),(seed.double()*difference).sum(),atol=3e-5,rtol=1e-3)

@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
def test_all_2d_kernel_pair_reductions(kernel):
 ctx,v,_,run=case(2,correction='all',kernel=kernel)
 pairs=torch.stack([run(v,adjacency=one_reference(ctx,j)) for j in range(len(ctx.reference.positions))]);close(run(v),exact_pairs(pairs))

def test_exceptional_vector_intermediate_overflow():
 # Robustness/routing contract only: this artificial input does not assess
 # whether FP32 is suitable for a physical workload or justify wider defaults.
 ctx,values,_,run=case(2,correction='raw',inviscid=True,approach=False,morris=False)
 if values[0].dtype!=torch.float32:pytest.skip('FP32 intermediate-overflow replay contract')
 v=[x.detach().clone() for x in values]
 v[0][:]=v[0].new_tensor([.25,.25]);v[1][:]=v[1].new_tensor([.375,.375]);v[2].fill_(.5);v[3].fill_(.5);v[5].fill_(1);v[6].fill_(1);v[7].fill_(1);v[8].zero_();v[9].zero_()
 v[9][:7,0]=4096;v[9][7:,0]=-4096
 def pair_values():return torch.stack([run(v,adjacency=one_reference(ctx,j)) for j in range(len(ctx.reference.positions))])
 pairs=pair_values();scale=(torch.finfo(torch.float32).max/4)/float(pairs.abs().max());v[5].fill_(scale);pairs=pair_values();assert torch.isfinite(pairs).all()
 # Seven positives force actual overflow in the first balanced block; the
 # complete seven-minus-four sum remains representable. Preserve existing replay.
 first=pairs[:8];tree=(first[0]+first[1])+(first[2]+first[3]);tree=tree+((first[4]+first[5])+(first[6]+first[7]));assert torch.isinf(tree).all()
 expected=exact_pairs(pairs);assert torch.isfinite(expected).all();torch.testing.assert_close(run(v),expected,atol=0,rtol=0)
