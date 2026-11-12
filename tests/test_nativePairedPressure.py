"""Pressure reduction, density quotient and single-scatter overflow controls."""
from dataclasses import replace
import math
import pytest,torch
import warpSPHCore as sph
from warpSPH.enumTypes import PressureForceScheme
from warpSPH.modules.pressure.native import nt_surface_ad as ad
from test_nativeSurfacePressureAD import case,equation,bars
from test_nativePairedDensity import one_reference
from _liu_contract import close

def exact_pairs(pairs):return pairs.new_tensor([math.fsum(row) for row in pairs.detach().cpu().flatten(1).T.tolist()]).reshape(pairs.shape[1:])

@pytest.mark.parametrize('scheme',list(PressureForceScheme))
@pytest.mark.parametrize('grid',[False,True])
def test_independent_pressure_products_and_density_quotient(scheme,grid):
 ctx,v,states,run=case(2);adjacency=ctx.adjacency
 if grid:
  from warpSPHCore.radiusSearch import buildCompactHashMap
  q,r,d=states(v)
  with torch.no_grad():adjacency=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode)
 y=run(v,scheme=scheme,adjacency=adjacency);seed=torch.sin(torch.arange(y.numel(),device=y.device,dtype=y.dtype).reshape_as(y)+.3);gradient=bars(y,v,seed)
 direction=tuple(torch.sin(torch.arange(x.numel(),device=x.device,dtype=x.dtype).reshape_as(x)+k+.4)*.001 for k,x in enumerate(v))
 with torch.autograd.forward_ad.dual_level():
  primal,jvp=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction)),scheme=scheme,adjacency=adjacency))
 close(primal,y);close((seed.double()*jvp.double()).sum().to(y),sum((g.double()*t.double()).sum() for g,t in zip(gradient,direction)).to(y))
 independent=lambda values:equation(values,ctx,scheme=scheme)
 inputs=tuple(x.detach().double() for x in v);directions=tuple(x.double() for x in direction);close(y,independent(inputs).to(y))
 eps=1e-5;difference=(independent(tuple(x+eps*t for x,t in zip(inputs,directions)))-independent(tuple(x-eps*t for x,t in zip(inputs,directions))))/(2*eps)
 torch.testing.assert_close(jvp.double(),difference,atol=3e-5,rtol=1e-3)
 torch.testing.assert_close(sum((g.double()*t).sum() for g,t in zip(gradient,directions)),(seed.double()*difference).sum(),atol=3e-5,rtol=1e-3)

@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
def test_all_2d_pressure_kernel_pair_reductions(kernel):
 ctx,values,_,run=case(2);v=list(values);v[6]=torch.ones_like(v[6]);properties=replace(ctx.properties,kernel=kernel)
 pairs=torch.stack([run(v,properties=properties,adjacency=one_reference(ctx,j)) for j in range(len(ctx.reference.positions))]);close(run(v,properties=properties),exact_pairs(pairs))

def test_pressure_actual_tree_overflow_reverse_does_not_scatter_twice():
 # Guard/AD routing only; this artificial input is not a precision-feasibility
 # criterion and does not justify wider arithmetic in ordinary fluid rows.
 ctx,values,_,run=case(2,correction=False,volume=False)
 if values[0].dtype!=torch.float32:pytest.skip('FP32 exceptional pressure replay contract')
 v=[x.detach().clone() for x in values];v[0][:]=v[0].new_tensor([.25,.25]);v[1][:]=v[1].new_tensor([.375,.375]);v[2].fill_(.5);v[3].fill_(.5);v[5].fill_(.1);v[6].fill_(1);v[7].fill_(1);v[19].zero_();v[20].zero_()
 v[20][:7]=1;v[20][7:]=-1
 kwargs=dict(scheme=PressureForceScheme.conservative,mask='none')
 def pair_values():return torch.stack([run(v,adjacency=one_reference(ctx,j),**kwargs) for j in range(len(ctx.reference.positions))])
 pairs=pair_values()
 scale=(torch.finfo(torch.float32).max/4)/float(pairs.abs().max());v[20].mul_(scale);pairs=pair_values()
 assert torch.isfinite(pairs).all();expected=exact_pairs(pairs)
 first=pairs[:8];tree=(first[0]+first[1])+(first[2]+first[3]);tree=tree+((first[4]+first[5])+(first[6]+first[7]));assert torch.isinf(tree).all()
 for k in [6,19,20]:v[k].requires_grad_()
 y=run(v,**kwargs);torch.testing.assert_close(y,expected,atol=0,rtol=0)
 seed=torch.zeros_like(y);seed[:,0]=1
 gradients=torch.autograd.grad(y,(v[6],v[19],v[20]),seed)
 unit=[x.detach().clone() for x in v];unit[19].zero_();unit[20].zero_();unit[20][0]=1
 coefficient=run(unit,adjacency=one_reference(ctx,0),**kwargs)
 nref=len(ctx.reference.positions)
 close(gradients[0],-y.detach()[:,0]);close(gradients[1],-nref*coefficient[:,0]);close(gradients[2],coefficient[:,0].double().sum().to(y).expand_as(v[20]))
 for role in [6,19,20]:
  direction=torch.cos(torch.arange(v[role].numel(),device=y.device,dtype=y.dtype)).reshape_as(v[role])*.01
  duals=list(v)
  with torch.autograd.forward_ad.dual_level():
   duals[role]=torch.autograd.forward_ad.make_dual(v[role],direction);primal,jvp=torch.autograd.forward_ad.unpack_dual(run(duals,**kwargs))
  torch.testing.assert_close(primal,y,atol=0,rtol=0)
  target=(-y.detach()*direction[:,None] if role==6 else -nref*coefficient*direction[:,None] if role==19 else coefficient*direction.double().sum().to(y))
  close(jvp,target)
 plain=torch.zeros_like(expected)
 for value in pairs:plain+=value
 assert not torch.equal(plain,expected)
 assert torch.isinf(plain).all()
