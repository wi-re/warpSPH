#!/usr/bin/env python3
"""Fixed-input GPU arithmetic diagnostic, no evolving physical trajectory."""
from pathlib import Path
import argparse,json,math,os
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--capture',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
from warpSPHBootstrap import bootstrap
bootstrap(precision='float32')
import torch,warp as wp
from warpSPH.modules.artificialCompressible.referenceExecution import arithmetic
from warpSPH.modules.artificialCompressible.referenceExecution.point_implicit import point_implicit_factors
from acsph_reference.diagnostic_state import map_tensors
from warpSPHCore.type_config import scalar_t

@wp.kernel
def _difference(x:wp.array(dtype=scalar_t),xp:wp.array(dtype=scalar_t),xpp:wp.array(dtype=scalar_t),alpha:scalar_t,gamma:scalar_t,out:wp.array(dtype=scalar_t)):
    i=wp.tid();out[i]=alpha*(x[i]-xp[i])-gamma*(xp[i]-xpp[i])

payload=map_tensors(torch.load(a.capture,map_location='cpu',weights_only=False),device='cuda:0');p=payload['problem'];r=payload['result'];x=r.positions;v=r.velocities;xp,xpp=p.history[:2];alpha,beta,gamma=p.bdf
source=arithmetic.launch(arithmetic._bdf,[x,xp,xpp,alpha,beta,gamma],torch.empty_like(x))
difference=arithmetic.launch(_difference,[x,xp,xpp,alpha,gamma],torch.empty_like(x))
truth=alpha*x.double()+beta*xp.double()+gamma*xpp.double()
f=p.state.kinds==0;bulk=f & (x[:,0].abs()<.5-p.state.supports) & (x[:,1]>-.5+p.state.supports) & (x[:,1]<-p.state.supports)
vmax=max(1e-5,min(.1*float(p.schemeConfig.fluid.fixedSoundSpeed),float(v[f].norm(dim=-1).max())))
norm=lambda q:float(q[bulk].double().square().sum().sqrt()/p.nFluid/vmax)
_,weights=point_implicit_factors(p.tableau,p.dtau,2*p.dtau,alpha,'source')
rate=v-source;split=x.clone();total=0.
for i in range(3):
    weight=weights[i]*p.dtau*float(p.tableau.b[i]);total+=weight;split=arithmetic.rk(split,rate,weight)
combined=arithmetic.rk(x,rate,total)
changed_split=(split!=x).any(-1);changed_combined=(combined!=x).any(-1)
report=dict(capture=str(a.capture),mode='Fixed saved FP32 inputs; no simulation or precision promotion',bulkParticles=int(bulk.sum()),
    sourceBdfErrorVsFP64Inputs=norm(source.double()-truth),differenceBdfErrorVsFP64Inputs=norm(difference.double()-truth),
    sourcePositionResidualAtSavedFinalVelocity=norm(v-source),differencePositionResidualAtSavedFinalVelocity=norm(v-difference),
    sourcePositionEpsilonAtSavedFinalVelocity=math.log10(norm(v-source)),differencePositionEpsilonAtSavedFinalVelocity=math.log10(norm(v-difference)),
    sourceVsDifferenceChangedBulkParticles=int(((source!=difference).any(-1)&bulk).sum()),
    splitRkFrozenRateChangedBulkParticles=int((changed_split&bulk).sum()),combinedRkFrozenRateChangedBulkParticles=int((changed_combined&bulk).sum()),
    combinedMovesWhereSplitSticks=int((changed_combined&~changed_split&bulk).sum()),
    interpretation='BDF errors use exactly the same stored FP32 coordinates/history, evaluated in FP64. Saved final state and frozen-rate RK probes are not the last-stage convergence metric. No fields or histories were changed in a trajectory.')
a.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
