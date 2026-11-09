#!/usr/bin/env python3
"""Inspect actual final-stage residuals of one captured ACSPH solve.

The observer must reproduce the saved source tensors and controller history before
its residual fields are interpreted. This is a fixed-input diagnostic, not a
trajectory or restart with changed physics. No extra pseudo-iteration is evaluated.
"""
from pathlib import Path
from dataclasses import replace
import argparse,inspect,json,time
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--capture',type=Path,required=True);ap.add_argument('--row',type=Path,required=True)
ap.add_argument('--out',type=Path,required=True);ap.add_argument('--precision',choices=('float32','float64'),required=True)
ap.add_argument('--reference',type=Path,help='Exact same-precision solve-output.pt and result.json reference directory')
a=ap.parse_args()
from warpSPHBootstrap import bootstrap
bootstrap(precision=a.precision)
import torch
from acsph_reference.diagnostic_state import map_tensors,tensor_fingerprints
from warpSPH.modules.artificialCompressible.referenceExecution import ExecutionOptions
from warpSPH.modules.artificialCompressible.referenceExecution.qualified_reference import QualifiedReference
a.out.mkdir(parents=True,exist_ok=False)
saved=torch.load(a.capture,map_location='cpu',weights_only=False)
run=map_tensors(saved,device='cuda:0',dtype=getattr(torch,a.precision));p=run['problem']
variant=json.loads(a.row.read_text())['acsph_variant'];periodic=bool(p.config.domain.periodic.any())
p.schemeConfig._dyngpusphExecution=ExecutionOptions(a.out,compact=not periodic,allow_periodic=periodic,**variant)
p.schemeConfig._dyngpusphGraphValidated=False;p.schemeConfig._acsphGraphDisabled=None
options={k:v for k,v in variant.items() if k in inspect.signature(QualifiedReference).parameters}
ref=QualifiedReference(a.out,compact=not periodic,capture_first_iteration=True,capture_last_iteration=True,**options)
print('RESIDUAL_OBSERVER_START',a.precision,flush=True);start=time.monotonic()
r=ref.solve(p,run['x0'],run['v0'],run['p0']);torch.cuda.synchronize();diag=p.schemeConfig._dyngpusphSolveDiagnostics
expected=saved['result'];history=saved['diagnostics']['history']
if a.reference:
 expected=torch.load(a.reference/'solve-output.pt',map_location='cpu',weights_only=False)['result'];history=json.loads((a.reference/'result.json').read_text())['history']
assert a.precision=='float32' or a.reference,'FP64 requires exact same-precision reference after the FP32 gate'
exact=tensor_fingerprints(map_tensors(r,device='cpu'))==tensor_fingerprints(expected);exact_history=diag['history']==history
assert exact and exact_history,'Observer changed source result/history'
out=map_tensors(ref.last_iteration,device='cpu');assert out[7].tolist()==[diag['epsilonV'],diag['epsilonP']]
f=p.fluidIndex.cpu();pos=r.positions.detach().cpu();vel=r.velocities.detach().cpu();kx=out[8].double();kp=out[9].double();n=len(f)
q=kx[f].square().sum(-1);normvel=vel[f].double().norm(dim=-1).max().clamp(1e-5,.1*float(p.schemeConfig.fluid.fixedSoundSpeed));order=q.argsort(descending=True);st=map_tensors(p.state,device='cpu')
wall=pos[st.kinds==1];top=f[order[:20]];nearest=torch.cdist(pos[top],wall).min(-1).values
from warpSPH.modules.artificialCompressible.wallClosure import bounceVelocities
pb=p
if p.schemeConfig.acParams.incrementalPositions:
 pb=replace(p,positionOrigin=run['x0'],positionLow=p.positionLow if p.positionLow is not None else torch.zeros_like(run['x0']),previousPositionStep=p.previousPositionStep if p.previousPositionStep is not None else p.history[0]-p.history[1])
bx,bv=ref.source_bdf(pb,r.positionStep if p.schemeConfig.acParams.incrementalPositions else r.positions,r.velocities)
accepted_kx=map_tensors(bounceVelocities(p.bounce,r.positions,r.velocities)-bx,device='cpu').double()
accepted_q=accepted_kx[f].square().sum(-1)
last_inputs=map_tensors(ref.last_inputs,device='cpu')
update_x=out[0]-last_inputs[0];update_v=out[1]-last_inputs[1];update_p=out[2]-last_inputs[2]
extra=dict(acceptedKinematicEpsilon=float(torch.log10(accepted_q.sum().sqrt()/(n*normvel))),acceptedKinematicRMS=float(accepted_q.mean().sqrt()),lastUpdatePositionRMS=float(update_x[f].double().square().mean().sqrt()),lastUpdateVelocityRMS=float(update_v[f].double().square().mean().sqrt()),lastUpdatePressureRMS=float(update_p[f].double().square().mean().sqrt()))
record=dict(precision=a.precision,iterations=diag['iterations'],epsilonV=diag['epsilonV'],epsilonP=diag['epsilonP'],exitReason=diag['exitReason'],exactResultTensorBits=exact,exactControllerHistory=exact_history,seconds=time.monotonic()-start,graphValidated=bool(p.schemeConfig._dyngpusphGraphValidated),metricMatchesActualLastStage=True,nFluid=n,dx=float(p.config.dx),normalizingSpeed=float(normvel),residualRMS=float(q.mean().sqrt()),requiredRMS=float(n**.5*normvel*10**p.schemeConfig.acParams.epsilonV),residualMaximum=float(q.max().sqrt()),top1SquaredFraction=float(q.max()/q.sum()),top5PercentSquaredFraction=float(q[order[:max(1,int(.05*n))]].sum()/q.sum()),fluidSpeeds={str(v):float(torch.quantile(vel[f].double().norm(dim=-1),v)) for v in (.5,.9,.99,.999,1.)},top=[dict(uid=int(st.UIDs[t]),index=int(t),position=pos[t].tolist(),velocity=vel[t].tolist(),positionResidual=kx[t].tolist(),wallDistanceDx=float(nearest[i])/float(p.config.dx)) for i,t in enumerate(top)],history=diag['history'])
torch.save(dict(result=map_tensors(r,device='cpu'),lastIteration=out,fluidIndex=f,kinds=st.kinds,UIDs=st.UIDs,inputPositions=saved['x0'],candidate=map_tensors(ref.diagnostic_candidate,device='cpu'),acceptedKinematicResidual=accepted_kx,lastInputs=last_inputs),a.out/'residual-fields.pt')
record.update(extra)
(a.out/'result.json').write_text(json.dumps(record,indent=2)+'\n');print('RESIDUAL_OBSERVER_RESULT',json.dumps({k:v for k,v in record.items() if k not in ('history','top')}),flush=True)
