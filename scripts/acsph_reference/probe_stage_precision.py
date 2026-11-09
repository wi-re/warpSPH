#!/usr/bin/env python3
"""Same stored FP32 state: explicit eager stage operators, no trajectory advance."""
from pathlib import Path
from dataclasses import replace
import argparse,json,time
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,required=True)
ap.add_argument('--mode',choices=('prepare','source32','source64','matched-upstream64','closure64-in-fp32','wall-pressure64-in-fp32','moments64-in-fp32'),required=True)
a=ap.parse_args();root=a.root.resolve()
from warpSPHBootstrap import bootstrap
precision='float64' if a.mode in ('source64','matched-upstream64') else 'float32'
bootstrap(precision=precision)
import torch
from acsph_reference.diagnostic_state import map_tensors,tensor_fingerprints
from warpSPHCore import buildVerletList
from warpSPH.modules.artificialCompressible.referenceExecution.qualified_reference import QualifiedReference,SolveWorkspace
from warpSPH.modules.artificialCompressible.referenceExecution.traversal import StageTraversal
from warpSPH.modules.artificialCompressible.referenceExecution import ExecutionOptions
from warpSPH.modules.artificialCompressible.workingState import workingState
from warpSPH.modules.artificialCompressible.referenceExecution.cone import raw_surface
from warpSPH.modules.artificialCompressible.surfaceFlags import diffusionTaper
from warpSPH.modules.artificialCompressible import dyngpusphOperators as ops
from warpSPH.modules.artificialCompressible.wallClosure import bounceVelocities
root.mkdir(parents=True,exist_ok=True)
if a.mode=='prepare':
    manifest=json.loads((root.parent/'manifest.json').read_text());capture=Path(manifest['capture'])
    saved=map_tensors(torch.load(capture,map_location='cpu',weights_only=False),device='cuda:0',dtype=torch.float32)
    p=saved['problem'];variant=json.loads((capture.parent/'input.json').read_text())['acsph_variant']
    periodic=bool(p.config.domain.periodic.any())
    p.schemeConfig._dyngpusphExecution=ExecutionOptions(root,compact=not periodic,allow_periodic=periodic,**variant)
    p.schemeConfig._dyngpusphGraphValidated=False;p.schemeConfig._acsphGraphDisabled=None
    ref=QualifiedReference(root,compact=not periodic,capture_first_iteration=True,**{k:variant[k] for k in ('pressure_trim','cone_angles','point_implicit','shift_history','cell_membership','position_form')})
    result=ref.solve(p,saved['x0'],saved['v0'],saved['p0'])
    assert tensor_fingerprints(map_tensors(result,device='cpu'))==tensor_fingerprints(map_tensors(saved['result'],device='cpu')),'Full source result changed'
    assert p.schemeConfig._dyngpusphSolveDiagnostics['history']==saved['diagnostics']['history'],'Full source controller history changed'
    initial=ref.first_iteration
    metric=initial[7].detach().cpu().tolist();expected=saved['diagnostics']['history'][0]
    assert metric==[expected['epsilonV'],expected['epsilonP']],(metric,expected)
    p=replace(p,positionOrigin=saved['x0'],positionLow=p.positionLow if p.positionLow is not None else torch.zeros_like(saved['x0']),previousPositionStep=p.previousPositionStep if p.previousPositionStep is not None else p.history[0]-p.history[1])
    payload=dict(problem=p,result=saved['result'],switch=initial[6],adjacency=ref.diagnostic_candidate,cellPositions=saved['x0'])
    torch.save(map_tensors(payload,device='cpu'),root/'stage-input.pt')
    (root/'preparation.json').write_text(json.dumps(dict(passed=True,initialIterationMetricExact=True,fullSourceResultAndHistoryExact=True,metric=metric,mode='Next operator stage at saved FP32 solution; not the last-stage convergence residual'),indent=2)+'\n')
    print('STAGE_PREPARED',metric,flush=True);raise SystemExit(0)
assert json.loads((root/'preparation.json').read_text())['passed']
run=map_tensors(torch.load(root/'stage-input.pt',map_location='cpu',weights_only=False),device='cuda:0',dtype=getattr(torch,precision))
p=run['problem'];r=run['result'];st=workingState(p.state,r.positions,r.velocities,r.pressures)
prior=r.referenceFields;cells=run['cellPositions'];ad=run['adjacency']
if not bool(p.config.domain.periodic.any()):
    workspace=StageTraversal(ad);ad=workspace.select(st.positions,st.supports,st.kinds,cells,source_cells=False)
frozen=None
if a.mode=='matched-upstream64':frozen=map_tensors(torch.load(root/'source32/outputs.pt',map_location='cpu',weights_only=False),device='cuda:0',dtype=torch.float64)
if a.mode.endswith('in-fp32'):frozen=map_tensors(torch.load(root/'source64/outputs.pt',map_location='cpu',weights_only=False),device='cuda:0',dtype=torch.float32)
start=time.monotonic()
closed,normal,average,divF,lapV=ops.closures(st,p.config,ad,prior['lambdas'],prior['edges'],p.bodyForce)
if a.mode in ('matched-upstream64','closure64-in-fp32'):
    closed,normal,average,divF,lapV=[frozen[k] for k in ('closed','wallNormal','wallAverage','fluidDiv','velocityLap')]
elif a.mode=='wall-pressure64-in-fp32':closed=frozen['closed']
st.pressures=closed
lam,norm,grad,lap=ops.moments(st,p.config,ad);norm=torch.where((st.kinds==1)[:,None],normal,norm)
if a.mode in ('matched-upstream64','moments64-in-fp32'):lam,norm,grad,lap=[frozen[k] for k in ('lambda','normal','pressureGrad','pressureLap')]
edges=raw_surface(st,p.config,ad,lam,norm,cell_positions=cells,normalized_angles=False,source_cells=False)
if a.mode=='matched-upstream64':edges=frozen['edgesInput']
terms=ops.residual_terms(st,p.config,ad,normal,average,divF,lapV,grad,lap,edges,frozen_switch=run['switch'])
beta=.75*(st.supports/2)/p.dtau
jst=ops.momentum_jst(st,terms,lapV,beta);acoustic=(beta*st.supports/2)[:,None]*terms[3]
rV=terms[1]+p.nu[:,None]*terms[2]+p.bodyForce+acoustic+jst
rP=-beta.square()*st.densities*terms[0]+(.1*st.supports/2*beta)*terms[7]*diffusionTaper(lam)
ref=QualifiedReference(root,position_form='incremental',cell_membership='live',shift_history='relabel')
bx,bv=ref.source_bdf(p,r.positionStep,r.velocities)
kinematic=bounceVelocities(p.bounce,st.positions,st.velocities)-bx
outputs=dict(positions=st.positions,closed=closed,wallNormal=normal,wallAverage=average,fluidDiv=divF,velocityLap=lapV,**{'lambda':lam},normal=norm,pressureGrad=grad,pressureLap=lap,edgesInput=edges,switch=run['switch'],jst=jst,acoustic=acoustic,momentumRhs=rV,pressureRhs=rP,bdfPosition=bx,bdfVelocity=bv,kinematicResidual=kinematic,momentumResidual=rV-bv)
for i,t in enumerate(terms):outputs['term'+str(i)]=t
i,j=ad.livePairs();keep=(st.kinds[i]==0)&(st.kinds[j]!=2)&(i!=j);ii=i[keep].long();jj=j[keep].long()
dr=st.positions[ii].double()-st.positions[jj].double()
for axis in range(2):
    if p.config.domain.periodic[axis]:
        span=float(p.config.domain.max[axis]-p.config.domain.min[axis]);dr[:,axis]-=torch.round(dr[:,axis]/span)*span
d=dr.square().sum(-1);outside=(d>=st.supports[ii].double().square()).sum()
out=root/a.mode;out.mkdir(exist_ok=False);torch.save(map_tensors(outputs,device='cpu'),out/'outputs.pt')
meta=dict(mode=a.mode,precision=precision,seconds=time.monotonic()-start,fluidParticles=int((st.kinds==0).sum()),candidateFluidPairs=len(ii),physicalPairsFP64=int(len(ii)-outside),periodicity=p.config.domain.periodic.tolist(),inputsSHA=tensor_fingerprints(dict(positions=st.positions,velocities=st.velocities,pressures=r.pressures)))
(out/'result.json').write_text(json.dumps(meta,indent=2)+'\n');print('STAGE_RESULT',json.dumps(meta),flush=True)
