#!/usr/bin/env python3
"""Compare last-stage and coherent combined-state residuals on an exact solve trace.

Tiny frozen-input diagnostic: no accepted physical step, video or history roll.
The original result/history must match before any extra equation evaluation.
"""
from pathlib import Path
from dataclasses import replace
import argparse,inspect,json,time,hashlib
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--capture',type=Path,required=True);ap.add_argument('--row',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--precision',choices=('float32','float64'),default='float32');ap.add_argument('--reference',type=Path);a=ap.parse_args()
if a.precision=='float64':
    gate=json.loads((a.out.parent/'float32/result.json').read_text())
    assert gate['exactResultTensorBits'] and gate['exactControllerHistory']
    assert gate['captureSHA256']==hashlib.sha256(a.capture.read_bytes()).hexdigest()
    assert a.reference,'FP64 exact same-precision reference required'
from warpSPHBootstrap import bootstrap
bootstrap(precision=a.precision)
import torch
from acsph_reference.diagnostic_state import map_tensors,tensor_fingerprints
from acsph_reference.accepted_residuals import accepted_equations
from warpSPH.modules.artificialCompressible.referenceExecution import ExecutionOptions
from warpSPH.modules.artificialCompressible.referenceExecution.qualified_reference import QualifiedReference,SolveWorkspace
from warpSPH.modules.artificialCompressible.referenceExecution.traversal import StageTraversal
saved=torch.load(a.capture,map_location='cpu',weights_only=False);run=map_tensors(saved,device='cuda:0',dtype=getattr(torch,a.precision));p=run['problem'];variant=json.loads(a.row.read_text())['acsph_variant'];periodic=bool(p.config.domain.periodic.any());a.out.mkdir(parents=True,exist_ok=False)
p.schemeConfig._dyngpusphExecution=ExecutionOptions(a.out,compact=not periodic,allow_periodic=periodic,**variant);p.schemeConfig._dyngpusphGraphValidated=False;p.schemeConfig._acsphGraphDisabled=None
options={k:v for k,v in variant.items() if k in inspect.signature(QualifiedReference).parameters};ref=QualifiedReference(a.out,compact=not periodic,capture_first_iteration=True,capture_last_iteration=True,capture_iteration_states=True,**options)
print('SAMPLING_START',a.precision,flush=True);start=time.monotonic();result=ref.solve(p,run['x0'],run['v0'],run['p0']);torch.cuda.synchronize();diag=p.schemeConfig._dyngpusphSolveDiagnostics;expected=saved['result'];history=saved['diagnostics']['history']
if a.reference:
    expected=torch.load(a.reference/'solve-output.pt',map_location='cpu',weights_only=False)['result'];history=json.loads((a.reference/'result.json').read_text())['history']
exact=tensor_fingerprints(map_tensors(result,device='cpu'))==tensor_fingerprints(expected);exact_history=diag['history']==history;assert exact and exact_history,'Trace observation changed source solve'
expected_bits=tensor_fingerprints(map_tensors(result,device='cpu'));assert len(ref.iteration_states)==diag['iterations'];f=p.fluidIndex;n=p.nFluid;dt=p.dtau*p.schemeConfig.acParams.dtOverDtau;rho0=float(p.schemeConfig.fluid.restDensity);c0=float(p.schemeConfig.fluid.fixedSoundSpeed)
rows=[];fields={}
for index,(inputs,out) in enumerate(ref.iteration_states):
    eq=accepted_equations(ref,p,run['x0'],out,ref.diagnostic_candidate,run['x0']);vmax=out[1][f].double().norm(dim=-1).max().clamp(1e-5,.1*c0)
    norms={}
    for name in ('position','momentum','pressure'):
        values=eq[name][f].double();sq=values.square().sum(-1) if values.ndim==2 else values.square();norms[name+'RMS']=float(sq.mean().sqrt());norms[name+'Maximum']=float(sq.max().sqrt())
    av=float(torch.log10(eq['position'][f].double().square().sum().sqrt()/(n*vmax)));apressure=float(torch.log10(eq['pressure'][f].double().square().sum().sqrt()/n*dt/(rho0*.01*c0*c0)))
    row=dict(iteration=index+1,stageEpsilonV=history[index]['epsilonV'],stageEpsilonP=history[index]['epsilonP'],acceptedEpsilonV=av,acceptedEpsilonP=apressure,acceptedBothPass=av<-5.5 and apressure<-4.5,normalizingSpeed=float(vmax),**norms);rows.append(row)
    if index+1 in (1,8,9,10,11,12,39,40) or row['acceptedBothPass'] and not any(r['acceptedBothPass'] for r in rows[:-1]):fields[index+1]=map_tensors(eq,device='cpu')
    if (index+1)%10==0:print('SAMPLING_PROGRESS',json.dumps(row),flush=True)
assert tensor_fingerprints(map_tensors(result,device='cpu'))==expected_bits,'Equation observation mutated accepted result'
first=next((x for x in rows if x['acceptedBothPass']),None)
# Independently verify the observer against actual source stage-zero slopes.
# The extra eager RK map is discarded; it does not advance a physical state.
verified=[]
for iteration in sorted({len(rows),first['iteration'] if first else len(rows)}):
    state=ref.iteration_states[iteration-1][1];pb=p
    if p.schemeConfig.acParams.incrementalPositions:
        pb=replace(p,positionOrigin=run['x0'],positionLow=p.positionLow if p.positionLow is not None else torch.zeros_like(run['x0']),previousPositionStep=p.previousPositionStep if p.previousPositionStep is not None else p.history[0]-p.history[1])
    workspace=SolveWorkspace.from_problem(pb,run['x0'])
    if ref.compact:workspace.traversal=StageTraversal(ref.diagnostic_candidate)
    ref.capture_stage_zero=True
    ref.iteration(pb,*state[:7],warmup=False,initialize_switch=False,cell_positions=run['x0'],adjacency=ref.diagnostic_candidate,workspace=workspace)
    observation=fields.get(iteration) or map_tensors(accepted_equations(ref,p,run['x0'],state,ref.diagnostic_candidate,run['x0']),device='cpu')
    for name,actual in zip(('position','momentum','pressure'),ref.stage_zero):
        assert tensor_fingerprints(actual[f].detach().cpu())==tensor_fingerprints(observation[name][f.cpu()]),(iteration,name,'Accepted observer differs from actual source stage-zero slopes')
    verified.append(iteration)
assert tensor_fingerprints(map_tensors(result,device='cpu'))==expected_bits

report=dict(sourceStageZeroSlopesExactAtIterations=verified,precision=a.precision,sourceIterations=diag['iterations'],sourceExit=diag['exitReason'],exactResultTensorBits=exact,exactControllerHistory=exact_history,acceptedResultUnchangedAfterObservation=True,captureSHA256=hashlib.sha256(a.capture.read_bytes()).hexdigest(),graphValidated=bool(p.schemeConfig._dyngpusphGraphValidated),seconds=time.monotonic()-start,firstAcceptedBothPassing=first,last=rows[-1],history=rows,interpretation='Coherent stage-zero equation evaluation at stored combined RK states with normal pseudo-time coefficients; no changed controller, no physical step or shift/remap')
torch.save(dict(result=map_tensors(result,device='cpu'),observedFields=fields,trace=map_tensors(ref.iteration_states,device='cpu')),a.out/'sampling-fields.pt');(a.out/'result.json').write_text(json.dumps(report,indent=2)+'\n');print('SAMPLING_RESULT',json.dumps({k:v for k,v in report.items() if k!='history'}),flush=True)
