#!/usr/bin/env python3
"""One captured hydrostatic dual-time solve: exact FP32 reload, then FP64 diagnostic.

No accepted trajectory/history roll, no relaxation into a changed long-run state.
The FP64 call is permitted only after its FP32 input-reload control matches exactly.
"""
from pathlib import Path
import argparse,json,time
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--capture',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--precision',choices=('float32','float64'),required=True);ap.add_argument('--row',type=Path,help='Recorded matrix row whose complete numerical policy is retained');a=ap.parse_args()
from warpSPHBootstrap import bootstrap
bootstrap(precision=a.precision)
import torch
from acsph_reference.diagnostic_state import map_tensors,tensor_fingerprints
from acsph_reference.fluid_matrix import VARIANT
from warpSPH.modules.artificialCompressible.referenceExecution import ExecutionOptions
if a.precision=='float64':
    gate=json.loads((a.out.parent/'float32/result.json').read_text())
    assert gate['exactCapturedResult'] and gate['exactControllerHistory'],'FP32 reload equivalence required'
a.out.mkdir(parents=True,exist_ok=False)
saved=torch.load(a.capture,map_location='cpu',weights_only=False)
run=map_tensors(saved,device='cuda:0',dtype=getattr(torch,a.precision));p=run['problem']
if a.precision=='float64':
    p.schemeConfig._dyngpusphGraphValidated=False
    p.schemeConfig._acsphGraphDisabled=None
row=json.loads(a.row.read_text()) if a.row else None
variant=row['acsph_variant'] if row else dict(VARIANT,position_form='incremental' if p.schemeConfig.acParams.incrementalPositions else 'absolute')
periodic=bool(saved['problem'].config.domain.periodic.any())
p.schemeConfig._dyngpusphExecution=ExecutionOptions(a.out,compact=not periodic,allow_periodic=periodic,**variant)
start=time.monotonic();result=p.schemeConfig._dyngpusphExecution.solve(p,run['x0'],run['v0'],run['p0']);torch.cuda.synchronize()
diag=p.schemeConfig._dyngpusphSolveDiagnostics
same=tensor_fingerprints(map_tensors(result,device='cpu'))==tensor_fingerprints(saved['result']) if a.precision=='float32' else None
report=dict(precision=a.precision,mode='Single frozen-input dual-time solve only; no physical step or history roll',iterations=diag['iterations'],checkedV=diag['checkedV'],checkedP=diag['checkedP'],epsilonV=diag['epsilonV'],epsilonP=diag['epsilonP'],exitReason=diag['exitReason'],seconds=time.monotonic()-start,graphValidated=bool(getattr(p.schemeConfig,'_dyngpusphGraphValidated',False)),graphDisabled=diag['graphDisabled'],exactCapturedResult=same,exactControllerHistory=diag['history']==saved['diagnostics']['history'] if a.precision=='float32' else None,history=diag['history'])
torch.save(map_tensors(dict(result=result,surface=p.schemeConfig._dyngpusphSurface),device='cpu'),a.out/'solve-output.pt')
f=saved['problem'].state.kinds==0
report['fluidFieldDifferencesFromCapturedFP32']={name:dict(maximum=float((getattr(result,name)[f].double().cpu()-getattr(saved['result'],name)[f].double()).norm(dim=-1).max()) if getattr(result,name).ndim==2 else float((getattr(result,name)[f].double().cpu()-getattr(saved['result'],name)[f].double()).abs().max()),rms=float((getattr(result,name)[f].double().cpu()-getattr(saved['result'],name)[f].double()).square().mean().sqrt())) for name in ('positions','velocities','pressures')}
(a.out/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='history'},indent=2),flush=True)
if a.precision=='float32':assert same and report['exactControllerHistory']
