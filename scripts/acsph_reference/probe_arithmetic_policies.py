#!/usr/bin/env python3
"""One explicit arithmetic choice on an immutable captured dual-time problem."""
from pathlib import Path
import argparse,json,time,hashlib
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--capture',type=Path,required=True);ap.add_argument('--row',type=Path,required=True)
ap.add_argument('--root',type=Path,required=True);ap.add_argument('--name',required=True)
ap.add_argument('--precision',choices=('float32','float64'),required=True)
ap.add_argument('--options',default='{}');ap.add_argument('--reference',type=Path)
a=ap.parse_args();changes=json.loads(a.options)
if set(changes)-{'pressure_balance','geometry_rounding','field_rounding','pair_distance'}:raise ValueError('Only declared arithmetic policies may change')
if a.name!='source32':
    gate=json.loads((a.root/'source32/result.json').read_text());assert gate['exactResultTensorBits'] and gate['exactControllerHistory']
if changes.get('geometry_rounding')=='float32' or changes.get('field_rounding','source')!='source':
    gate=json.loads((a.root/'source64/result.json').read_text());assert gate['exactResultTensorBits'] and gate['exactControllerHistory']
out=a.root/a.name;out.mkdir(parents=True,exist_ok=False)
from warpSPHBootstrap import bootstrap
bootstrap(precision=a.precision)
import torch
from acsph_reference.diagnostic_state import map_tensors,tensor_fingerprints
from warpSPH.modules.artificialCompressible.referenceExecution import ExecutionOptions
saved=torch.load(a.capture,map_location='cpu',weights_only=False)
run=map_tensors(saved,device='cuda:0',dtype=getattr(torch,a.precision));p=run['problem']
variant=dict(json.loads(a.row.read_text())['acsph_variant']);variant.update(changes)
periodic=bool(saved['problem'].config.domain.periodic.any())
p.schemeConfig._dyngpusphGraphValidated=False;p.schemeConfig._acsphGraphDisabled=None
options=ExecutionOptions(out,compact=not periodic,allow_periodic=periodic,**variant)
p.schemeConfig._dyngpusphExecution=options
print('ARITHMETIC_START',a.name,a.precision,changes,flush=True)
start=time.monotonic();result=options.solve(p,run['x0'],run['v0'],run['p0']);torch.cuda.synchronize()
diag=p.schemeConfig._dyngpusphSolveDiagnostics;cpu=map_tensors(result,device='cpu')
torch.save(cpu,out/'solve-output.pt')
reference=saved['result'];history=saved['diagnostics']['history']
if a.reference:
    reference=torch.load(a.reference/'solve-output.pt',map_location='cpu',weights_only=False)['result']
    history=json.loads((a.reference/'result.json').read_text())['history']
record=dict(name=a.name,precision=a.precision,changes=changes,iterations=diag['iterations'],checkedV=diag['checkedV'],checkedP=diag['checkedP'],fullV=diag['epsilonV'],fullP=diag['epsilonP'],exitReason=diag['exitReason'],seconds=time.monotonic()-start,graphValidated=bool(p.schemeConfig._dyngpusphGraphValidated),graphDisabled=diag['graphDisabled'],exactResultTensorBits=tensor_fingerprints(cpu)==tensor_fingerprints(reference),exactControllerHistory=diag['history']==history,fieldDtypes={n:str(getattr(result,n).dtype) for n in ('positions','velocities','pressures','positionLow','positionStep')},history=diag['history'],captureSHA256=hashlib.sha256(a.capture.read_bytes()).hexdigest())
(out/'result.json').write_text(json.dumps(record,indent=2)+'\n')
print('ARITHMETIC_RESULT',json.dumps({k:v for k,v in record.items() if k!='history'}),flush=True)
if a.name in ('source32','source64'):assert record['exactResultTensorBits'] and record['exactControllerHistory'],'Source control changed; stop'
assert record['graphValidated'] and record['graphDisabled'] is None
