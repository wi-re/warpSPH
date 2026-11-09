#!/usr/bin/env python3
"""Serial, fixed-input FP32 position arithmetic isolation; no physical trajectory."""
from pathlib import Path
import argparse,json,hashlib,time
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--capture',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
from warpSPHBootstrap import bootstrap
bootstrap(precision='float32')
import torch
from acsph_reference.diagnostic_state import map_tensors,tensor_fingerprints
from acsph_reference.fluid_matrix import VARIANT
from warpSPH.modules.artificialCompressible.referenceExecution import ExecutionOptions
saved=torch.load(a.capture,map_location='cpu',weights_only=False)
choices=[('source',{}),('bdf-differences',dict(position_bdf='differences')),('combined-update',dict(position_update='combined')),('differences-and-combined',dict(position_bdf='differences',position_update='combined')),('incremental',dict(position_form='incremental'))]
records=[]
for name,changes in choices:
    print('POSITION_PROBE_START',name,flush=True);out=a.out/name;out.mkdir()
    run=map_tensors(saved,device='cuda:0');p=run['problem'];p.schemeConfig.acParams.incrementalPositions=changes.get('position_form')=='incremental'
    p.schemeConfig._dyngpusphGraphValidated=False;p.schemeConfig._acsphGraphDisabled=None
    options=ExecutionOptions(out,allow_periodic=True,**VARIANT,**changes);p.schemeConfig._dyngpusphExecution=options
    start=time.monotonic();result=options.solve(p,run['x0'],run['v0'],run['p0']);torch.cuda.synchronize()
    diag=p.schemeConfig._dyngpusphSolveDiagnostics
    cpu=map_tensors(result,device='cpu');torch.save(cpu,out/'solve-output.pt')
    record=dict(name=name,changes=changes,precision='float32',iterations=diag['iterations'],checkedV=diag['checkedV'],checkedP=diag['checkedP'],exitReason=diag['exitReason'],graphValidated=bool(p.schemeConfig._dyngpusphGraphValidated),graphDisabled=diag['graphDisabled'],seconds=time.monotonic()-start,allResultTensorBits=tensor_fingerprints(cpu)==tensor_fingerprints(saved['result']),allIterationHistory=diag['history']==saved['diagnostics']['history'],history=diag['history'])
    record['fieldDtypes']={n:str(getattr(result,n).dtype) for n in ('positions','velocities','pressures')}
    if result.positionLow is not None:record.update(lowDtype=str(result.positionLow.dtype),stepDtype=str(result.positionStep.dtype))
    (out/'result.json').write_text(json.dumps(record,indent=2)+'\n');records.append(record)
    print('POSITION_PROBE_RESULT',json.dumps({k:v for k,v in record.items() if k!='history'}),flush=True)
    if name=='source':assert record['allResultTensorBits'] and record['allIterationHistory'],'Default changed; do not continue'
    assert all(v=='torch.float32' for v in record['fieldDtypes'].values())
(a.out/'summary.json').write_text(json.dumps(records,indent=2)+'\n')
