"""Replay one captured ACSPH solve on identical inputs with explicit backends.

This is a fixed-input diagnostic, not an evolving simulation or throughput claim.
It retains all fields, controller histories and timing, including failed checks.
Run each backend into a new directory; --expected compares the saved Warp replay.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import time


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--entry',type=Path,required=True)
    ap.add_argument('--row',type=Path,required=True,help='Saved matrix input.json declaring the numerical variant.')
    ap.add_argument('--backend',choices=('warp','native'),required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--expected',type=Path,help='Output directory of the same-entry Warp control.')
    ap.add_argument('--mode',choices=('graph','eager'),default='graph')
    ap.add_argument('--repeat',type=int,default=1)
    ap.add_argument('--search-backend',choices=('warp','native'),default='warp',help='Keep Warp for the initial kernel-only comparison; qualify native search separately.')
    ap.add_argument('--profile',action='store_true')
    ap.add_argument('--require-no-warp',action='store_true',help='Reject any Warp import in the fully native host process, including checkpoint loading.')
    ap.add_argument('--candidate-scale',type=float,default=2.,help='Initial geometry-only coverage scale; smaller values can exercise the existing discard/widen/retry guard.')
    ap.add_argument('--steady-validation',action='store_true',help='Validate the first graph exactly; subsequent repetitions use the production validation cache.')
    args=ap.parse_args()
    if args.repeat<1:ap.error('--repeat must be positive')
    if args.require_no_warp:
        import importlib.abc
        import sys
        class RejectWarp(importlib.abc.MetaPathFinder):
            def find_spec(self,fullname,path=None,target=None):
                if fullname=='warp' or fullname.startswith('warp.'):
                    raise AssertionError('Native ACSPH imported Warp: '+fullname)
        sys.meta_path.insert(0,RejectWarp())
    args.out.mkdir(parents=True,exist_ok=False)
    os.environ['WARPSPH_FRONTEND_OPERATORS']=args.backend
    bootstrap_start=time.perf_counter()
    from warpSPHBootstrap import bootstrap
    row=json.loads(args.row.read_text())
    bootstrap(precision=row['precision'])
    bootstrap_seconds=time.perf_counter()-bootstrap_start
    import torch
    from .diagnostic_state import map_tensors,tensor_fingerprints
    from warpSPH.modules.artificialCompressible.referenceExecution import ExecutionOptions,CoverageControl
    torch.set_num_threads(4)
    entry_start=time.perf_counter()
    entry=torch.load(args.entry,map_location='cpu',weights_only=False)
    entry_load_seconds=time.perf_counter()-entry_start
    assert all(entry[k].dtype==torch.float32 for k in ('x0','v0','p0')),'FP32 screening entry required'
    periodic=bool(entry['problem'].config.domain.periodic.any())
    policy=ExecutionOptions(args.out,coverage=CoverageControl(initial_scale=args.candidate_scale),
        compact=not periodic,allow_periodic=periodic,**row['acsph_variant'])
    records=[];results=[]
    for repeat in range(args.repeat):
        restore_start=time.perf_counter()
        saved=map_tensors(entry,device='cuda:0');p=saved['problem'];scheme=p.schemeConfig
        scheme._dyngpusphExecution=policy
        p.config.compute.neighborBackend=args.search_backend
        scheme.cudaGraph=args.mode=='graph';scheme._dyngpusphGraphValidated=bool(args.steady_validation and repeat>0 and records[0]['runtimeChecks']['graphReplay'])
        scheme._acsphGraphDisabled=None
        torch.cuda.synchronize();restore_seconds=time.perf_counter()-restore_start;start=time.perf_counter()
        profiler=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],profile_memory=True) if args.profile else None
        if profiler:profiler.__enter__()
        result=policy.solve(p,saved['x0'],saved['v0'],saved['p0'])
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        profile_output_start=time.perf_counter()
        if profiler:
            profiler.__exit__(None,None,None)
            profiler.export_chrome_trace(str(args.out/f'trace-{repeat}.json'))
            events=profiler.key_averages()
            (args.out/f'profile-{repeat}.txt').write_text(events.table(sort_by='self_device_time_total',row_limit=45))
            (args.out/f'profile-counts-{repeat}.json').write_text(json.dumps([
                dict(key=e.key,count=e.count,cpu_us=e.self_cpu_time_total,device_us=e.self_device_time_total,
                     cpu_bytes=e.self_cpu_memory_usage,device_bytes=e.self_device_memory_usage)
                for e in events],indent=2)+'\n')
        profile_output_seconds=time.perf_counter()-profile_output_start
        export_start=time.perf_counter()
        fields={k:getattr(result,k) for k in ('positions','velocities','pressures','positionStep','positionLow')}
        fields.update(referenceFields=result.referenceFields,surface=scheme._dyngpusphSurface,cellPositions=scheme._dyngpusphCellPositions)
        fields=map_tensors(fields,device='cpu');results.append(fields)
        record=dict(wallSeconds=elapsed,diagnostics=scheme._dyngpusphSolveDiagnostics,motion=scheme._dyngpusphMotionDiagnostics,
                    inputHistories=tensor_fingerprints(p.history),fields=tensor_fingerprints(fields))
        record['phases']=dict(restoreDeviceSeconds=restore_seconds,solveSeconds=elapsed,
            profileOutputSeconds=profile_output_seconds,exportFieldsSeconds=time.perf_counter()-export_start)
        record['runtimeChecks']=dict(
            finitePrimaryFields=all(bool(torch.isfinite(fields[k]).all()) for k in ('positions','velocities','pressures')),
            graphReplay=args.mode!='graph' or (record['diagnostics']['graphCaptured'] and
                record['diagnostics']['graphReplays']>0 and not record['diagnostics']['graphDisabled']))
        records.append(record)
        print('ACSPH_FIXED_SOLVE',json.dumps(dict(backend=args.backend,repeat=repeat,seconds=elapsed,
            iterations=record['diagnostics']['iterations'],exit=record['diagnostics']['exitReason'],
            graphCaptured=record['diagnostics']['graphCaptured'],graphReplays=record['diagnostics']['graphReplays'])),flush=True)
    serialization_start=time.perf_counter();torch.save(results,args.out/'fields.pt')
    serialization_seconds=time.perf_counter()-serialization_start
    report=dict(backend=args.backend,searchBackend=args.search_backend,mode=args.mode,
        hostBackend=os.environ.get('WARPSPHCORE_BACKEND','warp'),noWarpRequired=args.require_no_warp,
        setup=dict(bootstrapSeconds=bootstrap_seconds,entryLoadSeconds=entry_load_seconds,
                   serializeFieldsSeconds=serialization_seconds),
        initialCandidateScale=args.candidate_scale,
        entry=str(args.entry.resolve()),entrySHA256=hashlib.sha256(args.entry.read_bytes()).hexdigest(),
        driverSHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        rowSHA256=hashlib.sha256(args.row.read_bytes()).hexdigest(),steadyValidation=args.steady_validation,
        row=str(args.row.resolve()),policy=row['acsph_variant'],records=records,passed=None,
        runtimePassed=all(all(r['runtimeChecks'].values()) for r in records))
    if args.expected:
        reference=json.loads((args.expected/'result.json').read_text());expected=torch.load(args.expected/'fields.pt',weights_only=False,map_location='cpu')[0]
        assert reference['entrySHA256']==report['entrySHA256']
        same_backend=reference['backend']==args.backend
        if not same_backend:assert reference['backend']=='warp'
        assert reference['policy']==report['policy']
        checks=[]
        def errors(a,b,path=''):
            if isinstance(a,torch.Tensor):
                delta=(a.double()-b.double()).abs();scale=b.double().abs()
                passed=bool((delta<=3e-6+3e-5*scale).all())
                return {path:dict(passed=passed,maxAbs=float(delta.max()) if delta.numel() else 0.,rms=float(delta.square().mean().sqrt()) if delta.numel() else 0.)}
            if a is None:return {path:dict(passed=b is None)}
            items=a.items() if isinstance(a,dict) else enumerate(a)
            result={}
            for k,v in items:result.update(errors(v,b[k],path+'/'+str(k)))
            return result
        for r,fields in zip(records,results):
            a,b=r['diagnostics'],reference['records'][0]['diagnostics']
            controller={k:a[k]==b[k] for k in ('iterations','exitReason','trimmed','coverageAttempts','candidateScale')}
            # Compare every residual sample, including the trim transition.
            controller['historyLength']=len(a['history'])==len(b['history'])
            controller['residualHistory']=controller['historyLength'] and all(
                x['trimmed']==y['trimmed'] and all(x[k]==y[k] or abs(x[k]-y[k])<=1e-3
                    for k in ('epsilonV','epsilonP','checkedV','checkedP'))
                for x,y in zip(a['history'],b['history']))
            if same_backend:
                controller['allNumericalHistoryBits']=a['history']==b['history']
                controller['allOutputTensorBits']=r['fields']==reference['records'][0]['fields']
            checks.append(dict(controller=controller,inputHistories=r['inputHistories']==reference['records'][0]['inputHistories'],fields=errors(fields,expected)))
        report.update(comparison=checks,tolerance=dict(rtol=3e-5,atol=3e-6,residualLog10=1e-3),passed=report['runtimePassed'] and all(all(c['controller'].values()) and c['inputHistories'] and all(x['passed'] for x in c['fields'].values()) for c in checks))
    (args.out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    if report['passed'] is False or not report['runtimePassed']:raise SystemExit('Native fixed-input comparison failed; retained result.json identifies the first unresolved differences')


if __name__=='__main__':main()
