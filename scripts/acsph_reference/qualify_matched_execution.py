"""Bounded fixed-input solve; no evolving trajectory/video or viewer registration."""
from pathlib import Path
import argparse, hashlib, json, os, sys, time
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--variant',choices=['oracle','explicit'],required=True)
ap.add_argument('--runtime',type=Path,required=True)
ap.add_argument('--oracle-root',type=Path,required=True)
ap.add_argument('--manifest',type=Path,required=True)
ap.add_argument('--dependency-root',type=Path,required=True)
ap.add_argument('--mode',choices=['graph','eager'],default='graph')
ap.add_argument('--precision',choices=('float32','float64'),default='float32')
ap.add_argument('--epsilon',type=float,default=-5.5)
ap.add_argument('--scale',type=float,default=2.)
ap.add_argument('--out',type=Path,required=True)
ap.add_argument('--profile',action='store_true')
ap.add_argument('--repeat',type=int,default=1)
ap.add_argument('--compact',action='store_true')
ap.add_argument('--shift-history',choices=('source','relabel'),default='source')
ap.add_argument('--cell-membership',choices=('source','live'),default='source')
ap.add_argument('--point-implicit',choices=('source','source-3over2','source-bdf','row-source','row-implicit','none'),default='source')
ap.add_argument('--cone-angles',choices=('source','normalized'),default='source')
ap.add_argument('--pressure-trim',choices=('source','stable-id'),default='source')
ap.add_argument('--steady-validation',action='store_true')
ap.add_argument('--entry',type=Path,required=True)
ap.add_argument('--expected',type=Path,help='Independent oracle result.json; exact comparison is required for an equivalence verdict')

args=ap.parse_args()
if args.variant=='oracle' and any(value!='source' for value in [args.pressure_trim,args.cone_angles,args.point_implicit,args.shift_history,args.cell_membership]):
    ap.error('Experimental policies require --variant explicit; the frozen oracle cannot select them')
if args.repeat<1 or not 0<args.scale<=8:ap.error('repeat must be positive and scale within (0,8]')
out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
Q=args.oracle_root.resolve();F=args.dependency_root.resolve();R=args.runtime.resolve()
sys.path[:0]=[str(R/'src'),str(R/'scripts/acsph_reference'),str(Q)]
os.environ['WARPSPH_DEVELOPMENT_ROOT']=str(F)
for k in ['WARPSPHCORE_BACKEND','WARPSPHCORE_OPERATORS','WARPSPH_FRONTEND_OPERATORS']:os.environ[k]='warp'
from warpSPHBootstrap import bootstrap
bootstrap(precision=args.precision)
import torch
from diagnostic_state import map_tensors
from warpSPH.modules.artificialCompressible import dyngpusphReference as ref
from warpSPH.modules.artificialCompressible import dyngpusphOperators as ops
from warpSPH.utils.cudaGraph import GraphedTensorFunction
if args.variant=='explicit':
    from warpSPH.modules.artificialCompressible.referenceExecution import ExecutionOptions
    from warpSPH.modules.artificialCompressible.referenceExecution.qualified_reference import QualifiedReference,CoverageControl
# Snapshot generic module bindings before selecting either implementation.
bindings={name:getattr(ref,name) for name in ['iteration','solve','residual_metrics']}
cone_binding=ops.raw_surface
torch.set_num_threads(4)
manifest=json.loads(args.manifest.read_text())
if all(isinstance(v,str) for v in manifest.values()):
    for name,sha in manifest.items():assert hashlib.sha256((R/name).read_bytes()).hexdigest()==sha,name
else:
    for label,source in manifest.items():
        if label!='reference':
            for name,sha in source['files'].items():assert hashlib.sha256((R/name).read_bytes()).hexdigest()==sha,name
if args.variant=='oracle':
    import cone_arithmetic,cone_coverage,source_temporal_control,source_trim,coverage_fix
    cone_arithmetic.install();cone_coverage.install();source_temporal_control.install(out)
    coverage_fix.install(out,max_attempts=6,initial_scale=args.scale)
    source_trim.install(ref)
    solve=ref.solve
else:
    runtime=QualifiedReference(out,CoverageControl(max_attempts=6,initial_scale=args.scale),compact=args.compact,pressure_trim=args.pressure_trim,cone_angles=args.cone_angles,point_implicit=args.point_implicit,shift_history=args.shift_history,cell_membership=args.cell_membership)
    from warpSPH.modules.artificialCompressible.dualTime import solveDualTime
    def solve(problem,*inputs):
        problem.schemeConfig._dyngpusphExecution=ExecutionOptions(out,CoverageControl(max_attempts=6,initial_scale=args.scale),args.compact,args.pressure_trim,args.cone_angles,point_implicit=args.point_implicit,shift_history=args.shift_history,cell_membership=args.cell_membership)
        return solveDualTime(problem,*inputs)
entry_path=args.entry.resolve()
entry_sha=hashlib.sha256(entry_path.read_bytes()).hexdigest()
entry=torch.load(entry_path,map_location='cpu',weights_only=False)
assert all(entry[k].dtype==getattr(torch,args.precision) for k in ('x0','v0','p0')), 'Fixed-input precision differs; implicit promotion is forbidden'
def digest(t):
    b=t.detach().contiguous().cpu()
    return dict(shape=list(b.shape),dtype=str(b.dtype),sha256=hashlib.sha256(b.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())
records=[]
for repeat in range(args.repeat):
    saved=map_tensors(entry,device='cuda:0');problem=saved['problem'];scheme=problem.schemeConfig
    scheme._dyngpusphGraphValidated=args.steady_validation and repeat>0;scheme._acsphGraphDisabled=None
    scheme.cudaGraph=args.mode=='graph';scheme.acParams.epsilonV=args.epsilon
    scheme.acParams.maxPseudoIterations=200
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    before=torch.cuda.memory_allocated();tick=time.perf_counter()
    print('START',args.variant,args.mode,args.epsilon,args.scale,repeat,flush=True)
    activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]
    profiler=torch.profiler.profile(activities=activities,profile_memory=True) if args.profile else None
    start_event=torch.cuda.Event(enable_timing=True);end_event=torch.cuda.Event(enable_timing=True)
    if profiler:profiler.__enter__()
    start_event.record();result=solve(problem,saved['x0'],saved['v0'],saved['p0']);end_event.record()
    torch.cuda.synchronize();elapsed=time.perf_counter()-tick
    if profiler:
        profiler.__exit__(None,None,None)
        profiler.export_chrome_trace(str(out/'trace.json'))
        (out/'profile.txt').write_text(profiler.key_averages().table(sort_by='self_cuda_time_total',row_limit=50))
        counts=[dict(key=e.key,count=e.count,cpu_us=e.self_cpu_time_total,device_us=e.self_device_time_total,cpu_bytes=e.self_cpu_memory_usage,device_bytes=e.self_device_memory_usage) for e in profiler.key_averages()]
        (out/'profile-counts.json').write_text(json.dumps(counts,indent=2)+'\n')
    fields={'result:'+k:digest(getattr(result,k)) for k in ['positions','velocities','pressures']}
    fields.update({'reference:'+k:digest(v) for k,v in result.referenceFields.items()})
    fields.update({f'surface_{i}':digest(v) for i,v in enumerate(scheme._dyngpusphSurface)})
    fields['cellPositions']=digest(scheme._dyngpusphCellPositions)
    diag=scheme._dyngpusphSolveDiagnostics
    record=dict(fields=fields,diagnostics=diag,motion=scheme._dyngpusphMotionDiagnostics,
        wallSeconds=elapsed,cudaSpanMs=start_event.elapsed_time(end_event),
        peakAllocatedBytes=torch.cuda.max_memory_allocated(),beforeAllocatedBytes=before,
        preservedHistory=[digest(v) for v in problem.history],
        bdf=problem.bdf,dtau=problem.dtau,
        moduleBindingsUnchanged=all(getattr(ref,k) is v for k,v in bindings.items()) and ops.raw_surface is cone_binding)
    if args.variant=='explicit' and runtime.lastTraversal is not None:
        tr=runtime.lastTraversal
        record['traversal']=dict(candidatePairs=int(tr.candidate.numNeighbors.sum()),
            selectedPairs=int(tr.selected.numNeighbors.sum()),capacity=tr.selected.paddedJ.numel())
    records.append(record)
    assert args.variant=='oracle' or record['moduleBindingsUnchanged']
    if args.mode=='graph':assert diag['graphCaptured'] and diag['graphReplays']>0 and not diag['graphDisabled']
    print('COMPLETE',json.dumps(dict(variant=args.variant,mode=args.mode,epsilon=args.epsilon,iterations=diag['iterations'],trimmed=diag['trimmed'],attempts=diag['coverageAttempts'],wallSeconds=elapsed,cudaSpanMs=record['cudaSpanMs'])),flush=True)
report=dict(precision=args.precision,driverSHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),shiftHistory=args.shift_history,cellMembership=args.cell_membership,scope=__doc__,variant=args.variant,mode=args.mode,epsilon=args.epsilon,scale=args.scale,pressureTrim=args.pressure_trim,coneAngles=args.cone_angles,pointImplicit=args.point_implicit,entry=str(entry_path),runtime=str(R),manifest=str(args.manifest.resolve()),entrySHA256=entry_sha,records=records)
report['passed']=None
if args.expected:
    oracle_report=json.loads(args.expected.read_text())
    assert oracle_report['variant']=='oracle','Independent frozen oracle result required'
    assert oracle_report['entrySHA256']==entry_sha,'Oracle/candidate solve inputs differ'
    oracle=oracle_report['records'][0]
    keys=['iterations','epsilonV','epsilonP','checkedV','checkedP','exitReason','trimmed','history','coverageAttempts','candidateScale','explicitConeCells']
    checks=[dict(fields=record['fields']==oracle['fields'],history=record['preservedHistory']==oracle['preservedHistory'],
        bdf=list(record['bdf'])==oracle['bdf'],dtau=record['dtau']==oracle['dtau'],motion=record['motion']==oracle['motion'],
        controller=all(record['diagnostics'][k]==oracle['diagnostics'][k] for k in keys)) for record in records]
    report.update(expected=str(args.expected.resolve()),equivalence=checks,passed=all(all(row.values()) for row in checks))
report['qualifierSHA256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
if report['passed'] is False:raise SystemExit('Exact oracle comparison failed; see retained result.json')
print('EQUIVALENCE',report['passed'] if args.expected else 'not assessed: independent --expected required',flush=True)
