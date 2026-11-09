#!/usr/bin/env python3
"""Fresh-IC FP32 hydrostatic ablations; immutable rows, serial GPU, no recovery."""
from pathlib import Path
from copy import deepcopy
import argparse,hashlib,json,os,signal,sqlite3,subprocess,sys,time

REPO=Path(__file__).resolve().parents[2]
LOCK='/tmp/warpsph-gpu-coordination/gpu.lock'

def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_suffix('.pending');pending.write_text(json.dumps(value,indent=2)+'\n');pending.replace(path)


def make_plan():
    from run_fluidMatrix import make_plan as classic_plan
    from acsph_reference.fluid_matrix import make_plan as ac_plan
    base=next(r for r in ac_plan(classic_plan)['rows'] if r['test']=='hydrostatic' and r['boundary']=='particles')
    definitions=[
        ('selected-control',{}, {},'Repeat selected combination; observer/equivalence control'),
        ('source-remap',{'remap_count':'source'}, {},'Undo single remap counting only'),
        ('source-shift',{'shift_count':'source'}, {},'Undo single shift counting only'),
        ('source-cohesion',{'cohesion_angles':'source'}, {},'Undo cohesion-angle validation only'),
        ('source-history',{'shift_history':'source'}, {},'Undo history relabeling only'),
        ('legacy-trim',{'pressure_trim':'source'}, {},'Port legacy Lobovsky-index trim only; not exact external hydrostatic mask'),
        ('bdf-point',{'point_implicit':'source-bdf'}, {},'Actual BDF point coefficient, source placement'),
        ('hard-bounce',{}, {'wall_bounce_ramp':0.},'Hard rather than soft fresh position-only bounce'),
        ('shift-off',{}, {'shift_active':False},'Whole shift/remap off, diagnostic only'),
        ('cache-decay',{'shift_cache':'decay'}, {},'Clear inactive cached shift derivative only'),
    ]
    rows=[]
    for name,options,diagnostic,reason in definitions:
        row=deepcopy(base);row['id']=name;row['acsph_variant'].update(options)
        row['acsph_diagnostic']=dict(capture_steps=[1,10,30],**diagnostic)
        row['ablation']=dict(reason=reason,optionChanges=options,diagnosticChanges=diagnostic)
        row['timeout_seconds']=720;rows.append(row)
    return dict(profile='hydrostatic-ablation',version=1,precision='float32',target=4.,epsilonV=-5.5,epsilonP=-4.5,
        controls='Fresh original ICs; unchanged actual remapped-max adaptive clock policy, support, c0, cap200; stop50consecutive caps after30startup; no retries/defaults.',
        globalElapsedLimitSeconds=3600,stallSeconds=180,rows=rows,
        reference=str(REPO/'.tmp/acsph-newmark/fluid-matrix-promising-r3-2026-11-08/hydrostatic__artificialCompressible__particles'))


def make_compensated_plan():
    """Declared continuation of the converging FP32 hydrostatic experiment."""
    reference=REPO/'.tmp/acsph-newmark/hydrostatic-position-arithmetic-2026-11-08/fresh-ic/incremental'
    prior=json.loads((reference.parent/'manifest.json').read_text())
    base=deepcopy(next(r for r in prior['rows'] if r['id']=='incremental'))
    definitions=[('selected-control',{}, {},'Repeat compensated control with phase-energy observer'),
        ('restart-500',{}, {},'Same complete state/path restart atstep500 through4s'),
        ('shift-off',{}, {'shift_active':False},'Disable whole external shift and remap'),
        ('velocity-remap-off',{'remap_velocity':False},{},'Disable only external velocity field remapping; preserve position/pressure shift'),
        ('pressure-remap-off',{'remap_pressure':False},{},'Disable only external pressure field remapping; preserve position/velocity shift'),
        ('source-remap',{'remap_count':'source'},{},'Restore source repeated remap gradient counting only'),
        ('source-shift',{'shift_count':'source'},{},'Restore source repeated shift counting only')]
    rows=[]
    for name,options,diagnostic,reason in definitions:
        row=deepcopy(base);row['id']=name;row['acsph_variant'].update(options)
        row['acsph_diagnostic'].update(trace_phases=True,**diagnostic)
        row['ablation']=dict(reason=reason,optionChanges=options,diagnosticChanges=diagnostic)
        if name=='restart-500':
            row['acsph_restart']=str(reference/'checkpoint-000500.pt')
            row['spec']['resumeStepOffset']=500
        rows.append(row)
    return dict(profile='hydrostatic-compensated-followup',version=1,precision='float32',target=4.,epsilonV=-5.5,epsilonP=-4.5,
        controls='Compensated positions and physical fields FP32; original ICs except exact same-path restart row; same tolerances/cap/clock/guards. No retries/defaults.',
        globalElapsedLimitSeconds=3600,stallSeconds=180,rows=rows,reference=str(reference),
        gates='Exact repeat before restart; exact restart before any numerical ablations.')


def make_component_plan():
    prior=make_compensated_plan();base=deepcopy(prior['rows'][0])
    rows=[]
    for name,options,reason in [('selected-control',{},'Recompiled source-enabled displacement control; require exact prior equivalence'),
            ('cohesion-off',{'shift_cohesion':False},'Disable only the source cohesion displacement; retain regularization/collision and remap'),
            ('regularization-off',{'shift_regularization':False},'Disable only raw Michel regularization; retain cohesion/collision and remap')]:
        row=deepcopy(base);row['id']=name;row['acsph_variant'].update(options)
        row['ablation']=dict(reason=reason,optionChanges=options,diagnosticChanges={});rows.append(row)
    prior.update(profile='hydrostatic-shift-components',rows=rows,
        reference=str(REPO/'.tmp/acsph-newmark/hydrostatic-compensated-followup-2026-11-08/selected-control'),
        gates='Recompiled enabled control must exactly reproduce all accepted tensors, clocks and solver histories before displacement-component ablations.')
    return prior



def make_limiter_plan():
    """One surface-beta limiter change behind a bitwise enabled-source control."""
    prior=make_component_plan();base=deepcopy(prior['rows'][0]);rows=[]
    for name,options,reason in [('selected-control',{},'Exact enabled-source control before limiter experiment'),
            ('adjusted-beta',{'shift_limiter':'adjusted-beta'},'Use the same surface-adjusted beta in limiter test and emitted displacement; retain coefficient and all other shifting terms')]:
        row=deepcopy(base);row['id']=name;row['acsph_variant'].update(options)
        row['ablation']=dict(reason=reason,optionChanges=options,diagnosticChanges={});rows.append(row)
    prior.update(profile='hydrostatic-shift-limiter',rows=rows,
        reference=str(REPO/'.tmp/acsph-newmark/hydrostatic-shift-components-2026-11-08/selected-control'),
        gates='Exact full source control before fresh original-IC FP32 limiter-only run; unchanged tolerances, clock and guards. No default promotion.')
    return prior


def paused(out):
    """Read only the local publisher library; pauses suspend active watchdogs."""
    path=out/'daemon.json'
    if not path.exists():return False
    try:
        key=json.loads(path.read_text())['id']
        for db in (Path.home()/'.local/state/warpsph-remote/libraries').glob('*/runs.sqlite3'):
            with sqlite3.connect(f'file:{db}?mode=ro',uri=True,timeout=.1) as conn:
                row=conn.execute('SELECT body FROM runs WHERE id=?',(key,)).fetchone()
            if row:
                meta=json.loads(row[0]);return bool(meta.get('pause') or meta.get('status')=='paused')
    except (OSError,ValueError,sqlite3.Error):pass
    return False


def baseline_audit(root,reference):
    """CPU comparison: all saved tensor bits and every controller row."""
    from warpSPHBootstrap import bootstrap
    bootstrap(precision='float32')
    import torch
    from acsph_reference.diagnostic_state import tensor_fingerprints
    old=[json.loads(x) for x in (reference/'solver-history.jsonl').read_text().splitlines()]
    if json.loads((root/'manifest.json').read_text()).get('auditKind')=='controller-prefix':
        new=[json.loads(x) for x in (root/'selected-control/solver-history.jsonl').read_text().splitlines()]
        report=dict(passed=bool(new) and old[:len(new)]==new,allControllerHistories=old[:len(new)]==new,controllerRows=len(new),kind='Exact controller prefix replay; no prior complete checkpoint exists at this endpoint')
        write(root/'baseline-equivalence.json',report);print('PREFIX_AUDIT',json.dumps(report),flush=True)
        return report['passed']
    step=old[-1]['step']
    left=torch.load(reference/f'checkpoint-{step:06d}.pt',map_location='cpu',weights_only=False)
    right=torch.load(root/f'selected-control/checkpoint-{step:06d}.pt',map_location='cpu',weights_only=False)
    subset=lambda a:{k:a[k] for k in ('system','schemeDynamic')}
    a=tensor_fingerprints(subset(left));b=tensor_fingerprints(subset(right))
    old=[json.loads(x) for x in (reference/'solver-history.jsonl').read_text().splitlines()]
    new=[json.loads(x) for x in (root/'selected-control/solver-history.jsonl').read_text().splitlines()]
    report=dict(tensorCount=len(a),allTensorBits=a==b,clock=left['clock']==right['clock'],allControllerHistories=old==new,
        differences=[k for k in set(a)|set(b) if a.get(k)!=b.get(k)])
    report['passed']=all(report[k] for k in ('allTensorBits','clock','allControllerHistories'))
    write(root/'baseline-equivalence.json',report);print(json.dumps(report),flush=True)
    return report['passed']


def restart_audit(root,row,reference):
    """Compare full accepted state and every resumed controller row."""
    from warpSPHBootstrap import bootstrap
    bootstrap(precision='float32')
    import torch
    from acsph_reference.diagnostic_state import tensor_fingerprints,checkpoint_metadata
    rows=lambda p:[json.loads(x) for x in p.read_text().splitlines()]
    old=rows(reference/'solver-history.jsonl');new=rows(root/row['id']/'solver-history.jsonl')
    offset=int(row['spec']['resumeStepOffset']);step=old[-1]['step']
    left=torch.load(reference/f'checkpoint-{step:06d}.pt',map_location='cpu',weights_only=False)
    right=torch.load(root/row['id']/f'checkpoint-{step:06d}.pt',map_location='cpu',weights_only=False)
    subset=lambda a:{k:a[k] for k in ('system','schemeDynamic','clock','configDomain','bodies')}
    a=tensor_fingerprints(subset(left));b=tensor_fingerprints(subset(right))
    report=dict(allTensorBits=a==b,tensorCount=len(a),clock=left['clock']==right['clock'],
        metadata=checkpoint_metadata(subset(left))==checkpoint_metadata(subset(right)),
        allControllerHistories=[x for x in old if x['step']>offset]==new,
        suffixSteps=len(new),differences=[k for k in set(a)|set(b) if a.get(k)!=b.get(k)])
    report['passed']=all(report[k] for k in ('allTensorBits','clock','metadata','allControllerHistories'))
    write(root/'restart-equivalence.json',report);print('RESTART_AUDIT',json.dumps(report),flush=True)
    return report['passed']


def execute(root,plan):
    started=time.monotonic();coord=Path('/tmp/warpsph-gpu-coordination/acsph-status.json')
    old=REPO/'.tmp/acsph-newmark/matched-trajectory-eps55-2026-11-06/fp64-2s'
    fingerprint=lambda:{n:hashlib.sha256((old/n).read_bytes()).hexdigest() for n in ('progress.jsonl','accepted-control.jsonl','graphs.jsonl','pseudo-residuals.jsonl')}
    before=fingerprint();env=os.environ.copy();env.update(PYTHONPATH=f'{REPO}/src:{REPO}/scripts',WARPSPHCORE_BACKEND='warp',WARPSPHCORE_OPERATORS='warp',WARPSPH_FRONTEND_OPERATORS='warp',VISPY_APP='egl',PYOPENGL_PLATFORM='egl',NUMBA_CACHE_DIR='/tmp/acsph-numba-cache',MPLCONFIGDIR='/tmp/acsph-mpl',OMP_NUM_THREADS='4')
    reason=None
    try:
        for index,row in enumerate(plan['rows']):
            if time.monotonic()-started>plan['globalElapsedLimitSeconds']:reason='Declared one-hour diagnostic elapsed ceiling';break
            out=root/row['id']
            if (out/'result.json').exists():raise FileExistsError(f'Refusing to overwrite {out}')
            out.mkdir();write(root/'queue-status.json',dict(state='running',current=row['id'],index=index,total=len(plan['rows']),pid=os.getpid()))
            print('ABLATION_START',row['id'],row['ablation']['reason'],flush=True)
            write(coord,dict(active=False,waitingForGpuLock=True,work='Hydrostatic FP32 ablation '+row['id'],historicalPausedPid=979363))
            with (out/'run.log').open('w') as log:
                child=subprocess.Popen(['flock',LOCK,sys.executable,str(REPO/'scripts/run_fluidMatrix.py'),'worker','--root',str(root),'--row',row['id']],cwd=REPO,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
                last_count=0;last_progress=time.monotonic();active=0.;previous=time.monotonic();running=False
                while child.poll() is None:
                    time.sleep(2);now=time.monotonic();running=(out/'input.json').exists()
                    held=paused(out) if running else False
                    if not running or held:last_progress=now
                    else:active+=now-previous
                    previous=now
                    journal=out/'solver-history.jsonl';lines=journal.read_text().splitlines() if journal.exists() else []
                    if len(lines)!=last_count:
                        r=json.loads(lines[-1]);last_count=len(lines);last_progress=now
                        if r['step']<=3 or r['step']%10==0:print('ABLATION_PROGRESS',row['id'],json.dumps({k:r[k] for k in ('step','t','iterations','checkedV','checkedP','exitReason')}),flush=True)
                    write(coord,dict(active=running,waitingForGpuLock=not running,work='Hydrostatic FP32 ablation '+row['id'],historicalPausedPid=979363))
                    why='No accepted progress for180s' if now-last_progress>plan['stallSeconds'] else 'Case active ceiling720s' if active>row['timeout_seconds'] else 'Diagnostic elapsed ceiling3600s' if now-started>plan['globalElapsedLimitSeconds'] and not held else None
                    if why:
                        reason=why;os.killpg(child.pid,signal.SIGTERM)
                        try:child.wait(timeout=10)
                        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
                        write(out/'watchdog.json',dict(reason=why,activeSeconds=active));break
                code=child.wait()
            write(coord,dict(active=False,gpuLockReleased=True,work='Between hydrostatic rows',historicalPausedPid=979363))
            result=json.loads((out/'result.json').read_text()) if (out/'result.json').exists() else {}
            print('ABLATION_FINISH',row['id'],json.dumps(dict(returncode=code,status=result.get('status'),activeSeconds=active)),flush=True)
            if reason:break
            if code and not (out/'first-numerical-failure.json').exists():reason='Unexpected runtime failure; preserve evidence before further rows';break
            if index==0:
                # This subprocess is CPU-only after the GPU lock is released.
                audit=subprocess.run([sys.executable,str(Path(__file__).resolve()),'audit','--root',str(root)],env=dict(env,CUDA_VISIBLE_DEVICES=''),cwd=REPO)
                if audit.returncode:reason='Observer/control equivalence failed';break
            if row.get('acsph_equivalence_reference'):
                from acsph_reference.diagnostic_state import tensor_fingerprints
                import torch
                reference=Path(row['acsph_equivalence_reference'])
                journal=lambda path:[json.loads(x) for x in (path/'solver-history.jsonl').read_text().splitlines()]
                old_h=journal(reference);new_h=journal(out);step=old_h[-1]['step']
                a=torch.load(reference/f'checkpoint-{step:06d}.pt',map_location='cpu',weights_only=False)
                b=torch.load(out/f'checkpoint-{step:06d}.pt',map_location='cpu',weights_only=False)
                subset=lambda value:{k:value[k] for k in ('system','schemeDynamic')}
                report=dict(allTensorBits=tensor_fingerprints(subset(a))==tensor_fingerprints(subset(b)),clock=a['clock']==b['clock'],allControllerHistories=old_h==new_h)
                report['passed']=all(report.values());write(out/'source-equivalence.json',report)
                print('SECONDARY_SOURCE_AUDIT',row['id'],json.dumps(report),flush=True)
                if not report['passed']:reason='Secondary source equivalence failed';break
            if row.get('acsph_restart'):
                audit=subprocess.run([sys.executable,str(Path(__file__).resolve()),'restart-audit','--root',str(root),'--row',row['id']],env=dict(env,CUDA_VISIBLE_DEVICES=''),cwd=REPO)
                if audit.returncode:reason='Complete compensated restart equivalence failed';break
        after=fingerprint();write(root/'closing-status.json',dict(state='stopped' if reason else 'finished',reason=reason,wallSeconds=time.monotonic()-started,historicalNumericalFilesUnchanged=before==after,before=before,after=after))
        write(root/'queue-status.json',dict(state='stopped' if reason else 'finished',reason=reason))
    finally:write(coord,dict(active=False,gpuLockReleased=True,work='Hydrostatic ablation queue closed; CPU analysis only',historicalPausedPid=979363))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=('plan','plan-compensated','plan-components','plan-limiter','run','audit','restart-audit'));ap.add_argument('--root',type=Path,required=True);ap.add_argument('--row');a=ap.parse_args();root=a.root.resolve()
    if a.action in ('plan','plan-compensated','plan-components','plan-limiter'):
        root.mkdir(parents=True,exist_ok=False);write(root/'manifest.json',make_limiter_plan() if a.action=='plan-limiter' else make_component_plan() if a.action=='plan-components' else make_compensated_plan() if a.action=='plan-compensated' else make_plan());return
    plan=json.loads((root/'manifest.json').read_text())
    if a.action=='restart-audit':
        row=next(r for r in plan['rows'] if r['id']==a.row)
        raise SystemExit(0 if restart_audit(root,row,Path(plan['reference'])) else 1)
    if a.action=='audit':raise SystemExit(0 if baseline_audit(root,Path(plan['reference'])) else 1)
    execute(root,plan)

if __name__=='__main__':main()
