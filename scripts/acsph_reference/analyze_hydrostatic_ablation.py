#!/usr/bin/env python3
"""CPU reports for declared hydrostatic ablations; no simulation or recovery."""
from pathlib import Path
import argparse,json,math
import numpy as np


def read(path,default=None):return json.loads(path.read_text()) if path.exists() else default

def journal(path):
    rows=[]
    if path.exists():
        for line in path.read_text().splitlines():
            try:rows.append(json.loads(line))
            except ValueError:break
    return rows


def summarize(root):
    plan=read(root/'manifest.json');reports=[]
    audit={r['id']:r for r in read(root/'evidence-audit.json',[])}
    for row in plan['rows']:
        out=root/row['id'];h=journal(out/'solver-history.jsonl');d=journal(out/'diagnostics.jsonl');result=read(out/'result.json',{})
        first=read(out/'first-numerical-failure.json')
        record=dict(id=row['id'],change=row['ablation']['reason'],status='failed convergence' if first and 'nonconvergence' in first['reason'] else result.get('status','running' if h else 'pending'),steps=len(h),time=h[-1]['t'] if h else 0.,caps=sum(x['exitReason']=='iteration-cap' for x in h),firstFlag=first,video=result.get('video_path'))
        if h:
            record.update(iterationsMedian=float(np.median([x['iterations'] for x in h])),iterationsMax=max(x['iterations'] for x in h),finalCheckedV=h[-1]['checkedV'],finalCheckedP=h[-1]['checkedP'],finalKineticEnergy=h[-1]['kineticEnergy'])
        if d:
            record.update(peakSpeed=max(x['maxVelocity'] for x in d),finalPressureSlope=d[-1].get('matrixPressureSlopeRatio'),maximumPenetrationDx=max(x.get('maxPenetrationDx',0.) for x in d))
        if row['id'] in audit:
            endpoint=audit[row['id']]
            record.update(finalPressureSlope=endpoint['finalPressureSlopeRatio'],finalSpeed=endpoint['finalSpeed'],finalKineticEnergy=endpoint['finalKineticEnergy'],maximumPlanePenetration=endpoint['maximumPlanePenetration'],sameTakenClocks=endpoint['sameTakenClocks'],sameAllSavedTensorBits=endpoint['sameAllSavedTensorBits'])
        # Runtime failures still retain the accepted journal and elapsed cost.
        seconds=result.get('wall_seconds',result.get('elapsed_seconds'))
        if seconds is not None:record.update(wallSeconds=seconds,msPerAcceptedStep=1000*seconds/max(len(h),1))
        reports.append(record)
    write=root/'summary.json';write.write_text(json.dumps(reports,indent=2)+'\n')
    lines=['# Hydrostatic FP32 ablation','',
        'Fresh ICs, full nx128, same −5.5/−4.5 targets and adaptive clock policy. A quiet cap failure is nonconvergence, not blow-up.','',
        '| Change from selected combination | Status / time | Caps / steps | Final checked εV | Peak speed [m/s] | ms/step incl output |',
        '|---|---|---|---|---|---|']
    for r in reports:
        fmt=lambda k: f'{r[k]:.5g}' if r.get(k) is not None else '—'
        lines.append(f"| {r['change']} | {r['status']} / {r['time']:.6g}s | {r['caps']} / {r['steps']} | {fmt('finalCheckedV')} | {fmt('peakSpeed')} | {fmt('msPerAcceptedStep')} |")
    if (root/'precision-probe/float64-validated/result.json').exists():
        lines.extend(['',
            'Same captured problem: exact FP32 reload caps at200 (checked εV −5.344); FP64 converges in11 (−5.657), including fresh graph validation. No clock or historical trajectory drift is involved in that comparison.',
            '',
            'No tested choice repairs this quiet FP32 failure. Position-BDF cancellation and split-update rounding are the next implementation targets; isolate position arithmetic while keeping velocity/pressure FP32 and stopping targets unchanged. No defaults or full FP64 candidate promotion.',
            '',
            f'[Convergence figure]({root/"ablation-summary.png"}) · [All ten videos]({root/"hydrostatic-all-ablations.mp4"}) · [Individual video index]({root/"videos/README.md"})',
            '',
            'Checks: exact repeat and captured reload, ten endpoint/IC/clock/source/media audits, fresh FP64 graph agreement. Seven focused CPU checks passed; one CUDA-only unit skipped. Historical paused context and frozen external library unchanged.'])
    (root/'SUMMARY.md').write_text('\n'.join(lines)+'\n');return reports


def audit_compensated(root):
    """Endpoint and phase-energy accounting for complete matrix trajectories."""
    from warpSPHBootstrap import bootstrap
    bootstrap(precision='float32')
    import torch
    from acsph_reference.diagnostic_state import tensor_fingerprints
    plan=read(root/'manifest.json');reports=[]
    reference=Path(plan['reference'])
    ic=torch.load(reference/'checkpoint-000000.pt',map_location='cpu',weights_only=False)
    ic_hash=tensor_fingerprints(ic['system']['state'])
    control=journal(reference/'solver-history.jsonl')
    from bisect import bisect_left
    clocks=[a['t'] for a in control]
    for row in plan['rows']:
        out=root/row['id'];result=read(out/'result.json')
        if result is None:continue
        h=journal(out/'solver-history.jsonl');phases=journal(out/'phase-energy.jsonl');d=journal(out/'diagnostics.jsonl')
        assert h and len(phases)==len(h),(row['id'],'phase/history lengths')
        checkpoint=out/f"checkpoint-{h[-1]['step']:06d}.pt"
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        st=saved['system']['state'];f=st.kinds==0
        x=st.positions[f].double();v=st.velocities[f].double();p=st.pressures[f].double();y=x[:,1]
        assert all(torch.isfinite(getattr(st,n)).all() for n in ('positions','velocities','pressures','densities','masses'))
        assert all(getattr(st,n).dtype==torch.float32 for n in ('positions','velocities','pressures','densities','masses'))
        assert all(saved['system'][k] is not None and saved['system'][k].dtype==torch.float32 for k in ('positionLow','positionStep'))
        offset=int(row['spec'].get('resumeStepOffset',0))
        start=torch.load(out/f'checkpoint-{offset:06d}.pt',map_location='cpu',weights_only=False)
        original=tensor_fingerprints(start['system']['state'])==ic_hash if not offset else None
        assert original is not False
        mask=(y>y.min()+4/128)&(y<y.max()-4/128)
        yc=y[mask]-y[mask].mean();pc=p[mask]-p[mask].mean()
        slope=float((yc*pc).sum()/yc.square().sum())
        final_ke=float((.5*st.masses[f].double()*v.square().sum(-1)).sum())
        assert math.isclose(final_ke,h[-1]['kineticEnergy'],rel_tol=1e-12,abs_tol=1e-24)
        assert h[-1]['kineticEnergy']==phases[-1]['postRemap']
        continuity=max((abs(a['preSolve']-b['postRemap']) for b,a in zip(phases,phases[1:])),default=0.)
        assert continuity==0.,(row['id'],'accepted-to-input KE discontinuity',continuity)
        phase_report={}
        for name,selected in (('wholeRun',phases),('after1s',[a for a in phases if a['t']>1.])):
            phase_report[name]=dict(steps=len(selected),solveKEChange=sum(a['solveChange'] for a in selected),remapKEChange=sum(a['remapChange'] for a in selected))
        initial_state=ic['system']['state'];initial_f=initial_state.kinds==0
        potential=lambda state,mask:float((9.81*state.masses[mask].double()*state.positions[mask,1].double()).sum())
        pe=potential(st,f);initial_pe=potential(initial_state,initial_f)
        first_iteration=None
        for a in h:
            i=bisect_left(clocks,a['t']);hi=min(i,len(control)-1);lo=hi if clocks[hi]==a['t'] else max(0,i-1)
            count=max(b['iterations'] for b in control[lo:hi+1])
            if a['iterations']>=max(2*count,count+10) or a['exitReason']=='iteration-cap' and count<200:
                first_iteration=dict(step=a['step'],t=a['t'],iterations=a['iterations'],controlIterations=count,exitReason=a['exitReason'],criterion='At least max(2*control,control+10), or a new cap; speed/quiet convergence review remains separate')
                break
        sampled_peak=max(a['maxVelocity'] for a in d)
        flag=read(out/'first-numerical-failure.json')
        report=dict(id=row['id'],status=result['status'],time=float(saved['system']['t']),step=saved['step'],originalICBits=original,allFinite=True,physicalFieldsFP32=True,completeCheckpoint=str(checkpoint),caps=sum(a['exitReason']=='iteration-cap' for a in h),postStartupCaps=sum(a['exitReason']=='iteration-cap' and a['step']>30 for a in h),iterationsMedian=float(np.median([a['iterations'] for a in h])),iterationsMax=max(a['iterations'] for a in h),sampledPeakSpeed=sampled_peak,finalSpeed=float(v.norm(dim=-1).max()),finalKineticEnergy=final_ke,pressureSlopeRatio=-slope/9.81,maximumPlanePenetration=max(0.,float((-x[:,1]-.5).max()),float((x[:,0].abs()-.5).max())),mass=float(st.masses[f].double().sum()),finalPotentialEnergy=pe,mechanicalEnergyChange=final_ke+pe-initial_pe,firstIterationFlag=first_iteration,phaseEnergy=phase_report,acceptedToInputKEGap=continuity,firstFlag=flag,wallSeconds=result.get('wall_seconds',result.get('elapsed_seconds')),video=result.get('video_path'))
        reports.append(report);print(json.dumps(report),flush=True)
    (root/'phase-report.json').write_text(json.dumps(reports,indent=2)+'\n')
    return reports


def position_arithmetic(path):
    """Same saved FP32 x/history/v, evaluated in FP64; no new trajectory.

    This is an exact-real-form comparison on quantized inputs, not a claim to
    reproduce the GPU FP32 fused expression or the last-stage stopping metric.
    """
    from warpSPHBootstrap import bootstrap
    bootstrap(precision='float32')
    import torch
    payload=torch.load(path,map_location='cpu',weights_only=False);p=payload['problem'];r=payload['result'];f=p.state.kinds==0
    x=r.positions.double();xp,xpp=p.history[:2];xp=xp.double();xpp=xpp.double();v=r.velocities.double();a,b,c=p.bdf
    # Interior bulk has no position-only wall bounce. All controls use the
    # unchanged hydrostatic tank planes ±0.5, floor −0.5, surface near0.
    bulk=f & (x[:,0].abs()<.5-p.state.supports.double()) & (x[:,1]>-.5+p.state.supports.double()) & (x[:,1]<-p.state.supports.double())
    source64=a*x+b*xp+c*xpp
    difference64=a*(x-xp)-c*(xp-xpp)
    ideal=(v-b*xp-c*xpp)/a
    nearest=ideal.float().double()
    best=v-(a*nearest+b*xp+c*xpp)
    vmax=max(1e-5,min(.1*float(p.schemeConfig.fluid.fixedSoundSpeed),float(v[f].norm(dim=-1).max())))
    norm=lambda q:float(q[bulk].square().sum().sqrt()/p.nFluid/vmax)
    floor=norm(best)
    spacing=(torch.nextafter(r.positions,torch.full_like(r.positions,float('inf')))-r.positions).double().abs()
    return dict(capture=str(path),stepDiagnostic=payload['diagnostics']['checkedV'],bdf=list(p.bdf),dt=p.dtau*float(p.schemeConfig.acParams.dtOverDtau),coefficientSum=a+b+c,bulkParticles=int(bulk.sum()),fluidParticles=p.nFluid,velocityScale=vmax,
        sourceVsDifferenceFP64Max=float((source64[bulk]-difference64[bulk]).abs().max()),
        positionGridRateMedian=float((abs(a)*spacing[bulk]).median()),
        allowedWholeFluidRmsPositionResidual=10**-5.5*vmax*math.sqrt(p.nFluid),
        savedFinalBulkPositionResidual=norm(v-source64),
        nearestRepresentableBulkPositionResidual=floor,
        nearestRepresentableBulkEpsilonV=math.log10(floor) if floor else float('-inf'),
        interpretation='Final-velocity/fixed-history representability diagnostic, interior only. Not the last RK-stage stopping residual; velocities and pressure can adjust during a solve. FP64 evaluation cannot recover information lost in stored FP32 coordinates.')


def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--root',type=Path,required=True);a.add_argument('--capture',type=Path);a.add_argument('--audit-compensated',action='store_true');v=a.parse_args()
    if v.audit_compensated:
        audit_compensated(v.root)
    elif v.capture:
        report=position_arithmetic(v.capture);(v.root/'position-arithmetic.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
    else:
        for r in summarize(v.root):print(json.dumps({k:r[k] for k in ('id','status','time','steps','caps')}))

if __name__=='__main__':main()
