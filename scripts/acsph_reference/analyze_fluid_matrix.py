"""Concise cross-case ACSPH verdicts from saved data; never runs a simulation."""
import argparse
import json
import math
from pathlib import Path


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def journal(path):
    rows=[]
    if path.exists():
        for line in path.read_text().splitlines():
            try:rows.append(json.loads(line))
            except json.JSONDecodeError:break
    return rows


def summarize(root):
    manifest=read(root/'manifest.json'); rows=[]
    for row in manifest['rows']:
        out=root/row['id']; result=read(out/'result.json',{})
        history=journal(out/'solver-history.jsonl'); diag=journal(out/'diagnostics.jsonl')
        verdict=dict(id=row['id'],test=row['test'],boundary=row['boundary'],
            execution='unsupported' if row['skip'] else result.get('status','pending'),
            reason=row['skip'] or result.get('stop_reason') or result.get('error'),
            target=row['spec']['tLimit'], acceptedTime=history[-1]['t'] if history else result.get('time'),
            complete=result.get('status')=='completed',
            video=result.get('video_path'), variant=read(out/'variant.json'),
            firstFailure=read(out/'first-numerical-failure.json'))
        review_video=root/'videos'/(row['test']+'.mp4')
        verdict['reviewVideo']=str(review_video.resolve()) if review_video.exists() else None
        verdict['runtimeStatus']=result.get('status')
        if verdict['firstFailure'] and 'Sustained nonconvergence' in verdict['firstFailure']['reason']:
            verdict['execution']='failed convergence'
            verdict['reason']=verdict['firstFailure']['reason']
        if verdict['firstFailure'] and verdict['firstFailure'].get('flags'):
            verdict['execution']='significant deviation'
            verdict['reason']='Paired screening: '+', '.join(verdict['firstFailure']['flags'])
        metrics=read(out/'metrics.json',{})
        verdict['maximumWallPenetrationDx']=metrics.get('maxPenetrationDx_max')
        verdict['maximumObstaclePenetrationDx']=metrics.get('maxObstaclePenDx_max')
        verdict['massRelativeDrift']=metrics.get('mass_relative_drift')
        if history:
            caps=[h for h in history if h['exitReason']=='iteration-cap']
            missing=[h for h in history if not (h['epsilonV'] < -5.5 and h['epsilonP'] < -4.5)]
            verdict.update(steps=len(history),caps=len(caps),
                firstCap=dict(step=caps[0]['step'],t=caps[0]['t']) if caps else None,
                capsAfterStep30=sum(h['step']>30 for h in caps),
                maximumIterations=max(h['iterations'] for h in history),
                trimmedExits=sum(h['exitReason']=='trimmed-residuals' for h in history),
                plateauExits=sum(h['exitReason']=='pressure-plateau' for h in history),
                fullResidualMisses=len(missing),
                externalShiftRemapEveryStep=all(h.get('externalShiftRemapExecuted') is True for h in history))
        if diag:
            final=result.get('final') or diag[-1]
            energy=[d.get('fluidKineticEnergy') for d in diag if d.get('fluidKineticEnergy') is not None]
            verdict.update(maxVelocity=max(d.get('maxVelocity',0.) for d in diag),
                finalKineticEnergy=energy[-1] if energy else None,
                maximumKineticEnergyRatio=max(energy)/energy[0] if energy and energy[0]>0 else None,
                tgvVelocityRelativeL2=final.get('tgvVelocityRelativeL2'),
                tgvPressureRelativeL2=final.get('tgvPressureRelativeL2'),
                hydrostaticPressureSlopeRatio=final.get('matrixPressureSlopeRatio'),
                finalMaximumVelocity=final.get('maxVelocity'))
            if row['test']=='tgv' and energy and energy[0]>0:
                t=float(result.get('time') or diag[-1]['t'])
                verdict['tgvEnergyRelativeError']=energy[-1]/energy[0]/math.exp(-.04*t)-1
        # A mechanical endpoint is deliberately not an accuracy or video verdict.
        reviews=read(root/'visual-review.json',{})
        verdict['videoReview']=reviews.get(row['id'],'pending' if verdict['video'] else 'no video yet')
        rows.append(verdict)
    (root/'qualification-summary.json').write_text(json.dumps(rows,indent=2)+'\n')
    text=['# ACSPH cross-case qualification','',
        'Use convergence counts, analytic measurements and the retained recorded-frame review notes to judge each result. Unsupported rows are not passes.','',
        '| Case | Boundary | Execution / accepted time | Caps (after step 30) | Main measurement |',
        '|---|---|---|---|---|']
    for d in rows:
        measure=''
        if d.get('tgvVelocityRelativeL2') is not None:
            measure=f"velocity L2 {100*d['tgvVelocityRelativeL2']:.2f}%; energy error {100*d['tgvEnergyRelativeError']:+.2f}%; pressure L2 (mean removed) {100*d['tgvPressureRelativeL2']:.2f}%"
        elif d.get('hydrostaticPressureSlopeRatio') is not None:
            measure=f"pressure slope {d['hydrostaticPressureSlopeRatio']:.3g}; final speed {d['finalMaximumVelocity']:.3g}"
        elif d.get('maxVelocity') is not None:measure=f"peak speed {d['maxVelocity']:.3g}"
        t=d.get('acceptedTime');status=d['execution']+(f' / {t:.6g}s' if t is not None else '')
        caps=f"{d['caps']} ({d['capsAfterStep30']})" if 'caps' in d else '—'
        label=f"[{d['test']}]({d['reviewVideo']})" if d.get('reviewVideo') else d['test']
        text.append(f"| {label} | {d['boundary']} | {status} | {caps} | {measure or d['reason'] or ''} |")
    (root/'QUALIFICATION.md').write_text('\n'.join(text)+'\n')
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    summarize(parser.parse_args().root)
