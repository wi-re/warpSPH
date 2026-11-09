#!/usr/bin/env python3
"""CPU report for explicitly listed continuous qualification segments."""
from pathlib import Path
import argparse,bisect,json,os,statistics,sys,subprocess


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def integral(rows,end):
    times=[r['t'] for r in rows]
    i=bisect.bisect_left(times,end)
    points=[(0.,0.)]+[(r['t'],r['kineticEnergy']) for r in rows[:i]]
    if times[i]==end:
        value=rows[i]['kineticEnergy']
    else:
        a,b=rows[i-1:i+1];w=(end-a['t'])/(b['t']-a['t'])
        value=a['kineticEnergy']*(1-w)+b['kineticEnergy']*w
    points.append((end,value))
    return sum((b[0]-a[0])*(b[1]+a[1])/2 for a,b in zip(points,points[1:]))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--segments',type=Path,nargs='+',required=True)
    ap.add_argument('--runtime',type=Path,required=True)
    ap.add_argument('--control',type=Path,nargs='+',required=True)
    ap.add_argument('--control-summary',type=Path)
    ap.add_argument('--endpoint-checkpoint',type=Path,help='Explicit same-boundary complete checkpoint, e.g. from a verified replay after a runtime stop')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--start-step',type=int,default=1)
    ap.add_argument('--start-time',type=float,default=0.)
    ap.add_argument('--end-time',type=float,default=2.)
    ap.add_argument('--precision',choices=('float32','float64'),default='float32')
    a=ap.parse_args();execution=[];timing=[];physical={};flags=[];active=held=launch_wait=0.
    for segment in a.segments:
        status=json.loads(segment.with_name(segment.name+'-supervisor.json').read_text())
        assert status['status']=='finished',segment
        execution+=read(segment/'execution.jsonl');timing+=read(segment/'solve-timing.jsonl')
        active+=status['activeSeconds'];held+=status['wallSeconds']-status['activeSeconds']
        launch_log=segment.with_name(segment.name+'-supervision.log')
        if launch_log.exists():
            birth=float(subprocess.check_output(['stat','-c','%W',str(launch_log)],text=True).strip())
            if birth>0:
                launched=segment.with_name(segment.name+'-supervisor.json').stat().st_mtime-status['wallSeconds']
                launch_wait+=max(0.,launched-birth)
        if (segment/'first-flag.json').exists():flags.append(json.loads((segment/'first-flag.json').read_text()))
        for row in read(segment/'progress.jsonl'):
            if row.get('pseudoIterations',0)>0:physical[row['t']]=row
    assert [r['step'] for r in execution]==list(range(a.start_step,execution[-1]['step']+1))
    rows=sorted(physical.values(),key=lambda x:x['t']);last=execution[-1];control={}
    for source in a.control:
        for row in read(source):
            if row.get('pseudoIterations',0)>0:control[row['t']]=row
    control=sorted(control.values(),key=lambda x:x['t'])
    report=dict(segments=[str(p.resolve()) for p in a.segments],endpoint=last['t'],steps=len(execution),experiments=last.get('experiments'),firstFlags=flags,
        outcome=('observed to endpoint after retained flags' if flags else 'strict window completed') if last['t']>=a.end_time else 'stopped before requested endpoint',
        performance=dict(activeSeconds=active,heldSeconds=held+launch_wait,pausedAfterLaunchSeconds=held,prelaunchWaitSeconds=launch_wait,heldTimeNote='Prelaunch wait inferred from launch-log filesystem birth time and final supervisor elapsed time; sub-second timestamp uncertainty per segment.',meanSolveMs=statistics.mean(r['solve_wall_ms'] for r in timing),activeMsPerStep=active*1000/len(execution)),
        checks=dict(continuousSteps=True,exactClock=all(r['t']==(execution[i-1]['t'] if i else a.start_time)+r['dt'] for i,r in enumerate(execution)),allGraphsCaptured=all(r['graphCaptured'] for r in execution),allGraphsReplayed=all(r['graphReplays']>0 for r in execution)),
        caps=[dict(step=r['step'],t=r['t']) for r in execution if r['exitReason']=='iteration-cap'],
        maxIterationsAfterStartup=max((r['iterations'] for r in execution if r['step']>30),default=None))
    for key in ('maxVelocity','maxPressure','minPressure'):
        row=(min if key=='minPressure' else max)(rows,key=lambda x:x[key])
        report.setdefault('extrema',{})[key]=dict(value=row[key],t=row['t'])
    if a.start_time==0. and last['t']>=a.end_time:
        report['kineticEnergyIntegralDifferencePercent']=100*(integral(rows,a.end_time)/integral(control,a.end_time)-1)
    # The supplied frozen runtime defines the checkpoint schema. Do not promote
    # tensors: a same-precision saved state is required even for CPU reporting.
    sys.path.insert(0,str(a.runtime.resolve()/'src'))
    for key in ('WARPSPHCORE_BACKEND','WARPSPHCORE_OPERATORS','WARPSPH_FRONTEND_OPERATORS'):os.environ[key]='warp'
    from warpSPHBootstrap import bootstrap
    bootstrap(precision=a.precision)
    import torch
    torch.set_num_threads(4)
    checkpoint=a.endpoint_checkpoint or a.segments[-1]/f"checkpoint-{last['step']:06d}.pt"
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False);s=saved['system']['state']
    assert s.positions.dtype==getattr(torch,a.precision)
    fluid=s.kinds==0;x=s.positions[fluid].double();v=s.velocities[fluid].double();p=s.pressures[fluid].double();m=s.masses[fluid].double();rho=s.densities[fluid].double()
    speed=v.norm(dim=-1);penetration=torch.maximum(-x,x-x.new_tensor([1.61,1.4])).clamp_min(0).max(-1).values
    report['checkpoint']=str(checkpoint.resolve())
    report['endpointFields']=dict(fluidParticles=len(v),maxSpeed=float(speed.max()),speedQuantiles=torch.quantile(speed,speed.new_tensor([.5,.9,.99,.999,.9999])).tolist(),kineticEnergy=float((.5*m*speed.square()).sum()),potentialEnergy=float((9.81*m*x[:,1]).sum()),mass=float(m.sum()),volume=float((m/rho).sum()),momentum=(m[:,None]*v).sum(0).tolist(),pressureMin=float(p.min()),pressureMax=float(p.max()),pressureQuantiles=torch.quantile(p,p.new_tensor([.01,.5,.99,.999])).tolist(),negativePressureFraction=float((p<0).double().mean()),maximumPenetrationM=float(penetration.max()),penetratingParticles=int((penetration>0).sum()),finite=all(bool(torch.isfinite(z).all()) for z in (x,v,p,m,rho)))
    if a.control_summary and last['t']>=a.end_time:
        baseline=json.loads(a.control_summary.read_text());b=baseline['endpointFields'];c=report['endpointFields']
        mechanical=c['kineticEnergy']+c['potentialEnergy'];base=b['kineticEnergy']+b['potentialEnergy']
        report['endpointComparison']=dict(controlTime=baseline['endpoint'],candidateTime=last['t'],timeOffsetSeconds=last['t']-baseline['endpoint'],kineticDifferencePercent=100*(c['kineticEnergy']/b['kineticEnergy']-1),potentialDifferencePercent=100*(c['potentialEnergy']/b['potentialEnergy']-1),mechanicalEnergy=mechanical,controlMechanicalEnergy=base,mechanicalDifferencePercent=100*(mechanical/base-1),note='K+gravitational PE at the actual near-endpoint times; not a conservation-error or accuracy verdict. KE integral uses exactly the declared full interval.')
    report['checks'].update(fieldsFinite=report['endpointFields']['finite'],savedClockMatchesEndpoint=saved['system']['t']==last['t'] and saved['clock']['nextDt']==last['nextDt'])
    assert all(report['checks'].values()),report['checks']
    a.out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('firstFlags','caps')},indent=2),flush=True)

if __name__=='__main__':main()
