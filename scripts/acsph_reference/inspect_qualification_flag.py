#!/usr/bin/env python3
"""CPU field and matched-time context for a retained first qualification flag."""
from pathlib import Path
import argparse,bisect,json,os,sys

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True);ap.add_argument('--runtime',type=Path,required=True)
    ap.add_argument('--control',type=Path,nargs='+',required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--precision',choices=('float32','float64'),default='float32')
    a=ap.parse_args();flag=json.loads((a.run/'first-flag.json').read_text());records={}
    for p in a.control:
        for line in p.read_text().splitlines():
            r=json.loads(line)
            if r.get('pseudoIterations',0)>0:records[r['t']]=r
    rows=sorted(records.values(),key=lambda r:r['t']);i=bisect.bisect_left([r['t'] for r in rows],flag['t']);i=max(1,min(i,len(rows)-1));left,right=rows[i-1:i+1]
    w=(flag['t']-left['t'])/(right['t']-left['t'])
    paired={k:left[k]*(1-w)+right[k]*w for k in ('kineticEnergy','meanPressure','minPressure','maxPressure','maxVelocity')}
    report=dict(firstFlag=flag,interpolatedControl=paired,controlBracket=[left['t'],right['t']],kineticDifferencePercent=100*(flag['kineticEnergy']/paired['kineticEnergy']-1),note='Field localization and interpolated scalar context for review; no automatic stability or accuracy verdict.')
    sys.path.insert(0,str(a.runtime.resolve()/'src'))
    for key in ('WARPSPHCORE_BACKEND','WARPSPHCORE_OPERATORS','WARPSPH_FRONTEND_OPERATORS'):os.environ[key]='warp'
    from warpSPHBootstrap import bootstrap
    bootstrap(precision=a.precision)
    import torch
    torch.set_num_threads(4)
    path=a.run/f"checkpoint-{flag['step']:06d}.pt";saved=torch.load(path,map_location='cpu',weights_only=False);s=saved['system']['state'];fluid=s.kinds==0
    assert s.positions.dtype==getattr(torch,a.precision)
    assert saved['step']==flag['step'] and saved['system']['t']==flag['t']
    x=s.positions[fluid].double();v=s.velocities[fluid].double();m=s.masses[fluid].double();p=s.pressures[fluid].double();speed=v.norm(dim=-1);ke=.5*m*speed.square();total=float(ke.sum())
    report['fastGroups']={}
    for threshold in (5.,10.,20.,30.):
        mask=speed>threshold
        report['fastGroups'][str(threshold)]=dict(particles=int(mask.sum()),kineticFraction=float(ke[mask].sum())/total,positionMin=x[mask].amin(0).tolist() if mask.any() else None,positionMax=x[mask].amax(0).tolist() if mask.any() else None)
    top=torch.topk(speed,min(16,len(speed))).indices
    report['fastest16KineticFraction']=float(ke[top].sum())/total
    report['fieldsFinite']=all(bool(torch.isfinite(z).all()) for z in (x,v,p,m))
    report['checkpoint']=str(path.resolve());report['residualTail']=json.loads((a.run/'execution.jsonl').read_text().splitlines()[-1])['history'][-5:]
    a.out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('firstFlag','residualTail')},indent=2),flush=True)

if __name__=='__main__':main()
