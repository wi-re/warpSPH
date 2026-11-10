"""Accepted-step screening against a fixed, bracketing physical-time envelope."""
from bisect import bisect_left
import hashlib
import json
from pathlib import Path


def record_first_observation(out, step, time, detail, checkpoint):
    """Retain the first warning even when its configured action is to continue."""
    path=Path(out)/'first-screen-observation.json'
    if path.exists() or not detail['flags']:
        return False
    checkpoint()
    pending=path.with_suffix('.pending')
    pending.write_text(json.dumps(dict(step=step,t=time,pairing=detail,
        reason='First paired warning; complete state retained, not a blow-up verdict'),indent=2)+'\n')
    pending.replace(path)
    return True


class QualificationScreen:
    def __init__(self, paths):
        records={}
        self.sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        for path in paths:
            for line in path.read_text().splitlines():
                row=json.loads(line);t=float(row['t'])
                if t not in records or row.get('pseudoIterations',0)>records[t].get('pseudoIterations',0):records[t]=row
        self.times=sorted(records)
        self.rows=[records[t] for t in self.times]
        if not self.times:raise ValueError('Empty qualification control')

    def check(self,t,speed,iterations,exit_reason):
        i=bisect_left(self.times,t);hi=min(i,len(self.times)-1)
        lo=hi if self.times[hi]==t else max(0,i-1)
        lo=min(lo,len(self.times)-1)
        envelope=self.rows[lo:hi+1]
        peak=max(x['maxVelocity'] for x in envelope)
        count=max(x.get('pseudoIterations',0) for x in envelope)
        peak_limit=max(1.30*peak,peak+.05)
        iteration_limit=max(2*count,count+10)
        flags=[]
        if speed>peak_limit:flags.append('paired peak speed')
        if iterations>=iteration_limit:flags.append('iteration increase')
        if exit_reason=='iteration-cap' and count<200:flags.append('new iteration cap')
        detail=dict(controlTimeBracket=[self.times[lo],self.times[hi]],controlPeak=peak,
            peakLimit=peak_limit,controlIterations=count,iterationLimit=iteration_limit,
            candidatePeak=speed,candidateIterations=iterations,flags=flags)
        return detail
