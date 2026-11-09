#!/usr/bin/env python3
"""Bound one serial matched-execution row; never resume the preserved FP64 run."""
from pathlib import Path
from urllib.request import Request, urlopen
import argparse,json,os,signal,subprocess,sys,time

def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return {}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runtime',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--preserved-run',type=Path,required=True)
    ap.add_argument('--active-seconds',type=float,required=True)
    ap.add_argument('command',nargs=argparse.REMAINDER)
    args=ap.parse_args();out=args.out.resolve();out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    if args.active_seconds<=0:raise ValueError('Positive active budget required')
    cmd=args.command[1:] if args.command[:1]==['--'] else args.command
    if not cmd:ap.error('A runner command is required after --')
    sys.path.insert(0,str(args.runtime.resolve()/'src'))
    from warpsph_remote.daemon import descriptor
    status_path=out.parent/(out.name+'-supervisor.json')
    events=out.parent/(out.name+'-supervisor-events.jsonl')
    def request(run,action):
        d=descriptor();req=Request(d['endpoint']+'/v1/runs/'+run['id']+'/'+action,data=b'{}',
            headers={'Authorization':'Bearer '+d['token'],'Content-Type':'application/json'})
        with urlopen(req,timeout=10) as response:reply=json.load(response)
        with events.open('a') as f:f.write(json.dumps(dict(unix=time.time(),runId=run['id'],action=action,result=reply))+'\n')
    def others(own=None):
        result=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=20)
        if result.returncode:raise RuntimeError('GPU process query failed')
        run=read(args.preserved_run/'daemon-run.json');meta=read(args.preserved_run/'daemon-status.json')
        ignored={own}
        if meta.get('status')=='paused' and run.get('id')==meta.get('id'):ignored.add(run.get('pid'))
        return [int(x.strip()) for x in result.stdout.splitlines() if x.strip().isdigit() and int(x.strip()) not in ignored]
    # A paused context is excluded only after checking its matching daemon ID.
    while others():
        print('WAITING for exclusive GPU',flush=True);time.sleep(5)
    start=time.monotonic();last=start;last_progress=start;active=0.;step=-1;guardian=False;idle=0;stop_at=None
    record=dict(command=cmd,status='starting',activeSeconds=0.,budgetSeconds=args.active_seconds)
    with (out.parent/(out.name+'.log')).open('w') as log:
        child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while child.poll() is None:
                time.sleep(2);now=time.monotonic();meta=read(out/'daemon-status.json');run=read(out/'daemon-run.json')
                paused=meta.get('status')=='paused'
                if paused:last_progress=now
                else:active+=now-last
                last=now
                if meta.get('step',-1)>step:step=meta['step'];last_progress=now
                occupied=others(child.pid);idle=0 if occupied else idle+1
                if run and not meta.get('closed'):
                    if occupied and not paused and not guardian:request(run,'pause');guardian=True
                    elif not occupied and guardian and paused and idle>=2:request(run,'resume');guardian=False
                if active>=args.active_seconds and stop_at is None and out.exists():
                    (out/'stop-at-boundary').write_text('Bounded active-time budget reached; preserve complete accepted state.\n')
                    stop_at=active
                if not paused and (now-last_progress>300 or stop_at is not None and active-stop_at>120):
                    raise RuntimeError('No completed-step progress for300active seconds, or boundary stop overdue')
                record=dict(pid=child.pid,command=cmd,status=meta.get('status','starting'),step=step,
                    simulatedTime=meta.get('time'),wallSeconds=now-start,activeSeconds=active,
                    otherGpuPids=occupied,budgetSeconds=args.active_seconds,budgetStop=stop_at is not None)
                pending=status_path.with_suffix('.pending');pending.write_text(json.dumps(record)+'\n');pending.replace(status_path)
                print('PROGRESS',json.dumps({k:v for k,v in record.items() if k!='command'}),flush=True)
        except BaseException:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=20)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
            raise
        code=child.wait()
    try:
        accepted=json.loads((out/'execution.jsonl').read_text().splitlines()[-1])
        record.update(step=accepted['step'],simulatedTime=accepted['t'])
    except (OSError,ValueError,IndexError):pass
    outcome=read(out/'execution-result.json').get('outcome')
    record.update(status='finished',returncode=code,numericalOutcome=outcome,wallSeconds=time.monotonic()-start)
    status_path.write_text(json.dumps(record,indent=2)+'\n')
    print('ROW COMPLETE',json.dumps(record),flush=True)
    raise SystemExit(code)

if __name__=='__main__':main()
