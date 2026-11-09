#!/usr/bin/env python3
"""CPU exact comparison of full checkpoints and their continuous restart rows."""
from pathlib import Path
import argparse,json,os,sys
from diagnostic_state import tensor_fingerprints,checkpoint_metadata

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--left',type=Path,required=True);ap.add_argument('--right',type=Path,required=True)
    ap.add_argument('--runtime',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--left-execution',type=Path,required=True);ap.add_argument('--right-execution',type=Path,required=True)
    ap.add_argument('--precision',choices=('float32','float64'),default='float32');a=ap.parse_args()
    sys.path[:0]=[str(a.runtime.resolve()/'src'),str(a.runtime.resolve()/'scripts/acsph_reference')]
    for key in ('WARPSPHCORE_BACKEND','WARPSPHCORE_OPERATORS','WARPSPH_FRONTEND_OPERATORS'):os.environ[key]='warp'
    from warpSPHBootstrap import bootstrap
    bootstrap(precision=a.precision)
    import torch
    torch.set_num_threads(4);left=torch.load(a.left,map_location='cpu',weights_only=False);right=torch.load(a.right,map_location='cpu',weights_only=False)
    fa=tensor_fingerprints(left);fb=tensor_fingerprints(right)
    x={r['step']:r for r in [json.loads(l) for l in a.left_execution.read_text().splitlines() if l] if r['step']<=left['step']}
    y=[r for r in [json.loads(l) for l in a.right_execution.read_text().splitlines() if l] if r['step']<=right['step']]
    strip=lambda row:{k:v for k,v in row.items() if k!='wallSeconds'}
    report=dict(left=str(a.left.resolve()),right=str(a.right.resolve()),tensorCount=len(fa),checks=dict(allTensorBits=fa==fb,allSavedMetadata=checkpoint_metadata(left)==checkpoint_metadata(right),clock=left['clock']==right['clock'],allControllerHistories=all(r['step'] in x and strip(x[r['step']])==strip(r) for r in y),continuousRestartSteps=[r['step'] for r in y]==list(range(y[0]['step'],right['step']+1))))
    report['passed']=all(report['checks'].values());a.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));assert report['passed'],report

if __name__=='__main__':main()
