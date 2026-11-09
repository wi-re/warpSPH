"""A Torch-only map must capture before the Warp host runtime has a CUDA context."""
import os
from pathlib import Path
import subprocess
import sys
import pytest
import torch

COLD_INTEROP_PROGRAM = r'''
from warpSPHBootstrap import bootstrap
bootstrap(precision='float32')
import torch
from warpSPH.utils.cudaGraph import GraphedTensorFunction
before=torch.cuda.current_stream()
f=GraphedTensorFunction(lambda x:(x.square()+.13*x,), 'cold native tensor map')
for value in (0.,.25,-.5):
    x=torch.arange(37,device='cuda',dtype=torch.float32)+value
    (actual,)=f(x)
    assert f.graph is not None and f.disabled is None, f.disabled
    assert torch.equal(actual,x.square()+.13*x)
    assert torch.cuda.current_stream()==before
assert f.replays==3
print('COLD_INTEROP_CAPTURE_PASSED',flush=True)
'''


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_cold_torch_map_captures_in_warp_host_runtime():
    repo=Path(__file__).resolve().parents[1]
    env=dict(os.environ,WARPSPHCORE_BACKEND='warp',WARPSPHCORE_OPERATORS='warp',
        WARPSPH_FRONTEND_OPERATORS='native',warpSPHCore_PRECISION='float32')
    env['PYTHONPATH']=str(repo/'src')+os.pathsep+env.get('PYTHONPATH','')
    result=subprocess.run([sys.executable,'-u','-c',COLD_INTEROP_PROGRAM],env=env,
        cwd=repo,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=90)
    assert result.returncode==0,result.stdout
    assert 'COLD_INTEROP_CAPTURE_PASSED' in result.stdout
