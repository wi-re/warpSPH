"""Bootstrap reports the native dtype and protects its first-import lock."""
import os
import subprocess
import sys
import pytest


@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('backend',['warp','native'])
def test_native_bootstrap_dynamic_dimension_and_precision_lock(precision,backend):
    script='''
from typing import Any
from warpSPHBootstrap import bootstrap,activePrecision
import warpSPHCore_config as config
requested=__import__('sys').argv[1]
first=bootstrap(requested,initWarp=False,setArchList=False)
assert first.dim is Any
assert str(first.dtype)=='torch.'+requested
assert activePrecision()==requested
assert bootstrap(requested,initWarp=False,setArchList=False).dtype==first.dtype
try:
    bootstrap('float64' if requested=='float32' else 'float32',initWarp=False,setArchList=False)
except RuntimeError:
    pass
else:
    raise AssertionError('native precision lock was bypassed')
assert activePrecision()==requested and config.precision==requested
'''
    result=subprocess.run([sys.executable,'-c',script,precision],
        env=os.environ|dict(WARPSPHCORE_BACKEND=backend,CUDA_VISIBLE_DEVICES=''),
        capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr
