"""The qualified native primal interface must import without Warp installed."""
import os
from pathlib import Path
import subprocess
import sys


def test_qualified_native_host_does_not_import_warp():
    repo=Path(__file__).resolve().parents[1]
    program='''
import importlib.abc,sys
class RejectWarp(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname=='warp' or fullname.startswith('warp.'):
            raise AssertionError('Native ACSPH imported Warp: '+fullname)
sys.meta_path.insert(0,RejectWarp())
from warpSPHBootstrap import bootstrap
bootstrap(precision='float32')
from warpSPH.modules.artificialCompressible.referenceExecution import ExecutionOptions
from warpSPH.modules.artificialCompressible.native import reference,nt_runtime
from warpSPH.modules.artificialCompressible.dyngpusphReference import external_shift
from warpSPH.cases import importCase
for name in ('hydrostaticColumn','tgv-wc','dambreak'):
    importCase(name)
assert 'warp' not in sys.modules
print('NATIVE_ACSPH_HOST_IMPORT_PASSED')
'''
    env=dict(os.environ,WARPSPHCORE_BACKEND='native',WARPSPHCORE_OPERATORS='native',
        WARPSPH_FRONTEND_OPERATORS='native',CUDA_VISIBLE_DEVICES='')
    env['PYTHONPATH']=str(repo/'src')+os.pathsep+env.get('PYTHONPATH','')
    result=subprocess.run([sys.executable,'-c',program],cwd=repo,env=env,text=True,
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=60)
    assert result.returncode==0,result.stdout
    assert 'NATIVE_ACSPH_HOST_IMPORT_PASSED' in result.stdout
