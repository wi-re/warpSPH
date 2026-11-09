"""Native import gates are separate from native kernel-dispatch tests."""
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest


@pytest.mark.parametrize('precision', ['float32', 'float64'])
def test_native_scalar_configs_and_public_namespace(tmp_path, precision):
    probe = Path(__file__).with_name('native_import_probe.py')
    values = {}
    for runtime in ('warp', 'native'):
        env = os.environ.copy()
        env.update(WARPSPHCORE_BACKEND=runtime, WARPSPHCORE_OPERATORS='native',
                   WARPSPH_FRONTEND_OPERATORS='native',
                   warpSPHCore_PRECISION=precision, CUDA_VISIBLE_DEVICES='',
                   NUMBA_CACHE_DIR=str(tmp_path / 'numba'),
                   MPLCONFIGDIR=str(tmp_path / 'matplotlib'), OMP_NUM_THREADS='1')
        result = subprocess.run([sys.executable, str(probe)], env=env,
                                text=True, capture_output=True)
        assert result.returncode == 0, result.stdout + result.stderr
        payload = [line for line in result.stdout.splitlines()
                   if line.startswith('SNAPSHOT ')]
        assert len(payload) == 1
        values[runtime] = json.loads(payload[0][9:])
    assert values['native'] == values['warp']
