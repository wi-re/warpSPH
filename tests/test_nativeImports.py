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


@pytest.mark.parametrize('precision', ['float32', 'float64'])
def test_native_support_owner_contracts_without_warp(tmp_path, precision):
    probe = Path(__file__).with_name('native_owner_probe.py')
    env = os.environ | dict(WARPSPHCORE_BACKEND='native', WARPSPHCORE_OPERATORS='native',
        WARPSPH_FRONTEND_OPERATORS='native', WARPSPHCORE_NATIVE_BUILD='cpu',
        warpSPHCore_PRECISION=precision, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
        NUMBA_CACHE_DIR=str(tmp_path / 'numba'), MPLCONFIGDIR=str(tmp_path / 'matplotlib'))
    result = subprocess.run([sys.executable, str(probe),
        str(Path(__file__).with_name('test_nativeSupportOperators.py')), '-xq', '-k',
        'gather_omega or native_support_independent_address_widths or native_omega_geometry'],
        env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize('scheme', ['Monaghan', 'CompSPH', 'CRKSPH', 'PESPH',
    'GSPH', 'InutsukaGSPH', 'MFM', 'MFV'])
@pytest.mark.parametrize('precision', ['float32', 'float64'])
def test_native_complete_run_preserves_runtime_independent_state(tmp_path, precision, scheme):
    _complete_run_pair(tmp_path, precision, scheme)


@pytest.mark.parametrize('representation', ['particles', 'analytic'])
@pytest.mark.parametrize('scheme', ['deltaSPH', 'iisph', 'dfsph', 'dfsphPredictor', 'dfsphShift'])
@pytest.mark.parametrize('precision', ['float32', 'float64'])
def test_native_wall_run_preserves_state(tmp_path, precision, scheme, representation):
    _complete_run_pair(tmp_path, precision, scheme, case='dambreak', representation=representation)


def _complete_run_pair(tmp_path, precision, scheme, case='gresho', representation='particles'):
    import torch
    probe = Path(__file__).with_name('native_run_probe.py')
    snapshots = {}
    for runtime in ('warp', 'native'):
        target = tmp_path / (runtime + '.pt')
        env = os.environ | dict(WARPSPHCORE_BACKEND=runtime, WARPSPHCORE_OPERATORS='native',
            WARPSPH_FRONTEND_OPERATORS='native', WARPSPHCORE_NATIVE_BUILD='cpu',
            warpSPHCore_PRECISION=precision, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
            WARPSPHBOUNDARIES_BACKEND='native', WARPSPHBOUNDARIES_NATIVE_BUILD='cpu',
            NUMBA_CACHE_DIR=str(tmp_path / 'numba'), MPLCONFIGDIR=str(tmp_path / 'matplotlib'))
        result = subprocess.run([sys.executable, str(probe), '--output',
            str(tmp_path / runtime), '--result', str(target), '--scheme', scheme, '--case', case, '--representation', representation],
            env=env, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        assert 'QUALIFIED ' in result.stdout
        snapshots[runtime] = torch.load(target, weights_only=True)
    assert snapshots['native'].keys() == snapshots['warp'].keys()
    for name, value in snapshots['native'].items():
        reference = snapshots['warp'][name]
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(value, reference, rtol=0, atol=0)
        else:
            assert value == reference, name
