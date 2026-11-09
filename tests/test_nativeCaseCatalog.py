"""Builtin discovery preserves registry metadata without unrelated runtime imports."""
import os
from pathlib import Path
import subprocess
import sys
import pytest


GUARD = '''
import importlib.abc, sys
class NoWarp(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] == 'warp':
            raise AssertionError('Case lookup attempted Warp import: ' + name)
sys.meta_path.insert(0, NoWarp())
'''


def _run(code, runtime):
    env = os.environ | dict(WARPSPHCORE_BACKEND=runtime, WARPSPHCORE_OPERATORS='native',
        WARPSPH_FRONTEND_OPERATORS='native', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1')
    result = subprocess.run([sys.executable, '-c', (GUARD if runtime == 'native' else '') + code],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_selected_cases_and_cli_help_without_warp():
    _run('''
from warpSPHBootstrap import bootstrap
bootstrap(precision='float32')
from warpSPH.cases import importCase
from warpSPH.cases._catalog import CASE_OWNERS
from warpSPH.runner import Case, registerCase
for name in ('gresho', 'dambreak', 'drivenTurbulence', 'tgv-wc'):
    assert importCase(name).name == name
assert 'warpSPH.cases.compressible.linearWave' not in sys.modules
custom = registerCase(Case(name='custom-native', scheme='Monaghan', buildSystem=lambda ctx: None,
                           description='Injected custom case'))
assert importCase('custom-native') is custom
from warpSPHRun import _listCases
import io, contextlib
out = io.StringIO()
with contextlib.redirect_stdout(out):
    assert _listCases() == 0
text = out.getvalue()
assert all(name in text for name in CASE_OWNERS)
assert 'custom-native' in text and 'Injected custom case' in text
assert 'warpSPH.cases.compressible.linearWave' not in sys.modules
assert 'warp' not in sys.modules
''', 'native')


def test_catalog_matches_reference_registry_names_and_descriptions():
    import importlib.util
    if importlib.util.find_spec('warp') is None:
        pytest.skip('Reference registry requires optional Warp installation')
    _run('''
from warpSPHBootstrap import bootstrap
bootstrap(precision='float32')
from warpSPH.cases import importAll, CASE_MODULES
from warpSPH.cases._catalog import CASE_OWNERS, CASE_DESCRIPTIONS
from warpSPH.runner import getCase, listCases
importAll()
assert set(CASE_OWNERS) == set(listCases())
assert set(CASE_OWNERS.values()) == set(CASE_MODULES)
assert all(CASE_DESCRIPTIONS[name] == getCase(name).description for name in listCases())
''', 'warp')
