"""Verify installed provenance, no Warp, actual native runs and lifecycle output."""
import argparse
import importlib.metadata as metadata
import importlib.util
import json
from pathlib import Path
import sys
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument('--prefix', type=Path, required=True)
parser.add_argument('--precision', required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
assert sys.flags.isolated and sys.prefix == str(args.prefix)
assert importlib.util.find_spec('warp') is None
assert not any(d.metadata['Name'].lower() == 'warp-lang' for d in metadata.distributions())
assert not any('__editable__' in p.name for p in args.prefix.rglob('*.pth'))
origins = {}
for name in ('warpSPH', 'warpSPHCore', 'warpSPHIntegrators', 'warpSPHBoundaries'):
    spec = importlib.util.find_spec(name)
    assert spec is not None and Path(spec.origin).is_relative_to(args.prefix), (name, spec)
    origins[name] = spec.origin
from warpSPHBootstrap import bootstrap, activePrecision
bootstrap(precision=args.precision)
assert activePrecision() == args.precision
from warpSPHRun import _listCases
_listCases()
subprocess.run([str(args.prefix / 'bin/warpsph-run'), '--precision', args.precision, '--help'], check=True)
import pytest
result = pytest.main([str(Path(__file__).with_name('test_nativeWholeRun.py')),
    str(Path(__file__).with_name('test_nativeParticleOrder.py')), '-k',
    'not test_nativeParticleOrder or (analytic_provider_and_body_pose_restart and polygon)',
    '-xq', '-s', '--basetemp=' + str(args.output.with_suffix('')),
    '--junitxml=' + str(args.output.with_suffix('.xml'))])
assert result == 0, result
assert not any(name.split('.')[0] == 'warp' for name in sys.modules)
args.output.write_text(json.dumps(dict(precision=args.precision, origins=origins,
    isolated=True, warp_absent=True, pytest_result=result), indent=2) + '\n')
