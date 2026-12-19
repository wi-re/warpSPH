"""Probe (`ACSPH_PLAN.md` Part 8 step 8, De Courcy et al.'s Figs. 2/16): a
head-to-head of all four pressure-smoothing operators (AC-2, AC-2L, AC-4,
AC-JST) on `hydrostaticColumn` -- the paper's own operator discriminator
(§4.1.1): AC-2 cannot hold a hydrostatic gradient and diffuses the free
surface, AC-2L/AC-4/AC-JST all should.

Reuses `hydrostaticDiagnostics`'s own figures of merit, already built for
exactly this (`ACSPH_PLAN.md` step 5b): `pressureSlopeRatio` (1.0 = exact
hydrostatic `dp/dy = -rho0 g`) and `pressureResidual` (rms departure from
the fitted line, normalised by the column's own pressure drop -- the
free-surface/noise axis, independent of the slope).

Not a literal reproduction of Fig. 2's `t=50s` -- that horizon is far beyond
what this CPU-bound prototype can run in one sitting at any reasonable
resolution (see `probe_acsphOscillatingDropletTable1.py`'s own note on per-
step cost). Runs a fixed, moderate step count instead and reports whatever
happens, divergence included -- AC-4 is already known
(`modules/artificialCompressible/pressureSmoothing.py`) to diverge run
standalone at this resolution, and this script is partly what surfaced
that, not something to hide by cutting the run short.

Usage:
  python scripts/probe_acsphPressureSmoothingComparison.py [--nx 32]
      [--nSteps 100]
      [--schemes laplacian renormalizedBiLaplacian biharmonic jst]
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from shutil import copy2
from tempfile import mkdtemp

from _runWatch import runObserved, withPseudoIterationDiagnostics

parser = argparse.ArgumentParser()
parser.add_argument('--nx', type=int, default=32)
parser.add_argument('--nSteps', type=int, default=100)
parser.add_argument('--no-cudaGraph', dest='cudaGraph', action='store_false')
parser.add_argument('--no-video', dest='video', action='store_false',
                    help='omit VisPy video for a bounded set of short comparisons')
parser.add_argument('--no-daemon', dest='daemon', action='store_false',
                    help='explicitly opt out of viewer registration')
parser.add_argument('--device', help='simulation device (case default otherwise)')
parser.add_argument('--out', type=Path, default=Path('reports/acsph-pressure-smoothing'))
parser.add_argument('--noBounce', action='store_true', help='D5 wall bounce-back off (config default is on)')
parser.add_argument('--schemes', nargs='+',
                     default=['laplacian', 'renormalizedBiLaplacian', 'biharmonic', 'jst'],
                     choices=['laplacian', 'renormalizedBiLaplacian', 'biharmonic', 'jst'])
args = parser.parse_args()

from warpSPHBootstrap import bootstrap
bootstrap(precision='float32')

import numpy as np

from warpSPH.cases.boundaries.hydrostaticColumn import hydrostaticColumnCase as case
from warpSPH.runner import run
from warpSPH.enumTypes import PressureSmoothingScheme

_NAMES = {
    'laplacian': 'AC-2', 'renormalizedBiLaplacian': 'AC-2L',
    'biharmonic': 'AC-4', 'jst': 'AC-JST',
}


def _configure(mode):
    base = case.configureScheme

    def wrapped(ctx):
        base(ctx)
        ctx.schemeConfig.acParams.pressureSmoothing = mode
        if args.noBounce:
            ctx.schemeConfig.acParams.wallBounceBack = False

    return wrapped


def main():
    args.out.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix='comparison-', dir=args.out))
    copy2(__file__, output)
    print(f'Video={args.video}. Comparison output in {output}', flush=True)

    hdr = (f"{'scheme':>8} {'steps':>6} {'div':>4} {'final t':>8} "
           f"{'‖v‖ max':>9} {'pSlopeRatio':>11} {'pResidual':>10}")
    print(hdr, '-' * len(hdr), sep='\n', flush=True)
    settings = dict(scheme='artificialCompressible', nx=args.nx, nSteps=args.nSteps,
                    store=False, quiet=True, cudaGraph=args.cudaGraph)
    if args.device is not None:
        settings['device'] = args.device

    failed = False
    for index, name in enumerate(args.schemes):
        row = output / f'{index}-{name}'
        row.mkdir()
        mode = getattr(PressureSmoothingScheme, name)
        control = withPseudoIterationDiagnostics(replace(case, configureScheme=_configure(mode)))
        r = runObserved(run, control, row, name=f'ACSPH pressure smoothing | {_NAMES[name]}',
                        video=args.video, daemon=args.daemon, **settings)

        tr = [sample for sample in r.trajectory if 'maxVelocity' in sample]
        valid_fit = False
        if tr:
            vmax = np.array([sample['maxVelocity'] for sample in tr])
            slopeRatio = tr[-1].get('pressureSlopeRatio', float('nan'))
            residual = tr[-1].get('pressureResidual', float('nan'))
            valid_fit = np.isfinite(slopeRatio) and np.isfinite(residual)
            print(f"{_NAMES[name]:>8} {r.nSteps:6d} {('yes' if r.diverged else 'no'):>4} "
                  f"{tr[-1]['t']:8.3f} {np.nanmax(vmax):9.3g} {slopeRatio:11.4f} {residual:10.4f}",
                  flush=True)
        ms = r.wallTime * 1000 / r.nSteps if r.nSteps else float('nan')
        print(f'{_NAMES[name]}: {r.wallTime:.3f} s wall, {ms:.3f} ms/step', flush=True)
        if r.diverged or r.stopReason or r.nSteps != args.nSteps:
            failed = True
            print(f"{_NAMES[name]} stopped: {r.stopReason or 'divergence or incomplete comparison'}",
                  flush=True)
        elif not valid_fit:
            failed = True
            print(f"{_NAMES[name]} has no finite bulk pressure fit at nx={args.nx}", flush=True)
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
