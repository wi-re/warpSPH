"""Run or rescore the controlled cleaning matrix against frozen Phantom trajectories."""
import argparse
import itertools
import json
from pathlib import Path

from seed_controls import MODES, seedSigma
from validate_phantom import compare


def rowName(nx, mode, courant):
    """Directory shared by a reference pair and a separate CUDA trajectory."""
    suffix = {.3: "3", .15: "15"}[courant]
    return f'{nx}_{mode}_{suffix}'


def benchmark(root, references, nx, mode, courant, *, scoreOnly=False):
    name = rowName(nx, mode, courant)
    case = f'seed{nx}'
    reference = references/name/case
    target = root/name
    if not (reference/'instrumented/accepted.bin').is_file() or not (reference/'stock/timing.json').is_file():
        raise FileNotFoundError(f'Missing Phantom pair at {reference}')
    sigma = seedSigma(mode)
    print(f'{name}  sigma={sigma}  C_cour={courant}', flush=True)
    if not scoreOnly:
        from run_cuda import run
        run(target, case, cleanSigma=sigma, courant=courant, plot=True, video=True, progress=True,
            velocityAlarmPlotInterval=1, stallProgress=1.e-3)
    result = compare(target, reference/'instrumented', case, reference/'stock',
                     cleanSigma=sigma, courant=courant)
    (target/'comparison.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    failed = [gate for gate, passed in result['gates'].items() if not passed]
    seed = result['seed']['warpSPH']
    summary = dict(case=case, mode=mode, courant=courant, failed=failed, steps=result['warpSPH']['steps'],
                   maxBxError=result['trajectory']['Bx']['peak'], maxPhiError=result['trajectory']['phi']['peak'],
                   acceptedTimeError=result['clocks']['time']['peak'], speed=seed['propagation'].get('phaseSpeed'),
                   damped=seed['energyOverSeed']['damped']['final'],
                   energyResidual=seed['energyOverSeed']['accountedChange']['final'])
    print('FAIL' if failed else 'PASS', name, summary, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exportRoot', type=Path, required=True)
    parser.add_argument('--references', type=Path, required=True)
    parser.add_argument('--nx', type=int, nargs='+', choices=(16, 32), default=(16, 32))
    parser.add_argument('--mode', nargs='+', choices=MODES, default=tuple(MODES))
    parser.add_argument('--courant', type=float, nargs='+', choices=(.3, .15), default=(.3, .15))
    parser.add_argument('--score-only', action='store_true', help='Recheck saved traces without evolution')
    args = parser.parse_args()
    results = {}
    for nx, courant, mode in itertools.product(args.nx, args.courant, args.mode):
        name = rowName(nx, mode, courant)
        results[name] = benchmark(args.exportRoot, args.references, nx, mode, courant, scoreOnly=args.score_only)
    print('Completed', len(results), 'comparisons', flush=True)
    return int(any(row['failed'] for row in results.values()))


if __name__ == '__main__':
    raise SystemExit(main())
