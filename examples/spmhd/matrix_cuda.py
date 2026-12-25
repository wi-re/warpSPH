"""Run and score CUDA cases serially against separately captured original releases."""
import argparse
import json
from pathlib import Path

import validate_nd21
import validate_nd21_2d
from decks import LINE, PLANE
from run_cuda import run


def referencePath(folder, case):
    # The original captures predate the native solver. Only use ref/release
    # and ref/diagnostic. No previous warpSPH states are read.
    if case in PLANE:
        return folder/'nd21-2d'/case/'ref'
    if case == 'mshk1':
        return folder/'nd21/ref'
    if case.startswith('mshk'):
        return folder/'nd21-inflow'/case/'ref'
    return folder/'nd21/paired'/case/'ref'


def benchmark(case, root, references):
    name = case.removesuffix('-clean')
    constrained = case != name
    target = root/name/('constrained' if constrained else 'warp')
    reference = referencePath(references, name)
    if not (reference/'diagnostic/trace.npz').is_file():
        raise FileNotFoundError(f'Missing reference for {name} at {reference}')
    run(target, name, cleanSigma=.3 if constrained else None, video=True, plot=True,
        progress=True, velocityAlarmPlotInterval=1, stallProgress=1.e-3)
    if name in PLANE:
        result = validate_nd21_2d.compare(reference, target)
    else:
        result = validate_nd21.compare(reference, target)
    (target/'comparison.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    failed = [k for k,v in result['gates'].items() if not v]
    print('CHECK', case, 'FAIL' if failed else ('COMMON STARTUP' if constrained else 'PASS'), *failed, flush=True)
    return failed


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--exportRoot', required=True, type=Path)
    cli.add_argument('--references', required=True, type=Path)
    cli.add_argument('--cases', required=True, nargs='+',
                     choices=[*LINE, *PLANE, 'ot16-clean', 'ot32-clean', 'ot32-half-clean', 'ot64-clean'])
    args = cli.parse_args()
    failures = {case: failed for case in args.cases if (failed := benchmark(case, args.exportRoot, args.references))}
    print('RESULT', len(args.cases), 'cases, failed comparisons', failures)
    raise SystemExit(int(bool(failures)))
