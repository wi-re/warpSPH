"""Run the NDSPMHD tensile cases serially and retain every failed comparison."""
import argparse
import json
from pathlib import Path

from nd21_2d_reference import CASES, UNSTABLE, WAVE
from validate_nd21_2d import compare


CASES_TO_RUN = tuple(name for name, deck in CASES.items()
                     if deck in (WAVE, UNSTABLE) or deck.equilibrium is not None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--references', type=Path, required=True)
    parser.add_argument('--exportRoot', type=Path, required=True)
    parser.add_argument('--cases', nargs='+', choices=CASES_TO_RUN, default=CASES_TO_RUN)
    parser.add_argument('--scoreOnly', action='store_true')
    parser.add_argument('--replayFailures', action='store_true')
    parser.add_argument('--velocityControl', type=Path, help='Optional one-ULP munstable capture')
    args = parser.parse_args()
    if args.velocityControl and 'munstable' not in args.cases:
        parser.error('--velocityControl requires munstable')
    failed = []
    for case in args.cases:
        reference = args.references/case
        candidate = args.exportRoot/case
        if not args.scoreOnly:
            from run_cuda import run
            run(candidate, case, plot=True, video=True, progress=True,
                velocityAlarmPlotInterval=1, stallProgress=1.e-3)
        result = compare(reference, candidate)
        if result['case'] != case or result['cleanSigma'] is not None:
            raise ValueError(f'Expected original numerical switches for {case}')
        if case == 'munstable' and args.velocityControl:
            from nd21_2d_reference import deckMetadata
            from tensile_metrics import waveSensitivity
            from validate_nd21 import load

            metadata = json.loads((args.velocityControl/'case.json').read_text())
            if metadata != dict(deckMetadata(UNSTABLE), perturbVelocity=True):
                raise ValueError('Expected the one-ULP munstable control')
            result['sensitivity'] = waveSensitivity(load(reference/'release/dumps.npz'),
                                                    load(candidate/'dumps.npz'),
                                                    load(args.velocityControl/'dumps.npz'), UNSTABLE)
        (candidate/'comparison.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        print(case, result['gates'], flush=True)
        if all(result['gates'].values()):
            continue
        failed.append(case)
        if args.replayFailures:
            from replay_cuda import replay
            report = replay(reference, candidate/'replay.json', case=case, exportRoot=candidate/'replay')
            print(f"{case} | {report['steps']} isolated replays | {report['wallSeconds']:.3f} s | "
                  f"{report['msPerReplay']:.3f} ms/replay | CUDA {report['graphMsPerReplay']:.4f} ms", flush=True)
    if failed:
        raise SystemExit('Strict comparison failed for ' + ', '.join(failed))


if __name__ == '__main__':
    main()
