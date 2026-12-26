"""Independent NDSPMHD runs, validation and optional restored-step diagnosis."""
import argparse
import json
from pathlib import Path


def matrixParser(description, cases):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--references', type=Path, required=True)
    parser.add_argument('--exportRoot', type=Path, required=True)
    parser.add_argument('--cases', nargs='+', choices=cases, default=cases)
    parser.add_argument('--scoreOnly', action='store_true')
    parser.add_argument('--replayFailures', action='store_true')
    return parser


def runMatrix(args, score):
    failed = []
    for case in args.cases:
        reference = args.references/case
        candidate = args.exportRoot/case
        if not args.scoreOnly:
            from run_cuda import run
            run(candidate, case, plot=True, video=True, progress=True,
                velocityAlarmPlotInterval=1, stallProgress=1.e-3)
        result = score(case, reference, candidate, args)
        if result['case'] != case or result.get('cleanSigma') is not None:
            raise ValueError(f'Expected original numerical switches for {case}')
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
