#!/usr/bin/env python3
"""Run every registered case and report which ones survive.

Each case runs in its **own process**, sequentially -- a case must be able to
tear down and be analysed before the next one starts, and one crashing case
must not take the sweep with it.

By default this is a *smoke* sweep: every case runs for a handful of steps just
to prove it builds, samples, and steps without blowing up. That is the mode you
want after refactoring. ``--full`` runs to each case's configured endpoint,
requires VisPy video, and registers runs with warpSPHRemote by default.

Usage::

    scripts/run_sweep.py                     # smoke sweep, 5 steps per case
    scripts/run_sweep.py --nSteps 25         # a bit deeper
    scripts/run_sweep.py --full              # run every case to completion
    scripts/run_sweep.py --cases sod noh     # only these
    scripts/run_sweep.py --skip dambreak     # everything but these
    scripts/run_sweep.py --list              # show the registry and exit
    scripts/run_sweep.py -- --scheme CRKSPH  # pass extra flags to every case

Everything after ``--`` is forwarded verbatim to every case, so the per-case
sweep configs in ``examples/sweeps/`` compose with this::

    scripts/run_sweep.py --cases sod -- --config examples/sweeps/sod_highres.yaml

Output (logs + per-case export trees + ``summary.json``) lands in a timestamped
directory under ``sweeps/`` so repeat sweeps never overwrite each other.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from shlex import join as shell_join
from shutil import copy2
from threading import Thread

REPO = Path(__file__).resolve().parent.parent

# Cases that are expected to be slow even in smoke mode, purely informational.
SLOW_HINT = {"dambreak", "openFlow", "movingObstacle", "triplePoint"}


@dataclass
class Result:
    case: str
    status: str          # ok | fail | timeout
    seconds: float
    returncode: int | None
    logPath: str


def discoverCases() -> list[dict]:
    """Ask a child process for the case registry.

    Done out-of-process so the sweep driver never imports warpSPH itself --
    importing it would lock the precision for the whole run.
    """
    code = (
        "from warpSPH.cases import importAll; importAll()\n"
        "from warpSPH.runner import listCases, getCase\n"
        "import json\n"
        "print('__CASES__' + json.dumps("
        "[{'name': n, 'description': getCase(n).description} for n in listCases()]))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO,
                          capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        if line.startswith("__CASES__"):
            return json.loads(line[len("__CASES__"):])
    sys.stderr.write(proc.stdout + proc.stderr)
    raise SystemExit("could not enumerate cases -- see output above")


def displayPath(path: Path) -> str:
    """Repo-relative when it lives under the repo, absolute otherwise."""
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def runCase(case: str, sweepDir: Path, args, passthrough: list[str]) -> Result:
    from _runBudget import terminate_worker, wait_active

    logPath = sweepDir / "logs" / f"{case}.log"
    logPath.parent.mkdir(parents=True, exist_ok=True)

    if args.full:
        runDir = sweepDir / "observation" / case
        runDir.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--_worker", str(runDir),
               "daemon" if args.daemon else "local"]
    else:
        cmd = [sys.executable, "-u", "-m", "warpSPHRun"]
    cmd += [case, "--precision", args.precision, "--exportRoot", str(sweepDir / "export")]
    if not args.full:
        cmd += ["--nSteps", str(args.nSteps), "--progress"]
    if args.store:
        cmd += ["--store"]
    if not args.verbose:
        cmd += ["--quiet"]
    cmd += passthrough
    if args.full:
        from _runWatch import PROBE_WATCH_DEFAULTS

        cmd += ["--plot", "--video", "--plotBackend", "vispy", "--no-show", "--no-holdPlot",
                "--progress", "--velocityAlarmPlotInterval",
                str(PROBE_WATCH_DEFAULTS["velocityAlarmPlotInterval"]),
                "--stallProgress", str(PROBE_WATCH_DEFAULTS["stallProgress"])]

    start = time.monotonic()
    with logPath.open("w") as log:
        log.write(f"$ {shell_join(cmd)}\n\n")
        log.flush()
        with subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              encoding="utf-8", errors="replace", start_new_session=True) as child:
            stream = Thread(target=streamLog, args=(child.stdout, log))
            stream.start()
            try:
                if args.full and args.daemon:
                    returncode = wait_active(child, runDir, timeout=args.timeout)
                else:
                    returncode = child.wait(timeout=args.timeout)
                status = "ok" if returncode == 0 else "fail"
            except subprocess.TimeoutExpired:
                returncode = None
                status = "timeout"
            finally:
                terminate_worker(child)
                stream.join()
        if status == "timeout":
            log.write(f"\n== killed after {args.timeout:g}s of active time ==\n")
    seconds = time.monotonic() - start
    return Result(case, status, seconds, returncode, displayPath(logPath))


def streamLog(source, log):
    """Normalize the progress carriage returns and show run events live."""
    last_progress = None
    for line in source:
        log.write(line)
        log.flush()
        if " | t=" in line:
            progress = " | ".join(line.split(" | ", 2)[:2]).strip()
            if progress != last_progress:
                print(f"      | {progress}", file=sys.stderr, flush=True)
                last_progress = progress
        elif any(piece in line for piece in ("VELOCITY ALARM", "non-finite", "stopping",
                                            "Traceback", "Remote run registered:", "[sweep]")):
            print(f"      | {line.rstrip()}", file=sys.stderr, flush=True)


def monitoredCase(case, argv, runDir, daemon):
    from _runWatch import requireVispy, runWithViewer
    from warpSPH.runner import caseMain

    def launch(watched):
        result = caseMain(watched, argv)
        if result is not None:
            ms_per_step = result.wallTime * 1000 / result.nSteps if result.nSteps else float("nan")
            print(f"[sweep] {case.name}: {result.nSteps} steps, {result.wallTime:.3f} s wall, "
                  f"{ms_per_step:.3f} ms/step", flush=True)
            if not result.videoPath and not (result.diverged or result.stopReason):
                raise RuntimeError(f"{case.name} produced no video")
        return result

    case = requireVispy(case)
    if daemon:
        result = runWithViewer(case, launch, runDir, name=f"Sweep | {case.name}")
    else:
        result = launch(case)
    if result is not None and result.stopReason:
        raise RuntimeError(result.stopReason)
    return result


def worker(runDir, daemon, argv):
    from warpSPHRun import _main

    if daemon:
        from _runBudget import __file__ as budget_source
        from _runWatch import __file__ as watch_source
        from warpSPHRun import __file__ as cli_source

        for source in (__file__, budget_source, watch_source, cli_source):
            copy2(source, runDir / Path(source).name)
    return _main(argv, run_case=lambda case, args: monitoredCase(case, args, runDir, daemon))


def tail(path: Path, n: int = 12) -> str:
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return "<no log>"
    return "\n".join(f"      | {line}" for line in lines[-n:])


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", nargs="+", metavar="CASE", help="only run these cases")
    parser.add_argument("--skip", nargs="+", metavar="CASE", default=[], help="skip these cases")
    parser.add_argument("--nSteps", type=int, default=5, help="steps per case in smoke mode (default: 5)")
    parser.add_argument("--full", action="store_true", help="run each case to its own tLimit instead")
    parser.add_argument("--precision", default="float32", help="scalar precision (default: float32)")
    parser.add_argument("--timeout", type=float, default=900, help="active seconds per case (default: 900)")
    parser.add_argument("--no-daemon", dest="daemon", action="store_false",
                        help="explicitly opt out of viewer registration in a full sweep")
    parser.add_argument("--store", action="store_true", help="also write trajectories, not just run")
    parser.add_argument("--outRoot", default=None, help="parent for sweep dirs (default: <repo>/sweeps)")
    parser.add_argument("--list", action="store_true", help="list the registered cases and exit")
    parser.add_argument("--verbose", action="store_true", help="do not pass --quiet to the cases")
    parser.add_argument("rest", nargs="*", help="extra flags forwarded to every case (after --)")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")

    registry = discoverCases()
    names = [c["name"] for c in registry]

    if args.list:
        for entry in registry:
            print(f"  {entry['name']:<18} {entry['description']}")
        return 0

    selected = names if not args.cases else list(args.cases)
    unknown = [c for c in selected if c not in names]
    if unknown:
        print(f"unknown case(s): {', '.join(unknown)}", file=sys.stderr)
        print(f"known: {', '.join(names)}", file=sys.stderr)
        return 2
    selected = [c for c in selected if c not in args.skip]

    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    outRoot = Path(args.outRoot).resolve() if args.outRoot else REPO / "sweeps"
    sweepDir = outRoot / f"sweep_{stamp}"
    sweepDir.mkdir(parents=True, exist_ok=True)

    mode = "full" if args.full else f"smoke ({args.nSteps} steps)"
    print(f"== warpSPH sweep -- {mode}, {len(selected)} cases, {args.precision} ==")
    print(f"   output: {sweepDir}")
    print()

    results: list[Result] = []
    for i, case in enumerate(selected, 1):
        hint = "  (slow)" if case in SLOW_HINT and args.full else ""
        print(f"[{i:>2}/{len(selected)}] {case:<18}{hint}", flush=True)
        result = runCase(case, sweepDir, args, args.rest)
        results.append(result)
        mark = {"ok": "ok", "fail": "FAIL", "timeout": "TIMEOUT"}[result.status]
        print(f" {mark:>8}  {result.seconds:6.1f}s")

    summary = {
        "timestamp": stamp,
        "mode": mode,
        "precision": args.precision,
        "extraArgs": args.rest,
        "results": [asdict(r) for r in results],
    }
    (sweepDir / "summary.json").write_text(json.dumps(summary, indent=2))

    failed = [r for r in results if r.status != "ok"]
    print()
    print(f"== {len(results) - len(failed)}/{len(results)} passed ==")
    if failed:
        print()
        for result in failed:
            print(f"  {result.case} [{result.status}] -> {result.logPath}")
            print(tail(REPO / result.logPath))
            print()
    print(f"summary: {sweepDir / 'summary.json'}")
    return 1 if failed else 0


if __name__ == "__main__":
    if len(sys.argv) > 3 and sys.argv[1] == "--_worker":
        raise SystemExit(worker(Path(sys.argv[2]), sys.argv[3] == "daemon", sys.argv[4:]))
    raise SystemExit(main())
