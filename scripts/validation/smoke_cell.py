"""Run one registered warpSPH case and check its physical state and named diagnostics."""
import argparse
import json
import math
import sys


def check_result(result, precision, steps, outputs):
    import torch

    if result is None:
        return ["case returned no RunResult"]
    reasons = []
    if result.diverged:
        reasons.append(f"diverged: {result.stopReason}")
    if result.nSteps != steps:
        reasons.append(f"reached {result.nSteps} of {steps} steps")

    particles = getattr(result.state, "state", None)
    for name in ("positions", "velocities", "densities", "pressures"):
        value = getattr(particles, name, None)
        if not isinstance(value, torch.Tensor) or value.numel() == 0:
            reasons.append(f"missing or empty particle tensor: {name}")
            continue
        if value.dtype != getattr(torch, precision):
            reasons.append(f"{name} dtype {value.dtype}, requested {precision}")
        if not torch.isfinite(value).all().item():
            reasons.append(f"non-finite {name}")

    if outputs:
        offset = result.ctx.spec.resumeStepOffset
        rows = [row for row in result.trajectory if row["step"] >= offset]
        if [row["step"] for row in rows] != list(range(offset, offset + steps)):
            reasons.append("missing or unexpected accepted-step diagnostics")
        for row in rows:
            for name in outputs:
                if name not in row:
                    reasons.append(f"step {row['step']} missing output {name}")
                elif not math.isfinite(row[name]):
                    reasons.append(f"step {row['step']} non-finite {name}")
    return reasons


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("case")
    parser.add_argument("precision", choices=("float32", "float64"))
    parser.add_argument("steps", type=int)
    parser.add_argument("--require-output", action="append", default=[], metavar="NAME")
    args, options = parser.parse_known_args(argv)
    for option in options:
        if option.partition("=")[0] in {"--precision", "--nSteps"}:
            parser.error("set the precision and step count using the positional arguments")
    if args.steps < 1:
        parser.error("steps must be positive")
    verdict = dict(case=args.case, precision=args.precision, steps=args.steps,
                   requiredOutputs=args.require_output, options=options)
    try:
        from warpSPHBootstrap import bootstrap

        bootstrap(precision=args.precision, verbose=False)
        from warpSPH.cases import importAll
        from warpSPH.runner import getCase
        from warpSPH.runner.cli import caseMain

        importAll()
        result = caseMain(getCase(args.case), [*options, "--precision", args.precision,
                                               "--nSteps", str(args.steps)])
        if result is not None:
            verdict["nSteps"] = result.nSteps
        reasons = check_result(result, args.precision, args.steps, args.require_output)
    except (Exception, SystemExit) as error:
        reasons = [f"{type(error).__name__}: {error}"]

    verdict.update(passed=not reasons, reasons=reasons)
    print(json.dumps(verdict))
    return int(bool(reasons))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
