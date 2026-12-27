"""Run the Mach 0.1 Gresho vortex with the Spheral parameter control."""

import argparse
from dataclasses import replace
import json
from math import pi
from pathlib import Path
from shutil import copy2
import sys


def build_low_mach_gresho(ctx):
    from warpSPH.cases.compressible.greshoVortex import greshoVortexCase
    from warpSPH.modules.eos import idealGasEOS
    from warpSPH.modules.timestep import defaultTimestep

    system = greshoVortexCase.buildSystem(ctx)
    state = system.state
    gamma = ctx.schemeConfig.gamma
    pressure_offset = 1.0 / (gamma * 0.1**2) - 5.5
    state.entropies, state.internalEnergies, state.pressures, state.soundspeeds = idealGasEOS(
        A=None, u=None, P=state.pressures + pressure_offset, rho=state.densities, gamma=gamma)
    state.totalEnergies = state.masses * (
        state.internalEnergies + 0.5 * state.velocities.square().sum(dim=1))
    # Recompute the sampler's initial proposal using the new sound speed.
    ctx.config.dt = None
    ctx.config.dt = defaultTimestep(ctx, system)
    return system


def configuration(nx, output, device):
    from warpSPH.cases.compressible.greshoVortex import greshoVortexCase
    from warpSPH.modules.timestep import defaultTimestep
    from warpSPH.runner import RunConfiguration

    case = replace(greshoVortexCase, buildSystem=build_low_mach_gresho, timestep=defaultTimestep)
    settings = RunConfiguration(
        case.name, variant="default",
        simulation=dict(
            nx=nx, device=device, precision="float64", tLimit=0.4*pi,
            kernel="QuinticSpline", n_h=4.53, adaptiveDt=True, dt=None, cflFactor=0.25,
            calibrateNormalization=False, densityCorrection=False,
            plot=True, video=True, show=False, asyncPlot=False, plotBackend="vispy",
            plotBackendOptions={"app_backend": "egl", "jupyter_backend": "image"},
            plotInterval=40, progress=True, quiet=True, exportRoot=str(output/"exports"),
            velocityAlarmPlotInterval=1, velocityAlarmStopRatio=20.0, stallProgress=1e-3,
            store=True, storeInterval=3000, storeMode="states"),
        solver=dict(scheme="CRKSPH", crkViscosityParams=dict(
            viscosityKernelScale=3.0, monotonePairVelocity=False, oneSidedWork=True)),
    )
    return case, settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=64)
    parser.add_argument("--output", type=Path, default=Path("reports/gresho-crksph"))
    parser.add_argument("--check-only", action="store_true", help="Sample on CPU without stepping")
    args = parser.parse_args()

    # Keep PYTHONPATH authoritative if an editable install points at another checkout.
    sys.meta_path[:] = [finder for finder in sys.meta_path
                        if type(finder).__module__ != "_warpSPH_editable"]
    from warpSPHBootstrap import bootstrap
    bootstrap(precision="float64")

    output = args.output.resolve()
    case, settings = configuration(args.nx, output, "cpu" if args.check_only else "cuda:0")
    if args.check_only:
        ctx = settings.prepare(case)
        system = case.buildSystem(ctx)
        state = system.state
        print(json.dumps(dict(particles=len(state.masses), integrator=ctx.integrator.name,
                              initialDt=float(ctx.config.dt),
                              maxMach=float((state.velocities.norm(dim=1)/state.soundspeeds).max()))))
        return 0

    from _runWatch import runWithViewer

    output.mkdir(parents=True)
    copy2(__file__, output/"greshoCRKSPH.py")
    result = runWithViewer(case, settings.run, output, name=f"Mach 0.1 Gresho | CRKSPH {args.nx}²")
    print(f"{result.nSteps} steps to t={float(result.state.t):.9g} in {result.wallTime:.3f} s")
    if result.nSteps:
        print(f"Wall time per step {1000*result.wallTime/result.nSteps:.3f} ms")
    print(f"Video {result.videoPath}")
    return 2 if result.diverged or result.stopReason else 0


if __name__ == "__main__":
    raise SystemExit(main())
