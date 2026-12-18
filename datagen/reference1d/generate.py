"""Generate a self-describing reference trajectory with the normal warpSPH runner."""

import argparse
from dataclasses import replace
import hashlib
from pathlib import Path

from trajectory import CASES, MAX_FRAMES, SCHEMA, evaluate, make_reference, write_json

ROOT = Path(__file__).resolve().parents[2]
SCHEMES = ("Monaghan", "CompSPH", "CRKSPH", "GSPH", "InutsukaGSPH", "PESPH", "MFM", "MFV")
DEFAULTS = {
    "acoustics": dict(scheme="CRKSPH", nx=128, duration=1., frames=37),
    "sod": dict(scheme="CompSPH", nx=256, duration=.15, frames=37),
}
FIELDS = dict(x="positions", velocity="velocities", density="densities", pressure="pressures",
              mass="masses", support="supports", internalEnergy="internalEnergies")


def run_options(case, overrides):
    if case not in CASES:
        raise ValueError("Choose acoustics or sod.")
    if not isinstance(overrides, dict) or set(overrides) - {"scheme", "nx", "duration", "frames", "device", "precision"}:
        raise ValueError("Unknown run settings.")
    options = DEFAULTS[case] | dict(device="cpu", precision="float64") | overrides
    if options["scheme"] not in SCHEMES:
        raise ValueError("Choose a supported compressible scheme.")
    if options["device"] not in ("cpu", "cuda:0") or options["precision"] not in ("float32", "float64"):
        raise ValueError("Choose CPU or CUDA and single or double precision.")
    if type(options["nx"]) is not int or not 32 <= options["nx"] <= 2048:
        raise ValueError("Choose nx between 32 and 2048.")
    if type(options["frames"]) is not int or not 2 <= options["frames"] <= MAX_FRAMES - 1:
        raise ValueError(f"Choose 2–{MAX_FRAMES - 1} requested frames.")
    duration = options["duration"]
    if type(duration) not in (int, float) or not (0. < duration <= (2. if case == "acoustics" else .27)):
        raise ValueError("Choose a positive duration within 2 time units for acoustics or 0.27 for Sod.")
    return options


def generate(case, options, output, live_output=None):
    import numpy as np
    import torch
    from warpSPHBootstrap import bootstrap

    if options["device"] == "cuda:0" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but no CUDA device is available.")
    bootstrap(precision=options["precision"], setArchList=False)
    from warpSPH.cases.compressible.linearWave import linearWaveCase
    from warpSPH.cases.compressible.sod import sodCase
    from warpSPH.modules.timestep import defaultTimestep
    from warpSPH.runner import CaseSpec, run, resolvedConfiguration

    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(0)
    np.random.seed(0)
    base = linearWaveCase if case == "acoustics" else sodCase
    params = dict(base.params)
    if case == "acoustics":
        params.update(A=.001, lamda=1., c_s=1., rho0=1., gamma=5/3,
                      stepsPerCrossing=max(512, 4 * options["nx"]))
        initial = dict(pressureAmplitude=params["A"], wavelength=params["lamda"], soundSpeed=params["c_s"],
                       density=params["rho0"], gamma=params["gamma"], propagation="positive-x",
                       phaseOrigin=0., ambientPressure=params["rho0"] * params["c_s"]**2 / params["gamma"],
                       initialization="analytic travelling-wave mass per sample volume")
        args = dict(L=1., tLimit=options["duration"])
    else:
        params.update(gamma=1.4, samplingRatio=8, smoothIC=False, jitter=0., right_rho=.125, right_pressure=.1)
        initial = dict(gamma=params["gamma"], layout="mirrored-periodic", diaphragm=.5, mirroredDiaphragm=-.5,
                       left=dict(pressure=params["left_pressure"], density=params["left_rho"], velocity=params["left_velocity"]),
                       right=dict(pressure=params["right_pressure"], density=params["right_rho"], velocity=params["right_velocity"]))
        args = dict(tLimit=options["duration"])

    spec = CaseSpec(**base.defaults).merged(
        **args, scheme=options["scheme"], nx=options["nx"], params=params,
        supportMode="KernelMeanSymmetric",
        precision=options["precision"], device=options["device"], execution="eager",
        progress=False, quiet=True, plot=False, store=False, video=False)

    data = dict(schema=SCHEMA, metadata=dict(case=case, scheme=spec.scheme, units="nondimensional",
                dimension=1, initialCondition=initial, requested=options, seed=0,
                generatorSHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
                particleIds=[], frames=[])
    cadence = spec.tLimit / (options["frames"] - 1)
    target_index = 0
    accepted = -1

    def build(ctx):
        if case == "acoustics":
            from warpSPH.caseUtils import sampleLinearWave
            from warpSPH.configurations import CompressibleSPHConfig
            from warpSPH.configurations.meshless import MeshlessConfig
            from warpSPH.caseUtils.meshless import toMeshlessSystem
            from warpSPH.systems.compressibleMonaghan import CompressibleState, CompressibleSystem

            config = ctx.schemeConfig
            meshless = isinstance(config, MeshlessConfig)
            sampling = CompressibleSPHConfig(gamma=ctx.param("gamma")) if meshless else config
            state_type = CompressibleState if meshless else ctx.SimulationState
            system_type = CompressibleSystem if meshless else ctx.SimulationSystem
            system = sampleLinearWave(ctx.spec.nx, ctx.config, sampling, state_type, system_type,
                *(ctx.param(k) for k in ("A", "lamda", "c_s", "rho0", "gamma")),
                supportScheme=sampling.adaptiveSupportScheme, analyticMass=True)
            return toMeshlessSystem(system, ctx.config, config) if meshless else system
        system = base.buildSystem(ctx)
        state = system.state
        # The mirrored Sod sampler has overlapping source IDs. Give each
        # input row a unique trajectory identity before stepping.
        if case == "sod":
            uids = torch.arange(len(state.positions), device=state.positions.device, dtype=state.UIDs.dtype)
            system.state.UIDs = uids
            system.state.UIDcounter = len(uids)
        return system

    def list_field(state, name):
        values = getattr(state, name).detach().cpu()
        return values.reshape(len(values), -1)[:, 0].tolist()

    def capture(ctx, system, step):
        state = system.state
        frame = dict(time=float(system.t), step=step,
                     **{key: list_field(state, name) for key, name in FIELDS.items()})
        if not data["frames"]:
            box = ctx.config.domain
            meta = data["metadata"]
            meta["domain"] = dict(min=float(box.min[0]), max=float(box.max[0]), periodic=bool(box.periodic[0]),
                                  coordinateConvention="unwrapped positions, periodic evaluation")
            meta["resolved"] = resolvedConfiguration(ctx)
            data["particleIds"] = list_field(state, "UIDs")
            meta["particleKinds"] = list_field(state, "kinds")
            meta["materialIds"] = list_field(state, "materials")
            meta["initialSolverFields"] = {
                key: value.detach().cpu().tolist()
                for key in ("soundspeeds", "entropies", "totalEnergies", "alphas", "alpha0s", "Q")
                if isinstance(value := getattr(state, key, None), torch.Tensor)
            }
            reference = make_reference(meta)
            if reference.end is not None and spec.tLimit >= reference.end:
                raise ValueError(f"Duration must be below the first mirrored-wave interaction at t={reference.end:.5g}.")
        data["frames"].append(frame)
        if live_output:
            write_json(live_output, data)
        print(f"step {step} | t={frame['time']:.8g} | {len(data['frames'])} frames", flush=True)

    clock_end = float(torch.tensor(spec.tLimit, dtype=torch.float32 if spec.precision == "float32" else torch.float64))

    def observe(ctx, system):
        nonlocal target_index, accepted
        accepted += 1
        time = float(system.t)
        if time >= target_index * cadence or time >= clock_end:
            capture(ctx, system, accepted)
            target_index = max(target_index + 1, int(time / cadence) + 1)
        # Cap only the next accepted step to land on the declared endpoint.
        # The runner recomputes the scheme CFL before this hook.
        if time < clock_end:
            ctx.config.dt = min(float(ctx.config.dt), clock_end - time)
        return base.diagnostics(ctx, system)

    def snap(ctx, system, step):
        if base.postStep:
            base.postStep(ctx, system, step)
        t = float(system.t)
        if abs(t - clock_end) <= 4. * torch.finfo(ctx.dtype).eps * clock_end:
            clock = system.t
            system.t = clock.new_tensor(clock_end) if isinstance(clock, torch.Tensor) else clock_end

    def timestep(ctx, system):
        if options["scheme"] in ("MFM", "MFV"):
            return defaultTimestep(ctx, system)
        return ctx.config.dt

    result = run(replace(base, buildSystem=build, diagnostics=observe, postStep=snap,
                         timestep=base.timestep or timestep), spec)
    if data["frames"][-1]["step"] < result.nSteps:
        capture(result.ctx, result.state, result.nSteps)
    data["metadata"]["completion"] = dict(steps=result.nSteps, wallSeconds=result.wallTime,
        stopReason=result.stopReason, diverged=result.diverged, alarms=result.velocityAlarms,
        meanStepMs=float(result.series("stepTime_ms")[1:].mean()) if result.nSteps else None)
    score = evaluate(data)["summary"]
    write_json(output, data)
    print(f"{output} | {score['metric']}={score['finalScore']} | "
          f"{result.wallTime:.2f}s, {data['metadata']['completion']['meanStepMs']} ms/step", flush=True)
    if result.diverged or float(result.state.t) < spec.tLimit * (1 - 1e-6):
        raise RuntimeError(result.stopReason or "The runner stopped before the requested endpoint.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--output", type=Path, required=True, help="Output .json or .json.gz")
    parser.add_argument("--live-output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--scheme", choices=SCHEMES)
    parser.add_argument("--nx", type=int)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda:0"))
    parser.add_argument("--precision", choices=("float32", "float64"))
    args = parser.parse_args()
    options = run_options(args.case, {key: getattr(args, key) for key in DEFAULTS[args.case] | {"device": None, "precision": None}
                                     if getattr(args, key) is not None})
    generate(args.case, options, args.output, args.live_output)


if __name__ == "__main__":
    main()
