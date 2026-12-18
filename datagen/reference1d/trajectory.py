"""Validation, analytic references, and scoring for the two 1D pilot cases."""

from dataclasses import dataclass
import gzip
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable

import numpy as np

SCHEMA = "warpsph-reference-1d/v1"
CASES = ("acoustics", "sod")
FIELDS = ("x", "velocity", "density", "pressure", "mass", "support", "internalEnergy")
MAX_BYTES = 64 * 1024 * 1024
MAX_FRAMES = 240
MAX_PARTICLES = 5000


def read_trajectory(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        payload = stream.read(MAX_BYTES + 1)
    if len(payload) > MAX_BYTES:
        raise ValueError("Trajectory exceeds the 64 MiB uncompressed limit.")
    return json.loads(payload)


def write_json(path, value):
    """Publish complete snapshots to readers, including while a job is running."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
    if path.suffix == ".gz":
        payload = gzip.compress(payload, mtime=0)
    with NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        output.write(payload)
    temporary.replace(path)


@dataclass(frozen=True)
class Reference:
    window: tuple
    end: float | None
    sample: Callable
    fronts: Callable
    primary: str
    scale: float


def _number(mapping, key):
    n = mapping.get(key)
    if type(n) not in (float, int) or not np.isfinite(n):
        raise ValueError(f"{key} must be a finite number.")
    return n


def make_reference(metadata):
    case = metadata.get("case")
    initial = metadata.get("initialCondition")
    if case not in CASES or not isinstance(initial, dict):
        raise ValueError("A supported case and initialCondition are required.")
    domain = metadata.get("domain")
    if not isinstance(domain, dict) or domain.get("periodic") is not True:
        raise ValueError("The pilot requires its declared periodic domain.")
    lo, hi = (_number(domain, k) for k in ("min", "max"))
    gamma = _number(initial, "gamma")
    if hi <= lo or gamma <= 1.0:
        raise ValueError("The domain must have positive length and gamma must exceed one.")
    if case == "acoustics":
        amplitude, wavelength, sound, density = (
            _number(initial, k) for k in ("pressureAmplitude", "wavelength", "soundSpeed", "density"))
        if min(amplitude, wavelength, sound, density) <= 0:
            raise ValueError("Acoustic amplitude, wavelength, sound speed and density must be positive.")
        pressure = density * sound**2 / gamma
        cycles = (hi - lo) / wavelength
        if amplitude > 0.01 * pressure or cycles < 1 - 1e-8 or not np.isclose(cycles, round(cycles), rtol=0, atol=1e-8):
            raise ValueError("Use an integer number of wavelengths and pressure amplitude at most 1% of background pressure.")
        if initial.get("propagation") != "positive-x":
            raise ValueError("The acoustic pilot requires a right-going wave.")
        phase_origin = _number(initial, "phaseOrigin")

        def sample(x, time, *, grid=False):
            perturbation = amplitude * np.sin(2 * np.pi * (x - phase_origin - sound * time) / wavelength)
            return dict(density=density + perturbation / sound**2,
                        pressure=pressure + perturbation, velocity=perturbation / (density * sound))

        return Reference((lo, hi), None, sample, lambda t: {}, "acousticVelocityL1", amplitude / (density * sound))

    if (lo, hi) != (-1., 1.) or initial.get("layout") != "mirrored-periodic":
        raise ValueError("Sod requires the mirrored periodic interval [-1, 1].")
    left, right = initial.get("left"), initial.get("right")
    if not isinstance(left, dict) or not isinstance(right, dict):
        raise ValueError("Sod requires explicit left and right Riemann states.")
    pl, dl, vl = (_number(left, k) for k in ("pressure", "density", "velocity"))
    pr, dr, vr = (_number(right, k) for k in ("pressure", "density", "velocity"))
    at = _number(initial, "diaphragm")
    if not pl > pr > 0 or min(dl, dr) <= 0 or (vl, vr, at) != (0., 0., .5) or initial.get("mirroredDiaphragm") != -.5:
        raise ValueError("The reference is for Sod with the high-pressure gas on the left, both gases at rest, and diaphragm x=0.5.")

    from warpSPH.caseUtils.compressible.sod.sodSolution import calculate_regions, calc_positions, create_arrays
    r1, r3, r4, r5, shock_speed = calculate_regions(pl, vl, dl, pr, vr, dr, gamma)
    if not np.isfinite(shock_speed) or not pr < r4[0] < pl:
        raise ValueError("Could not solve the declared Riemann states.")
    labels = ("Rarefaction head", "Rarefaction tail", "Contact", "Shock")

    def locations(time):
        return calc_positions(pl, pr, r1, r3, shock_speed, at, time, gamma)

    def sample(x, time, *, grid=False):
        fronts = locations(time)
        # Use the repository's exact piecewise sampler at the particle positions.
        # Interpolating a regular grid would smear the shock and contact.
        if grid:
            _, p, rho, u = create_arrays(pl, pr, x[0], x[-1], fronts, r1, r3, r4, r5, len(x), gamma, time, at)
        else:
            values = [create_arrays(pl, pr, at_x, at_x, fronts, r1, r3, r4, r5,
                                    1, gamma, time, at)[1:] for at_x in x]
            p, rho, u = np.asarray(values)[:, :, 0].T
        return dict(density=rho, pressure=p, velocity=u)

    end = min(at / np.sqrt(gamma * pl / dl), (1. - at) / shock_speed)
    return Reference((0., 1.), float(end), sample,
                     lambda t: dict(zip(labels, map(float, locations(t)))),
                     "sodDensityL1", 1.)


def evaluate(trajectory, *, profiles=False):
    """Score observations from their declared physics, using no uploaded scores."""
    if not isinstance(trajectory, dict) or trajectory.get("schema") != SCHEMA:
        raise ValueError(f"Expected trajectory schema {SCHEMA}.")
    metadata, frames, ids = (trajectory.get(k) for k in ("metadata", "frames", "particleIds"))
    if not isinstance(metadata, dict) or not isinstance(metadata.get("scheme"), str):
        raise ValueError("A case, scheme and initial-state metadata are required.")
    if (not isinstance(ids, list) or not 2 <= len(ids) <= MAX_PARTICLES
            or not all(type(uid) is int and 0 <= uid < 2**53 for uid in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Expected unique integer particle IDs.")
    if not isinstance(frames, list) or not 1 <= len(frames) <= MAX_FRAMES:
        raise ValueError(f"Expected between 1 and {MAX_FRAMES} frames including t=0.")
    reference = make_reference(metadata)
    plot_x = np.linspace(*reference.window, 641)
    rows = []
    baseline = None
    last_time, last_step = -1., -1
    for index, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise ValueError(f"Frame {index} must be an object.")
        time, step = _number(frame, "time"), frame.get("step")
        if type(step) is not int or time <= last_time or step <= last_step or (index == 0 and (time, step) != (0, 0)):
            raise ValueError("Frames must start at t=0, step 0, with strictly increasing times and steps.")
        last_time, last_step = time, step
        arrays = {}
        for key in FIELDS:
            data = np.asarray(frame.get(key))
            if data.shape != (len(ids),) or data.dtype.kind not in "fiu":
                raise ValueError(f"Frame {index} requires a numeric {key} value for each particle.")
            values = data.astype(float)
            if not np.isfinite(values).all():
                raise ValueError(f"Frame {index} contains non-finite {key} values.")
            if key in ("density", "pressure", "mass", "support", "internalEnergy") and np.any(values <= 0):
                raise ValueError(f"Frame {index} contains nonpositive {key} values.")
            arrays[key] = values
        x, velocity, density, pressure, mass, _, energy = (arrays[k] for k in FIELDS)
        domain = metadata["domain"]
        x = domain["min"] + np.remainder(x - domain["min"], domain["max"] - domain["min"])
        budget = np.array([mass.sum(), mass @ velocity, mass @ (energy + 0.5 * velocity**2)])
        if not np.isfinite(budget).all():
            raise ValueError(f"Frame {index} has a non-finite physical budget.")
        if baseline is None:
            baseline = budget
        drift = budget - baseline
        row = dict(time=time, step=step, massRelativeDrift=float(drift[0] / baseline[0]),
                   momentumChange=float(drift[1]), energyRelativeDrift=float(drift[2] / baseline[2]))
        valid = reference.end is None or time < reference.end
        if valid:
            low, high = reference.window
            use = (x >= low) & (x <= high)
            if not np.any(use):
                raise ValueError(f"Frame {index} has no particles in the evaluation window.")
            weights = mass[use] / density[use]
            exact = reference.sample(x[use], time)
            errors = {key: float(np.average(np.abs(values[use] - exact[key]), weights=weights))
                      for key, values in (("density", density), ("velocity", velocity), ("pressure", pressure))}
            row["l1"] = errors
            row["primary"] = errors["velocity"] / reference.scale if reference.primary == "acousticVelocityL1" else errors["density"]
            if profiles:
                row["reference"] = {key: values.tolist() for key, values in reference.sample(plot_x, time, grid=True).items()}
                row["fronts"] = reference.fronts(time)
        rows.append(row)
    scored = [row for row in rows if row["step"] > 0 and "primary" in row]
    summary = dict(metric=reference.primary, lastScoredTime=scored[-1]["time"] if scored else None,
                   finalScore=scored[-1]["primary"] if scored else None,
                   scoredFrames=len(scored), referenceEnd=reference.end, window=reference.window)
    result = dict(summary=summary, frames=rows)
    if profiles:
        result["referenceX"] = plot_x.tolist()
    return result
