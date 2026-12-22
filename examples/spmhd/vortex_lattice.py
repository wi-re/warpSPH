"""Compare frozen vortex-peak Nyquist modes with the Core SPMHD stage on CPU.

The Fourier parity is even in neighbor offsets, so its contraction with the
odd kernel gradient vanishes. Thus pressure and physical B stay fixed to
first order under a displacement, and only the background stress times the
kernel Hessian remains. This is a uniform-lattice mechanism check at t=0.
"""
import argparse
import json
import math
from pathlib import Path
import time

import torch

from warpSPH.configurations.spmhd import SPMHDConfig
from warpSPH.modules.eos import idealGasEOS
from warpSPH.modules.spmhd import refreshDensity
from warpSPH.sample.spmhdVortex import VORTEX_KERNELS, vortexSPMHD
from warpSPH.schemes.experimental.spmhd import spmhdStep


MODES = dict(parallel=(1, 0), perpendicular=(0, 1), checkerboard=(1, 1))


def hessianSymbol(kernel, winding, massOverArea):
    """Return dx² D = dx² Σ 2m(1−cos(k·r)) Hessian(W) for rho0=1."""
    symbol = torch.zeros((2, 2), dtype=torch.float64)
    identity = torch.eye(2, dtype=symbol.dtype)
    # Use h=2 and dx=1 for the dimensionless sum. The physical correction
    # to particle mass is m/dx², supplied from the Core-calibrated lattice.
    for i in range(-3, 4):
        for j in range(-3, 4):
            odd = (i * winding[0] + j * winding[1]) % 2
            q = math.hypot(i, j) / 2
            if not odd or q >= 2:
                continue
            if kernel == 'cubic':
                normalization = 10 / (7 * math.pi)
                df = -3 * q + 2.25 * q**2 if q <= 1 else -0.75 * (2 - q)**2
                ddf = -3 + 4.5 * q if q <= 1 else 1.5 * (2 - q)
            else:
                normalization = 7 / (4 * math.pi)
                g = 1 - q / 2
                df = -5 * q * g**3
                ddf = g**2 * (10 * q - 5)
            unit = symbol.new_tensor([i, j]) / (2 * q)
            radial = torch.outer(unit, unit)
            hessian = normalization / 16 * (ddf * radial + (df / q) * (identity - radial))
            symbol += 4 * massOverArea * hessian
    return symbol


def stateRates(system, config, model):
    s = system.state
    update, _ = spmhdStep(system, 0., config, model)
    rho = s.densities
    pressure = idealGasEOS(None, s.internalEnergies, None, rho, model.gamma)[2]
    drho = rho.square() * update.dudt / pressure
    db = rho[:, None] * update.dqdt + drho[:, None] * s.fieldOverDensity
    return update, drho, db


def startup(system, config, vortex, model):
    s = system.state
    volume = s.masses / s.densities
    pressure = idealGasEOS(None, s.internalEnergies, None, s.densities, model.gamma)[2]
    magneticPressure = s.magneticField.square().sum(1) / (2 * model.mu)
    pressureOffset = float((volume * (pressure - magneticPressure)).sum() / volume.sum())
    peak = vortex.reference(s.positions.new_tensor([0., -vortex.radius / 3]), 0.)
    update, drho, db = stateRates(system, config, model)
    uPower = (s.masses * update.dudt).sum()
    kineticPower = (s.masses[:, None] * s.velocities * update.dvdt).sum()
    fieldPower = ((s.magneticField * db).sum(1) * volume / model.mu
                  - s.magneticField.square().sum(1) * volume * drho / (2 * model.mu * s.densities)).sum()
    rates = dict(thermalPower=float(uPower), kineticPower=float(kineticPower), magneticPower=float(fieldPower),
                 energyRate=float(uPower + kineticPower + fieldPower),
                 momentumRateMax=float((s.masses[:, None] * update.dvdt).sum(0).abs().amax()),
                 volumeRate=float(-(s.masses * drho / s.densities.square()).sum()))
    return pressureOffset, peak, rates


def measure(nx, kernel, amplitude=1e-5):
    """Use two displaced particle states per projection without integration."""
    if nx % 2:
        raise ValueError('The Nyquist parity requires an even resolution')
    if not math.isfinite(amplitude) or amplitude <= 0.:
        raise ValueError('The displacement amplitude in dx must be finite and positive')
    fixed = SPMHDConfig(volumeDensity=1.)
    system, config, _, vortex = vortexSPMHD(nx, model=fixed, kernel=VORTEX_KERNELS[kernel])
    s = system.state
    x = s.positions.clone()
    if x.dtype != torch.float64:
        raise ValueError('Use FP64 for the finite-difference stiffness reference')
    pressureOffset, peak, physicalRates = startup(system, config, vortex, fixed)
    field = peak['field']
    pressure = peak['pressure']
    massOverArea = float(s.masses[0]) / config.dx**2
    peakMagnetic = float(field.square().sum()) / (2 * fixed.mu)
    chi = 1 - 2 * peakMagnetic / (float(pressure) + peakMagnetic)
    offsets = dict(unshifted=0., gas=1., fixedVolumeFrozen=pressureOffset,
                   blendedVolumeFrozen=chi * pressureOffset)
    # A frozen evaluation uses the same stress operator with its offset
    # prescribed. The true volume normalization and mean offset vary only
    # at second order for these Nyquist parity displacements.
    models = {name: SPMHDConfig(referencePressure=offset) for name, offset in offsets.items()}
    indices = ((x + 0.5) / config.dx - 0.5).round().to(torch.int64)
    polarizations = torch.eye(2, dtype=x.dtype)
    epsilon = amplitude * config.dx
    modes = {}
    for mode, winding in MODES.items():
        parity = 1 - 2 * (indices @ indices.new_tensor(winding)).remainder(2)
        s.positions = x
        refreshDensity(system, config, volumeDensity=fixed.volumeDensity)
        s.fieldOverDensity = field / s.densities[:, None]
        s.internalEnergies = pressure / ((fixed.gamma - 1) * s.densities)
        s.velocities = parity[:, None] * x.new_tensor([0.13, -0.17, 0.23])
        _, drho, db = stateRates(system, config, fixed)
        parityRates = dict(densityRateMax=float(drho.abs().amax()), fieldRateMax=float(db.abs().amax()))
        s.velocities.zero_()

        columns = {name: [] for name in models}
        for direction in polarizations:
            acceleration = {}
            for sign in (-1, 1):
                s.positions = x + sign * epsilon * parity[:, None] * direction
                refreshDensity(system, config)
                s.fieldOverDensity = field / s.densities[:, None]
                s.internalEnergies = pressure * s.densities.pow(fixed.gamma - 1) / (fixed.gamma - 1)
                for name, model in models.items():
                    update, _ = spmhdStep(system, 0., config, model)
                    acceleration[name, sign] = (parity[:, None] * update.dvdt).mean(0)
            for name in models:
                columns[name].append((acceleration[name, -1] - acceleration[name, 1]) * config.dx**2 / (2 * epsilon))

        symbol = hessianSymbol(kernel, winding, massOverArea)
        rows = {}
        for name, offset in offsets.items():
            stencil = torch.stack(columns[name], dim=1)
            stress = torch.outer(field[:2], field[:2]) / fixed.mu
            stress.diagonal().sub_(float(pressure) + peakMagnetic - offset)
            exact = -stress @ symbol
            # At these reflection-symmetric modes the projected matrix is diagonal
            # in the axes of B and the in-plane direction perpendicular to B.
            diagonal = stencil[:2].diagonal()
            rows[name] = dict(stiffnessDx2=stencil.tolist(), expectedDx2=exact.tolist(),
                              errorDx2Max=float((stencil[:2] - exact).abs().amax()),
                              growthTimesDx=(-diagonal).clamp_min(0.).sqrt().tolist())
        modes[mode] = dict(windingParity=winding, hessianDx2=symbol.tolist(), parityRates=parityRates, cases=rows)
    return dict(kernel=kernel, nx=nx, dx=config.dx, dtype=str(x.dtype), displacementOverDx=amplitude,
                massOverArea=massOverArea, field=field.tolist(), pressure=float(pressure),
                chi=chi, offsets=offsets, maxIdentityResidual=max(abs(physicalRates[key]) for key in
                    ('energyRate', 'volumeRate', 'momentumRateMax')), physicalRates=physicalRates, modes=modes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nx', nargs='+', type=int, default=(64, 128, 256))
    parser.add_argument('--kernel', nargs='+', choices=VORTEX_KERNELS, default=tuple(VORTEX_KERNELS))
    parser.add_argument('--amplitude', type=float, default=1e-5, help='Finite displacement in dx')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with args.output.open('x') as output:
        for nx in args.nx:
            for kernel in args.kernel:
                print(f'Evaluating static {kernel} Nyquist response at {nx}²', flush=True)
                started = time.perf_counter()
                row = measure(nx, kernel, args.amplitude)
                row['seconds'] = time.perf_counter() - started
                print(json.dumps(row, allow_nan=False), file=output, flush=True)
                print(f'Completed {kernel} {nx}² in {row["seconds"]:.2f} s', flush=True)
