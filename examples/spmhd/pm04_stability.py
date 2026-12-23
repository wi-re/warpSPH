"""Frozen lattice diagnostics for the two Paper I MHD shock tubes.

Paper I equations (23), (25), (46)–(60), doi:10.1111/j.1365-2966.2004.07345.x.
Evaluate the current pair operator on perturbed particle states, then use the
constant-step characteristic roots of the previous-midpoint predictor.
"""
from dataclasses import dataclass, replace
import cmath
import json
import math
from types import SimpleNamespace

import numpy as np
import torch
from warpSPHCore import KernelFunctions, get_torch_precision

from warpSPH.modules.spmhd.pm04 import pm04Pairs
from warpSPH.modules.timestep.pm04 import COURANT, timestepLimit
from warpSPH.sample.pm04 import (FIGURE_LEFT_SPACING, SWITCH_GAMMA, SWITCH_LEFT_SPACING,
                                 brioWuPM04, switchOnPM04)
from warpSPH.systems.pm04 import K_MIN, MU, PM04State, pm04Adjacency, thermalEnergy
from warpSPH.utils.domain import buildDomainDescription


@dataclass(frozen=True)
class Plateau:
    density: float
    pressure: float
    fieldY: float
    fieldX: float
    gamma: float
    leftSpacing: float

    @property
    def spacing(self):
        return self.leftSpacing / self.density

    @property
    def compressionStress(self):
        """Pressure-like longitudinal stress, equal to minus Sxx in Eq. (2)."""
        return self.pressure + (self.fieldY**2 - self.fieldX**2) / (2 * MU)


PLATEAUS = {
    2: {'left': Plateau(1., 1., 1., 0.75, 2., FIGURE_LEFT_SPACING),
        'right': Plateau(0.125, 0.1, -1., 0.75, 2., FIGURE_LEFT_SPACING)},
    3: {'left': Plateau(1., 1., 1., 1., SWITCH_GAMMA, SWITCH_LEFT_SPACING),
        'right': Plateau(0.2, 0.1, 0., 1., SWITCH_GAMMA, SWITCH_LEFT_SPACING)},
}
MIXED_VELOCITY = (1., 0.4, -0.3)


def analyticMode(plateau):
    """Return fast speed, axial stiffness times dx², and gated damping times dx."""
    soundSquared = plateau.gamma * plateau.pressure / plateau.density
    alfvenSquared = (plateau.fieldX**2 + plateau.fieldY**2) / (MU * plateau.density)
    cross = 2 * plateau.fieldX * math.sqrt(soundSquared / (MU * plateau.density))
    fast = (math.sqrt(soundSquared + alfvenSquared + cross)
            + math.sqrt(soundSquared + alfvenSquared - cross)) / 2
    # The odd kernel gradient cancels in continuity and induction at Nyquist.
    # W'' at ±dx (q=2/3) vanishes. The surviving stiffness is 8m/rho²
    # times Bx² times -R'W' at dx, where R'W'=-2.4/(mu h³).
    stiffnessDx2 = 8 * 2.4 * plateau.fieldX**2 / (MU * plateau.density * 1.5**3)
    # One of the two nearest neighbours approaches. Its velocity jump is
    # twice the amplitude, v_sig=2cf to first order and |W'|=2/(3h²).
    dampingDx = (32 / 27) * K_MIN * fast
    return fast, stiffnessDx2, dampingDx


def historyAmplification(stiffnessDx2, dampingDx, dtOverDx):
    """Spectral radius of the previous-midpoint predictor at constant dt.

    Substitute the previous accepted increment for the stored midpoint
    derivative to get the AB2 polynomial for each modal rate. Setting
    stiffness to zero also produces a neutral displacement eigenvalue.
    """
    slope = cmath.sqrt((0.5 * dampingDx)**2 - stiffnessDx2)
    ratesDx = (-0.5 * dampingDx + slope, -0.5 * dampingDx - slope)
    return max(_historyRootMagnitude(rate * dtOverDx) for rate in ratesDx)


def _historyRootMagnitude(z):
    linear = 1 + 1.5 * z
    disc = cmath.sqrt(linear**2 - 2 * z)
    return max(abs((linear + disc) / 2), abs((linear - disc) / 2))


def transverseVelocityAmplification(dampingDx, dtOverDx):
    """Amplification of pure velocity decay when the axial jump opens the gate."""
    return _historyRootMagnitude(-dampingDx * dtOverDx)


def _uniformState(plateau, count=48):
    if get_torch_precision() != torch.float64:
        raise ValueError('The PM04 finite-difference diagnostic requires float64')
    dx = plateau.spacing
    dtype = torch.float64
    x = (torch.arange(count, dtype=dtype) + 0.5 - count / 2) * dx
    rho = torch.full_like(x, plateau.density)
    field = x.new_tensor((plateau.fieldX, plateau.fieldY, 0.)).expand(count, 3).clone()
    u = plateau.pressure / ((plateau.gamma - 1) * rho)
    energy = u + field.square().sum(dim=1) / (2 * MU * rho)
    ids = torch.arange(count, dtype=torch.int32)
    state = PM04State(
        positions=x[:, None], velocities=torch.zeros_like(field),
        supports=torch.full_like(x, 3 * dx), masses=rho * dx, densities=rho,
        kinds=torch.zeros_like(ids), materials=torch.zeros_like(ids), UIDs=ids, UIDcounter=count,
        specificTotalEnergies=energy, magneticField=field, dissipation=torch.full_like(x, K_MIN),
        fixed=torch.zeros(count, dtype=torch.bool), gamma=plateau.gamma)
    domain = buildDomainDescription((count + 2) * dx, 1, False, 'cpu', dtype)
    config = SimpleNamespace(domain=domain, dim=1, kernel=KernelFunctions.CubicSpline, verletScale=1.2)
    parity = (1 - 2 * (ids % 2)).to(dtype)
    return state, config, parity


def measureMode(plateau, *, epsilon=1.e-5):
    """Project the signed pair acceleration from two-sided static probes."""
    if not math.isfinite(epsilon) or not 0. < epsilon < 0.1:
        raise ValueError('epsilon must be positive and small compared with unity')
    state, config, parity = _uniformState(plateau)
    dx = plateau.spacing
    interior = slice(4, -4)

    def rates(particles):
        return pm04Pairs(particles, config, pm04Adjacency(particles, config))

    def probe(amplitude):
        def difference(plus, minus):
            plusRates, minusRates = rates(plus), rates(minus)
            delta = plusRates.acceleration[interior] - minusRates.acceleration[interior]
            slope = -(parity[interior, None] * delta).mean(dim=0) * dx / (2 * amplitude)
            return slope, (plusRates, minusRates)

        displacement = amplitude * dx * parity[:, None]
        stiffness, shifted = difference(
            replace(state, positions=state.positions + displacement),
            replace(state, positions=state.positions - displacement))

        def kick(direction):
            delta = amplitude * parity[:, None] * state.velocities.new_tensor(direction)
            # Preserve thermodynamic pressure through the changed kinetic energy.
            energy = state.specificTotalEnergies + 0.5 * delta.square().sum(dim=1)
            return difference(replace(state, velocities=delta, specificTotalEnergies=energy),
                              replace(state, velocities=-delta, specificTotalEnergies=energy))

        mixed, mixedProbes = kick(MIXED_VELOCITY)
        transverse, transverseProbes = kick((0., *MIXED_VELOCITY[1:]))
        probes = (*shifted, *mixedProbes, *transverseProbes)

        def peakRate(name, scale=1.):
            peak = max(float(getattr(item, name)[interior].abs().max()) for item in probes)
            return peak * dx / (amplitude * scale)

        return {
            'stiffnessDx2': stiffness,
            'mixedDampingDx': mixed,
            'transverseDampingDx': transverse,
        }, {
            'densityRateDxOverPerturbation': peakRate('densityRate', plateau.density),
            'fieldRateDxOverPerturbation': peakRate('fieldRate'),
            'switchRateDxOverPerturbation': peakRate('alphaRate'),
        }

    full, fullRates = probe(epsilon)
    half, halfRates = probe(epsilon / 2)
    # The third neighbours straddle the compact cutoff, and the approach
    # jump also enters the signal speed. Both leave O(epsilon) slope error.
    extrapolated = {name: (2 * half[name] - slope).tolist() for name, slope in full.items()}
    return {
        **extrapolated,
        **{name: max(rate, halfRates[name]) for name, rate in fullRates.items()},
        'epsilon': epsilon,
        'fullEpsilonSlopes': {name: slope.tolist() for name, slope in full.items()},
        'halfEpsilonSlopes': {name: slope.tolist() for name, slope in half.items()},
        'courantRateDx': float(rates(state).maxSignalRate[interior].max()) * dx,
    }


def fourierSymbol(plateau, theta, *, projectedDamping=True):
    """First variation for lattice angle theta=k dx, in time units dx.

    Use cosine amplitudes for x/dx and v and sine amplitudes for rho, u
    and transverse B. The frozen switch floor enters momentum, thermal
    energy and induction through the odd part of the approach gate. A
    nonzero axial velocity supplies the gate for this directional projection.
    """
    rho, pressure, h = plateau.density, plateau.pressure, 1.5
    bx = plateau.fieldX
    field = np.array([bx, plateau.fieldY, 0.])
    axis = np.array([1., 0., 0.])
    stress = bx * field / MU - (pressure + (field @ field) / (2 * MU)) * axis
    fast, _, _ = analyticMode(plateau)
    odd = oddH = tensileOdd = tensileOddH = even = tensileEven = damping = 0.
    reference = 10 / (27 * h)  # W(dx,h), with dx=1.
    for offset in (1, 2):
        q = offset / h
        if q < 1:
            w = (2 / 3) * (1 - 1.5 * q**2 + 0.75 * q**3) / h
            dw = (2 / 3) * (-3 * q + 2.25 * q**2) / h**2
            ddw = (2 / 3) * (-3 + 4.5 * q) / h**3
        else:
            w = (2 - q)**3 / (6 * h)
            dw = -(2 - q)**2 / (2 * h**2)
            ddw = (2 - q) / h**3
        dwh = -(2 * dw + offset * ddw) / h
        correction = -0.4 / MU * (w / reference)**5
        correctionR = 5 * correction * dw / w
        correctionH = -q * correctionR  # W and W(dx,h) both carry h**-1.
        sine, oneMinusCosine = math.sin(offset * theta), 1 - math.cos(offset * theta)
        odd -= 2 * rho * dw * sine
        oddH -= 2 * rho * dwh * sine
        tensileOdd -= 2 * rho * correction * dw * sine
        tensileOddH -= 2 * rho * (correction * dwh + correctionH * dw) * sine
        even += 4 * rho * ddw * oneMinusCosine
        tensileEven += 4 * rho * (correction * ddw + correctionR * dw) * oneMinusCosine
        if projectedDamping:
            damping -= 2 * K_MIN * fast * dw * oneMinusCosine

    # Index order: xi/dx, vx, vy, vz, rho, u, By, Bz. Eq. (25) gives
    # delta h = -h delta rho / rho, and the stress uses P=(gamma-1)rho*u.
    a = np.zeros((8, 8))
    a[0, 1] = 1.
    a[1:4, 0] = (even * stress + tensileEven * bx**2 * axis) / rho**2
    a[1:4, 1:4] = -damping * np.eye(3)
    a[1:4, 4] = -((2 * stress + pressure * axis) * odd + h * stress * oddH
                  + bx**2 * axis * (2 * tensileOdd + h * tensileOddH)) / rho**3
    a[1:4, 5] = -(plateau.gamma - 1) * odd / rho * axis
    a[1:4, 6:8] = odd / (MU * rho**2) * (bx * np.eye(3)[:, 1:] - np.outer(axis, field[1:]))
    a[4, 1] = odd
    a[5, 1] = pressure * odd / rho**2
    a[5, 5] = -damping
    a[6:8, 1:4] = odd / rho * (np.outer(field[1:], axis) - bx * np.eye(3)[1:, :])
    a[6:8, 6:8] = -damping * np.eye(2)
    return a


def measureFourierDirection(plateau, mode, direction, *, period=40, epsilon=1.e-5):
    """Return the centered pair derivative projected onto a non-Nyquist bin."""
    if not 0 < mode < period / 2:
        raise ValueError('Use measureMode for Nyquist, or choose an interior Fourier bin')
    state, config, _ = _uniformState(plateau, count=period + 8)
    dx = plateau.spacing
    angle = 2 * math.pi * mode / period * state.UIDs.to(state.positions.dtype) + 0.193
    c, s = angle.cos(), angle.sin()
    perturbation = c.new_tensor(direction)
    rho0, b0, u0 = state.densities, state.magneticField, thermalEnergy(state)
    interior = slice(4, -4)

    def probe(delta):
        rho = rho0 + delta * s * perturbation[4]
        u = u0 + delta * s * perturbation[5]
        b = b0.clone()
        b[:, 1:] += delta * s[:, None] * perturbation[6:8]
        v = delta * c[:, None] * perturbation[1:4]
        energy = u + v.square().sum(dim=1) / 2 + b.square().sum(dim=1) / (2 * MU * rho)
        trial = replace(state, positions=state.positions + dx * delta * c[:, None] * perturbation[0],
                        densities=rho, supports=3 * state.masses / rho, velocities=v,
                        specificTotalEnergies=energy, magneticField=b)
        rates = pm04Pairs(trial, config, pm04Adjacency(trial, config))
        du = (rates.totalEnergyRate - (v * rates.acceleration).sum(dim=1)
              - (b * rates.fieldRate).sum(dim=1) / (MU * rho)
              + b.square().sum(dim=1) * rates.densityRate / (2 * MU * rho.square()))
        return torch.column_stack((v[:, 0] / dx, rates.acceleration, rates.densityRate, du, rates.fieldRate[:, 1:]))

    basis = torch.column_stack((c[:, None].expand(-1, 4), s[:, None].expand(-1, 4)))[interior]

    def slope(amplitude):
        oddRates = (probe(amplitude) - probe(-amplitude))[interior] / (2 * amplitude)
        return dx * (basis * oddRates).sum(dim=0) / basis.square().sum(dim=0)

    return (2 * slope(epsilon / 2) - slope(epsilon)).numpy()


def bandSummary(plateau, dtOverDxPerCourant, *, points=4096):
    """Scan the frozen spatial and projected temporal symbols for 0 < theta <= pi."""
    angles = np.linspace(math.pi / points, math.pi, points)
    conservative = np.stack([fourierSymbol(plateau, theta, projectedDamping=False) for theta in angles])
    rates = np.linalg.eigvals([fourierSymbol(plateau, theta) for theta in angles])
    # The transverse polarization normal to both x and B carries no axial
    # velocity. Its gate is exactly closed, and there is no resistive decay.
    # In a parallel field both transverse polarizations have this property.
    alfven = np.linalg.eigvals(conservative[:, [3, 7]][:, :, [3, 7]])

    def peak(courant, eigenvalues=rates):
        z = eigenvalues * (dtOverDxPerCourant * courant)
        linear = 1 + 1.5 * z
        disc = np.sqrt(linear**2 - 2 * z + 0j)
        radii = np.maximum(abs(linear + disc), abs(linear - disc)).max(axis=1) / 2
        i = radii.argmax()
        return float(radii[i]), float(angles[i] / math.pi)

    growth = float(rates.real.max())
    onset = 0. if growth > 1e-10 else None
    if onset is None and peak(1.)[0] > 1 + 1e-11:
        lower, upper = 0., 1.
        for _ in range(28):
            mid = (lower + upper) / 2
            if peak(mid)[0] > 1 + 1e-11:
                upper = mid
            else:
                lower = mid
        onset = (lower + upper) / 2
    return {
        'maxConservativeSpatialGrowthTimesDx': float(np.linalg.eigvals(conservative).real.max()),
        'maxProjectedSpatialGrowthTimesDx': growth,
        'projectedCourantOnset': onset,
        'fullPeakGainAndThetaOverPi': peak(COURANT),
        'halfPeakGainAndThetaOverPi': peak(COURANT / 2),
        'fullUngatedAlfvenPeakGainAndThetaOverPi': peak(COURANT, alfven),
        'halfUngatedAlfvenPeakGainAndThetaOverPi': peak(COURANT / 2, alfven),
    }


def sampleRightParity(figure):
    """Measure the actual centred-spacing seed on the undisturbed right plateau."""
    sampler = {2: brioWuPM04, 3: switchOnPM04}[figure]
    plateau = PLATEAUS[figure]['right']
    system, config = sampler()
    dt = float(timestepLimit(system, config))
    state = system.state
    rates = pm04Pairs(state, config, system.adjacency)
    x = state.positions[:, 0]
    parity = 1 - 2 * state.UIDs.remainder(2)
    right = (x > 0.33) & (x < 0.45)  # Away from both the transition and fixed rows.
    gaps = (x[:-1] > 0.33) & (x[1:] < 0.45)
    gapAlternation = float((parity[:-1][gaps] * (x.diff()[gaps] / plateau.spacing - 1)).mean())
    forceAlternation = (parity[right, None] * rates.acceleration[right]).mean(dim=0)
    _, stiffness, _ = analyticMode(plateau)
    # A fractional gap alternation g corresponds to xi/dx = -g/2.
    return {
        'initialDtFromSample': dt,
        'signedFractionalGapAlternation': gapAlternation,
        'signedAccelerationAlternation': forceAlternation.tolist(),
        'axialAccelerationFromLinearSeed': stiffness * gapAlternation / (2 * plateau.spacing),
    }


def main():
    for figure, plateaus in PLATEAUS.items():
        left = plateaus['left']
        leftFast, _, _ = analyticMode(left)
        # Dense-side plateau controls the initial step. The right uniform
        # train approximates Eq. (67)'s potentially alternating gaps.
        dt = COURANT * (1.5 * left.spacing) / (2 * leftFast)
        for side, plateau in plateaus.items():
            fast, stiffness, damping = analyticMode(plateau)
            dtOverDx = dt / plateau.spacing
            print(json.dumps({
                'figure': figure, 'plateau': side, 'spacing': plateau.spacing, 'fastSpeed': fast,
                'compressionStress': plateau.compressionStress,
                'analyticStiffnessDx2': stiffness, 'analyticDampingDx': damping,
                'mixedVelocityDirection': MIXED_VELOCITY,
                'measured': measureMode(plateau),
                'initialDt': dt, 'courant': COURANT,
                'amplification': historyAmplification(stiffness, damping, dtOverDx),
                'halfCourantAmplification': historyAmplification(stiffness, damping, dtOverDx / 2),
                'gatedTransverseVelocityAmplification': transverseVelocityAmplification(damping, dtOverDx),
                'pureTransverseVelocityAmplification': transverseVelocityAmplification(0., dtOverDx),
                'band': bandSummary(plateau, dtOverDx / COURANT),
                **({'rightSample': sampleRightParity(figure)} if side == 'right' else {}),
            }), flush=True)


if __name__ == '__main__':
    main()
