"""Frozen alternating-mode diagnostic for the Paper I Brio–Wu plateaus.

Paper I equations (23), (25), (46)–(60), doi:10.1111/j.1365-2966.2004.07345.x.
Evaluate the current pair operator on perturbed particle states, then use the
constant-step characteristic roots of the previous-midpoint predictor.
"""
from dataclasses import dataclass, replace
import cmath
import json
import math
from types import SimpleNamespace

import torch
from warpSPHCore import KernelFunctions, get_torch_precision

from warpSPH.modules.spmhd.pm04 import pm04Pairs
from warpSPH.modules.timestep.pm04 import COURANT
from warpSPH.sample.pm04 import FIGURE_LEFT_SPACING
from warpSPH.systems.pm04 import GAMMA, K_MIN, MU, PM04State, pm04Adjacency
from warpSPH.utils.domain import buildDomainDescription


@dataclass(frozen=True)
class Plateau:
    density: float
    pressure: float
    fieldY: float

    @property
    def spacing(self):
        return FIGURE_LEFT_SPACING / self.density


PLATEAUS = {'left': Plateau(1., 1., 1.), 'right': Plateau(0.125, 0.1, -1.)}
FIELD_X = 0.75
MIXED_VELOCITY = (1., 0.4, -0.3)


def analyticMode(plateau):
    """Return fast speed, axial stiffness times dx², and gated damping times dx."""
    soundSquared = GAMMA * plateau.pressure / plateau.density
    alfvenSquared = (FIELD_X**2 + plateau.fieldY**2) / (MU * plateau.density)
    cross = 2 * FIELD_X * math.sqrt(soundSquared / (MU * plateau.density))
    fast = (math.sqrt(soundSquared + alfvenSquared + cross)
            + math.sqrt(soundSquared + alfvenSquared - cross)) / 2
    # The odd kernel gradient cancels in continuity and induction at Nyquist.
    # W'' at ±dx (q=2/3) vanishes. The surviving stiffness is 8m/rho²
    # times Bx² times -R'W' at dx, where R'W'=-2.4/(mu h³).
    stiffnessDx2 = 8 * 2.4 * FIELD_X**2 / (MU * plateau.density * 1.5**3)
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


def _uniformState(plateau):
    count = 48
    dx = plateau.spacing
    dtype = torch.float64
    x = (torch.arange(count, dtype=dtype) + 0.5 - count / 2) * dx
    rho = torch.full_like(x, plateau.density)
    field = x.new_tensor((FIELD_X, plateau.fieldY, 0.)).expand(count, 3).clone()
    u = plateau.pressure / ((GAMMA - 1) * rho)
    energy = u + field.square().sum(dim=1) / (2 * MU * rho)
    ids = torch.arange(count, dtype=torch.int32)
    state = PM04State(
        positions=x[:, None], velocities=torch.zeros_like(field),
        supports=torch.full_like(x, 3 * dx), masses=rho * dx, densities=rho,
        kinds=torch.zeros_like(ids), materials=torch.zeros_like(ids), UIDs=ids, UIDcounter=count,
        specificTotalEnergies=energy, magneticField=field, dissipation=torch.full_like(x, K_MIN),
        fixed=torch.zeros(count, dtype=torch.bool))
    domain = buildDomainDescription((count + 2) * dx, 1, False, 'cpu', dtype)
    config = SimpleNamespace(domain=domain, dim=1, kernel=KernelFunctions.CubicSpline, verletScale=1.2)
    parity = (1 - 2 * (ids % 2)).to(dtype)
    return state, config, parity


def measureMode(plateau, *, epsilon=1.e-5):
    """Project the signed pair acceleration from two-sided static probes."""
    if get_torch_precision() != torch.float64:
        raise ValueError('The PM04 finite-difference diagnostic requires float64')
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


def main():
    left = PLATEAUS['left']
    leftFast, _, _ = analyticMode(left)
    # The dense plateau sets the measured initial global timestep. The ideal
    # uniform right train does not include Eq. (67)'s alternating gaps.
    dt = COURANT * (1.5 * left.spacing) / (2 * leftFast)
    for side, plateau in PLATEAUS.items():
        fast, stiffness, damping = analyticMode(plateau)
        print(json.dumps({
            'plateau': side, 'spacing': plateau.spacing, 'fastSpeed': fast,
            'analyticStiffnessDx2': stiffness, 'analyticDampingDx': damping,
            'mixedVelocityDirection': MIXED_VELOCITY,
            'measured': measureMode(plateau),
            'initialDt': dt,
            'courant': COURANT,
            'amplification': historyAmplification(stiffness, damping, dt / plateau.spacing),
            'halfCourantAmplification': historyAmplification(stiffness, damping, dt / (2 * plateau.spacing)),
            'gatedTransverseVelocityAmplification': transverseVelocityAmplification(damping, dt / plateau.spacing),
            'pureTransverseVelocityAmplification': transverseVelocityAmplification(0., dt / plateau.spacing),
        }), flush=True)


if __name__ == '__main__':
    main()
