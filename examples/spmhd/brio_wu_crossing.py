"""Audit all forces immediately before a saved Brio–Wu order violation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from warpSPHCore.math import periodic_difference

from oblique_stage import forcePieces
from warpSPH.configurations.spmhd import SPMHDConfig
from warpSPH.modules.eos import idealGasEOS
from warpSPH.modules.spmhd import fastBound
from warpSPH.modules.spmhd.dissipation import shockDissipation
from warpSPH.sample.brioWuSPMHD import BRIO_WU_KERNELS, brioWuSPMHD
from warpSPH.schemes.experimental.spmhd import spmhdStep


def radialGradient(radius, support, kernel):
    """Independent 1D derivatives of the unit-support kernel polynomials."""
    q = radius / support
    tail = (1 - q).clamp_min(0).square()
    if kernel == 'cubic':
        derivative = (8 / 3) * (-3 * tail + 12 * (0.5 - q).clamp_min(0).square())
    else:
        derivative = -15 * q * tail
    return derivative / support.square()


def pairForces(state, domain, pressure, model, kernel, pair):
    """Return per-neighbor acceleration vectors for each of the pair's two members."""
    x = state.positions
    delta = periodic_difference(x[pair, None], x[None], domain.periodic, domain.max - domain.min)[..., 0]
    radius = delta.abs()
    hi, hj = state.supports[pair, None], state.supports[None]
    active = (radius > 0) & (radius < torch.maximum(hi, hj))
    # Match the published symmetric SPH gradient and Core's origin guard.
    epsilon = 1e-15 if x.dtype == torch.float64 else 1e-7
    radial = (radialGradient(radius, hi, kernel) + radialGradient(radius, hj, kernel)) / 2
    grad = radial * delta / radius.clamp_min(epsilon)
    weighted = (state.masses * grad)[..., None]
    rho, field = state.densities, state.magneticField
    axis = field.new_tensor([1., 0., 0.])

    def symmetric(stress):
        scaled = stress / rho[:, None].square()
        return weighted * (scaled[pair, None] + scaled[None])

    magnetic = field.square().sum(1) / (2 * model.mu)
    gasPressure = symmetric(-pressure[:, None] * axis)
    magneticPressure = symmetric(-magnetic[:, None] * axis)
    tension = symmetric(field * field[:, :1] / model.mu)
    # The symmetric div B has the same mass weighting as a stress row;
    # its query-density prefactor cancels 1/rho in the xi force.
    divB = symmetric(field[:, :1])
    xi = -(model.tensileCorrection / model.mu) * field[pair, None] * divB

    direction = delta.sign()
    normalV = state.velocities[:, 0]
    approach = (-(normalV[pair, None] - normalV[None]) * direction).clamp_min(0)
    fast = ((model.gamma * pressure + field.square().sum(1) / model.mu) / rho).sqrt()
    speed = (fast[pair, None] + fast[None]) / 2
    meanDensity = (rho[pair, None] + rho[None]) / 2
    viscosity = (-model.alphaViscosity * state.masses * grad / meanDensity
                 * (speed + 2 * approach) * approach)[..., None] * axis
    return delta, active, dict(gasPressure=gasPressure, magneticPressure=magneticPressure,
                               tension=tension, xi=xi, viscosity=viscosity)


def restore(saved):
    settings = json.loads(saved['model'].item())
    settings['referenceField'] = tuple(settings['referenceField'])
    model = SPMHDConfig(**settings)
    if model.volumeDensity is not None or model.usesReferenceStress:
        raise ValueError('Crossing audit requires unshifted, unconstrained Brio–Wu stress')
    kernel = saved['kernel'].item()
    system, config, _ = brioWuSPMHD(saved['nx'].item(), model=model, kernel=BRIO_WU_KERNELS[kernel],
                                    supportDx=saved['supportDx'].item())
    config.verletScale = saved['verletScale'].item()
    for key in ('positions', 'velocities', 'densities', 'masses', 'supports',
                'fieldOverDensity', 'internalEnergies', 'cleaning', 'UIDs'):
        value = torch.from_numpy(saved['uids' if key == 'UIDs' else key])
        expected = getattr(system.state, key)
        if value.shape != expected.shape or value.dtype != expected.dtype or not torch.isfinite(value).all():
            raise ValueError(f'Invalid {key} shape, precision or values. Use the saved run precision.')
        setattr(system.state, key, value)
    system.t = saved['time'].item()
    # A fresh adjacency contains exactly the same nonzero-kernel neighbors.
    system.adjacency = None
    return system, config, model, kernel


def auditCrossing(path):
    with np.load(path, allow_pickle=False) as saved:
        system, config, model, kernel = restore(saved)
        selected = saved['pairUIDs'].tolist()
        crossingTime, crossingStep = saved['crossingTime'].item(), saved['crossingStep'].item()
        step = saved['step'].item()
        pairs = saved['sameStepPairUIDs'].tolist()
        storedPressure = torch.from_numpy(saved['pressure'])
        storedField = torch.from_numpy(saved['field'])
    s = system.state
    storedDensity = s.densities
    update, _ = spmhdStep(system, dt=0., config=config, schemeConfig=model)
    _, _, pressure, sound = idealGasEOS(None, s.internalEnergies, None, s.densities, model.gamma)
    field = s.magneticField
    core = forcePieces(system, config, pressure, field, model)
    core['xi'] = core.pop('monopole')
    core['viscosity'] = (shockDissipation(s, config, model, system.adjacency,
                                         fastBound(s, sound, model.mu)).acceleration
                         if model.alphaViscosity else torch.zeros_like(update.dvdt))
    stateReplay = dict(density=float((storedDensity - s.densities).abs().amax()),
                       pressure=float((storedPressure - pressure).abs().amax()),
                       field=float((storedField - field).abs().amax()))
    labels = {uid: index for index, uid in enumerate(s.UIDs.tolist())}
    results = []
    for uids in pairs:
        pair = torch.tensor([labels[uid] for uid in uids])
        delta, active, pieces = pairForces(s, system.domain, pressure, model, kernel, pair)
        summed = {name: value.sum(1) for name, value in pieces.items()}
        actual = {name: value[pair] for name, value in core.items()}
        exact = update.dvdt[pair]
        residuals = {name: float((summed[name] - value).abs().amax()) for name, value in actual.items()}
        residuals['stageFromCorePieces'] = float((sum(actual.values()) - exact).abs().amax())
        residuals['stageFromPairSums'] = float((sum(summed.values()) - exact).abs().amax())
        totalByNeighbor = sum(pieces.values())
        neighbors = []
        for j in active.any(dim=0).nonzero().flatten().tolist():
            neighbors.append(dict(uid=int(s.UIDs[j]), x=float(s.positions[j, 0]),
                                  separation=delta[:, j].tolist(), mass=float(s.masses[j]),
                                  acceleration={name: component[:, j].tolist() for name, component in pieces.items()},
                                  relativeAccelerationX=float(totalByNeighbor[1, j, 0] - totalByNeighbor[0, j, 0])))
        relative = {name: float((component[1] - component[0])[0]) for name, component in summed.items()}
        relative['total'] = float((exact[1] - exact[0])[0])
        results.append(dict(pairUIDs=uids, signedGap=float(delta[1, pair[0]]),
                            relativeVelocityX=float(s.velocities[pair[1], 0] - s.velocities[pair[0], 0]),
                            relativeAccelerationX=relative,
                            acceleration={name: value.tolist() for name, value in summed.items()},
                            stageAcceleration=exact.tolist(), closure=residuals, neighbors=neighbors))
    maximumResidual = max(max(stateReplay.values()), *(max(result['closure'].values()) for result in results))
    tolerance = 1e-9 if s.positions.dtype == torch.float64 else 2e-3
    return dict(time=system.t, step=step, crossingTime=crossingTime, crossingStep=crossingStep,
                kernel=kernel, primaryPairUIDs=selected, pairs=results, stateReplay=stateReplay,
                maximumResidual=maximumResidual, tolerance=tolerance, closed=maximumResidual < tolerance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('--output', type=Path, help='Save the JSON force audit to this file')
    args = parser.parse_args()
    report = auditCrossing(args.snapshot)
    encoded = json.dumps(report, allow_nan=False)
    if args.output:
        args.output.write_text(encoded + '\n')
    else:
        print(encoded)
    return 0 if report['closed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
