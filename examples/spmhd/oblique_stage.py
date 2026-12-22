"""Measure the signed fundamental of one CPU SPMHD derivative without advancing time."""
import argparse
import json

import numpy as np
import torch

from oblique_modes import polarization, project
from warpSPH.configurations.spmhd import SPMHDConfig
from warpSPH.modules.eos import idealGasEOS
from warpSPH.sample.spmhd import periodicSPMHD
from warpSPH.sample.spmhdOblique import obliqueSPMHD
from warpSPH.schemes.experimental.spmhd import spmhdStep


def harmonics(phase, values):
    """Fit f = mean + Re(h exp(i k·x)) at the actual particle positions."""
    design = torch.stack((phase.cos(), phase.sin(), torch.ones_like(phase)), dim=1)
    coefficients = torch.linalg.lstsq(design, torch.stack(tuple(values.values()), dim=1)).solution
    return {key: complex(cosine, -sine) for key, cosine, sine in
            zip(values, coefficients[0].tolist(), coefficients[1].tolist())}


def rates(system, config, model, mode):
    state = system.state
    update, _ = spmhdStep(system, dt=0., config=config, schemeConfig=model)
    rho, u, b = state.densities, state.internalEnergies, state.magneticField
    pressure = idealGasEOS(None, u, None, rho, model.gamma)[2]
    # In the undamped adiabatic operator, du/dt = P/rho² dρ/dt.
    drho = rho.square() * update.dudt / pressure
    dp = (model.gamma - 1) * (rho * update.dudt + drho * u)
    # B = ρq. The integrated q derivative omits the compression term in dB.
    db = rho[:, None] * update.dqdt + drho[:, None] * state.fieldOverDensity
    ac = update.dvdt
    return dict(density=drho, pressure=dp, longitudinalVelocity=ac @ mode.normal,
                transverseVelocity=ac @ mode.transverse, longitudinalField=db @ mode.normal,
                transverseField=db @ mode.transverse)


def continuumRates(values, k, gamma, mu, bn, bt):
    """Linear primitive rates about rho=P=1 for a solenoidal harmonic."""
    p, b = values['pressure'], values['transverseField']
    vn, vt = values['longitudinalVelocity'], values['transverseVelocity']
    multiplier = -1j * k
    return dict(density=multiplier * vn, pressure=multiplier * gamma * vn,
                longitudinalVelocity=multiplier * (p + bt * b / mu),
                transverseVelocity=-multiplier * bn * b / mu,
                longitudinalField=0j, transverseField=multiplier * (bt * vn - bn * vt))


def travelingRates(values, gamma, mu, bn, speeds, ratios):
    even = project(values, gamma, ratios)
    cs, cf = speeds['slow'], speeds['fast']
    # δvt = -Bn δBt/(mu c) for a right-going mode at rho0=1.
    vs, vf = (-bn * ratios[key] / (mu * speeds[key]) for key in ('slow', 'fast'))
    odd = np.linalg.solve([[cs, cf], [vs, vf]],
                          [values['longitudinalVelocity'], values['transverseVelocity']])
    return {f'{key}{direction}': (even[key] + sign * difference) / 2
            for key, difference in zip(('slow', 'fast'), odd)
            for direction, sign in (('+', 1), ('-', -1))} | dict(entropy=even['entropy'])


def diagnose(family, nx, xi):
    model = SPMHDConfig(tensileCorrection=xi)
    system, config, _, mode = obliqueSPMHD(family, nx, model=model)
    background, restConfig, _ = periodicSPMHD('uniform', nx, dim=2, model=model)
    rest = background.state
    rest.velocities.zero_()
    rest.fieldOverDensity = mode.backgroundField / rest.densities[:, None]

    restRates = rates(background, restConfig, model, mode)
    stageRates = rates(system, config, model, mode)
    state = system.state
    gamma, mu = model.gamma, model.mu
    normal, transverse = mode.normal, mode.transverse
    bn = float(mode.backgroundField @ normal)
    bt = float(mode.backgroundField @ transverse)
    k, speeds, ratios = polarization(dict(wavevector=mode.wavevector.tolist(),
                                            field=mode.backgroundField.tolist(), gamma=gamma, mu=mu))
    phase = mode.phase(state.positions, 0)
    p = idealGasEOS(None, state.internalEnergies, None, state.densities, gamma)[2]
    values = dict(density=state.densities - 1, pressure=p - 1,
                  longitudinalVelocity=state.velocities @ normal,
                  transverseVelocity=state.velocities @ transverse,
                  transverseField=(state.magneticField - mode.backgroundField) @ transverse)
    initial = harmonics(phase, values)
    measured = harmonics(phase, stageRates)
    seeded = continuumRates(initial, k, gamma, mu, bn, bt)
    exact = {key: -1j * k * mode.speed * amplitude for key, amplitude in
             dict(density=mode.densityAmplitude, pressure=gamma * mode.densityAmplitude,
                  longitudinalVelocity=float(mode.velocityAmplitude @ normal),
                  transverseVelocity=float(mode.velocityAmplitude @ transverse), longitudinalField=0.,
                  transverseField=float(mode.fieldAmplitude @ transverse)).items()}
    rateScale = k * mode.speed * mode.densityAmplitude

    def pair(value):
        return float(value.real), float(value.imag)

    def report(observed, target, seed, scale):
        return {key: dict(measured=pair(observed[key] / scale), ideal=pair(target[key] / scale),
                          seeded=pair(seed[key] / scale), residual=pair((observed[key] - seed[key]) / scale))
                for key in observed}

    actual, ideal, fromSeed = (travelingRates(row, gamma, mu, bn, speeds, ratios)
                              for row in (measured, exact, seeded))
    return dict(family=family, nx=nx, dtype=str(config.dtype), xi=xi, wavenumber=k, speeds=speeds,
                time=system.t, relativePressureSeed=pair(initial['pressure'] / (gamma * mode.densityAmplitude)),
                signedConvention='Re[(a+ib) exp(i k·x)]; array [a,b] contains cosine and negative sine',
                restMax={key: float(value.abs().max()) for key, value in restRates.items()},
                primitiveRates=report(measured, exact, seeded, 1.),
                modalDensityRateScale=rateScale, modalRates=report(actual, ideal, fromSeed, rateScale))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nx', type=int, default=(32, 64), nargs='+')
    parser.add_argument('--family', default=('slow', 'fast'), choices=('slow', 'fast'), nargs='+')
    parser.add_argument('--xi', type=float, choices=(0., 0.5, 1.), default=0.5)
    args = parser.parse_args()
    for family in args.family:
        for nx in args.nx:
            print(json.dumps(diagnose(family, nx, args.xi)), flush=True)
