"""Measure the signed fundamental of one CPU SPMHD derivative without advancing time."""
import argparse
from dataclasses import replace
import json
import math

import numpy as np
import torch
from warpSPHCore import GradientScheme, WarpOperation

from oblique_modes import polarization, project
from warpSPH.configurations.spmhd import SPMHDConfig
from warpSPH.modules.eos import idealGasEOS
from warpSPH.modules.spmhd import refreshDensity
from warpSPH.modules.spmhd.operators import _derivative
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
    rho, u = state.densities, state.internalEnergies
    pressure = idealGasEOS(None, u, None, rho, model.gamma)[2]
    # In the undamped adiabatic operator, du/dt = P/rho² dρ/dt.
    drho = rho.square() * update.dudt / pressure
    dp = (model.gamma - 1) * (rho * update.dudt + drho * u)
    # B = ρq. The integrated q derivative omits the compression term in dB.
    db = rho[:, None] * update.dqdt + drho[:, None] * state.fieldOverDensity
    ac = update.dvdt
    scalarRates = dict(density=drho, pressure=dp, longitudinalVelocity=ac @ mode.normal,
                       transverseVelocity=ac @ mode.transverse, longitudinalField=db @ mode.normal,
                       transverseField=db @ mode.transverse)
    return scalarRates, ac, (update.dudt, db)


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


def symmetricDivergence(system, config, field, *, geometric=False):
    mode = GradientScheme.Summation if geometric else GradientScheme.Symmetric
    return _derivative(system, config, field, WarpOperation.Divergence, mode).reshape(-1)


def stressForce(system, config, stress, *, geometric=False):
    rho = system.state.densities
    return torch.stack([symmetricDivergence(system, config, row, geometric=geometric)
                        for row in stress.unbind(1)], dim=1) / rho[:, None]


def forcePieces(system, config, pressure, field, model):
    mu = model.mu
    identity = torch.eye(3, dtype=field.dtype, device=field.device)[:, :config.dim]
    isotropic = field.square().sum(dim=1) / (2 * mu)
    dyad = field[:, :, None] * field[:, None, :config.dim] / mu
    divB = symmetricDivergence(system, config, field[:, :config.dim])
    monopole = -(model.tensileCorrection / mu) * field * (divB / system.state.densities)[:, None]
    return dict(gasPressure=stressForce(system, config, -pressure[:, None, None] * identity),
                magneticPressure=stressForce(system, config, -isotropic[:, None, None] * identity),
                tension=stressForce(system, config, dyad), monopole=monopole)


def compareForces(system, config, pressure, backgroundField, model, totalForce=None):
    """Use the same positions and densities for every stress comparison."""
    state = system.state
    field, rho, mu = state.magneticField, state.densities, model.mu
    referencePressure = torch.ones_like(pressure)
    full = forcePieces(system, config, pressure, field, model)
    background = forcePieces(system, config, referencePressure, backgroundField.expand_as(field), model)
    perturbation = {key: full[key] - background[key] for key in full}
    total = sum(full.values())
    reconstruction = None
    if totalForce is not None:
        reconstruction = float((total - totalForce).abs().amax())
        tolerance = 1e-10 if state.positions.dtype == torch.float64 else 1e-4
        torch.testing.assert_close(total, totalForce, rtol=0, atol=tolerance)

    delta = field - backgroundField
    divDelta = symmetricDivergence(system, config, delta[:, :config.dim])
    referenceShift = sum(perturbation[key] for key in ('gasPressure', 'magneticPressure', 'tension'))
    # The conjugate of the retained induction for |B-B0|²/(2μρ) has δB⊗B.
    # Subtract the extra B0⊗δB term from the full constant-tensor shift.
    matched = referenceShift - backgroundField * (divDelta / (mu * rho))[:, None]
    identity = torch.eye(3, dtype=field.dtype, device=field.device)[:, :config.dim]
    totalPressure = pressure + field.square().sum(dim=1) / (2 * mu)
    stress = field[:, :, None] * field[:, None, :config.dim] / mu - totalPressure[:, None, None] * identity
    divGeometric = symmetricDivergence(system, config, field[:, :config.dim], geometric=True)
    geometric = (stressForce(system, config, stress, geometric=True)
                 - (model.tensileCorrection / mu) * field * (divGeometric / rho)[:, None])
    # The paper's dyad shift changes only magnetic tension. Also retain a
    # comparison at the baseline xi to isolate the effect of this stress term.
    dyadShift = total - background['tension']
    alternatives = dict(geometric=geometric, dyadShiftWithBaselineXi=dyadShift,
                        publishedDyadShift=dyadShift - full['monopole'],
                        constantTensorShift=referenceShift, energyPairedShift=matched)
    return full, background, perturbation, alternatives, reconstruction


def forceHarmonics(phase, mode, fields):
    components = {f'{name}.{label}': value @ direction for name, value in fields.items()
                  for label, direction in (('n', mode.normal), ('t', mode.transverse))}
    fit = harmonics(phase, components)
    return {name: {axis: fit[f'{name}.{axis}'] for axis in ('n', 't')} for name in fields}


def forceReport(system, config, model, mode, pressure, stageAcceleration, stageRates, work, initial, k, speeds, ratios):
    full, background, perturbation, alternatives, reconstruction = compareForces(
        system, config, pressure, mode.backgroundField, model, stageAcceleration)
    phase = mode.phase(system.state.positions, 0)
    forms = {key: forceHarmonics(phase, mode, values) for key, values in
             dict(full=full, displacedBackground=background, waveFields=perturbation,
                  alternatives=alternatives).items()}
    bn = float(mode.backgroundField @ mode.normal)
    bt = float(mode.backgroundField @ mode.transverse)
    ik = -1j * k
    target = dict(gasPressure=dict(n=ik * initial['pressure'], t=0j),
                  magneticPressure=dict(n=ik * bt * initial['transverseField'] / model.mu, t=0j),
                  tension=dict(n=0j, t=-ik * bn * initial['transverseField'] / model.mu),
                  monopole=dict(n=0j, t=0j))
    forms['seededContinuum'] = target
    forms['fullResidual'] = {name: {axis: forms['full'][name][axis] - exact[axis] for axis in exact}
                             for name, exact in target.items()}
    forms['waveFieldResidual'] = {name: {axis: forms['waveFields'][name][axis] - exact[axis] for axis in exact}
                                  for name, exact in target.items()}
    scale = k * mode.speed * mode.densityAmplitude
    current = harmonics(phase, stageRates)
    candidatePolars = {}
    for name, a in forms['alternatives'].items():
        updated = current | dict(longitudinalVelocity=a['n'], transverseVelocity=a['t'])
        candidatePolars[name] = {key: value / scale for key, value in
                                 travelingRates(updated, model.gamma, model.mu, bn, speeds, ratios).items()}

    s = system.state
    rho, mass = s.densities, s.masses
    delta = s.magneticField - mode.backgroundField
    du, db = work
    drho = stageRates['density']
    # E'=u+P0/ρ+|B-B0|²/(2μρ)+v²/2, with P0=1 for this seed.
    shiftedWork = (du - drho / rho.square() + (delta * db).sum(dim=1) / (model.mu * rho)
                   - delta.square().sum(dim=1) * drho / (2 * model.mu * rho.square()))
    budgets = {name: dict(shiftedEnergyRate=float((mass * (shiftedWork + (a * s.velocities).sum(dim=1))).sum()),
                          momentumRate=(mass[:, None] * a).sum(dim=0).tolist())
               for name, a in alternatives.items()}
    def pair(value):
        return float(value.real), float(value.imag)

    return dict(reconstructionMax=reconstruction,
                acceleration={section: {name: {axis: pair(value) for axis, value in h.items()}
                                         for name, h in group.items()} for section, group in forms.items()},
                alternativeModalRates={name: {key: pair(value) for key, value in modes.items()}
                                       for name, modes in candidatePolars.items()},
                budgets=budgets)


def diagnose(family, nx, xi):
    model = SPMHDConfig(tensileCorrection=xi)
    system, config, _, mode = obliqueSPMHD(family, nx, model=model)
    background, restConfig, _ = periodicSPMHD('uniform', nx, dim=2, model=model)
    rest = background.state
    rest.velocities.zero_()
    rest.fieldOverDensity = mode.backgroundField / rest.densities[:, None]

    restRates, _, _ = rates(background, restConfig, model, mode)
    stageRates, stageAcceleration, work = rates(system, config, model, mode)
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
                modalDensityRateScale=rateScale, modalRates=report(actual, ideal, fromSeed, rateScale),
                force=forceReport(system, config, model, mode, p, stageAcceleration, stageRates,
                                  work, initial, k, speeds, ratios))


def alignedStiffness(nx):
    """Centered zero-time stiffness -<u, δa>/<u,u> along a uniform Bx=4."""
    if nx % 4:
        raise ValueError('Use an nx divisible by four for the aligned stiffness control')
    model = SPMHDConfig(referenceField=(4., 0., 0.), referencePressure=1.)
    system, config, _ = periodicSPMHD('uniform', nx, model=model)
    state = system.state
    state.velocities.zero_()
    x = state.positions.clone()
    field = x.new_tensor(model.referenceField)
    # Use FP64 so rounding does not dominate the finite-difference displacement.
    if x.dtype != torch.float64:
        raise ValueError('Use FP64 precision for the aligned stiffness control')
    deltaOverDx = 1e-5
    options = dict(pressureAndField=model, fieldOnly=replace(model, referencePressure=0.),
                   halfTensile=SPMHDConfig(tensileCorrection=0.5), uncorrected=SPMHDConfig())
    coefficients = {}
    for winding in (1, nx // 4, nx // 2 - 1, nx // 2):
        phase = 2 * math.pi * winding * x[:, 0]
        # Phase origin is at the box center. The regular sampler uses half-cells.
        shape = phase.sin() if winding == nx // 2 else phase.cos()
        displacement = shape * deltaOverDx * config.dx
        acceleration = {}
        for sign in (-1, 1):
            state.positions = x + sign * displacement[:, None]
            refreshDensity(system, config)
            state.fieldOverDensity = field / state.densities[:, None]
            state.internalEnergies = state.densities.pow(model.gamma - 1) / (model.gamma - 1)
            acceleration[sign] = torch.stack([spmhdStep(system, 0., config, option)[0].dvdt[:, 0]
                                               for option in options.values()])
        stiffness = -((acceleration[1] - acceleration[-1]) @ displacement) / (2 * displacement.square().sum())
        coefficients[winding] = dict(zip(options, stiffness.tolist()))
    return dict(control='alignedStiffness', nx=nx, deltaOverDx=deltaOverDx,
                inverseTimeSquared=coefficients)



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nx', type=int, default=(32, 64), nargs='+')
    parser.add_argument('--family', default=('slow', 'fast'), choices=('slow', 'fast'), nargs='+')
    parser.add_argument('--xi', type=float, choices=(0., 0.5, 1.), default=0.5)
    parser.add_argument('--aligned-stiffness', action='store_true', help='Measure the stiffness of a straight guide field')
    args = parser.parse_args()
    for nx in args.nx:
        if args.aligned_stiffness:
            print(json.dumps(alignedStiffness(nx)), flush=True)
        else:
            for family in args.family:
                print(json.dumps(diagnose(family, nx, args.xi)), flush=True)
