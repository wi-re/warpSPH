"""Run a periodic low-beta magnetosonic wave with RK4 and a VisPy movie."""
import argparse
import math
from pathlib import Path

import torch

from periodic import REFERENCE_CHOICES, withReference
from periodic_stepper import periodicDevice, runPeriodic, savePeriodic
from warpSPH.configurations.spmhd import SPMHDConfig
from warpSPH.modules.eos import idealGasEOS
from warpSPH.sample.spmhdOblique import obliqueSPMHD


def waveMetrics(system, mode, model):
    s = system.state
    pressure = idealGasEOS(None, s.internalEnergies, None, s.densities, model.gamma)[2]
    measured = dict(density=s.densities - 1, pressure=pressure - 1,
                    velocity=s.velocities, field=s.magneticField - mode.backgroundField)
    expected = mode.reference(s.positions, system.t)
    errors = {key: float((values - expected[key]).norm() / expected[key].norm())
              for key, values in measured.items()}
    phase = mode.phase(s.positions, system.t)
    design = torch.stack((phase.cos(), phase.sin(), torch.ones_like(phase)), dim=1)
    # All rows use current positions. Retain the constant term so mean drift
    # cannot be mistaken for fundamental amplitude or phase on a moving lattice.
    longitudinalV = measured['velocity'] @ mode.normal
    values = torch.stack((measured['density'], measured['pressure'], longitudinalV,
                          measured['field'] @ mode.transverse), dim=1)
    coefficients = torch.linalg.lstsq(design, values).solution
    amplitude = coefficients[:2].norm(dim=0)
    expectedAmplitude = phase.new_tensor([mode.densityAmplitude, mode.gamma * mode.densityAmplitude,
                                         mode.speed * mode.densityAmplitude,
                                         float(mode.fieldAmplitude.norm())])
    expectedSign = phase.new_tensor([1, 1, 1, math.copysign(1, float(mode.fieldAmplitude @ mode.transverse))])
    residual = (values - design @ coefficients).square().mean(dim=0).sqrt()
    ratio = amplitude / expectedAmplitude
    # A numerical wave moving more slowly has a positive phase lag.
    lag = torch.atan2(-coefficients[1] * expectedSign, coefficients[0] * expectedSign)
    labels = ('density', 'pressure', 'longitudinalVelocity', 'transverseField')
    return dict(relativeRMS=errors, amplitudeRatio=dict(zip(labels, ratio.tolist())),
                phaseLag=dict(zip(labels, lag.tolist())),
                nonFundamentalRMS=dict(zip(labels, (math.sqrt(2) * residual / expectedAmplitude).tolist())))


def runOblique(family, nx, model, *, exportRoot, dtMax=None, periods=1.,
               plot=True, video=True, progress=True, cudaGraph=False, referenceStress='none',
               velocityAlarmPlotInterval=1, stallProgress=1e-3):
    if model.volumeDensity is not None:
        raise ValueError('Use the vortex example for the volume constraint')
    if model.alphaViscosity or model.alphaResistivity or model.alphaConductivity:
        raise ValueError('The linear oblique control requires zero viscosity and resistivity coefficients and no conductivity')
    if not math.isfinite(periods) or periods <= 0:
        raise ValueError('periods must be finite and positive')
    device = periodicDevice(dtMax, plot, video, cudaGraph)
    system, config, driver, mode = obliqueSPMHD(family, nx, model=model, device=device)
    model = withReference(model, referenceStress, mode.backgroundField.tolist())
    makeFrames = None
    if plot:
        from oblique_plot import ObliqueFrames

        def makeFrames(path):
            return ObliqueFrames(path, nx, mode, model)

    momentumScale = float(system.state.masses.sum() * mode.velocityAmplitude.norm() / math.sqrt(2))
    common = runPeriodic(system, config, driver, model, end=mode.period * periods, dtMax=dtMax,
                         exportRoot=exportRoot, label='oblique SPMHD',
                         sample=lambda state, _time: waveMetrics(state, mode, model),
                         makeFrames=makeFrames, alarmSpeed=100 * float(mode.velocityAmplitude.norm()),
                         cudaGraph=cudaGraph, progress=progress,
                         velocityAlarmPlotInterval=velocityAlarmPlotInterval, stallProgress=stallProgress)
    result = dict(case=family, nx=nx, dim=2, dtype=str(config.dtype), mu=model.mu, gamma=model.gamma,
                  plasmaBeta=1 / 8, wavevector=mode.wavevector.tolist(), field=mode.backgroundField.tolist(),
                  densityAmplitude=mode.densityAmplitude, speed=mode.speed, period=mode.period, periods=periods,
                  tensileCorrection=model.tensileCorrection, cleaningSigma=model.cleaningSigma,
                  wave=common['history'][-1], scaledMomentumDrift=common['momentumDrift'] / momentumScale,
                  relativeMeanFieldDrift=math.dist(common['final']['meanField'], common['initial']['meanField'])
                  / float(mode.backgroundField.norm()))
    result.update(common)
    savePeriodic(Path(exportRoot), result, video=video)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('family', choices=('slow', 'fast'))
    parser.add_argument('--nx', type=int, default=32)
    parser.add_argument('--xi', type=float, choices=(0., 0.5, 1.), default=0.,
                        help='Fraction of the symmetric monopole force subtracted')
    parser.add_argument('--sigma', type=float, help='Omit for ideal, zero for wave transport')
    parser.add_argument('--dt-max', type=float, help='Additional timestep cap in box units')
    parser.add_argument('--periods', type=float, default=1., help='Duration in wave periods')
    parser.add_argument('--reference-stress', choices=REFERENCE_CHOICES, default='none')
    parser.add_argument('--cuda-graph', action='store_true', help='Replay whole RK4 steps on CUDA')
    parser.add_argument('--export-root', type=Path, required=True, help='New directory for this run')
    args = parser.parse_args()
    runOblique(args.family, args.nx, SPMHDConfig(cleaningSigma=args.sigma, tensileCorrection=args.xi),
               dtMax=args.dt_max, periods=args.periods, exportRoot=args.export_root, plot=True,
               cudaGraph=args.cuda_graph, referenceStress=args.reference_stress, video=True,
               progress=True, velocityAlarmPlotInterval=1, stallProgress=1e-3)
