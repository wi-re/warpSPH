"""Run the compact periodically transported MHD vortex with RK4 and a VisPy movie."""
import argparse
from dataclasses import replace
import math
from pathlib import Path

import torch

from periodic import withReference
from periodic_stepper import periodicDevice, runPeriodic, savePeriodic
from vortex_spectrum import LabelVelocitySpectrum
from warpSPH.configurations.spmhd import SPMHDConfig
from warpSPH.modules.eos import idealGasEOS
from warpSPH.modules.spmhd import divergenceB
from warpSPH.sample.spmhdVortex import VORTEX_KERNELS, vortexSPMHD


def vortexMetrics(system, time, config, model, vortex, *, spectrum=None):
    s = system.state
    reference = vortex.reference(s.positions, time)
    pressure = idealGasEOS(None, s.internalEnergies, None, s.densities, model.gamma)[2]
    field = s.magneticField
    volume = s.masses / s.densities
    volumeSum = volume.sum()
    boost = s.positions.new_tensor([vortex.boost, 0., 0.])
    swirl = s.velocities - boost
    exactSwirl = reference['velocity'] - boost
    velocityError = swirl - exactSwirl

    def rms(values):
        squared = values.reshape((len(volume), -1)).square().sum(1)
        return ((volume * squared).sum() / volumeSum).sqrt()

    totalPressure = pressure + field.square().sum(1) / (2 * model.mu)
    metrics = dict(velocityRMS=rms(velocityError) / rms(exactSwirl),
                   fieldRMS=rms(field - reference['field']) / rms(reference['field']),
                   densityRMS=rms(s.densities - reference['density']),
                   gasPressureRMS=rms(pressure - reference['pressure']),
                   totalPressureRMS=rms(totalPressure - 1.),
                   peakSwirlRatio=swirl.norm(dim=1).amax() / vortex.peakSpeed,
                   peakFieldRatio=field.norm(dim=1).amax() / (math.sqrt(model.mu) * vortex.peakSpeed),
                   volumeSum=volumeSum)
    # Use the common comparison length R/2 and continuum peak field
    # sqrt(mu * rho0) times the peak swirl for both kernels.
    scale = s.supports / (2 * math.sqrt(model.mu) * vortex.peakSpeed)
    for symmetric, name in ((False, 'Difference'), (True, 'Symmetric')):
        div = scale * divergenceB(system, config, symmetric=symmetric)
        metrics.update({f'normalized{name}DivBRMS': rms(div),
                        f'normalized{name}DivBMax': div.abs().amax()})
    if spectrum is None:
        spectrum = LabelVelocitySpectrum(config.nx, s.positions.device)
    metrics.update(spectrum.metrics(velocityError, s.UIDs))
    return dict(zip(metrics, torch.stack(tuple(metrics.values())).tolist(), strict=True))


def vortexBudgetMetrics(common, model):
    volumes = [sample['volumeSum'] for sample in common['history']]
    initial, final = common['initial'], common['final']
    volumeChange = volumes[-1] - volumes[0]
    energyChange = final['total'] - initial['total']
    return dict(initialVolume=volumes[0], finalVolume=volumes[-1], volumeChange=volumeChange,
                maxVolumeChange=max(abs(volume - volumes[0]) for volume in volumes),
                energyChange=energyChange, energyVolumePairChange=energyChange + model.referencePressure * volumeChange,
                meanFieldDrift=math.dist(initial['meanField'], final['meanField']))


def runVortex(nx, model=SPMHDConfig(), *, exportRoot, boost=1., referenceStress='none', fixedVolume=False,
              volumeExponent=None, dtMax=None,
              kernel='cubic', verletScale=1.2, plot=True, video=True, progress=True, cudaGraph=False,
              velocityAlarmPlotInterval=1, stallProgress=1e-3):
    if boost not in (0., 1.):
        raise ValueError('The vortex control uses boost 0 or 1')
    if (model.alphaViscosity or model.alphaResistivity or model.alphaConductivity
            or model.cleaningSigma is not None or model.tensileCorrection):
        raise ValueError('The vortex control requires ideal SPMHD without tensile subtraction or cleaning')
    if referenceStress not in ('none', 'gas') or model.usesReferenceStress:
        raise ValueError('Choose none or the unit gas pressure reference through referenceStress')
    if model.volumeDensity is not None:
        raise ValueError('Select the volume constraint through fixedVolume or volumeExponent')
    if sum((fixedVolume, volumeExponent is not None, referenceStress != 'none')) > 1:
        raise ValueError('The vortex accepts one of fixedVolume, volumeExponent or referenceStress')
    if volumeExponent is not None and not 0. < volumeExponent < 1.:
        raise ValueError('volumeExponent must lie strictly between 0 and 1')
    if kernel not in VORTEX_KERNELS:
        raise ValueError('kernel must be cubic or wendland2')
    device = periodicDevice(dtMax, plot, video, cudaGraph)
    exponent = 1. if fixedVolume else volumeExponent
    if exponent is not None:
        model = replace(model, volumeDensity=1., volumeExponent=exponent)
    else:
        model = withReference(model, referenceStress, (0., 0., 0.))
    system, config, driver, vortex = vortexSPMHD(
        nx, model=model, device=device, boost=boost, kernel=VORTEX_KERNELS[kernel], verletScale=verletScale)
    spectrum = LabelVelocitySpectrum(nx, system.state.positions.device)
    makeFrames = None
    if plot:
        from vortex_plot import VortexFrames

        def makeFrames(path):
            return VortexFrames(path, nx, vortex, model)

    def sample(state, time):
        return vortexMetrics(state, time, config, model, vortex, spectrum=spectrum)

    common = runPeriodic(system, config, driver, model, end=1., dtMax=dtMax, exportRoot=exportRoot,
                         label='vortex SPMHD', sample=sample,
                         makeFrames=makeFrames, alarmSpeed=100 * (vortex.boost + vortex.peakSpeed),
                         cudaGraph=cudaGraph, progress=progress,
                         velocityAlarmPlotInterval=velocityAlarmPlotInterval, stallProgress=stallProgress)
    result = dict(case='vortex', nx=nx, dim=2, dtype=str(config.dtype), device=str(config.device),
                  kernel=kernel, mu=model.mu, gamma=model.gamma,
                  boost=vortex.boost, vortexRadius=vortex.radius, idealPeakSpeed=vortex.peakSpeed,
                  tensileCorrection=model.tensileCorrection, cleaningSigma=model.cleaningSigma,
                  alphaViscosity=model.alphaViscosity, alphaResistivity=model.alphaResistivity,
                  alphaConductivity=model.alphaConductivity, volumeDensity=model.volumeDensity,
                  volumeExponent=0. if exponent is None else exponent,
                  verletScale=config.verletScale, labelHighMinWavenumber=nx / 4,
                  vortex=common['history'][-1])
    result.update(common, **vortexBudgetMetrics(common, model))
    savePeriodic(Path(exportRoot), result, video=video)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nx', type=int, default=64)
    parser.add_argument('--kernel', choices=VORTEX_KERNELS, default='cubic', help='Kernel at the same compact support')
    parser.add_argument('--verlet-scale', type=float, default=1.2, help='Verlet search radius in units of kernel support')
    parser.add_argument('--boost', type=float, choices=(0., 1.), default=1.)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument('--reference-stress', choices=('none', 'gas'), default='none')
    variant.add_argument('--fixed-volume', action='store_true', help='Constrain the sum of particle volumes')
    variant.add_argument('--volume-exponent', type=float, help='Partial volume constraint with 0 < χ < 1')
    parser.add_argument('--dt-max', type=float, help='Additional timestep cap in box units')
    parser.add_argument('--cuda-graph', action='store_true', help='Replay whole RK4 steps on CUDA')
    parser.add_argument('--export-root', type=Path, required=True, help='New directory for this run')
    args = parser.parse_args()
    runVortex(args.nx, exportRoot=args.export_root, boost=args.boost, referenceStress=args.reference_stress,
              fixedVolume=args.fixed_volume, volumeExponent=args.volume_exponent, dtMax=args.dt_max,
              kernel=args.kernel, verletScale=args.verlet_scale,
              cudaGraph=args.cuda_graph, plot=True, video=True, progress=True,
              velocityAlarmPlotInterval=1, stallProgress=1e-3)
