"""One opt-in CRKSPH setup across cases, checked only during setup."""

from ..configurations.crkSPH import CRKSPHConfig, crkSPHConfigToDict
from ..enumTypes import AdaptiveSupportScheme


# A radius in particle spacings, not a fixed particle count across dimensions.
# Dimensional time bounds, physical sources, resolution and EOS belong to the run.
SIMULATION = dict(kernel='B7', n_h=4., supportMode='KernelMeanSymmetric',
                  integrationScheme='rungeKutta2', gradientMode='Difference',
                  adaptiveDt=True, dt=None, cflFactor=.15,
                  calibrateNormalization=False, densityCorrection=False)


def configureSupport(scheme):
    scheme.adaptiveSupportScheme = AdaptiveSupportScheme.Owen
    scheme.adaptiveSupportCorrections = False


def checkCommonCRK(ctx):
    """Fail on numerical drift, without comparing physical or execution inputs."""
    if not isinstance(ctx.schemeConfig, CRKSPHConfig) or ctx.schemeConfig.commonDefaults is not True:
        raise ValueError('solver.commonDefaults was changed during CRKSPH setup')
    for key, expected in SIMULATION.items():
        if key == 'dt':  # The sampler may have computed a physical timestep.
            continue
        value = getattr(ctx.config, key)
        if key == 'densityCorrection':
            value = value.enabled
        if getattr(value, 'name', value) != expected:
            raise ValueError(f'simulation.{key} conflicts with CRKSPH commonDefaults')
    # Accept an explicitly requested midpoint predictor on this profile.
    # Case hooks must still match the request before and after sampling.
    predictor = ctx.spec.schemeOverrides.get('crkEnergyPredictor', 'raw')
    reference = CRKSPHConfig(commonDefaults=True, crkEnergyPredictor=predictor)
    configureSupport(reference)
    expected = crkSPHConfigToDict(reference)
    actual = crkSPHConfigToDict(ctx.schemeConfig)
    for key in ('adaptiveSupportScheme', 'adaptiveSupportCorrections', 'adaptiveSupportIterations',
                'adaptiveSupportThreshold', 'owenTable', 'owenMaterialWeights',
                'diffusionParams', 'viscositySwitchParams', 'crkViscosityParams',
                'energyScheme', 'compatibleEnergy', 'crkDensityPolicy', 'crkEvolution',
                'crkEnergyPartition', 'crkEnergyPredictor', 'crkViscosityGradient'):
        if actual[key] != expected[key]:
            raise ValueError(f'solver.{key} conflicts with CRKSPH commonDefaults')
