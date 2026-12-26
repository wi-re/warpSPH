"""Normal runner declarations for the matched SPMHD case families."""
from dataclasses import replace
from functools import partial
from math import isfinite

from ...configurations.spmhd import PHANTOM_SEED_CASES, spmhdDomain
from ...configurations.spmhdPresets import LINE, PLANE, VOLUME, configuration, withCourant
from ...initializers.spmhd import buildSPMHD
from ...runner import Case, Parameter, registerCase
from ..common.magnetic import setupPlot, updatePlot, viewerFields
from ._families import FAMILIES


def _planeFamily(deck):
    if deck.equilibrium is not None:
        return 'spmhdEquilibrium'
    if deck.ohmicEta is not None:
        return 'spmhdOhmic'
    if deck.contact:
        return 'spmhdContact'
    return {
        'mshk1-2d': 'spmhdBrioWu2d',
        'mstable': 'spmhdAlfven',
        'morstang': 'spmhdOrszagTang',
        'mrotor': 'spmhdRotor',
        'mblast': 'spmhdBlast',
        'msheet': 'spmhdCurrentSheet',
        'jadvect': 'spmhdCurrentLoop',
        'kh': 'spmhdLayer',
    }[deck.key]


_PRESET_FAMILIES = {
    **dict.fromkeys(LINE, 'spmhdShockTube'),
    **{name: _planeFamily(deck) for name, deck in PLANE.items()},
    **{name: 'spmhdSeed' if name in PHANTOM_SEED_CASES else 'spmhdPhantomWave' for name in VOLUME},
}


def _presetConfig(spec, family, default):
    preset = spec.param('preset', default)
    if _PRESET_FAMILIES.get(preset) != family:
        raise ValueError(f'params.preset: {preset!r} does not belong to {family}')
    return withCourant(configuration(preset, spec.param('cleanSigma')), spec.param('courant'))


def _presetSimulation(config):
    length = config.xmax[0] - config.xmin[0]
    kernel = 'QuinticSpline' if config.ikernel == 3 else 'CubicSpline'
    return dict(dim=config.dim, L=length, nx=round(length/config.psep), periodic=all(config.periodic),
                n_h=config.hfact*config.radius, kernel=kernel, cflFactor=config.courantFactor)


def _resolveSimulation(spec, explicit, *, family, default):
    scheme = getattr(spec.scheme, 'name', spec.scheme)
    if scheme is not None and scheme.casefold() != 'spmhd':
        raise ValueError('solver.scheme: SPMHD cases require the SPMHD scheme')
    if 'integrationScheme' in explicit and spec.integrationScheme != 'leapFrog':
        raise ValueError('simulation.integrationScheme: SPMHD requires leapFrog')
    if spec.dt is not None or not spec.adaptiveDt:
        raise ValueError('SPMHD requires the adaptive release clock')
    config = _presetConfig(spec, family, default)
    simulation = _presetSimulation(config)
    for name, value in simulation.items():
        if name in explicit and getattr(spec, name) != value:
            raise ValueError(f'simulation.{name}: select a matching SPMHD preset')
    if spec.tLimit is None:
        simulation['tLimit'] = config.endTime
    elif not isfinite(spec.tLimit) or spec.tLimit <= 0.:
        raise ValueError('simulation.tLimit: must be finite and positive')
    return spec.merged(**simulation, integrationScheme='leapFrog')


def _configureScheme(ctx):
    config = _presetConfig(ctx.spec, ctx.case.name, ctx.case.params['preset'])
    if config.endTime != ctx.spec.tLimit:
        config = replace(config, endTime=ctx.spec.tLimit)
    ctx.schemeConfig = config
    ctx.config.domain = spmhdDomain(config, device=ctx.device, dtype=ctx.dtype)
    ctx.config.dx = config.psep
    # Preserve release-specific alarm scales even for initially static states.
    if config.phantom:
        ctx.velocityScale = .1 if config.case.startswith(('alfven', 'seed')) else .00025
    else:
        scale = .1 if config.case == 'mstable' else 1.5
        ctx.velocityScale = max(config.vxLeft, -config.vxRight, scale)
    ctx.velocityScaleSource = 'SPMHD preset'


def _buildSystem(ctx):
    return buildSPMHD(ctx.schemeConfig, device=ctx.device, domain=ctx.config.domain)


def _diagnostics(ctx, system):
    """Reuse safety reductions from the accepted step, including the initial state."""
    decision = ctx.scratch['stepObservation']
    return {name: decision[name] for name in ('minDensity', 'minPressure', 'minEnergy')}


def _extraData(ctx, system):
    return {'spmhdPreset': ctx.param('preset', ctx.case.params['preset'])}


def _declareCase(name, default, description):
    presets = tuple(preset for preset, family in _PRESET_FAMILIES.items() if family == name)
    return registerCase(Case(
        name=name,
        scheme='SPMHD',
        supportedSchemes=('SPMHD',),
        description=description,
        configureScheme=_configureScheme,
        buildSystem=_buildSystem,
        resolveSimulation=partial(_resolveSimulation, family=name, default=default),
        setupPlot=setupPlot,
        updatePlot=updatePlot,
        viewerFields=viewerFields,
        extraData=_extraData,
        diagnostics=_diagnostics,
        extraFields=('internalEnergies', 'supports', 'field', 'cleaning'),
        defaults=dict(
            **_presetSimulation(configuration(default)),
            tLimit=None,
            precision='float64',
            device='cuda',
            integrationScheme='leapFrog',
            execution='graph',
            plotBackend='vispy',
            videoFps=8,
            videoGif=False,
            stallProgress=1e-3,
            velocityAlarmPlotInterval=1,
        ),
        params=dict(preset=default, cleanSigma=None, courant=None),
        parameterDefinitions={
            'preset': Parameter('string', f'Matched preset, one of {", ".join(presets)}.', choices=presets),
            'cleanSigma': Parameter('number', 'Override constrained-cleaning damping on compatible presets.',
                                    nullable=True, minimum=0.),
            'courant': Parameter('number', 'Courant override for the seeded longitudinal controls.',
                                 nullable=True, choices=(.15, .3)),
        },
        simulationParameters={
            'tLimit': Parameter('number', 'End time. Null uses the selected preset’s end time.',
                                'time', nullable=True, exclusiveMinimum=0.),
        },
        variants={preset: {'params': {'preset': preset}} for preset in presets},
    ))


_CASES = {name: _declareCase(name, *entry) for name, entry in FAMILIES.items()}


def caseForPreset(preset):
    """Return the registered case family for a preset; pass the preset as a run parameter."""
    try:
        return _CASES[_PRESET_FAMILIES[preset]]
    except KeyError:
        raise KeyError(f'Unknown SPMHD preset {preset!r}') from None
