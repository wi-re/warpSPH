"""Versioned run documents and a strict, discoverable configuration contract.

This is the shared Python / file / future GUI interface. It resolves values
without sampling particles; prepareContext additionally runs case configuration
and solver validation, still without constructing or advancing the system.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields
from enum import Enum
import json
import math
from pathlib import Path
import subprocess
from typing import Any, Dict, get_args, get_origin, get_type_hints
import warnings

from .case import Case
from .caseSpec import CaseSpec, _FIELD_HELP, _readMapping, enumChoices
from .parameters import Parameter as P

VERSION = 1


def _registeredCase(name):
    from .case import getCase
    try:
        return getCase(name)
    except KeyError:
        from warpSPHCore._backend import BACKEND
        if BACKEND == 'native':
            from ..cases import importCase
            return importCase(name)
        from ..cases import importAll
        importAll()
        return getCase(name)


def _sameValue(left, right):
    if type(left) in (int, float) and type(right) in (int, float):
        return math.isclose(left, right, rel_tol=1e-12, abs_tol=0)
    return left == right


def resolveSimulationChoices(case, spec, explicit=(), *, legacy=False):
    """Resolve driver and case defaults while sparse callers still know their keys.

    In a materialized legacy CaseSpec, a value equal to a CaseSpec or case
    default is treated as inherited. Keyword overrides and versioned
    selections remain explicit even when their value equals a default.
    """
    scheme = spec.scheme or case.scheme
    schemeName = getattr(scheme, 'name', scheme)
    exactDelta = str(schemeName).casefold() == 'artificialcompressible'
    commonCRK = schemeName == 'CRKSPH' and spec.schemeOverrides.get('commonDefaults') is True
    if not exactDelta and not commonCRK and case.resolveSimulation is None:
        return spec

    original = spec
    explicit = set(explicit)
    choices = ('kernel', 'integrationScheme', 'cflFactor', 'dt', 'adaptiveDt')
    if commonCRK:
        from .commonCRK import SIMULATION
        choices = tuple(SIMULATION)
    if legacy:
        if spec.configuration is not None:
            variant = case.variants.get(spec.configuration.get('variant'), {})
            explicit.update(variant.get('simulation', {}))
            explicit.update(spec.configuration.get('simulation', {}))
        defaults = CaseSpec()
        for name in choices:
            value = getattr(spec, name)
            inherited = getattr(defaults, name)
            if value != inherited and value != case.defaults.get(name, inherited):
                explicit.add(name)

    if exactDelta:
        from ..schemes.exactDelta import resolveExactDeltaIntegrator
        method = resolveExactDeltaIntegrator(spec.integrationScheme, 'artificialCompressible',
                                             explicit='integrationScheme' in explicit)
        if method != spec.integrationScheme:
            spec = spec.merged(integrationScheme=method)
    if case.resolveSimulation is not None:
        spec = case.resolveSimulation(spec, explicit)

    if commonCRK:
        for name, expected in SIMULATION.items():
            if name in explicit and not _sameValue(getattr(spec, name), expected):
                raise ValueError(f'simulation.{name} conflicts with CRKSPH commonDefaults (expected {expected!r})')
        spec = spec.merged(**SIMULATION)
    if legacy and spec is not original:
        changed = [name for name in choices
                   if name not in explicit and getattr(spec, name) != getattr(original, name)]
        if changed:
            values = ', '.join(f'{name}={getattr(spec, name)!r}' for name in changed)
            warnings.warn(f'Legacy CaseSpec inherited defaults resolved to {values}. '
                          'Pass choices as run() keyword overrides or use RunConfiguration '
                          'to require a value equal to a default.', stacklevel=2)
    return spec


def parameterApplies(descriptor, spec):
    values = {**spec.params, 'solver.scheme': spec.scheme}
    matches = lambda condition: all(values.get(k) == v for k, v in condition.items())
    return matches(descriptor.appliesWhen or {}) and (
        not descriptor.appliesWhenAny or any(matches(c) for c in descriptor.appliesWhenAny))


def _mapping(value, path):
    if not isinstance(value, dict) or any(not isinstance(k, str) for k in value):
        raise ValueError(f'{path}: expected a mapping with string keys')
    return value


def _keys(value, allowed, path):
    _mapping(value, path)
    unknown = set(value) - set(allowed)
    if unknown:
        raise ValueError(f'{path}: unknown fields {sorted(unknown)}')


def simulationParameters():
    """Use CaseSpec types/help and the actual enum registries, not copied defaults."""
    hints, choices, out = get_type_hints(CaseSpec), enumChoices(), {}
    groups = {
        'discretization': {'nx', 'dim', 'L', 'n_h', 'kernel', 'supportMode', 'gradientMode',
                           'laplacianMode', 'samplingScheme', 'periodic', 'verletScale',
                           'densityCorrection', 'calibrateNormalization'},
        'time': {'dt', 'tLimit', 'adaptiveDt', 'cflFactor', 'minDt', 'maxDt', 'nSteps'},
        'runtime': {'precision', 'device', 'execution', 'cudaGraph', 'pipelineOutputs',
                    'graphMaxParticles', 'iterationChecks', 'krylovCheckEvery', 'neighborOmitI', 'neighborBackend', 'particleOrder', 'coverageRetries'},
    }
    positive = {'nx', 'L', 'n_h', 'tLimit', 'dt', 'cflFactor', 'minDt', 'maxDt',
                'exportInterval', 'plotInterval', 'storeInterval', 'videoFps', 'verletScale',
                'graphMaxParticles', 'krylovCheckEvery'}
    for f in fields(CaseSpec):
        if f.name in ('params', 'scheme', 'schemeOverrides', 'configuration'):
            continue
        annotation = hints[f.name]
        args = get_args(annotation)
        nullable = type(None) in args
        kind = next((a for a in args if a is not type(None)), annotation) if nullable else annotation
        kind = {int: 'integer', float: 'number', bool: 'boolean', str: 'string', dict: 'object'}.get(
            get_origin(kind) or kind)
        if kind is None:
            raise TypeError(f'No configuration descriptor for CaseSpec.{f.name}')
        allowed = tuple(choices.get(f.name, ()))
        if f.name == 'precision':
            from warpSPHBootstrap import PRECISIONS
            allowed = tuple(PRECISIONS)
        if f.name == 'dim':
            allowed = (1, 2, 3)
        if f.name == 'execution':
            from ..configurations.compute import EXECUTION_MODES
            allowed = tuple(EXECUTION_MODES)
        if f.name == 'iterationChecks':
            from ..configurations.compute import CHECK_SCHEDULES
            allowed = tuple(CHECK_SCHEDULES)
        if f.name == 'neighborBackend':
            allowed = ('warp', 'native', 'auto')
        if f.name == 'storeMode':
            allowed = ('states', 'trajectory')
        if f.name == 'plotBackend':
            allowed = ('matplotlib', 'vispy', 'pyVista')
        group = next((g for g, names in groups.items() if f.name in names), 'output')
        out[f.name] = P(kind, _FIELD_HELP.get(f.name, f.name), group,
                        exclusiveMinimum=0 if f.name in positive else None,
                        minimum=0 if f.name in ('nSteps', 'resumeStepOffset', 'coverageRetries') else None,
                        choices=allowed, nullable=nullable)
    return out


def solverParameters(scheme):
    """Curated supported controls, using native solver paths and enum names.

    Only controls consumed by each formulation are exposed. Additional solver
    families can register descriptors without changing the file or browser format.
    """
    from ..configurations.moduleConfigurations.diffusionParameters import (
        ViscosityTerms, BetaMode, VelocityPairPolicy, RiemannSolver, StateLimiter)
    from ..enumTypes import DensityDiffusionScheme, DualDensityModes, ViscositySwitch
    def choice(enum, description, group):
        return P('string', description, group, choices=tuple(m.name for m in enum))
    def positive(description, group='diffusion'):
        return P('number', description, group, minimum=0)
    if scheme == 'SPMHD':
        return {}  # SPMHD controls come from the matched case preset.
    if scheme == 'artificialCompressible':
        return {
            'acParams.cflT': P('number', 'Real-time CFL factor.', 'time', exclusiveMinimum=0, maximum=.4),
            'acParams.cflTau': P('number', 'Pseudo-time CFL factor.', 'pseudoTime', exclusiveMinimum=0),
            'acParams.dtOverDtau': P('number', 'Real/pseudo-time step ratio.', 'pseudoTime', exclusiveMinimum=0),
            'acParams.rkStages': P('integer', 'Pseudo-time Runge-Kutta stage count.', 'pseudoTime', choices=(2, 3, 4)),
            'acParams.epsilonV': P('number', 'Log10 velocity convergence target.', 'convergence', maximum=0),
            'acParams.maxPseudoIterations': P('integer', 'Maximum pseudo-time iterations.', 'convergence', minimum=1),
            'acParams.minPseudoIterations': P('integer', 'Minimum pseudo-time iterations.', 'convergence', minimum=1),
            'acParams.convergenceCheckSchedule': P('string', 'Convergence readback schedule.', 'convergence', choices=('auto', 'every', 'adaptive')),
            'acParams.k2Factor': P('number', 'Pressure-smoothing coefficient factor.', 'diffusion', minimum=0, maximum=.2),
        }
    if scheme in ('iisph', 'dfsph', 'dfsphPredictor', 'dfsphShift'):
        out = {
            'iisph.densitySourcePolicy': P('string', 'Native density constraint.', 'projection', choices=('absolute', 'periodicMeanFree')),
        }
        prefixes = ('iisph',) if scheme == 'iisph' else ('dfsph.density', 'dfsph.divergence')
        for prefix in prefixes:
            out.update({
                prefix+'.minIterations': P('integer', 'Minimum native pressure iterations.', 'projection', minimum=2 if prefix in ('iisph', 'dfsph.density') else 1),
                prefix+'.maxIterations': P('integer', 'Maximum native pressure iterations.', 'projection', minimum=2 if prefix in ('iisph', 'dfsph.density') else 1),
                prefix+'.maxErrorPercent': P('number', 'Native pressure stopping tolerance, percent.', 'projection', minimum=0),
                prefix+'.relaxationFactor': P('number', 'Native Jacobi relaxation.', 'projection', exclusiveMinimum=0, maximum=1),
                prefix+'.clampPressure': P('boolean', 'Use nonnegative native pressure.', 'projection'),
            })
        if scheme != 'iisph':
            out.update({
                'dfsph.warmStart': P('boolean', 'Reuse independent density/divergence pressure impulses.', 'projection'),
                'dfsph.deficiencyGuard': P('boolean', 'Retain native deficient-row stopping policy.', 'projection'),
                'dfsph.weakFactorThreshold': P('number', 'Native unscaled weak-factor cutoff.', 'projection', minimum=0),
                'dfsph.minDivergenceDensityRatio': P('number', 'Native clamped divergence sampling gate.', 'projection', minimum=0, maximum=1),
                'dfsph.pressureBoundary': P('string', 'Native or experimental pressure geometry.', 'boundary', choices=('native', 'band2018')),
            })
        return out
    if scheme in ('MFM', 'MFV'):
        return {
            'materials': P('array', 'Pure-material EOS table; list position is the fluid material ID. Null uses global gamma.',
                'fluid', nullable=True, minItems=1, items=P('object', 'Material description.',
                    properties={'name': P('string', 'Material name.'),
                        'eos': P('object', 'Equation of state.', properties={
                            'type': P('string', 'EOS family.', choices=('idealGas',)),
                            'gamma': P('number', 'Ratio of specific heats.', exclusiveMinimum=1)}, required=('type', 'gamma'))},
                    required=('name', 'eos'))),
            'order': P('integer', 'Spatial reconstruction order.', 'reconstruction', choices=(1, 2)),
            'cfl': P('number', 'Meshless signal timestep CFL factor.', 'time', exclusiveMinimum=0),
            'cflLength': P('string', 'Length used in the CFL estimate.', 'time', choices=('particle', 'support')),
            'temporalScheme': P('string', 'Meshless time advance.', 'time', choices=('auto', 'ssprk', 'hancock', 'kdk')),
            'neighborSkin': P('number', 'Validity-checked neighbor-search skin; 1 rebuilds, >1 caches padded lists and filters current pairs.', 'geometry', minimum=1),
            'closure': P('string', 'Effective-face closure treatment.', 'geometry', choices=('none', 'project')),
        }
    if scheme in ('deltaSPH', 'sun2017DeltaSPH', 'DualSPHysics'):
        from ..enumTypes import PressureForceScheme
        out = {
            'mdbcNoPenShiftMode': P('string', 'Placement of the no-penetration correction.', 'boundary',
                                    choices=('off', 'impulse', 'finalize', 'derivative')),
            'diffusionParams.densityDelta': positive('Density-diffusion strength.'),
            'diffusionParams.viscousTerm': P('string', 'Physical viscosity law.', 'diffusion',
                                            choices=('monaghanGingold', 'morris1997')),
            'diffusionParams.densityDiffusionTerm': choice(DensityDiffusionScheme, 'Density-diffusion formulation.', 'diffusion'),
        }
        if scheme == 'DualSPHysics':
            out['mdbcDensityScheme'] = P('string', 'Sampled wall density law.', 'boundary',
                                         choices=('dualsphysicsOriginal', 'dualsphysicsDBC', 'english2025'))
            out['viscoBoundFactor'] = positive('Multiplier for viscosity from sampled wall neighbours.')
            out['diffusionParams.densityDiffusionTerm'] = P('string', 'DualSPHysics density diffusion.', 'diffusion',
                                                          choices=tuple(mode.name for mode in DualDensityModes))
        if scheme in ('deltaSPH', 'DualSPHysics'):
            out['fluid.eosType'] = P('string', 'Fluid pressure-density relation.', 'fluid',
                                     choices=('isoThermal', 'stiffTait'))
            out['elementMirrorPressure'] = P('boolean', 'Reflected element pressure and continuity pair.', 'boundary')
            out['pressureForceTerm'] = choice(PressureForceScheme, 'Fluid pair pressure operator.', 'pressure')
        return out
    if scheme in ('GSPH', 'InutsukaGSPH'):
        out = {
            'diffusionParams.riemannSolver': choice(RiemannSolver, 'Pair Riemann solver.', 'riemann'),
            'diffusionParams.stateLimiter': choice(StateLimiter, 'Reconstructed-state limiter.', 'reconstruction'),
            'diffusionParams.shockSwitchC': positive('First-order shock-switch coefficient; 0 disables it.', 'reconstruction'),
        }
        if scheme == 'InutsukaGSPH':
            out['diffusionParams.cubicVolume'] = P('boolean', 'Use cubic rather than linear specific-volume interpolation.', 'reconstruction')
        return out
    if scheme == 'PESPH':
        from ..enumTypes import PESPHVariant, AdaptiveSupportScheme
        out = solverParameters('Monaghan')
        for name in ('materials', 'owenTable', 'owenMaterialWeights'):
            out.pop(name)
        out.update({
            'variant': choice(PESPHVariant, 'Integrated thermodynamic variable.', 'fluid'),
            'dissipation': P('boolean', 'Enable AV, conductivity and viscous heating; entropy requires an explicit source policy.', 'diffusion'),
            'entropyHeating': P('string', 'Entropy heat conversion: Guarded default, approximate SwiftLocal, NonlocalPower without conductivity, or experimental energy-conjugate NonlocalThermal.',
                                'diffusion', choices=('Guarded', 'SwiftLocal', 'NonlocalPower', 'NonlocalThermal')),
            'entropyInitialization': P('string', 'Entropy initialization: historical PressureVolume or experimental ThermalEnergy inversion (entropy only, 1 < gamma < 2).',
                                'diffusion', choices=('PressureVolume', 'ThermalEnergy')),
            'adaptiveSupportScheme': P('string', 'Number-density h constraint, or fixed supports.', 'geometry',
                                       choices=('NumberDensity', 'NoScheme')),
            'adaptiveSupportCorrections': P('boolean', 'Grad-h: on for NumberDensity, off for fixed supports.', 'geometry'),
            'adaptiveSupportIterations': P('integer', 'Maximum support iterations.', 'geometry', minimum=1),
            'adaptiveSupportThreshold': P('number', 'Relative support convergence tolerance.', 'geometry', exclusiveMinimum=0),
        })
        return out
    if scheme not in ('CompSPH', 'CRKSPH', 'Monaghan'):
        raise ValueError(f'solver.scheme: no version-{VERSION} configuration contract for {scheme!r}')
    out = {f'diffusionParams.{name}': positive(description) for name, description in {
        'K': 'Overall artificial-viscosity strength.', 'C_l': 'Linear viscosity coefficient.',
        'C_q': 'Quadratic viscosity coefficient.', 'thermalConductivity': 'Overall thermal-conductivity strength.',
        'Cu_l': 'Linear conductivity coefficient.', 'Cu_q': 'Quadratic conductivity coefficient.',
    }.items()}
    out.update({
        'owenTable': P('string', 'Owen support calibration and interpolation.',
            'geometry', choices=('lattice', 'shell', 'hermiteShell')),
        'owenMaterialWeights': P('boolean', 'Weight cross-material Owen moments by physical volume ratio; requires a materials table.',
            'geometry'),
        'materials': P('array', 'Pure-material EOS table; list position is the fluid material ID. Null uses global gamma.',
            'fluid', nullable=True, minItems=1, items=P('object', 'Material description.',
                properties={'name': P('string', 'Material name.'),
                    'eos': P('object', 'Equation of state.', properties={
                        'type': P('string', 'EOS family.', choices=('idealGas',)),
                        'gamma': P('number', 'Ratio of specific heats.', exclusiveMinimum=1)}, required=('type', 'gamma'))},
                required=('name', 'eos'))),
        'diffusionParams.viscosityTerm': P('string', 'Artificial-viscosity formulation.', 'diffusion',
            choices=tuple(term.name for term in ViscosityTerms if term is not ViscosityTerms.Hopkins2015)),
        'diffusionParams.betaMode': choice(BetaMode, 'Quadratic coefficient coupling policy.', 'diffusion'),
        'viscositySwitchParams.scheme': choice(ViscositySwitch, 'Artificial-viscosity switch.', 'viscositySwitch'),
        'viscositySwitchParams.alpha_min': positive('Lower switch coefficient.', 'viscositySwitch'),
        'viscositySwitchParams.alpha_max': positive('Upper switch coefficient.', 'viscositySwitch'),
    })
    # These hosts require Raw; advertising other policies would offer an unusable setting.
    policies = (VelocityPairPolicy.Raw,) if scheme in ('CompSPH', 'CRKSPH') else tuple(VelocityPairPolicy)
    if scheme == 'Monaghan':
        out['diffusionParams.thermalConductivityTerm'] = choice(ViscosityTerms,
            'Thermal-conductivity signal formulation; Hopkins2015 follows Eq. F18 with strength alpha_C.', 'diffusion')
        # PESPH reuses this descriptor set and the same reconstruction inputs.
        out['diffusionParams.correctReconstructionGradient'] = P('boolean',
            'Apply the existing matrix correction to the reconstructed velocity gradient.', 'reconstruction')
    out['diffusionParams.velocityPairPolicy'] = P('string', 'Pair velocity supplied to viscosity.',
                                                 'reconstruction', choices=tuple(m.name for m in policies))
    if scheme == 'CompSPH':
        out['compPairStorage'] = P('string', 'Pair work storage: native recomputation or expanded reference.', 'performance', choices=('expanded','recompute'))
    if scheme == 'CRKSPH':
        out['commonDefaults'] = P('boolean', 'Use the shared CRKSPH discretization and adaptive CFL across cases. Reject conflicting numerical settings.', 'geometry')
        out['crkPairStorage'] = P('string', 'Pair-data storage implementation; default recompute preserves native partition/fresh stages on single-gas eager steps. Walls, materials, experimental policies, AD and graph mode use expanded automatically.', 'compute', choices=('expanded','recompute'))
        out['crkDensityPolicy'] = P('string', 'CRK density sum; material policies are opt-in and retain all-material volume/moment/force support.',
            'fluid', choices=('legacy', 'sameMaterial', 'massReplacement'))
        out['crkEvolution'] = P('string', 'Density/volume scheduling: native summation, experimental current-Spheral stages or paper Eq75/76 stages. Support and pair force remain Warp.',
            'fluid', choices=('summation', 'spheral', 'paper'))
        out['crkViscosityGradient'] = P('string', 'Experimental AV gradient timing; cached requires midpoint integration.',
            'reconstruction', choices=('current', 'cached'))
        out['crkViscosityParams.viscosityKernelScale'] = P('number', 'Experimental Frontiere Q compact-radius/viscous-length ratio; zero keeps native kernel scale.',
            'diffusion', minimum=0)
        out['crkViscosityParams.oneSidedWork'] = P('boolean', 'Experimental one-sided Spheral raw viscous heating.', 'fluid')
        out['crkViscosityParams.monotonePairVelocity'] = P('boolean',
            'Bound the reconstructed normal jump by the sampled jump; prevents reversed artificial-viscosity work.', 'reconstruction')
        out['crkViscosityParams.meanVolumeWeights'] = P('boolean', 'Experimental arithmetic-mean squared pair volumes instead of product.', 'fluid')
        out['crkEnergyPartition'] = P('string', 'Experimental midpoint compatible-work weights.', 'fluid', choices=('native', 'entropy', 'spheral'))
        out['crkEnergyPredictor'] = P('string', 'Experimental midpoint energy predictor.', 'fluid', choices=('raw', 'compatible'))
        out['compatibleEnergy'] = P('boolean', 'Apply the final compatible energy update; false integrates the thermal du/dt directly.', 'fluid')
    return out


def _flatten(data, prefix=''):
    _mapping(data, prefix or 'solver')
    out = {}
    for key, value in data.items():
        path = f'{prefix}.{key}' if prefix else key
        if '.' in key or key.startswith('_'):
            raise ValueError(f'solver.{path}: use nested public parameter names')
        if isinstance(value, dict):
            if not value:
                raise ValueError(f'solver.{path}: empty parameter group')
            out.update(_flatten(value, path))
        else:
            out[path] = value
    return out


def _nested(properties):
    out = {}
    for path, value in properties.items():
        node = out
        parts = path.split('.')
        for name in parts[:-1]:
            node = node.setdefault(name, {'type': 'object', 'additionalProperties': False,
                                          'properties': {}})['properties']
        node[parts[-1]] = value
    return out


def _validateSolver(scheme, values):
    flat, descriptors = _flatten(values), solverParameters(scheme)
    _keys(flat, descriptors, 'solver')
    for path, value in flat.items():
        descriptors[path].validate(value, f'solver.{path}')
    return flat


@dataclass
class RunConfiguration:
    case: str
    simulation: Dict[str, Any] = field(default_factory=dict)
    params: Dict[str, Any] = field(default_factory=dict)
    solver: Dict[str, Any] = field(default_factory=dict)
    variant: str = 'default'
    schemaVersion: int = VERSION

    @classmethod
    def fromDict(cls, data):
        _keys(data, ('schemaVersion', 'case', 'simulation', 'params', 'solver', 'variant'), 'configuration')
        if type(data.get('schemaVersion')) is not int or data['schemaVersion'] != VERSION:
            raise ValueError(f'configuration.schemaVersion: expected {VERSION}')
        if not isinstance(data.get('case'), str) or not data['case']:
            raise ValueError('configuration.case: expected a registered case name')
        if not isinstance(data.get('variant', 'default'), str):
            raise ValueError('configuration.variant: expected a named case variant')
        for name in ('simulation', 'params', 'solver'):
            _mapping(data.get(name, {}), name)
        # Also rejects non-JSON objects and non-finite numbers nested in option dictionaries.
        try:
            json.dumps(data, allow_nan=False)
        except (ValueError, TypeError) as e:
            raise ValueError(f'configuration: values must be finite JSON data: {e}') from e
        return cls(**copy.deepcopy(data))

    @classmethod
    def fromOverrides(cls, case, overrides):
        """Convert sparse runner kwargs, e.g. warpSPHCases RunEntry.caseSpecOverrides().

        RunEntry.variant is a recipe label, not a physical variant identifier;
        it is intentionally not forwarded or guessed here.
        """
        known = {f.name for f in fields(CaseSpec)} - {'configuration'}
        _keys(overrides, known, 'runner overrides')
        values = copy.deepcopy(overrides)
        params = values.pop('params', {})
        solver = values.pop('schemeOverrides', {})
        _mapping(params, 'params')
        _mapping(solver, 'solver')
        if 'scheme' in solver:
            raise ValueError('runner overrides.schemeOverrides: put scheme at the top level')
        solver = {'scheme': values.pop('scheme', None) or case.scheme, **solver}
        document = cls(case.name, simulation=values, params=params, solver=solver)
        document.resolve(case)
        return document

    @classmethod
    def load(cls, path):
        return cls.fromDict(_readMapping(str(path)))

    def toDict(self):
        return copy.deepcopy(dict(schemaVersion=self.schemaVersion, case=self.case, variant=self.variant,
                                  simulation=self.simulation, params=self.params, solver=self.solver))

    def save(self, path):
        _write(path, self.toDict())
        return str(path)

    def resolve(self, case=None):
        # Python construction receives exactly the same structural checks as a file.
        self.fromDict(self.toDict())
        if case is None:
            case = _registeredCase(self.case)
        if case.name != self.case:
            raise ValueError(f'configuration.case: expected {case.name!r}, got {self.case!r}')
        if not case.parameterDefinitions or set(case.params) != set(case.parameterDefinitions):
            raise ValueError(f'configuration.case: {case.name!r} has not completed parameter migration')
        variants = {'default': {}, **case.variants}
        if self.variant not in variants:
            raise ValueError(f'configuration.variant: expected one of {list(variants)}')
        base = CaseSpec(caseName=case.name, scheme=case.scheme, params=copy.deepcopy(case.params)).merged(**copy.deepcopy(case.defaults))
        variant = variants[self.variant]
        _keys(variant, ('simulation', 'params', 'solver'), 'variant')
        simulation = {**variant.get('simulation', {}), **self.simulation}
        params = {**variant.get('params', {}), **self.params}
        # Merge nested numerical overrides without replacing untouched sibling values.
        solver = _merge(variant.get('solver', {}), self.solver)
        scheme = solver.pop('scheme', base.scheme)
        if scheme not in case.supportedSchemes:
            raise ValueError(f'solver.scheme: expected one of {list(case.supportedSchemes)}')
        descriptors = {**simulationParameters(), **case.simulationParameters}
        _keys(simulation, descriptors, 'simulation')
        _keys(params, case.parameterDefinitions, 'params')
        spec = base.merged(**simulation, scheme=scheme, params=params, schemeOverrides=solver, configuration=self.toDict())
        for name, descriptor in descriptors.items():
            if name in simulation and descriptor.readOnly and simulation[name] != getattr(base, name):
                raise ValueError(f'simulation.{name}: read-only; {descriptor.derivation or descriptor.description}')
            descriptor.validate(getattr(spec, name), f'simulation.{name}')
        # Validate raw input before a derivation can do arithmetic with it.
        for name, value in spec.params.items():
            case.parameterDefinitions[name].validate(value, f'params.{name}')
        if case.deriveParameters is not None:
            derived = case.deriveParameters(spec)
            _keys(derived, case.parameterDefinitions, 'derived parameters')
            for name, value in derived.items():
                if name in params and not _sameValue(params[name], value):
                    raise ValueError(f'params.{name}: derived from {case.parameterDefinitions[name].derivation}')
            spec = spec.merged(params=derived)
        for name, value in spec.params.items():
            descriptor = case.parameterDefinitions[name]
            descriptor.validate(value, f'params.{name}')
            if name in params and descriptor.readOnly and not descriptor.derivation and params[name] != base.params.get(name):
                raise ValueError(f'params.{name}: read-only; {descriptor.description}')
            if name in params and value is not None and descriptor.schemes and scheme not in descriptor.schemes:
                raise ValueError(f'params.{name}: not used by {scheme}')
            if name in params and not parameterApplies(descriptor, spec):
                raise ValueError(f'params.{name}: inactive for the selected solver/settings')
        if scheme in ('MFM', 'MFV') and not spec.periodic:
            open_inflow = case.name == 'noh' and spec.params['outerBoundary'] == 'open'
            reflected = spec.params.get('wallRepresentation') == 'reflected'
            if not (open_inflow or reflected):
                raise ValueError('simulation.periodic: MFM/MFV require a periodic domain, open inflow or supported reflected walls')
        if spec.minDt is not None and spec.maxDt is not None and spec.minDt > spec.maxDt:
            raise ValueError('simulation.minDt: must not exceed simulation.maxDt')
        spec = resolveSimulationChoices(case, spec, simulation)
        if case.validateConfiguration is not None:
            case.validateConfiguration(spec)
        _validateSolver(scheme, solver)
        return spec

    def prepare(self, case=None):
        from .runner import prepareContext
        case = case or _registeredCase(self.case)
        ctx = prepareContext(case, self.resolve(case))
        return ctx

    def run(self, case=None):
        from .runner import run
        case = case or _registeredCase(self.case)
        return run(case, self.resolve(case))


def _merge(base, overrides):
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        result[key] = _merge(result.get(key, {}), value) if isinstance(value, dict) else copy.deepcopy(value)
    return result


def _solverEnums():
    from ..configurations.moduleConfigurations.diffusionParameters import (
        ViscosityTerms, BetaMode, VelocityPairPolicy, RiemannSolver, StateLimiter)
    from ..enumTypes import DensityDiffusionScheme, ViscositySwitch, PESPHVariant, AdaptiveSupportScheme, ViscosityTerm, PressureForceScheme
    from ..enumTypes import EquationOfState
    return {'fluid.eosType': EquationOfState, 'pressureForceTerm': PressureForceScheme, 'diffusionParams.viscosityTerm': ViscosityTerms, 'diffusionParams.thermalConductivityTerm': ViscosityTerms, 'diffusionParams.betaMode': BetaMode,
            'diffusionParams.velocityPairPolicy': VelocityPairPolicy, 'diffusionParams.riemannSolver': RiemannSolver,
            'diffusionParams.stateLimiter': StateLimiter, 'diffusionParams.densityDiffusionTerm': DensityDiffusionScheme,
            'diffusionParams.viscousTerm': ViscosityTerm,
            'viscositySwitchParams.scheme': ViscositySwitch, 'variant': PESPHVariant,
            'adaptiveSupportScheme': AdaptiveSupportScheme}


def applySchemeOverrides(ctx):
    """Run after case configuration and before solver validation/system construction."""
    scheme = ctx.scheme.name if isinstance(ctx.scheme, Enum) else ctx.scheme
    flat = _validateSolver(scheme, ctx.spec.schemeOverrides) if ctx.spec.schemeOverrides else {}
    enums = _solverEnums()
    for path, value in flat.items():
        owner = ctx.schemeConfig
        parts = path.split('.')
        for name in parts[:-1]:
            if not hasattr(owner, name):
                raise ValueError(f'solver.{path}: unavailable on {scheme}')
            owner = getattr(owner, name)
        name = parts[-1]
        if not hasattr(owner, name):
            raise ValueError(f'solver.{path}: unavailable on {scheme}')
        old = getattr(owner, name)
        if path == 'materials':
            from ..configurations.moduleConfigurations.materials import normalizeMaterials
            value = normalizeMaterials(value)
        enum = enums.get(path)
        if enum:
            member = enum[value]
            value = member if isinstance(old, Enum) else member.value
        setattr(owner, name, value)
    ac = getattr(ctx.schemeConfig, 'acParams', None)
    if ac is not None and ac.minPseudoIterations > ac.maxPseudoIterations:
        raise ValueError('solver.acParams.minPseudoIterations: must not exceed maxPseudoIterations')
    switch = getattr(ctx.schemeConfig, 'viscositySwitchParams', None)
    if switch is not None and switch.alpha_min > switch.alpha_max:
        raise ValueError('solver.viscositySwitchParams.alpha_min: must not exceed alpha_max')
    surface = _surfaceDetectionStatus(ctx)
    if surface['required']:
        if not ctx.param('freeSurface', True) or not surface['enabled']:
            raise ValueError(f'{ctx.case.name}: exposed liquid requires active free-surface detection')
        if surface['status'] == 'projection-unqualified':
            warnings.warn(f'{ctx.case.name}: {scheme} does not evaluate the configured '
                          'free-surface detector in the projection stage. This setup is '
                          'available for diagnostics and is unqualified for exposed liquid.',
                          RuntimeWarning, stacklevel=2)


def _surfaceDetectionStatus(ctx):
    from ..enumTypes import (WeaklyCompressibleSPHScheme, isArtificialCompressibleScheme,
                             isIncompressibleScheme)
    from ..schemes.builder import buildScheme

    condition = ctx.case.requiresSurfaceDetection
    required = condition(ctx) if callable(condition) else condition
    detector = getattr(ctx.schemeConfig, 'surfaceDetectionConfig', None)
    enabled = detector is not None and bool(detector.active)
    status = 'disabled'
    if enabled:
        status = 'unverified'
        if ctx.stepFunction is buildScheme(ctx.scheme).stepFunction:
            if isIncompressibleScheme(ctx.scheme):
                status = 'projection-unqualified'
            elif isinstance(ctx.scheme, WeaklyCompressibleSPHScheme) or isArtificialCompressibleScheme(ctx.scheme):
                status = 'stage-detector-configured'
    return {'required': required, 'enabled': enabled, 'status': status}


def configurationSchema(case, scheme=None):
    scheme = scheme or case.scheme
    # Includes the migration/completeness checks and authoritative case defaults.
    spec = RunConfiguration(case.name, solver={'scheme': scheme}).resolve(case)
    sim = {**simulationParameters(), **case.simulationParameters}
    from .runner import prepareContext
    ctx = prepareContext(case, spec)
    numerical = {}
    enums = _solverEnums()
    for path, descriptor in solverParameters(scheme).items():
        value = ctx.schemeConfig
        for name in path.split('.'):
            value = getattr(value, name)
        if path in enums:
            value = value.name if isinstance(value, Enum) else enums[path](value).name
        elif path == 'materials':
            from ..configurations.moduleConfigurations.materials import materialsToDict
            value = materialsToDict(value)
        elif descriptor.kind == 'number':
            value = float(value)
        elif descriptor.kind == 'boolean':
            value = bool(value)
        numerical[path] = descriptor.schema(value)
    return {
        '$schema': 'https://json-schema.org/draft/2020-12/schema',
        'title': f'{case.name} run configuration', 'description': case.description,
        'type': 'object', 'additionalProperties': False, 'required': ['schemaVersion', 'case'],
        'properties': {
            'schemaVersion': {'const': VERSION}, 'case': {'const': case.name},
            'variant': {'type': 'string', 'enum': ['default', *case.variants], 'default': 'default'},
            'simulation': {'type': 'object', 'additionalProperties': False,
                           'properties': {n: p.schema(getattr(spec, n)) for n, p in sim.items()}},
            'params': {'type': 'object', 'additionalProperties': False,
                       'properties': {n: p.schema(spec.params[n]) if n in spec.params else p.schema()
                                      for n, p in case.parameterDefinitions.items()}},
            'solver': {'type': 'object', 'additionalProperties': False,
                       'properties': {'scheme': {'const': scheme, 'default': scheme},
                                      **_nested(numerical)}},
        },
        'x-supported-schemes': list(case.supportedSchemes),
        'x-variants': copy.deepcopy(case.variants),
    }


def parameterReference(case, scheme=None):
    schema = configurationSchema(case, scheme)
    lines = [f'# {case.name} configuration', '', case.description, '',
             f"Solver: `{scheme or case.scheme}`.", '',
             'Generated from the runtime parameter contract. Values use the case\'s chosen units.', '',
             '| Parameter | Type | Default | Description |', '|---|---|---|---|']
    def visit(properties, prefix=''):
        for name, item in properties.items():
            path = f'{prefix}.{name}' if prefix else name
            if 'properties' in item:
                visit(item['properties'], path)
            else:
                default = json.dumps(item.get('default', item.get('const'))) if 'default' in item or 'const' in item else 'solver default / unset'
                description = item.get('description', '')
                if item.get('x-applies-when'):
                    description += f" Applies when {item['x-applies-when']}."
                if item.get('x-supported-schemes'):
                    description += f" Used by {', '.join(item['x-supported-schemes'])}."
                if item.get('x-applies-when-any'):
                    description += f" Applies under any of {item['x-applies-when-any']}."
                if item.get('readOnly'):
                    description += ' Read-only.'
                if item.get('x-derived-from'):
                    description += f" Derived from {item['x-derived-from']}."
                if item.get('deprecated'):
                    description += ' Legacy compatibility field.'
                if item.get('x-units'):
                    description += f" Units: {item['x-units']}."
                bounds = {k: item[k] for k in ('minimum', 'exclusiveMinimum', 'maximum', 'exclusiveMaximum', 'minItems', 'maxItems', 'enum') if k in item}
                if bounds:
                    description += f' Constraints: {bounds}.'
                kind = item.get('type', 'constant')
                kind = ' / '.join(kind) if isinstance(kind, list) else kind
                lines.append(f'| `{path}` | {kind} | `{default}` | {description.replace("|", "/")} |')
                if item.get('items', {}).get('properties'):
                    visit(item['items']['properties'], path + '[]')
    visit(schema['properties'])
    return '\n'.join(lines) + '\n'


def executionConfiguration(ctx):
    """Report observed execution separately from the setup request."""
    from ..configurations import graphParticleLimit, requestedExecution
    from ..enumTypes import ArtificialCompressibleSPHScheme

    requested = requestedExecution(ctx.config, ctx.schemeConfig, ctx.spec)
    accepted = ctx.scratch.get('acceptedSteps')
    whole = ctx.scratch.get('stepGraph')
    rhs = getattr(ctx.schemeConfig, '_rhsGraph', None)
    admissionKnown = 'wholeStepGraphBlocker' in ctx.scratch
    zero = 0 if admissionKnown else None
    acceptedReplays = getattr(whole, 'acceptedReplays', zero)
    return {
        'requested': requested,
        'particleCount': ctx.scratch.get('initialParticleCount'),
        'autoParticleLimit': graphParticleLimit(ctx.config, ctx.scheme, ctx.spec.dim, ctx.schemeConfig)
        if requested == 'auto' else None,
        'selected': ctx.scratch.get('execution'),
        'acceptedSteps': accepted,
        'stepTimingScope': ctx.scratch.get('stepTimingScope'),
        'integratorStatusAssessmentEnabled': ctx.scratch.get('assessIntegratorStatus'),
        'wholeStep': {
            'admitted': whole is not None if admissionKnown else None,
            'blockedReason': ctx.scratch.get('wholeStepGraphBlocker'),
            'disabledReason': getattr(whole, 'disabled', None),
            'captures': getattr(whole, 'captures', zero),
            'captureSeconds': getattr(whole, 'captureSeconds', zero),
            'replayLaunches': getattr(whole, 'replays', zero),
            'acceptedReplays': acceptedReplays,
            'acceptedWithoutWholeStepReplay': accepted - acceptedReplays if accepted is not None else None,
            'warmupSteps': getattr(whole, 'warmupSteps', zero),
            'fallbacks': getattr(whole, 'fallbacks', zero),
            'fallbackReasons': dict(getattr(whole, 'fallbackReasons', {})),
        },
        'rhs': {'scope': 'current RHS graph instance', 'captures': rhs.captures,
                'replayCalls': rhs.replays, 'disabledReason': rhs.disabled} if rhs is not None else None,
        'pseudoTime': {
            'validatedGraphObserved': getattr(ctx.schemeConfig, '_acsphGraphValidated', False),
            'disabledReason': getattr(ctx.schemeConfig, '_acsphGraphDisabled', None),
        } if isinstance(ctx.scheme, ArtificialCompressibleSPHScheme) else None,
    }


def resolvedConfiguration(ctx):
    """Actual setup values (before or after sampling), suitable for a run manifest."""
    from ..configurations import configurationToDict
    versions = {}
    import importlib.metadata
    import importlib.util
    for package in ('warpSPH', 'warpSPHCore', 'warpSPHIntegrators'):
        info = {}
        try:
            info['version'] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
        module = importlib.util.find_spec(package)
        if module and module.origin:
            try:
                folder = str(Path(module.origin).parent)
                revision = subprocess.run(['git', '-C', folder, 'rev-parse', 'HEAD'],
                                          capture_output=True, text=True, timeout=3)
                if revision.returncode == 0:
                    info['commit'] = revision.stdout.strip()
                    dirty = subprocess.run(['git', '-C', folder, 'status', '--porcelain'],
                                           capture_output=True, text=True, timeout=3)
                    info['dirty'] = bool(dirty.stdout.strip())
            except (OSError, subprocess.TimeoutExpired):
                pass
        if info:
            versions[package] = info
    return {'schemaVersion': VERSION, 'case': ctx.case.name,
            'requested': ctx.spec.configuration,
            'spec': ctx.spec.toDict(), 'simulationConfig': configurationToDict(ctx.config),
            'integrator': {'identifier': ctx.integrator.identifier.name, 'name': ctx.integrator.name},
            'solverConfig': ctx.exportFunction(ctx.schemeConfig), 'versions': versions,
            'execution': executionConfiguration(ctx),
            'surfaceDetection': _surfaceDetectionStatus(ctx),
            **({'timestepPolicy': ctx.scratch['timestepPolicy']} if 'timestepPolicy' in ctx.scratch else {}),
            'stage': 'setup (no particle sampling)' if 'initialParticleCount' not in ctx.scratch else 'initialized'}


def _write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in ('.yaml', '.yml'):
        import yaml
        path.write_text(yaml.safe_dump(data, sort_keys=False))
    else:
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def configurationCatalogue(cases=None):
    """List contract coverage without constructing a context or sampling particles."""
    if cases is None:
        from ..cases import importAll
        from .case import getCase, listCases
        importAll()
        cases = [getCase(name) for name in listCases()]
    entries = []
    for case in sorted(cases, key=lambda c: c.name):
        missing = sorted(set(case.params) - set(case.parameterDefinitions))
        stale = sorted(set(case.parameterDefinitions) - set(case.params))
        ready = bool(case.parameterDefinitions) and not missing and not stale and bool(case.supportedSchemes)
        status = 'ready' if ready else 'unmigrated'
        error = None
        if ready:
            try:
                RunConfiguration(case.name).resolve(case)
            except (ValueError, TypeError) as failure:
                status, error = 'invalid', str(failure)
        entries.append({'id': case.name, 'description': case.description,
                        'status': status, 'error': error,
                        'parameterCount': len(case.params), 'missingParameters': missing,
                        'staleParameters': stale, 'schemes': list(case.supportedSchemes),
                        'variants': ['default', *case.variants]})
    return {'schemaVersion': VERSION, 'cases': entries}
