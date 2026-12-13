"""`WeaklyCompressibleSPHConfig`, the scheme config for delta-SPH / weakly
compressible SPH (`schemes/weaklyCompressible/deltaSPH.py`, `modules/timestep/weaklyCompressible.py`,
`modules/mdbc/velocity.py`), registered in the delta-SPH `SchemeBundle` in
`schemes/builder.py`. Same field set as `IncompressibleSPHConfig` minus
`solverConfig` (no pressure solver here): fluid properties, adaptive support,
diffusion, viscosity switch, boundary conditions, delta-SPH shifting,
`regions`, surface detection, and gravity. Rigid bodies belong to the
particle state. Unlike `IncompressibleSPHConfig`'s round-trip pair,
`weaklyCompressibleConfigToDict`/`dictToWeaklyCompressibleConfig` serialize
`regions`.
"""

__all__ = ['WeaklyCompressibleSPHConfig', 'Sun2017DeltaSPHConfig', 'DualSPHysicsConfig', 'weaklyCompressibleConfigToDict', 'dictToWeaklyCompressibleConfig']

# from ..system import CompressibleSystem, CompressibleSystemUpdate
# from ..config import SimulationConfig
import torch

# from ..modules import *
from warpSPHCore import *

from dataclasses import dataclass, field, replace
from typing import Optional
from ..enumTypes import AdaptiveSupportScheme, ViscositySwitch, EquationOfState

from .moduleConfigurations.diffusionParameters import DiffusionParameters, buildDefaultDiffusionParamsCompressibleSPH, diffusionParamsToDict, dictToDiffusionParams
from .moduleConfigurations.viscositySwitchParameters import ViscositySwitchConfig, viscositySwitchConfigToDict, dictToViscositySwitchConfig




from .moduleConfigurations.boundaryConditions import BoundaryCondition, BoundaryConditionType, boundaryConditionToDict, dictToBoundaryCondition
from typing import List


from dataclasses import dataclass, field
from typing import Optional
from enum import Enum

from .region import RegionType, ParticleRegion

from .moduleConfigurations.surfaceDetection import SurfaceDetectionConfig, buildDefaultSurfaceDetectionConfig
from .moduleConfigurations import *
from .moduleConfigurations.shifting import shiftPropertiesToDict, dictToShiftProperties
from ..enumTypes import *

@dataclass
class WeaklyCompressibleSPHConfig:
    fluid: fluidProperties = field(default_factory=buildDefaultFluidProperties, metadata={"description": "Fluid properties for the weakly compressible SPH simulation"})

    adaptiveSupportScheme: AdaptiveSupportScheme = field(default=AdaptiveSupportScheme.NoScheme, metadata={'description': 'Adaptive support scheme to use'})
    adaptiveSupportIterations: int = field(default=1, metadata={'description': 'Number of iterations for adaptive support scheme'})
    adaptiveSupportThreshold: float = field(default=1e-3, metadata={'description': 'Threshold for adaptive support scheme'})
    adaptiveSupportCorrections: bool = field(default=True, metadata={'description': 'Whether to apply corrections in the adaptive support scheme (grad-H terms)'})


    diffusionParams: WeaklyCompressibleDiffusionParams = field(default_factory=buildDefaultDiffusionParamsWeaklyCompressibleSPH, metadata={'description': 'Diffusion parameters for the weakly compressible SPH simulation'})

    # Sun et al. 2017 Sec. 2 (Antuono/Jameson technique): the delta-SPH
    # diffusive terms (density diffusion + artificial viscosity) are evaluated
    # ONCE per real step, at the committed t^n state, and held fixed across
    # every RK4 sub-stage rather than recomputed fresh at each stage's
    # (intermediate, possibly wildly different during a violent event) state.
    # False (default) leaves every existing case's behaviour unchanged --
    # `schemes/weaklyCompressible/deltaSPH.py` recomputes fresh every stage as it always has.
    # `DELTASPH_VALIDATION_PLAN.md` Part 1 flagged this as a known deviation
    # from Sun 2017; Part 5.1's Marrone dam-break investigation is the first
    # case to actually exercise the flag. Only meaningful with a multi-stage
    # RK integrator (`integrationScheme=rungeKutta4` etc.) -- a no-op under
    # any single-evaluation scheme (forwardEuler/semiImplicitEuler), since
    # there is only one stage to freeze against.
    freezeDiffusionAcrossStages: bool = field(default=False, metadata={'description': "Freeze delta-SPH's diffusive terms across RK sub-stages (Sun et al. 2017 Sec. 2), re-evaluating once per real step instead of once per stage"})
    freezeSurfaceMaskAcrossStages: bool = field(default=False, metadata={'description': "Reuse the first stage's free-surface mask (the Antuono pressure switch's input) at the later stages of a step (OPEN_PROBLEMS.md §1 step 1)"})
    surfaceMaskDiagnostics: bool = field(default=False, metadata={'description': "Count surface-mask flips per step (within a step, and step to step) into schemeConfig._surfaceMaskStats; eager only"})

    #: Lone fluid particles (no fluid neighbour in the support; wall rows may
    #: be present) get `rho = rho0` (p = 0) at the end of every step. A lone
    #: particle's continuity and DDT sums have no fluid pair to relax against,
    #: so it otherwise carries the density it had when it lost contact (or
    #: books a wall separation as a deficit) and releases it as a kick on the
    #: next contact (MDBC_CONTACT_LINE_PLAN.md §11-12). Physical reading: its
    #: mass is unchanged, a low density means the parcel is smeared out, and
    #: surface tension would pull it back into a compact blob at rest. Default
    #: off; diagnostic until validated.
    timeCentredContinuity: bool = field(default=True, metadata={'description': "Default on since 2026-09-29 (CEILING_STICKING_PLAN.md §7.2). Density as a drift field (warpSPHIntegrators/drift.py): under the Verlet-family integrators (symplecticEuler, velocityVerlet, leapFrog, semiImplicitEuler, pefrl, vefrl) the continuity rate -rho div v is advanced with the drifts, i.e. with the velocity the positions move with, instead of alongside the kicks. symplecticEuler then advances rho with (v^n + v^{n+1})/2 instead of the predictor velocity: the (rho, v) pair becomes Stormer-Verlet (|lambda| = 1 for omega dt < 2) instead of explicit midpoint (|lambda|^2 = 1 + (omega dt)^4/4, growth at any dt). RK integrators are unaffected. CEILING_STICKING_PLAN.md sections 3 and 6"})
    loneDensityReset: bool = field(default=False, metadata={'description': 'rho = rho0 on fluid rows with no fluid neighbour, every step'})
    #: english2025 mDBC: extrapolate the hydrostatic increment ghost -> wall
    #: one-sided, `P_b = P_g + max(0, rho0 (g - a_b) . relPos)` (SPHinXsys,
    #: Zhang et al. 2023 Eq. 2.11): a wall below the fluid gets the column's
    #: extra weight, a wall above it (a ceiling) gets nothing instead of
    #: tension. The two-sided term assumes a continuous column between ghost
    #: and wall, which a lone particle or thin film under a ceiling is not
    #: (MDBC_CONTACT_LINE_PLAN.md §12). Default off; diagnostic until validated.
    mdbcOneSidedHydrostatic: bool = field(default=False, metadata={'description': 'english2025: max(0, .) on the ghost-to-wall hydrostatic increment'})
    viscositySwitchParams: ViscositySwitchConfig = field(default_factory=ViscositySwitchConfig)

    schemeName: str = field(default='Compressible SPH', metadata={'description': 'Name of the compressible SPH scheme to use'})

    boundaryConditions: List[BoundaryCondition] = field(default_factory=list, metadata={'description': 'List of boundary conditions to apply in the simulation'})

    dt_viscosityConstraint: bool = field(default=True, metadata={'description': 'Whether to apply viscosity constraint in timestep computation'})
    dt_accelerationConstraint: bool = field(default=True, metadata={'description': 'Whether to apply acceleration constraint in timestep computation'})
    dt_acousticConstraint: bool = field(default=True, metadata={'description': 'Whether to apply acoustic constraint in timestep computation'})
    elementMirrorPressure: bool = field(default=False, metadata={'description': 'Pair the summed fluid pressure with reflected element pressure and normal continuity'})
    pressureForceTerm: PressureForceScheme = field(default=PressureForceScheme.Antuono, metadata={'description': 'Pressure force term to use'})
    #: Apply the same kernel-gradient renormalization matrix `deltaSPH.py`
    #: already computes for `gradRhoL` (`detectFreeSurface`'s per-particle
    #: covariance fit) to the pressure-force gradient too, but only where a
    #: per-particle kernel-completeness (Shepard-sum) gate says the local
    #: neighbourhood is complete AND the particle is not flagged free-surface
    #: -- everywhere else (including every free-surface particle) the raw,
    #: unrenormalized gradient is used, unchanged from the `False` behaviour.
    #: False (default) leaves every existing case unchanged.
    #:
    #: `DELTASPH_VALIDATION_PLAN.md` 5.14/5.15/5.17/5.19-5.22: the Antuono
    #: (`sun2018` Eq. 9) pressure switch's symmetric branch is a real,
    #: nonzero force at any truncated/disordered kernel support even for a
    #: uniform pressure field, because the raw `Sum_j V_j grad_i W_ij` is
    #: only ~0 for a complete, regular neighbourhood -- exactly what a
    #: renormalized gradient is meant to restore. Neither PST, the DDT
    #: renormalization, nor either dissipation term fixed it (5.20-5.22).
    #: 5.23's first attempt applied the renormalization unconditionally and
    #: made the peak 8.8x WORSE -- `Li` comes from a covariance fit that is
    #: itself most ill-conditioned exactly in the sparse/disordered
    #: neighbourhoods where the artifact lives, so an ungated renormalization
    #: amplifies noise there rather than correcting it. 5.32 traced what
    #: DualSPHysics' own production advanced-shifting extension does instead
    #: -- gate on kernel-sum completeness (`poup1>0.95`) and bulk
    #: classification, falling back to the raw gradient everywhere else --
    #: and this flag now reproduces exactly that gate (`schemes/weaklyCompressible/deltaSPH.py`
    #: step 13), rather than applying `Li` unconditionally.
    pressureForceRenormalized: bool = field(default=False, metadata={'description': 'Apply gradient renormalization to the pressure-force kernel gradient, gated on kernel-sum completeness and bulk classification (DualSPHysics-style)'})

    #: Where (and whether) the mDBC no-penetration correction is applied.
    #:
    #: * ``'derivative'`` -- the historical placement: `deltaSPH_step` folds
    #:   `nopenshift / config.dt` into `dvdt` alongside pressure/gravity/
    #:   viscosity, so it is re-evaluated at every RK sub-stage and goes
    #:   through the stage weighting.
    #: * ``'finalize'`` -- DualSPHysics' placement: applied **once per step**
    #:   in `WeaklyCompressibleSystem.finalize`, after the particle shift,
    #:   as a post-integration *velocity replacement*
    #:   (`v = v^n + nopenshift`, displacement recomputed from it) rather than
    #:   a force. See `JSphGpuSimple_ker.cu`'s `MDBC2_NoPen` blocks. Discards
    #:   the step's pressure braking on the corrected component while rho keeps
    #:   the compression: an energy source at wall contacts
    #:   (`CEILING_STICKING_PLAN.md` §7.1).
    #: * ``'impulse'`` (default) -- the same correction once per step, added to
    #:   the *integrated* velocity as a restitution impulse (x and rho left as
    #:   integrated); never adds kinetic energy (§7.1).
    #: * ``'off'`` -- not applied at all. DualSPHysics itself gates the term on
    #:   `SlipMode >= SLIP_NoSlip` and makes it opt-in, i.e. it is **never**
    #:   applied under free slip -- which is what Marrone 2011 Sec. 3
    #:   specifies. diffSPH disables its equivalent outright (`/ dt * 0`).
    #:
    #: `DELTASPH_VALIDATION_PLAN.md` 5.9.
    mdbcNoPenShiftMode: str = field(default='impulse', metadata={'description': "Where the mDBC no-penetration correction is applied: 'impulse' (default since 2026-09-29, CEILING_STICKING_PLAN.md §7.2; once per step, added to the integrated velocity as a contact impulse, x and rho left as integrated: restitution e = 1 - factor, never adds kinetic energy; the replacement discards the step's pressure impulse on the corrected component while rho keeps the compression, which pumps a lone wall rider's contact ringing -- CEILING_STICKING_PLAN.md §7), 'finalize' (the previous default, 2026-09-12 to 09-29; once per step, DualSPHysics-style velocity replacement v = v^n + shift), 'derivative' (summed into dvdt, historical), or 'off'. 'derivative' can only *oppose* an into-wall velocity, never replace it, so a particle grazing a wall keeps its normal velocity indefinitely while the correction cancels the displacement; the continuity equation then integrates that phantom velocity into a density collapse. Root cause of the sloshingTank divergence at t = 4.57 s -- measured rho 0.995 -> 0.60 on one particle pinned at the ceiling, fixed by the once-per-step placement ('finalize', and 'impulse' after it; DELTASPH_VALIDATION_PLAN.md 5.13(c))."})

    shiftProperties: ShiftProperties = field(default_factory=buildDefaultShiftProperties, metadata={'description': 'Properties for the delta-SPH shift'})

    regions: List[ParticleRegion] = field(default_factory=list, metadata={'description': 'List of particle regions in the simulation'})

    surfaceDetectionConfig: SurfaceDetectionConfig = field(default_factory=buildDefaultSurfaceDetectionConfig, metadata={'description': 'Configuration for surface detection module'})

    gravityConfig: gravityConfiguration = field(default_factory=buildDefaultGravityConfiguration, metadata={'description': 'Configuration for gravity module'})

    bandwith: float = field(default=10.0, metadata={'description': 'Bandwith for the divergence-free noise sampling module'})

    #: Which mDBC wall-density extrapolation `schemes/weaklyCompressible/deltaSPH.py` calls.
    #: `'ramped'` (default): `density2025.py`'s `computeMdbcDensity` --
    #: English et al. 2022 Eq. (12) ghost-node extrapolation, smoothly
    #: ramped down to a 0th-order Shepard fallback on `numNeighbors`/
    #: `|det(A_g)|`, clamped to `>= rho0` on the fallback share only.
    #: `'band'`: `densityBand.py`'s `computeMdbcDensityBand` -- Band et al.
    #: 2018-style fit directly at the boundary particle with a centroid-
    #: decoupled, Tikhonov-damped gradient block, UNCLAMPED. Prototyped in
    #: `scripts/probe_bandMlsPressureBoundary.py` against the "few particle
    #: large sheet" open item (DELTASPH_VALIDATION_PLAN.md); validate against
    #: the Marrone dam break before trusting it beyond that.
    mdbcDensityScheme: str = field(default='english2025', metadata={'description': "mDBC wall-density reconstruction: 'english2025' uses the matrix-corrected ghost value and pressure cloning with a Shepard fallback, 'ramped' extrapolates the fitted density gradient, and 'band' uses the Band et al. fit"})

def _buildSun2017ShiftProperties() -> ShiftProperties:
    props = buildDefaultShiftProperties()
    props.sun2017Eq7Shift = True
    return props


def _buildSun2017DiffusionParams() -> WeaklyCompressibleDiffusionParams:
    params = buildDefaultDiffusionParamsWeaklyCompressibleSPH()
    params.densityDiffusionTerm = DensityDiffusionScheme.deltaSPH
    params.approachOnly = False
    return params


@dataclass
class Sun2017DeltaSPHConfig(WeaklyCompressibleSPHConfig):
    """Sun et al. (2017) single-resolution δ⁺-SPH in the shared δ-SPH step.

    The wake selects Wendland C2 and defaults to RK4 with frozen dissipation.
    Its symplectic Euler option reevaluates dissipation at each RHS stage.
    The pressure sum, renormalized density diffusion, and shifting follow
    Eqs. (1), (4), and (7). Viscosity uses the no-slip mirror.
    """
    freezeDiffusionAcrossStages: bool = True
    pressureForceTerm: PressureForceScheme = PressureForceScheme.nonConservative  # p_j + p_i
    mdbcNoPenShiftMode: str = 'off'
    diffusionParams: WeaklyCompressibleDiffusionParams = field(default_factory=_buildSun2017DiffusionParams)
    shiftProperties: ShiftProperties = field(default_factory=_buildSun2017ShiftProperties)

    def validate(self, config):
        from warpSPHCore._backend import BACKEND

        if BACKEND != 'warp':
            raise NotImplementedError('The Sun 2017 scheme requires Warp')


@dataclass
class DualSPHysicsConfig(WeaklyCompressibleSPHConfig):
    """Partial single-phase, fixed-resolution mDBC replica; see DUALSPHYSICS_PLAN.md."""
    schemeName: str = 'DualSPHysics'
    viscoBoundFactor: float = 1.0
    mdbcDensityScheme: str = 'dualsphysicsOriginal'
    mdbcNoPenShiftMode: str = 'off'
    shiftProperties: ShiftProperties = field(default_factory=lambda: replace(buildDefaultShiftProperties(), active=False))
    pressureForceTerm: PressureForceScheme = PressureForceScheme.nonConservative
    fluid: fluidProperties = field(default_factory=lambda: fluidProperties(eosType=EquationOfState.stiffTait))
    timeCentredContinuity: bool = False
    diffusionParams: WeaklyCompressibleDiffusionParams = field(
        default_factory=lambda: WeaklyCompressibleDiffusionParams(
            densityDiffusionTerm=DensityDiffusionScheme.dualsphysicsDDT1))

    def validate(self, config):
        from warpSPHCore._backend import BACKEND
        from ..native import backend
        if BACKEND != 'warp' or backend() != 'warp':
            raise NotImplementedError('The DualSPHysics scheme requires Warp')
        from warpSPHIntegrators.schemes import IntegrationSchemeType
        if config.integrationScheme != IntegrationSchemeType.symplecticEuler:
            raise ValueError('DualSPHysics density correction requires the symplectic predictor and corrector')
        if self.timeCentredContinuity:
            raise ValueError('DualSPHysics Symplectic uses the complete midpoint density rate')
        if config.kernel not in (KernelFunctions.Wendland2, KernelFunctions.CubicSpline):
            raise NotImplementedError('DualSPHysics 5.4 uses Wendland C2 or cubic spline')
        if self.adaptiveSupportScheme != AdaptiveSupportScheme.NoScheme:
            raise NotImplementedError('DualSPHysics DDT1 currently supports fixed resolution')
        if self.diffusionParams.densityDiffusionTerm != DensityDiffusionScheme.dualsphysicsDDT1:
            raise NotImplementedError('The DualSPHysics scheme currently implements density diffusion mode 1')


from typing import Dict, Any


def weaklyCompressibleConfigToDict(config: WeaklyCompressibleSPHConfig) -> Dict[str, Any]:
    return {
        'eosType': config.fluid.eosType.name,
        'restDensity': config.fluid.restDensity,
        'polytropicExponent': config.fluid.polytropicExponent,
        'kappa': config.fluid.kappa,
        'gas_constant': config.fluid.gas_constant,
        'molarMass': config.fluid.molarMass,
        'fixedSoundSpeed': config.fluid.fixedSoundSpeed if not isinstance(config.fluid.fixedSoundSpeed, torch.Tensor) else config.fluid.fixedSoundSpeed.detach().cpu().item(),

        'adaptiveSupportScheme': config.adaptiveSupportScheme.name,
        'adaptiveSupportIterations': config.adaptiveSupportIterations,
        'adaptiveSupportThreshold': config.adaptiveSupportThreshold,
        'adaptiveSupportCorrections': config.adaptiveSupportCorrections,
        'diffusionParams': wcDiffusionParamsToDict(config.diffusionParams),
        'viscositySwitchParams': viscositySwitchConfigToDict(config.viscositySwitchParams),
        'schemeName': config.schemeName,
        **({'viscoBoundFactor': config.viscoBoundFactor} if isinstance(config, DualSPHysicsConfig) else {}),
        'boundaryConditions': [boundaryConditionToDict(bc) for bc in config.boundaryConditions],
        'dt_viscosityConstraint': config.dt_viscosityConstraint,
        'dt_accelerationConstraint': config.dt_accelerationConstraint,
        'dt_acousticConstraint': config.dt_acousticConstraint,
        'bandwith': config.bandwith,

        'pressureForceTerm': config.pressureForceTerm.name,
        'elementMirrorPressure': config.elementMirrorPressure,
        'pressureForceRenormalized': config.pressureForceRenormalized,
        'shiftProperties': shiftPropertiesToDict(config.shiftProperties),
        'surfaceDetectionConfig': {
            'active': config.surfaceDetectionConfig.active,
            'colorFieldThreshold': config.surfaceDetectionConfig.colorFieldThreshold,
            'colorFieldGradThreshold': config.surfaceDetectionConfig.colorFieldGradThreshold,
            'barecascoThreshold': config.surfaceDetectionConfig.barecascoThreshold,
            'expansionIterations': config.surfaceDetectionConfig.expansionIterations,
            'flagIsolated': config.surfaceDetectionConfig.flagIsolated,
            'scheme': config.surfaceDetectionConfig.scheme.name,
            'normalSource': config.surfaceDetectionConfig.normalSource.name,
        },
        'gravityConfig': gravityConfigurationToDict(config.gravityConfig),
        'regions': [region.toDict() for region in config.regions],
        'freezeDiffusionAcrossStages': config.freezeDiffusionAcrossStages,
        'freezeSurfaceMaskAcrossStages': config.freezeSurfaceMaskAcrossStages,
        'surfaceMaskDiagnostics': config.surfaceMaskDiagnostics,
        'timeCentredContinuity': config.timeCentredContinuity,
        'loneDensityReset': config.loneDensityReset,
        'mdbcOneSidedHydrostatic': config.mdbcOneSidedHydrostatic,
        'mdbcNoPenShiftMode': config.mdbcNoPenShiftMode,
        'mdbcDensityScheme': config.mdbcDensityScheme,
        'bandwith': config.bandwith,
    }

def dictToWeaklyCompressibleConfig(configDict: Dict[str, Any], *,
                                  configType=WeaklyCompressibleSPHConfig) -> WeaklyCompressibleSPHConfig:
    config = configType()
    if isinstance(config, DualSPHysicsConfig):
        config.viscoBoundFactor = float(configDict.get('viscoBoundFactor', config.viscoBoundFactor))
    config.fluid.eosType = EquationOfState[configDict['eosType']] if isinstance(configDict['eosType'], str) else configDict['eosType']
    config.fluid.restDensity = float(configDict['restDensity'])
    config.fluid.polytropicExponent = float(configDict['polytropicExponent'])
    config.fluid.kappa = float(configDict['kappa'])
    config.fluid.gas_constant = float(configDict['gas_constant'])
    config.fluid.molarMass = float(configDict['molarMass'])
    config.fluid.fixedSoundSpeed = float(configDict['fixedSoundSpeed'])
    config.adaptiveSupportScheme = AdaptiveSupportScheme[configDict['adaptiveSupportScheme']] if isinstance(configDict['adaptiveSupportScheme'], str) else configDict['adaptiveSupportScheme']
    config.adaptiveSupportIterations = int(configDict['adaptiveSupportIterations'])
    config.adaptiveSupportThreshold = float(configDict['adaptiveSupportThreshold'])
    config.adaptiveSupportCorrections = bool(configDict['adaptiveSupportCorrections'])
    config.diffusionParams = dictToWCDiffusionParams(configDict['diffusionParams'])
    config.viscositySwitchParams = dictToViscositySwitchConfig(configDict['viscositySwitchParams'])
    config.schemeName = configDict['schemeName']
    config.boundaryConditions = [dictToBoundaryCondition(bcDict) for bcDict in configDict['boundaryConditions']]
    config.dt_viscosityConstraint = bool(configDict['dt_viscosityConstraint'])
    config.dt_accelerationConstraint = bool(configDict['dt_accelerationConstraint'])
    config.dt_acousticConstraint = bool(configDict['dt_acousticConstraint'])
    # config.densityDiffusionTerm = DensityDiffusionScheme[configDict['densityDiffusionTerm']] if isinstance(configDict['densityDiffusionTerm'], str) else configDict['densityDiffusionTerm']
    config.pressureForceTerm = PressureForceScheme[configDict['pressureForceTerm']] if isinstance(configDict['pressureForceTerm'], str) else configDict['pressureForceTerm']
    config.pressureForceRenormalized = bool(configDict.get('pressureForceRenormalized', False))
    config.bandwith = float(configDict.get('bandwith', 10.0))
    shift = configDict.get('shiftProperties', {})
    if isinstance(config, DualSPHysicsConfig):
        shift = {**shiftPropertiesToDict(config.shiftProperties), **shift}
    config.shiftProperties = dictToShiftProperties(shift)
    surfaceConfigDict = configDict.get('surfaceDetectionConfig')
    if surfaceConfigDict is not None:
        config.surfaceDetectionConfig = SurfaceDetectionConfig(
            active=surfaceConfigDict.get('active', buildDefaultSurfaceDetectionConfig().active),
            colorFieldThreshold=float(surfaceConfigDict.get('colorFieldThreshold', buildDefaultSurfaceDetectionConfig().colorFieldThreshold)),
            colorFieldGradThreshold=float(surfaceConfigDict.get('colorFieldGradThreshold', buildDefaultSurfaceDetectionConfig().colorFieldGradThreshold)),
            barecascoThreshold=float(surfaceConfigDict.get('barecascoThreshold', buildDefaultSurfaceDetectionConfig().barecascoThreshold)),
            expansionIterations=int(surfaceConfigDict.get('expansionIterations', buildDefaultSurfaceDetectionConfig().expansionIterations)),
            flagIsolated=bool(surfaceConfigDict.get('flagIsolated', True)),
            scheme=SurfaceDetectionScheme[surfaceConfigDict.get('scheme', buildDefaultSurfaceDetectionConfig().scheme.name)] if isinstance(surfaceConfigDict.get('scheme', buildDefaultSurfaceDetectionConfig().scheme.name), str) else surfaceConfigDict.get('scheme', buildDefaultSurfaceDetectionConfig().scheme),
            normalSource=NormalSource[surfaceConfigDict.get('normalSource', buildDefaultSurfaceDetectionConfig().normalSource.name)] if isinstance(surfaceConfigDict.get('normalSource', buildDefaultSurfaceDetectionConfig().normalSource.name), str) else surfaceConfigDict.get('normalSource', buildDefaultSurfaceDetectionConfig().normalSource),
        )
    config.gravityConfig = dictToGravityConfiguration(configDict['gravityConfig']) if configDict.get('gravityConfig') is not None else buildDefaultGravityConfiguration()
    config.regions = [ParticleRegion.fromDict(regionDict) for regionDict in configDict.get('regions', [])]
    config.freezeDiffusionAcrossStages = bool(configDict.get('freezeDiffusionAcrossStages', False))
    config.freezeSurfaceMaskAcrossStages = bool(configDict.get('freezeSurfaceMaskAcrossStages', False))
    config.surfaceMaskDiagnostics = bool(configDict.get('surfaceMaskDiagnostics', False))
    config.timeCentredContinuity = bool(configDict.get('timeCentredContinuity', config.timeCentredContinuity))
    config.elementMirrorPressure = bool(configDict.get('elementMirrorPressure', config.elementMirrorPressure))
    config.loneDensityReset = bool(configDict.get('loneDensityReset', config.loneDensityReset))
    config.mdbcOneSidedHydrostatic = bool(configDict.get('mdbcOneSidedHydrostatic', config.mdbcOneSidedHydrostatic))
    config.mdbcNoPenShiftMode = str(configDict.get('mdbcNoPenShiftMode', config.mdbcNoPenShiftMode))
    config.mdbcDensityScheme = str(configDict.get('mdbcDensityScheme', config.mdbcDensityScheme))

    return config
