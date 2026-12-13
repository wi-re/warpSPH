"""Per-particle velocity-dissipation kernel for delta-SPH, plus
`alphaToNu`/`nuToAlpha` conversions between its two dissipation
parameterizations.

The named DualSPHysics branch uses the stock mass-weighted artificial or
laminar law documented in docs/CONFIGURATION.md. The following options
describe the other delta-SPH viscosity branches.

`inviscid=True` (the default) gives a Monaghan-style artificial-viscosity
term with coefficient `alpha * c_s * length`, where length is half the support
for Sun 2017, or the support divided by kernelXi otherwise; `inviscid=False` gives
a physical-viscosity Laplacian term with coefficient `2*(dim+2) * nu`. Both
share the switch `mu_ij = dot(vel_ij, x_ij) / (|x_ij|^2 + eps*h_i^2)`, and the
contribution is `apparentVolume * mu_ij * factor * gradW_ij /
mean(rho_i, rho_j)`. A `1e-14 * h_i^2` epsilon guards the `mu_ij` denominator
at zero separation. Contains a commented-out alternative symmetrization factor
for the physical-viscosity branch, left disabled.

`approachOnly` (default True, the historical behaviour) clamps `mu_ij <= 0` so
the term acts only on *approaching* neighbours. That clamp is an
artificial-viscosity device -- it is what makes the `inviscid=True` branch
stable -- and applying it to `inviscid=False` too is what stops that branch
from being a real physical viscosity: it halves the term and makes it
one-sided. Pass `approachOnly=False` to lift it, which turns the
`inviscid=False` branch into the Monaghan & Gingold (1983) velocity Laplacian
proper, `nu K sum_j (v_ij . x_ij)/|x_ij|^2 gradW_ij V_j` with
`K = 2(dim+2) = 8` in 2D and `10` in 3D -- De Courcy et al. 2024 Eq. (25)
verbatim, which is why ACSPH passes it (ACSPH_PLAN.md Sec. 4.1). Note this is
still the *normal-projected* form both papers use, not a shear-carrying
term; and note the `/ mean(rho_i, rho_j)`, which Eq. (25) does not have --
the shared entry point converts its configured kinematic viscosity to
`rho0 * nu`, the reference dynamic viscosity. Direct low-level callers use
that dynamic coefficient on the projected branch.
`morris=True` (with `inviscid=False`) replaces that branch with the Morris,
Fox & Zhu (1997) Eq. (8) viscous Laplacian, `sum_j m_j (mu_i + mu_j)/(rho_i
rho_j) (x_ij . gradW_ij)/(|x_ij|^2 + eta^2) v_ij`, mu = rho nu: the full
relative velocity, so it carries shear -- what a no-slip wall needs
(OPEN_PROBLEMS.md §7). `approachOnly` does not apply to it; its density
weighting is Morris' own, not the `/ mean(rho)` of the other branches.
Selected by `diffusionParams.viscousTerm = ViscosityTerm.morris1997`.
`alphaToNu`/`nuToAlpha` convert between the two coefficients (`alpha` given
`c_s`, `h`, `n=dim`, and vice versa) so a case can be configured in either
unit system.
"""
from __future__ import annotations
from typing import Any, Optional, Union, Tuple
import torch
from warpSPHCore import *
from warpSPHCore._backend import BACKEND
from warpSPHCore.profiling import record_function
from ...enumTypes import *

__all__ = ['computeVelocityDiffusionDeltaSPH', 'nuToAlpha', 'alphaToNu']

if BACKEND == "warp":
    from ._warp_viscosityDelta import _VELOCITY_DIFFUSION_DELTA_SPH, _VELOCITY_DIFFUSION_WITH_RATE
    from warp import bool as _hostBool, int32 as _hostInt
else:
    scalar_t = float
    _hostBool, _hostInt = bool, int
    from .native.nt_diffusion import declaration
    _VELOCITY_DIFFUSION_DELTA_SPH = declaration(1, (
        ExtraSpec("queryVelocities", ExtraKind.TENSOR, RowRole.QUERY),
        ExtraSpec("referenceVelocities", ExtraKind.TENSOR, RowRole.REFERENCE),
        ExtraSpec("inviscid", ExtraKind.SCALAR),
        ExtraSpec("alpha", ExtraKind.SCALAR),
        ExtraSpec("c_s", ExtraKind.SCALAR),
        ExtraSpec("nu", ExtraKind.SCALAR),
        ExtraSpec("dim", ExtraKind.SCALAR),
        ExtraSpec("approachOnly", ExtraKind.SCALAR),
        ExtraSpec("morris", ExtraKind.SCALAR),
        ExtraSpec("referenceDensity", ExtraKind.SCALAR),
    ))



def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _warp_viscosityDelta
    return getattr(_warp_viscosityDelta, name)


def alphaToNu(
    alpha: float, c_s: float, h: float, n: int
):
    return alpha * c_s * h / (2 * (n + 2))


def nuToAlpha(
    nu: float, c_s: float, h: float, n: int
):
    return nu * (2 * (n + 2)) / (c_s * h)


def computeVelocityDiffusionDeltaSPH(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,
    
    inviscid: bool = True,
    alpha: float = 0.01,
    c_s: float = 1.0,
    nu: float = 1e-3,
    approachOnly: bool = True,
    morris: bool = False,
    referenceDensity: float = 1.0,

    queryVelocities: Optional[torch.Tensor] = None, referenceVelocities: Optional[torch.Tensor] = None,

    queryVolumes: Optional[torch.Tensor] = None, referenceVolumes: Optional[torch.Tensor] = None,
    adjacency: Optional[Union[AdjacencyList, CompactHashMap]] = None, # if none a datastructure is created for EVERY operation!,
    referenceParticles: Optional[ParticleState] = None,
    crkState: Optional[CRKState] = None,
    gradHState: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], GradHState]] = None,
    renormalizationState: Optional[Union[torch.Tensor,RenormalizationState]] = None,
    *, sun2017: bool = False, halfSupport: bool = False, dualsphysics: bool = False, wallFactor: float = 1.0, viscousRate: bool = False,
):
    if referenceVelocities is None:
        referenceVelocities = queryVelocities

    with record_function("warpSPH[computeVelocityDiffusion]"):
        with record_function("warpSPH[computeVelocityDiffusion] - Preprocessing"):
            # Preprocessing and input validation
            device = queryParticles.positions.device
            # args, device, dim = parseArguments(
            #     queryParticles, operationProperties, domain,
            #     queryVolumes, referenceVolumes,
            #     adjacency,
            #     referenceParticles,
            #     crkState,
            #     gradHState,
            #     renormalizationState,
            # )

            referenceParticles = referenceParticles if referenceParticles is not None else queryParticles

        with record_function("warpSPH[computeVelocityDiffusionDeltaSPH] - Kernel Execution"):
            ctx = SPHContext(
                query=queryParticles, properties=operationProperties, domain=domain,
                adjacency=adjacency, reference=referenceParticles,
                corrections=Corrections(
                    volumes=(queryVolumes, referenceVolumes),
                    crk=crkState, gradH=gradHState, renorm=renormalizationState,
                ),
            )
            from ...native import backend
            if viscousRate and not dualsphysics:
                raise ValueError("The positive pair rate belongs to DualSPHysics viscosity")
            selected = _VELOCITY_DIFFUSION_WITH_RATE if viscousRate and backend() == "warp" else _VELOCITY_DIFFUSION_DELTA_SPH
            if backend() == 'native':
                if dualsphysics:
                    raise NotImplementedError('DualSPHysics viscosity requires Warp')
                if sun2017 or halfSupport:
                    raise NotImplementedError('Half-support artificial viscosity requires Warp')
                from ..deltaSPH.native.nt_diffusion import native_spec
                selected = native_spec(selected, 1)
            # Named artificial viscosity is linear in c0. Apply a device-held
            # coefficient after the sum, keeping ViscDt in its physical units.
            deviceSoundSpeed = dualsphysics and isinstance(c_s, torch.Tensor)
            result = launchOperator(
                selected, ctx,
                queryVelocities=queryVelocities, referenceVelocities=referenceVelocities,
                inviscid=_hostBool(inviscid), alpha=scalar_t(alpha), c_s=scalar_t(1.0 if deviceSoundSpeed else c_s), nu=scalar_t(nu),
                dim=_hostInt(domain.dim), approachOnly=_hostBool(approachOnly),
                morris=_hostBool(morris), referenceDensity=scalar_t(referenceDensity),
                **(dict(sun2017=_hostBool(sun2017), halfSupport=_hostBool(halfSupport or sun2017),
                        dualsphysics=_hostBool(dualsphysics), wallFactor=scalar_t(wallFactor),
                        viscousRate=_hostBool(viscousRate)) if backend() == 'warp' else {}),
            )
            if backend() == "native":
                return result
            accel = result[0] * c_s if deviceSoundSpeed and inviscid else result[0]
            return (accel, result[1]) if viscousRate else accel


        # with record_function("warpSPH[CRKVolume] - Kernel Execution"):
        #     warp_result = warpWrapper(
        #         launch_kernel, computeVelocityDiffusionDeltaSPH_Kernel, outputSize, outputDtype,
        #         *args,
        #         queryVelocities_, referenceVelocities_,
        #         queryEnergies_, referenceEnergies_,
        #         individual_cs, queryCs_, referenceCs_,
        #         viscositySwitch, queryAlphas_, referenceAlphas_,
        #         explicitPressure, queryPressures_, referencePressures_,
        #         conductivityParams
        #     )

    return warp_result
