"""Per-particle delta-SPH density-diffusion kernel: for each neighbor pair,
builds a Fick's-law-style flux `psi_ij` from the inter-particle density
difference and (depending on `densityScheme`) a renormalized or
unrenormalized density gradient, then accumulates `apparentVolume *
dot(psi_ij, gradW_ij)` as an unscaled divergence — the delta/c_s/h prefactor
is applied by the caller (`densityDiffusion.py`).

`densityScheme` (a `DensityDiffusionScheme` int) selects the flux:
- `deltaSPH`: `psi_ij = -(gradRhoL_i + gradRhoL_j) - 2*(rho_j-rho_i)*n_ij/r_ij`
  — renormalized gradients combined with the density-difference term.
- `denormalized`: the same combination but with the unrenormalized `gradRho`.
- `densityOnly`: just `-2*(rho_j-rho_i)*n_ij/r_ij` (no gradient term).
- `deltaOnly` / `denormalizedOnly`: just the (negated) renormalized/
  unrenormalized gradient sum (no density-difference term).
- `deltaSPH_wrongSign`: A/B-only, the pre-fix sign (see below) -- never a
  default, kept for controlled comparison per Part 4's own instruction.
- `dualsphysicsDDT1`: the mass-weighted density-ratio flux in DualSPHysics
  5.4 mode 1, documented in `modules/dualsphysics/ddt1.py`.
- `moltenicolagrossi2009` / `fourtakas2019`: formulations transcribed from the
  papers (`literature/molteni2009_*.pdf`, `literature/fourtakas2019_*.pdf`)
  rather than from DualSPHysics' C++ directly -- see each enum member's own
  docstring for exactly where they diverge from the C++ and from each
  other's citation of the same prior work. `DELTASPH_VALIDATION_PLAN.md`
  Part 8.15/8.16.

**On `moltenicolagrossi2009`/`fourtakas2019`'s three-way formula
disagreement, found while implementing these** (not resolved here, just
transcribed faithfully and flagged): Molteni & Colagrossi's own Eq. (16) is
a *ratio* term, `psi_ij = 2(v_i/v_j - 1) x_ij/(r_ij^2+eps_h h^2)` with
`v = 1/rho` (so `v_i/v_j = rho_j/rho_i`). DualSPHysics' `JSphCpu.cpp`
(`DDT_DDT`) instead codes `(rho_i/rho_j - 1)` -- the *reciprocal* ratio,
opposite sign to leading order for a small perturbation. Fourtakas et al.
2019's own citation of "Molteni and Colagrossi [32]" (their Eq. (13))
restates it as a plain *difference*, `2(rho_j-rho_i) x_ij/|x_ij|^2`, with
no ratio and no `eps_h h^2` regularizer at all -- algebraically distinct
from both. `moltenicolagrossi2009` here implements Molteni's own Eq. (16)
literally (the ratio form, scaled by `rho0` to carry density units so it
composes with the density-diffusion prefactor in the caller the
same way the difference-based schemes do); `densityOnly` is the
difference-based restatement Fourtakas' Eq. (13) and this codebase's own
prior "plain Molteni-Colagrossi" claim actually match. `fourtakas2019`
builds on the difference form (matching *his* Eq. (13)/(15)/(16), not
Molteni's own Eq. (16)), consistent with the paper's own prose ("use the
same formulation proposed by Molteni and Colagrossi... substituting the
dynamic density with the total one").

**On the relative sign of the two terms** (fixed 2026-09-05; it was `+grad -
rho` before, i.e. the gradient term entered with the wrong sign). Marrone et
al. 2011 Eq. (6) is `psi_ij = 2(rho_j - rho_i) r_ji/|r_ij|^2 - (<grad rho>^L_i
+ <grad rho>^L_j)` with `r_ji = r_j - r_i = -x_ij`, i.e. exactly `-rho_ij -
grad_ij` in this function's variables. The defining property is that the two
terms **cancel for a field that is linear in space**: with `f = a.x`,
`grad_ij.gradW = 2 a.gradW` and `rho_ij.gradW = -2 a.gradW` identically, so
`psi.gradW == 0` pair by pair. That is the whole point of the Antuono
correction (Antuono et al. 2010/2012) -- it promotes the plain
Molteni-Colagrossi Laplacian to a *bi*-Laplacian, which is what lets the
diffusive term reach a free surface without eating the hydrostatic gradient.
With the terms added instead of cancelled the operator degenerates to twice
the uncorrected Laplacian on any smooth field: still diffusive, so nothing blew
up, but second-order rather than fourth and actively diffusing exactly the
gradients it is supposed to leave alone.
`tests/test_deltaSPHDiffusion.py` pins both the linear (`~1e-13`) and the
quadratic (a bi-Laplacian annihilates those too) cancellation.
Branches that normalize `x_ij` guard the normalization and the density-difference
term's `1/r_ij` with a `1e-14 * h_i` epsilon to avoid division by zero at
zero separation. `computeDensityDiffusionDeltaSPH` is the public torch/warp
bridge; `_Func_i`/`_Func_Adjacency`/`_Kernel` are its warp-side
implementation and are not meant to be called directly.

**The diffused field is not necessarily the density.** Pass
`queryField`/`referenceField` (a scalar pair, both or neither) and the
`(f_j - f_i)` difference term reads those instead of `rho_j - rho_i`; the
`gradRho`/`gradRhoL` arguments are then that field's gradients. The volume
weight `m_j/rho_j` is untouched -- it is a quadrature weight, not part of the
diffused quantity. Nothing else in the operator is density-specific, so this
turns the same kernel into a general renormalized scalar Laplacian:

  - `densityOnly`     -> Molteni-Colagrossi, De Courcy et al. 2024 Eq. (32)
                         ("AC-2"), the plain pressure Laplacian.
  - `deltaSPH`        -> Antuono-corrected bi-Laplacian, De Courcy Eq. (33)
                         ("AC-2L"), the paper's working default.

On Eq. (33) specifically (ACSPH_PLAN.md Part 3): the paper writes the
*projected* form, contracting `(grad p_i + grad p_j)` onto `x_ij/|x_ij|`
before dotting with `gradW`, where this kernel uses the *unprojected* Marrone
et al. 2011 form. The two are algebraically identical whenever
`gradW_ij || x_ij` -- true for any isotropic kernel, since
`((g_i+g_j).xhat)(xhat.gradW) = W'(r) (g_i+g_j).x_ij / r = (g_i+g_j).gradW`.
They diverge only if `useGradientRenormalization` is on, which makes
`L gradW` no longer parallel to `x_ij`; `scripts/probe_deltaSPHPsiProjection.py`
measures both claims.
"""
from __future__ import annotations
from typing import Any, Optional, Union, Tuple
import torch
from warpSPHCore import *
from warpSPHCore._backend import BACKEND
from warpSPHCore.profiling import record_function
from ...enumTypes import *

__all__ = ['computeDensityDiffusionDeltaSPH']

if BACKEND == "warp":
    from ._warp_densityDelta import _DENSITY_DIFFUSION_DELTA_SPH
    from warp import bool as _hostBool, int32 as _hostInt
else:
    scalar_t = float
    _hostBool, _hostInt = bool, int
    from .native.nt_diffusion import declaration
    _DENSITY_DIFFUSION_DELTA_SPH = declaration(0, (
        ExtraSpec("queryGradRho", ExtraKind.TENSOR, RowRole.QUERY),
        ExtraSpec("referenceGradRho", ExtraKind.TENSOR, RowRole.REFERENCE),
        ExtraSpec("queryGradRhoL", ExtraKind.TENSOR, RowRole.QUERY),
        ExtraSpec("referenceGradRhoL", ExtraKind.TENSOR, RowRole.REFERENCE),
        ExtraSpec("useField", ExtraKind.SCALAR),
        ExtraSpec("queryField", ExtraKind.TENSOR, RowRole.QUERY),
        ExtraSpec("referenceField", ExtraKind.TENSOR, RowRole.REFERENCE),
        ExtraSpec("densityScheme", ExtraKind.SCALAR),
        ExtraSpec("blockAtWall", ExtraKind.SCALAR),
        ExtraSpec("gamma", ExtraKind.SCALAR),
        ExtraSpec("rho0", ExtraKind.SCALAR),
        ExtraSpec("c0", ExtraKind.SCALAR),
        ExtraSpec("queryGravity", ExtraKind.TENSOR, RowRole.QUERY),
    ))



def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _warp_densityDelta
    return getattr(_warp_densityDelta, name)


def computeDensityDiffusionDeltaSPH(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,
    
    densityScheme: DensityDiffusionScheme,

    queryGradRho: Optional[torch.Tensor] = None, referenceGradRho: Optional[torch.Tensor] = None,
    queryGradRhoL: Optional[torch.Tensor] = None, referenceGradRhoL: Optional[torch.Tensor] = None,
    queryField: Optional[torch.Tensor] = None, referenceField: Optional[torch.Tensor] = None,

    # Hydrostatic formulations use rho0, sound speed and acceleration. `gravity` is the constant acceleration vector (e.g.
    # `schemeConfig.gravityConfig.magnitude * .direction`), broadcast to
    # every particle by this function, not supplied pre-broadcast.
    rho0: Optional[float] = None, c0: Optional[float] = None,
    gravity: Optional[torch.Tensor] = None,

    queryVolumes: Optional[torch.Tensor] = None, referenceVolumes: Optional[torch.Tensor] = None,
    adjacency: Optional[Union[AdjacencyList, CompactHashMap]] = None, # if none a datastructure is created for EVERY operation!,
    referenceParticles: Optional[ParticleState] = None,
    crkState: Optional[CRKState] = None,
    gradHState: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], GradHState]] = None,
    renormalizationState: Optional[Union[torch.Tensor,RenormalizationState]] = None,
    *, originalDBC: bool = False, gamma: Optional[float] = None, sweepWrites: Optional[torch.Tensor] = None,
):
    if referenceGradRho is None:
        referenceGradRho = queryGradRho
    if referenceGradRhoL is None:
        referenceGradRhoL = queryGradRhoL
    if referenceField is None:
        referenceField = queryField
    if (queryField is None) != (referenceField is None):
        raise ValueError(
            "queryField and referenceField must be supplied together (or "
            "neither, to diffuse the state's density)")
    useField = queryField is not None
    if densityScheme == DensityDiffusionScheme.dualsphysicsNone:
        return torch.zeros_like(queryParticles.densities)
    hydrostatic = densityScheme in (DensityDiffusionScheme.dualsphysicsDDT2, DensityDiffusionScheme.dualsphysicsDDT2Full)
    blockAtWall = (densityScheme == DensityDiffusionScheme.dualsphysicsDDT1 and originalDBC
                   or densityScheme == DensityDiffusionScheme.dualsphysicsDDT2)
    if hydrostatic and (gamma is None or gamma <= 0 or rho0 is None or rho0 <= 0 or c0 is None or (not isinstance(c0, torch.Tensor) and c0 <= 0)):
        raise ValueError('DualSPHysics modes 2 and 3 require positive Tait exponent, rest density and sound speed')
    if densityScheme in DualDensityModes:
        from ...native import backend
        if BACKEND != 'warp' or backend() != 'warp':
            raise NotImplementedError('DualSPHysics density diffusion requires Warp')
        if useField or any(v is not None for v in (referenceVolumes, queryVolumes, crkState, renormalizationState)):
            raise ValueError('DualSPHysics density diffusion uses particle masses, densities and the uncorrected kernel gradient')

    with record_function("warpSPH[computeDensityDiffusion]"):
        with record_function("warpSPH[computeDensityDiffusion] - Preprocessing"):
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

            outputSize = queryParticles.positions.shape[0]

            referenceParticles = referenceParticles if referenceParticles is not None else queryParticles

            queryGradRho_ = queryGradRho if queryGradRho is not None else getCachedDummyTensor((outputSize, domain.dim), dtype=get_torch_precision(), device=device)
            queryGradRhoL_ = queryGradRhoL if queryGradRhoL is not None else getCachedDummyTensor((outputSize, domain.dim), dtype=get_torch_precision(), device=device)
            referenceGradRho_ = referenceGradRho if referenceGradRho is not None else getCachedDummyTensor((outputSize, domain.dim), dtype=get_torch_precision(), device=device)
            referenceGradRhoL_ = referenceGradRhoL if referenceGradRhoL is not None else getCachedDummyTensor((outputSize, domain.dim), dtype=get_torch_precision(), device=device)
            # `useField == 0` never indexes these, so a length-`outputSize`
            # dummy is enough -- but it must still be a real array, since warp
            # types the kernel argument regardless.
            queryField_ = queryField if queryField is not None else getCachedDummyTensor((outputSize,), dtype=get_torch_precision(), device=device)
            referenceField_ = referenceField if referenceField is not None else getCachedDummyTensor((referenceParticles.positions.shape[0],), dtype=get_torch_precision(), device=device)

            # The hydrostatic density terms use a constant vector. `gravity`
            # is one constant vector, broadcast here to a per-particle array
            # to reuse the existing TENSOR-extra plumbing (see the kernel's
            # own comment) -- every other scheme ignores it, so the zero
            # dummy below is harmless when it is not supplied.
            # `scalar_t(...)` (not a bare `float`): the kernel is generic and
            # warp infers a Python float as float32, which mismatches the
            # scalar_t build precision (the viscosity wrapper does the same).
            writeMask = sweepWrites if sweepWrites is not None else getCachedDummyTensor(
                (1,), dtype=torch.int32, device=device)
            rho0_ = scalar_t(float(rho0) if rho0 is not None else 1.0)
            # The runner may keep the sound speed on CUDA. Compute the stock
            # hydrostatic coefficient on that device, once per constant vector.
            c0_ = scalar_t(float(c0) if c0 is not None and not hydrostatic else 1.0)
            if hydrostatic and gravity is not None:
                gravity = gravity * gamma / (c0 * c0)
            if gravity is not None:
                queryGravity_ = gravity.to(dtype=get_torch_precision(), device=device).reshape(1, domain.dim).expand(outputSize, domain.dim).contiguous()
            else:
                queryGravity_ = getCachedDummyTensor((outputSize, domain.dim), dtype=get_torch_precision(), device=device)

        with record_function("warpSPH[computeDensityDiffusionDeltaSPH] - Kernel Execution"):
            ctx = SPHContext(
                query=queryParticles, properties=operationProperties, domain=domain,
                adjacency=adjacency, reference=referenceParticles,
                corrections=Corrections(
                    volumes=(queryVolumes, referenceVolumes),
                    crk=crkState, gradH=gradHState, renorm=renormalizationState,
                ),
            )
            from ...native import backend
            selected = _DENSITY_DIFFUSION_DELTA_SPH
            if backend() == 'native':
                from ..deltaSPH.native.nt_diffusion import native_spec
                selected = native_spec(selected, 0)
            return launchOperator(
                selected, ctx,
                queryGradRho=queryGradRho_, referenceGradRho=referenceGradRho_,
                queryGradRhoL=queryGradRhoL_, referenceGradRhoL=referenceGradRhoL_,
                useField=_hostInt(1 if useField else 0),
                queryField=queryField_, referenceField=referenceField_,
                densityScheme=_hostInt(densityScheme.value),
                blockAtWall=_hostBool(blockAtWall), gamma=scalar_t(gamma if hydrostatic else 1),
                **(dict(useWrites=_hostBool(sweepWrites is not None), queryWrites=writeMask)
                   if BACKEND == 'warp' else {}),
                rho0=rho0_, c0=c0_, queryGravity=queryGravity_,
            )


        # with record_function("warpSPH[CRKVolume] - Kernel Execution"):
        #     warp_result = warpWrapper(
        #         launch_kernel, computeDensityDiffusionDeltaSPH_Kernel, outputSize, outputDtype,
        #         *args,
        #         queryVelocities_, referenceVelocities_,
        #         queryEnergies_, referenceEnergies_,
        #         individual_cs, queryCs_, referenceCs_,
        #         viscositySwitch, queryAlphas_, referenceAlphas_,
        #         explicitPressure, queryPressures_, referencePressures_,
        #         conductivityParams
        #     )

    return warp_result
