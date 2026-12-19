#!/usr/bin/env python3
"""torch.autograd.gradcheck against modules/deltaSPH/{wp_densityDelta,wp_viscosityDelta}.py
-- Tier 2 of docs/historic_plans/CLEANUP_PLAN.md's Phase 4.1 gradcheck rollout.

`computeDensityDiffusionDeltaSPH` and `computeVelocityDiffusionDeltaSPH` are the
deltaSPH scheme's density- and velocity-diffusion correction terms
(schemes/weaklyCompressible/deltaSPH.py). Both share the same `Func_i` shape as every other module
gradchecked so far: a same-array-safe apparent-volume ternary
(`apparentVolume = mj / rhoj if not useVolume else referenceVolumes[j]`, confirmed
non-issue per Tier 0's own findings since the two branches read different arrays)
and a kernel/kernel-gradient call through `computeKernelGradientCRK`.

`computeDensityDiffusionDeltaSPH` checks the state's own density and, where
supported, a separate `queryField`/`referenceField` pair. Both checks include
the plain and Lagrangian-corrected density-gradient fields as direct inputs.
The nonzero DualSPHysics modes use a 2-D fluid patch with positive density,
Tait EOS constants and nonzero gravity. Those modes accept density only, so
the second pass checks that their entry point rejects a scalar field override.

`computeVelocityDiffusionDeltaSPH` takes `inviscid` (bool) which switches between
an artificial-viscosity-style term and a physical-viscosity term (`alphaToNu`),
plus the standard "moving apart doesn't dissipate" kink
(`if mu_ij > 0: mu_ij = 0.0`) already gradchecked clean in this same shape by
gradcheck_dissipation.py's Monaghan viscosity. Checked in all four
`inviscid` x `approachOnly` combinations -- `approachOnly=False` removes that
kink entirely (ACSPH needs the unclamped Monaghan-Gingold form, Eq. 25), which
makes the branch *smoother*, so it is the clamped cases that were ever at risk;
both are checked so a future edit to either side is covered. The Morris
1997 branch (`morris=True`, `inviscid=False`) is checked too: it has its own
density weighting (an if/else in the neighbour loop; a `continue` there
broke the position adjoint).

    python scripts/gradcheck_deltaSPH.py
"""

from __future__ import annotations

import os

os.environ.setdefault("warpSPHCore_PRECISION", "float64")

import sys

import torch
import warp as wp

from _gradcheck_common import (DEVICE, DTYPE, KERNEL, build_adjacency, compute_densities,
                               grid_case_2d, line_case, make_domain)
from warpSPHCore import OperationProperties, ParticleState
from warpSPHCore.enumTypes import SupportScheme

from warpSPH.enumTypes import DensityDiffusionScheme, DualDensityModes
from warpSPH.modules.deltaSPH.wp_densityDelta import computeDensityDiffusionDeltaSPH
from warpSPH.modules.deltaSPH.wp_viscosityDelta import computeVelocityDiffusionDeltaSPH

DIM = 1
N = 5


def _build_case():
    domain = make_domain(dim=DIM)
    positions, supports, masses = line_case(N)
    adjacency, kinds = build_adjacency(positions, supports, masses, domain, mode=SupportScheme.Gather)
    densities = compute_densities(positions, supports, masses, kinds, domain, adjacency, mode=SupportScheme.Gather)
    return domain, positions, supports, masses, densities, adjacency, kinds


def _build_dualsphysics_case():
    spacing = 0.01
    domain = make_domain(dim=2)
    positions, supports, _ = grid_case_2d(n_per_side=2, spacing=spacing)
    densities = torch.linspace(997., 1003., positions.shape[0], dtype=DTYPE, device=DEVICE,
                               requires_grad=True)
    masses = (densities.detach() * spacing**2).requires_grad_()
    adjacency, kinds = build_adjacency(positions, supports, masses, domain, mode=SupportScheme.Gather)
    return domain, positions, supports, masses, densities, adjacency, kinds


def _particles(pos, sup, mass, dens, kinds, velocities=None):
    p = ParticleState(positions=pos, supports=sup, masses=mass, densities=dens, kinds=kinds)
    if velocities is not None:
        p.velocities = velocities
    return p


def _run_density(label, densityScheme, withField=False) -> bool:
    density_only = (densityScheme in DualDensityModes
                    and densityScheme != DensityDiffusionScheme.dualsphysicsNone)
    case = _build_dualsphysics_case() if density_only else _build_case()
    domain, positions, supports, masses, densities, adjacency, kinds = case
    parameters = {}
    if density_only:
        parameters = dict(rho0=1000., c0=31., gamma=7.,
                          gravity=torch.tensor([0., -9.81], dtype=DTYPE, device=DEVICE))
    gradRho = torch.randn_like(positions, requires_grad=True)
    gradRhoL = torch.randn_like(positions, requires_grad=True)
    field = torch.randn_like(densities, requires_grad=True)

    def f(pos, sup, mass, dens, gRho, gRhoL, fld=None):
        p = _particles(pos, sup, mass, dens, kinds)
        return computeDensityDiffusionDeltaSPH(
            queryParticles=p,
            operationProperties=OperationProperties(kernel=KERNEL, supportMode=SupportScheme.Gather),
            domain=domain,
            densityScheme=densityScheme,
            queryGradRho=gRho,
            queryGradRhoL=gRhoL,
            queryField=fld,
            adjacency=adjacency,
            **parameters,
        )

    inputs = (positions, supports, masses, densities, gradRho, gradRhoL)
    if withField:
        inputs = inputs + (field,)
    if density_only and withField:
        print(f"\n=== computeDensityDiffusionDeltaSPH [{label}]: density-only input contract ===")
        try:
            f(*inputs)
        except ValueError as exc:
            if "uses particle masses, densities and the uncorrected kernel gradient" in str(exc):
                print("PASSED (rejected scalar field override)")
                return True
            print(f"FAILED: unexpected rejection: {exc}")
            return False
        print("FAILED: accepted a scalar field override for a density-only mode")
        return False

    print(f"\n=== computeDensityDiffusionDeltaSPH [{label}]: torch.autograd.gradcheck ===")
    try:
        ok = torch.autograd.gradcheck(f, inputs, eps=1e-6, atol=1e-5)
        print("PASSED" if ok else "FAILED (gradcheck returned False)")
        return bool(ok)
    except Exception as exc:  # noqa: BLE001 - deliberately broad, this is a canary script
        print(f"FAILED: {type(exc).__name__}: {exc}")
        return False


def _run_velocity(label, inviscid, approachOnly=True, morris=False) -> bool:
    domain, positions, supports, masses, densities, adjacency, kinds = _build_case()
    velocities = torch.randn(N, DIM, dtype=DTYPE, device=DEVICE, requires_grad=True)

    def f(pos, sup, mass, dens, vel):
        p = _particles(pos, sup, mass, dens, kinds, velocities=vel)
        return computeVelocityDiffusionDeltaSPH(
            queryParticles=p,
            operationProperties=OperationProperties(kernel=KERNEL, supportMode=SupportScheme.Gather),
            domain=domain,
            inviscid=inviscid,
            alpha=0.02,
            c_s=1.0,
            nu=5e-3,
            queryVelocities=vel,
            approachOnly=approachOnly,
            morris=morris,
            adjacency=adjacency,
        )

    print(f"\n=== computeVelocityDiffusionDeltaSPH [{label}]: torch.autograd.gradcheck ===")
    inputs = (positions, supports, masses, densities, velocities)
    try:
        ok = torch.autograd.gradcheck(f, inputs, eps=1e-6, atol=1e-5)
        print("PASSED" if ok else "FAILED (gradcheck returned False)")
        return bool(ok)
    except Exception as exc:  # noqa: BLE001
        print(f"FAILED: {type(exc).__name__}: {exc}")
        return False


def main():
    wp.init()
    torch.manual_seed(0)

    ok = True
    for scheme in DensityDiffusionScheme:
        ok &= _run_density(scheme.name, scheme)
    for scheme in DensityDiffusionScheme:
        ok &= _run_density(f"{scheme.name}, queryField", scheme, withField=True)
    for inviscid in (True, False):
        for approachOnly in (True, False):
            ok &= _run_velocity(f"inviscid={inviscid}, approachOnly={approachOnly}",
                                inviscid, approachOnly)
    # the Morris 1997 shear-carrying branch (OPEN_PROBLEMS.md §7): its own
    # density weighting, and the (unused) approachOnly flag
    for approachOnly in (True, False):
        ok &= _run_velocity(f"morris, approachOnly={approachOnly}", False, approachOnly, morris=True)

    print()
    if ok:
        print("ALL PASSED.")
    else:
        print("FAILED. See the operator diagnostics above.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
