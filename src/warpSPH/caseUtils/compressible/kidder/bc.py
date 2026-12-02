"""Driven boundary bands for the Kidder case, used by `warpSPH.cases.compressible.kidder`.

`buildKidderBCs` builds a dynamic `BoundaryCondition` that pins velocity,
density, and internal energy on the first/last `band` particles (the inner
and outer shell) to `KidderIsentropicCapsuleAnalyticSolution` at every step,
via `buffer_sdf`/`buffer_sdf_gradient` selecting those particles by index.
"""

import torch

def kidderVelocity(t, x, schemeConfig, solution):
    radius = torch.linalg.norm(x, dim=-1)
    return solution.vr(torch.as_tensor(t, dtype=x.dtype, device=x.device), radius).view(-1, 1)


def kidderDensity(t, x, schemeConfig, solution):
    radius = torch.linalg.norm(x, dim=-1)
    return solution.rho(torch.as_tensor(t, dtype=x.dtype, device=x.device), radius)


def kidderInternalEnergy(t, x, schemeConfig, solution):
    radius = torch.linalg.norm(x, dim=-1)
    time = torch.as_tensor(t, dtype=x.dtype, device=x.device)
    return solution.P(time, radius) / ((schemeConfig.gamma - 1) * solution.rho(time, radius))


def buffer_sdf(position, band):
    dist = torch.ones_like(position[:,0])
    dist[:band] = -1
    dist[-band:] = -1
    # dist[:] = -1
    return dist
def buffer_sdf_gradient(position, band):
    dist = torch.ones_like(position[:,0])
    dist[:band] = 1
    dist[-band:] = -1
    return dist

from warpSPH.modules.boundaryConditions import *
from warpSPH.configurations import *

__all__ = ['buildKidderBCs']


def buildKidderBCs(schemeConfig, kidderSolution, band):
    kidderBC = BoundaryCondition(
        type = BoundaryConditionType.dynamic,
        sdf = lambda x: (buffer_sdf(x, band), buffer_sdf_gradient(x, band)),
        dirichletFunctions = {
            'velocities': lambda state, cfg, schemeCfg, positions, d, n, t, dt: kidderVelocity(t, positions, schemeCfg, kidderSolution),
            'densities': lambda state, cfg, schemeCfg, positions, d, n, t, dt: kidderDensity(t, positions, schemeCfg, kidderSolution),
            'internalEnergies': lambda state, cfg, schemeCfg, positions, d, n, t, dt: kidderInternalEnergy(t, positions, schemeCfg, kidderSolution),
        },
        updateFunctions = {
            # 'dvdt': lambda state, cfg, schemeCfg, positions, d, n, t, dt: kidderAcceleration(t, positions),
            'dxdt': lambda state, cfg, schemeCfg, positions, d, n, t, dt: kidderVelocity(t, positions, schemeCfg, kidderSolution),
        }
    )
    return kidderBC