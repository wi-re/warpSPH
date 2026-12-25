"""Release-compatible density, grad-h and h iteration on Warp graph nodes."""

from typing import Any

import warp as wp

from warpSPHCore.dataTypes import adjacencyData, domainData
from warpSPHCore.type_config import index_t, scalar_t, vecArray_t

from ..adaptiveSupport.residentMonaghan import (
    INVALID_DENSITY, DensitySupportFields, ResidentMonaghan, SupportIteration,
    acceptDensitySupport, densitySupportNewtonStep, massDensitySupportDerivative,
)
from ..density.moments import gatherDensityMoments

from .neighbors import KernelTable, SPMHDNeighbors, kernelValueGradient, pairGeometry, warpView

wp.set_module_options({'enable_backward': False, 'fuse_fp': False})

_EPSILON = 2.220446049250313e-16 if scalar_t == wp.float64 else 1.1920928955078125e-7
_vec2 = wp.types.vector(length=2, dtype=scalar_t)
_vec3 = wp.types.vector(length=3, dtype=scalar_t)


@wp.func
def _tablePair(
    i: int, slot: index_t, _xi: Any, scale: _vec3, positions: vecArray_t, masses: wp.array(dtype=scalar_t),
    velocities: wp.array(dtype=_vec3), domain: domainData, table: KernelTable,
):
    j, dx, image = pairGeometry(positions, i, slot, domain)
    distanceSquared = wp.dot(dx, dx)
    invH = scale[0]
    q2 = distanceSquared * (invH * invH)
    if not q2 < table.radiusSquared:
        return scalar_t(0.), scalar_t(0.), scalar_t(0.), _vec2(scalar_t(0.))

    r = wp.sqrt(distanceSquared)
    kernel, gradient = kernelValueGradient(q2, table)
    w = kernel * scale[1]
    g = gradient * scale[2]
    dw = -r * g * invH - scalar_t(domain.dim) * w * invH
    vj = velocities[j]
    if image != 0:
        vj[0] = -vj[0]
    jump = scalar_t(0.)
    for d in range(domain.dim):
        jump += (velocities[i][d] - vj[d]) * (dx[d] / (r + scalar_t(wp.static(_EPSILON))))
    mass = masses[j]
    return mass, w, dw, _vec2(mass * jump * g, scalar_t(1.))


@wp.kernel
def _sweep(
    x: vecArray_t, v: wp.array(dtype=_vec3), fields: DensitySupportFields, work: SupportIteration,
    psi: wp.array(dtype=scalar_t),
    table: KernelTable, domain: domainData, adjacency: adjacencyData, neighborStatus: wp.array(dtype=int),
    hfact: scalar_t, tolerance: scalar_t, psep: scalar_t, maxSupport: scalar_t, maxIterations: int, nativePsi: bool,
):
    i = wp.tid()
    if work.active[i] == 0 or neighborStatus[0] != 0:
        return

    dim = domain.dim
    hi = fields.h[i]
    invH = scalar_t(1.) / hi
    invVolume = invH if dim == 1 else invH * invH
    invGradient = invVolume * invH
    massI = fields.mass[i]
    rho = massI * (table.w[0] * invVolume)
    dwdh = -scalar_t(dim) * rho * invH
    neighbors = adjacency.numNeighbors[i]
    rho, dwdh, auxiliary = gatherDensityMoments(
        _tablePair, adjacency.neighborOffsets[i], neighbors, adjacency.neighborList,
        i, x[i], _vec3(invH, invVolume, invGradient), x, fields.mass, v, domain, table,
        rho, dwdh, _vec2(scalar_t(0.)))
    count = int(auxiliary[1]) + 1

    fullSweep = work.activeCount[0] == x.shape[0]
    if fullSweep:
        count = neighbors + 1
    elif nativePsi:
        # v2.1 density_partial clears psi for every visited MHD row. Its
        # primitive refresh subsequently mirrors updated psi to ghost rows.
        psi[i] = scalar_t(0.)

    if rho <= scalar_t(0.) or not wp.isfinite(rho):
        wp.atomic_or(work.status, 0, wp.static(INVALID_DENSITY))
        return
    dhdrho = massDensitySupportDerivative(hi, rho, dim)
    omega = scalar_t(1.) - dhdrho * dwdh
    if omega == scalar_t(0.):
        omega = scalar_t(1.)
    if not wp.isfinite(omega):
        wp.atomic_or(work.status, 0, wp.static(INVALID_DENSITY))
        return

    proposed = densitySupportNewtonStep(hi, rho, massI, hfact, dim, omega, dhdrho)
    proposed = wp.clamp(proposed, scalar_t(0.8) * hi, scalar_t(1.2) * hi)
    if proposed <= scalar_t(0.) or omega <= scalar_t(0.) or work.sweeps[0] > 100:
        measure = massI / rho
        proposed = hfact * (measure if dim == 1 else wp.sqrt(measure))
    if count <= 1:
        proposed = hi + psep

    fields.rho[i] = rho
    fields.omega[i] = omega
    fields.drho[i] = auxiliary[0] * (scalar_t(1.) / omega)
    fields.dh[i] = dhdrho * fields.drho[i]
    acceptDensitySupport(i, fields, work, proposed, table.radius, tolerance, maxSupport, maxIterations)


class SPMHDDensity(ResidentMonaghan):
    """Supply the release's table, reflected velocity and partial-row rules."""

    def __init__(self, state, config, *, maxSupport, neighborsPerParticle=128):
        self.config = config
        neighbors = SPMHDNeighbors(state, config, maxSupport=maxSupport,
                                   neighborsPerParticle=neighborsPerParticle)
        super().__init__(neighbors, config.radius, config.maxdensits,
                         fixed=config.dim == 1 and not config.reflecting)

    def auxiliaryFields(self, state):
        return warpView(state.velocities, _vec3), warpView(state.cleaning)

    def sweep(self, positions, fields, adjacency, velocity, psi):
        cfg, neighbors = self.config, self.neighbors
        x = warpView(positions, wp.types.vector(length=cfg.dim, dtype=scalar_t))
        wp.launch(_sweep, self.n, device=self.device,
                  inputs=[x, velocity, fields, self.work, psi, neighbors.table, neighbors.domain,
                          adjacency, neighbors.status, scalar_t(cfg.hfact), scalar_t(cfg.tolh),
                          scalar_t(cfg.psep), scalar_t(neighbors.maxSupport), self.maxIterations,
                          cfg.idivbzero == 2])
