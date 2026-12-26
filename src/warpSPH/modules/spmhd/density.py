"""Release-compatible density, grad-h and h iteration on Warp graph nodes."""

from typing import Any

import warp as wp

from warpSPHCore.dataTypes import adjacencyData, domainData
from warpSPHCore.math.wp_pow import iPow
from warpSPHCore.type_config import index_t, scalar_t, vecArray_t

from ..adaptiveSupport.residentMonaghan import (
    INVALID_DENSITY, NOT_CONVERGED, DensitySupportFields, ResidentMonaghan, SupportIteration,
    acceptDensitySupport, densitySupportNewtonStep, massDensitySupportDerivative,
)
from ..density.moments import gatherDensityMoments

from .neighbors import (
    PARTICLE_BLOCK_SIZE, SUPPORT_EXCEEDED, KernelTable, SPMHDNeighbors, kernelValueGradient, pairGeometry, warpView,
)

wp.set_module_options({'block_dim': PARTICLE_BLOCK_SIZE, 'enable_backward': False, 'fuse_fp': False})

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


@wp.func
def _acceptPhantomMoments(
    i: int, fields: DensitySupportFields, work: SupportIteration, radius: scalar_t, tolerance: scalar_t,
    maxSupport: scalar_t, maxIterations: int, hfact: scalar_t, rho: scalar_t, dwdh: scalar_t, rawRate: scalar_t,
    evaluatedH: wp.array(dtype=scalar_t), viscositySupports: wp.array(dtype=scalar_t), boundedCandidates: bool,
):
    # Price et al. (2018), eqs. (9)-(13), and Phantom v1.0 dens.F90.
    # The release differentiates rho(h) in the Newton step and stores
    # h(rho_sum) after convergence at the sampled h.
    hi = fields.h[i]
    mass = fields.mass[i]
    rhoH = mass * iPow(hfact / hi, 3)
    dhdrho = massDensitySupportDerivative(hi, rhoH, 3)
    omega = scalar_t(1.) - dhdrho * dwdh
    if not wp.isfinite(omega):
        wp.atomic_or(work.status, 0, wp.static(INVALID_DENSITY))
        return

    denominator = omega
    if omega <= scalar_t(0.):
        denominator = wp.abs(omega + scalar_t(wp.static(_EPSILON)))
    update = hi - (rhoH - rho) * (dhdrho / denominator)
    proposed = wp.clamp(update, (scalar_t(4.) / scalar_t(5.)) * hi, (scalar_t(6.) / scalar_t(5.)) * hi)
    fields.omega[i] = omega
    acceptDensitySupport(i, fields, work, proposed, radius, tolerance, maxSupport, maxIterations)
    if work.active[i] != 0:
        return

    h = hfact * wp.pow(mass / rho, scalar_t(1.) / scalar_t(3.))
    support = radius * h
    if not wp.isfinite(support) or support <= scalar_t(0.):
        wp.atomic_or(work.status, 0, wp.static(INVALID_DENSITY))
        return
    if support > maxSupport:
        wp.atomic_or(work.status, 0, wp.static(NOT_CONVERGED))
        return

    correction = scalar_t(1.) / omega
    evaluatedH[i] = hi
    if not boundedCandidates:
        viscositySupports[i] = wp.max(support, radius * hi)
    fields.h[i] = h
    fields.support[i] = support
    fields.rho[i] = rho
    # Densities and force consume float64 in the pinned build. Force reads
    # the stored float32 reciprocal of Omega and the predictor reads div(v)
    # with the same storage precision.
    fields.omega[i] = scalar_t(1.) / scalar_t(wp.float32(correction))
    fields.drho[i] = rawRate * correction
    divergence = scalar_t(wp.float32(-fields.drho[i] / rho))
    fields.dh[i] = (h / scalar_t(3.)) * divergence


@wp.kernel
def _sweep(
    x: vecArray_t, v: wp.array(dtype=_vec3), fields: DensitySupportFields, work: SupportIteration,
    psi: wp.array(dtype=scalar_t),
    table: KernelTable, domain: domainData, adjacency: adjacencyData, neighborStatus: wp.array(dtype=int),
    hfact: scalar_t, tolerance: scalar_t, psep: scalar_t, maxSupport: scalar_t, maxIterations: int, nativePsi: bool,
    boundedCandidates: bool, evaluatedH: wp.array(dtype=scalar_t), viscositySupports: wp.array(dtype=scalar_t),
):
    i = wp.tid()
    if work.active[i] == 0 or neighborStatus[0] != 0:
        return
    if boundedCandidates:
        support = fields.support[i]
        if support <= scalar_t(0.) or support > maxSupport or not wp.isfinite(support):
            wp.atomic_or(neighborStatus, 0, wp.static(SUPPORT_EXCEEDED))
            return

    dim = domain.dim
    hi = fields.h[i]
    invH = scalar_t(1.) / hi
    invVolume = iPow(invH, dim)
    invGradient = invVolume * invH
    massI = fields.mass[i]
    w0 = table.w0 if table.analyticM6 else table.w[0]
    rho = massI * (w0 * invVolume)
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
    elif nativePsi and not table.analyticM6:
        # v2.1 density_partial clears psi for every visited MHD row. Its
        # primitive refresh subsequently mirrors updated psi to ghost rows.
        psi[i] = scalar_t(0.)

    if rho <= scalar_t(0.) or not wp.isfinite(rho):
        wp.atomic_or(work.status, 0, wp.static(INVALID_DENSITY))
        return
    if table.analyticM6:
        _acceptPhantomMoments(i, fields, work, table.radius, tolerance, maxSupport, maxIterations,
                              hfact, rho, dwdh, auxiliary[0], evaluatedH, viscositySupports, boundedCandidates)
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

    def __init__(self, state, config, *, maxSupport, neighborsPerParticle=128, boundedCandidates=False,
                 domain=None):
        self.config = config
        self.boundedCandidates = bool(boundedCandidates)
        neighbors = SPMHDNeighbors(state, config, maxSupport=maxSupport, neighborsPerParticle=neighborsPerParticle,
                                   boundedCandidates=self.boundedCandidates, domain=domain)
        super().__init__(neighbors, config.radius, config.maxdensits,
                         fixed=config.hasFixed)
        self.phantomEvaluatedH = None
        self._phantomEvaluatedH = None
        self._phantomViscositySupports = None
        if config.phantom:
            self.phantomEvaluatedH = state.smoothingLengths.new_empty((self.n,))
            self._phantomEvaluatedH = warpView(self.phantomEvaluatedH)
            if not self.boundedCandidates:
                self._phantomViscositySupports = wp.empty(self.n, dtype=scalar_t, device=self.device)

    def _prepareSweepNeighbors(self, positions, fields):
        if not self.boundedCandidates:
            return super()._prepareSweepNeighbors(positions, fields)
        # Only coordinates define the candidate topology. Three-dimensional
        # density, viscosity and force each enforce their physical q cutoff.
        self.neighbors.buildGrid(positions, fields.support)
        candidates = self.neighbors.collectBounded()
        return lambda: candidates

    def _enqueue(self, positions, fields, parents, auxiliary):
        super()._enqueue(positions, fields, parents, auxiliary)
        if self.config.phantom and not self.boundedCandidates:
            # Force uses stored h; the Phantom viscosity switch uses the last
            # evaluated h. Keep candidates for both and apply each cutoff in its gather.
            self.neighbors.collect(self._phantomViscositySupports)

    def auxiliaryFields(self, state):
        return warpView(state.velocities, _vec3), warpView(state.cleaning)

    def sweep(self, positions, fields, adjacency, velocity, psi):
        cfg, neighbors = self.config, self.neighbors
        x = warpView(positions, wp.types.vector(length=cfg.dim, dtype=scalar_t))
        wp.launch(_sweep, self.n, block_dim=PARTICLE_BLOCK_SIZE, device=self.device,
                  inputs=[x, velocity, fields, self.work, psi, neighbors.table, neighbors.domain,
                          adjacency, neighbors.status, scalar_t(cfg.hfact), scalar_t(cfg.tolh),
                          scalar_t(cfg.psep), scalar_t(neighbors.maxSupport), self.maxIterations,
                          cfg.idivbzero == 2, self.boundedCandidates, self._phantomEvaluatedH,
                          self._phantomViscositySupports])
