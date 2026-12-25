"""Release-compatible density, grad-h and h iteration on Warp graph nodes."""

import warp as wp

from warpSPHCore.dataTypes import adjacencyData, domainData
from warpSPHCore.type_config import offset_t, scalar_t, vecArray_t

from .neighbors import KernelTable, SPMHDNeighbors, kernelValueGradient, pairGeometry, warpView

wp.set_module_options({'enable_backward': False, 'fuse_fp': False})

NOT_CONVERGED = 8
INVALID_DENSITY = 16
_EPSILON = 2.220446049250313e-16 if scalar_t == wp.float64 else 1.1920928955078125e-7
_vec3 = wp.types.vector(length=3, dtype=scalar_t)


@wp.struct
class _DensityFields:
    mass: wp.array(dtype=scalar_t)
    rho: wp.array(dtype=scalar_t)
    h: wp.array(dtype=scalar_t)
    support: wp.array(dtype=scalar_t)
    omega: wp.array(dtype=scalar_t)
    psi: wp.array(dtype=scalar_t)
    drho: wp.array(dtype=scalar_t)
    dh: wp.array(dtype=scalar_t)
    fixedParent: wp.array(dtype=int)


@wp.struct
class _Iteration:
    entryH: wp.array(dtype=scalar_t)
    active: wp.array(dtype=int)
    activeCount: wp.array(dtype=int)
    remaining: wp.array(dtype=int)
    sweeps: wp.array(dtype=int)
    running: wp.array(dtype=int)
    status: wp.array(dtype=int)


@wp.kernel
def _combineStatus(firstDensity: wp.array(dtype=int), firstNeighbors: wp.array(dtype=int),
                   density: wp.array(dtype=int), neighbors: wp.array(dtype=int)):
    density[0] = density[0] | firstDensity[0]
    neighbors[0] = neighbors[0] | firstNeighbors[0]


@wp.kernel
def _startRows(fields: _DensityFields, work: _Iteration, radius: scalar_t):
    i = wp.tid()
    h = fields.h[i]
    work.entryH[i] = h
    fields.support[i] = radius * h
    fields.drho[i] = scalar_t(0.)
    fields.dh[i] = scalar_t(0.)
    work.active[i] = 1
    if fields.fixedParent.shape[0] > 0 and fields.fixedParent[i] >= 0:
        work.active[i] = 0


@wp.kernel
def _startControl(work: _Iteration, n: int):
    work.activeCount[0] = n
    work.remaining[0] = 0
    work.sweeps[0] = 0
    work.running[0] = 1
    work.status[0] = 0


@wp.kernel
def _startSweep(work: _Iteration):
    work.sweeps[0] += 1
    work.remaining[0] = 0


@wp.kernel
def _sweep(
    x: vecArray_t, v: wp.array(dtype=_vec3), fields: _DensityFields, work: _Iteration,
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
    continuity = scalar_t(0.)
    neighbors = adjacency.numNeighbors[i]
    count = int(1)
    begin = adjacency.neighborOffsets[i]
    for edge in range(neighbors):
        j, dx, image = pairGeometry(x, i, adjacency.neighborList[begin + offset_t(edge)], domain)
        distanceSquared = wp.dot(dx, dx)
        q2 = distanceSquared * (invH * invH)
        if q2 < table.radiusSquared:
            count += 1
            r = wp.sqrt(distanceSquared)
            kernel, gradient = kernelValueGradient(q2, table)
            w = kernel * invVolume
            g = gradient * invGradient
            massJ = fields.mass[j]
            rho += massJ * w
            dwdh += massJ * (-r * g * invH - scalar_t(dim) * w * invH)
            vj = v[j]
            if image != 0:
                vj[0] = -vj[0]
            jump = scalar_t(0.)
            for d in range(dim):
                jump += (v[i][d] - vj[d]) * (dx[d] / (r + scalar_t(wp.static(_EPSILON))))
            continuity += massJ * jump * g

    fullSweep = work.activeCount[0] == x.shape[0]
    if fullSweep:
        count = neighbors + 1
    elif nativePsi:
        # v2.1 density_partial clears psi for every visited MHD row. Its
        # primitive refresh subsequently mirrors updated psi to ghost rows.
        fields.psi[i] = scalar_t(0.)

    if rho <= scalar_t(0.) or not wp.isfinite(rho):
        wp.atomic_or(work.status, 0, wp.static(INVALID_DENSITY))
        return
    dhdrho = -hi / (scalar_t(dim) * rho)
    omega = scalar_t(1.) - dhdrho * dwdh
    if omega == scalar_t(0.):
        omega = scalar_t(1.)
    if not wp.isfinite(omega):
        wp.atomic_or(work.status, 0, wp.static(INVALID_DENSITY))
        return

    knownVolume = hi / hfact
    if dim == 2:
        knownVolume = knownVolume * knownVolume
    residual = massI / knownVolume - rho
    proposed = hi - residual / (omega / dhdrho)
    proposed = wp.clamp(proposed, scalar_t(0.8) * hi, scalar_t(1.2) * hi)
    if proposed <= scalar_t(0.) or omega <= scalar_t(0.) or work.sweeps[0] > 100:
        measure = massI / rho
        proposed = hfact * (measure if dim == 1 else wp.sqrt(measure))
    if count <= 1:
        proposed = hi + psep

    fields.rho[i] = rho
    fields.omega[i] = omega
    fields.drho[i] = continuity * (scalar_t(1.) / omega)
    fields.dh[i] = dhdrho * fields.drho[i]
    unfinished = wp.abs(proposed - hi) / work.entryH[i] >= tolerance or omega <= scalar_t(0.)
    if unfinished:
        newSupport = table.radius * proposed
        if not wp.isfinite(newSupport) or newSupport <= scalar_t(0.):
            wp.atomic_or(work.status, 0, wp.static(INVALID_DENSITY))
            return
        if newSupport > maxSupport:
            wp.atomic_or(work.status, 0, wp.static(NOT_CONVERGED))
            return
        if work.sweeps[0] < maxIterations:
            fields.h[i] = proposed
            fields.support[i] = newSupport
        wp.atomic_add(work.remaining, 0, 1)
    else:
        work.active[i] = 0


@wp.kernel
def _copyFixedDensity(fields: _DensityFields):
    i = wp.tid()
    j = fields.fixedParent[i]
    if j >= 0:
        fields.rho[i] = fields.rho[j]
        fields.omega[i] = fields.omega[j]
        fields.h[i] = fields.h[j]
        fields.support[i] = fields.support[j]
        fields.drho[i] = fields.drho[j]
        fields.dh[i] = fields.dh[j]


@wp.kernel
def _finishSweep(work: _Iteration, neighborStatus: wp.array(dtype=int), maxIterations: int):
    remaining = work.remaining[0]
    work.activeCount[0] = remaining
    if remaining > 0 and work.sweeps[0] >= maxIterations:
        work.status[0] = work.status[0] | wp.static(NOT_CONVERGED)
    work.running[0] = int(remaining > 0 and work.status[0] == 0 and neighborStatus[0] == 0)


class SPMHDDensity:
    """Fixed-shape workspace for in-place rho/h/Omega and density derivatives."""

    def __init__(self, state, config, *, maxSupport, neighborsPerParticle=128):
        self.config = config
        self.neighbors = SPMHDNeighbors(state, config, maxSupport=maxSupport,
                                        neighborsPerParticle=neighborsPerParticle)
        self.kernel = self.neighbors.table
        self.device = self.neighbors.device
        self.n = self.neighbors.n
        self.work = _Iteration()
        self.work.entryH = wp.empty(self.n, dtype=scalar_t, device=self.device)
        self.work.active = wp.empty(self.n, dtype=int, device=self.device)
        for name in ('activeCount', 'remaining', 'sweeps', 'running', 'status'):
            setattr(self.work, name, wp.zeros(1, dtype=int, device=self.device))
        self.status = self.work.status
        self._noParents = wp.empty(0, dtype=int, device=self.device)
        self._eagerGraphs = {}

    def saveStatus(self):
        """Retain the primitive solve flags across the second startup solve."""
        return wp.clone(self.status), wp.clone(self.neighbors.status)

    def includeStatus(self, previous):
        wp.launch(_combineStatus, 1, inputs=[*previous, self.status, self.neighbors.status], device=self.device)

    def _enqueue(self, positions, v, fields):
        cfg, work, neighbors = self.config, self.work, self.neighbors
        kw = dict(device=self.device)
        wp.launch(_startRows, self.n, inputs=[fields, work, self.kernel.radius], **kw)
        wp.launch(_startControl, 1, inputs=[work, self.n], **kw)
        neighbors.buildGrid(positions, fields.support)
        x = warpView(positions, wp.types.vector(length=cfg.dim, dtype=scalar_t))
        fixed = fields.fixedParent.shape[0] != 0 and cfg.dim == 1 and not cfg.reflecting

        def sweep():
            adjacency = neighbors.collect(fields.support)
            wp.launch(_startSweep, 1, inputs=[work], **kw)
            wp.launch(_sweep, self.n,
                      inputs=[x, v, fields, work, self.kernel, neighbors.domain, adjacency, neighbors.status,
                              scalar_t(cfg.hfact), scalar_t(cfg.tolh), scalar_t(cfg.psep),
                              scalar_t(neighbors.maxSupport), cfg.maxdensits, cfg.idivbzero == 2], **kw)
            if fixed:
                wp.launch(_copyFixedDensity, self.n, inputs=[fields], **kw)
            wp.launch(_finishSweep, 1, inputs=[work, neighbors.status, cfg.maxdensits], **kw)

        wp.capture_while(work.running, sweep)
        if fixed:
            neighbors.collect(fields.support)

    def refresh(self, state, out):
        """Build and solve in-place, returning the current Core CSR view."""
        positions = warpView(state.positions)
        velocity = warpView(state.velocities, _vec3)
        fields = _DensityFields()
        fields.mass = warpView(state.masses)
        fields.rho = warpView(state.densities)
        fields.h = warpView(state.smoothingLengths)
        fields.support = warpView(state.supports)
        fields.omega = warpView(state.omega)
        fields.psi = warpView(state.cleaning)
        fields.drho = warpView(out.drhodt)
        fields.dh = warpView(out.dhdt)
        fields.fixedParent = self._noParents if state.fixedParent is None else warpView(state.fixedParent)

        if self.device.is_cuda and not self.device.is_capturing:
            # Startup and isolated operator calls also use device conditionals.
            # Retain one graph per static field allocation, not a per-sweep poll.
            key = (positions.ptr, velocity.ptr, *(getattr(fields, key).ptr for key in (
                'mass', 'rho', 'h', 'support', 'omega', 'psi', 'drho', 'dh', 'fixedParent')))
            graph = self._eagerGraphs.get(key)
            if graph is None:
                with wp.ScopedCapture(device=self.device, apic=False) as capture:
                    self._enqueue(positions, velocity, fields)
                graph = capture.graph
                # The fallback is used for startup or an isolated workspace;
                # keep a single graph when callers supply changing allocations.
                self._eagerGraphs = {key: graph}
            wp.capture_launch(graph)
        else:
            self._enqueue(positions, velocity, fields)
        return self.neighbors.adjacency
