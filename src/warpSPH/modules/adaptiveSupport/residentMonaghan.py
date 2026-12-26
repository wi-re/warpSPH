"""Graph-resident Monaghan support solve using a caller's density moments.

The eager Monaghan solver uses h - h(rho) as its Newton residual. On
resident arrays the equivalent density residual m/(h/eta)^dim - rho
allows one gather per sweep, with no closing density pass or host
convergence read. The caller supplies the discrete kernel and step
policy. The accepted h is the one at which the returned moments were
evaluated.
"""

from abc import ABC, abstractmethod

import warp as wp

from warpSPHCore.math.wp_pow import iPow
from warpSPHCore.type_config import scalar_t

wp.set_module_options({'enable_backward': False, 'fuse_fp': False})

NOT_CONVERGED = 8
INVALID_DENSITY = 16


@wp.struct
class DensitySupportFields:
    mass: wp.array(dtype=scalar_t)
    rho: wp.array(dtype=scalar_t)
    h: wp.array(dtype=scalar_t)
    support: wp.array(dtype=scalar_t)
    omega: wp.array(dtype=scalar_t)
    drho: wp.array(dtype=scalar_t)
    dh: wp.array(dtype=scalar_t)


@wp.struct
class SupportIteration:
    entryH: wp.array(dtype=scalar_t)
    active: wp.array(dtype=int)
    activeCount: wp.array(dtype=int)
    remaining: wp.array(dtype=int)
    sweeps: wp.array(dtype=int)
    running: wp.array(dtype=int)
    status: wp.array(dtype=int)


@wp.func
def massDensitySupportDerivative(h: scalar_t, rho: scalar_t, dim: int):
    """Jacobian of h = eta (m/rho)^(1/dim)."""
    return -h / (rho * scalar_t(dim))


@wp.func
def densitySupportNewtonStep(h: scalar_t, rho: scalar_t, mass: scalar_t, eta: scalar_t,
                             dim: int, omega: scalar_t, dhdrho: scalar_t):
    """Newton update on the density form of the Monaghan constraint."""
    residual = mass / iPow(h / eta, dim) - rho
    return h - residual / (omega / dhdrho)


@wp.func
def acceptDensitySupport(
    row: int, fields: DensitySupportFields, work: SupportIteration,
    proposed: scalar_t, radius: scalar_t, tolerance: scalar_t, maxSupport: scalar_t, maxIterations: int,
):
    """Keep the current consistent moments, or request another sweep."""
    h = fields.h[row]
    if wp.abs(proposed - h) / work.entryH[row] >= tolerance or fields.omega[row] <= scalar_t(0.):
        support = radius * proposed
        if not wp.isfinite(support) or support <= scalar_t(0.):
            wp.atomic_or(work.status, 0, wp.static(INVALID_DENSITY))
            return
        if support > maxSupport:
            wp.atomic_or(work.status, 0, wp.static(NOT_CONVERGED))
            return
        if work.sweeps[0] < maxIterations:
            fields.h[row] = proposed
            fields.support[row] = support
        wp.atomic_add(work.remaining, 0, 1)
    else:
        work.active[row] = 0


@wp.kernel
def _startRows(fields: DensitySupportFields, work: SupportIteration,
               radius: scalar_t, fixedParent: wp.array(dtype=int)):
    i = wp.tid()
    h = fields.h[i]
    work.entryH[i] = h
    fields.support[i] = radius * h
    fields.drho[i] = scalar_t(0.)
    fields.dh[i] = scalar_t(0.)
    work.active[i] = 1
    if fixedParent.shape[0] > 0 and fixedParent[i] >= 0:
        work.active[i] = 0


@wp.kernel
def _startControl(work: SupportIteration, n: int):
    work.activeCount[0] = n
    work.remaining[0] = 0
    work.sweeps[0] = 0
    work.running[0] = 1
    work.status[0] = 0


@wp.kernel
def _startSweep(work: SupportIteration):
    work.sweeps[0] += 1
    work.remaining[0] = 0


@wp.kernel
def _finishSweep(work: SupportIteration, neighborStatus: wp.array(dtype=int), maxIterations: int):
    remaining = work.remaining[0]
    work.activeCount[0] = remaining
    if remaining > 0 and work.sweeps[0] >= maxIterations:
        work.status[0] = work.status[0] | wp.static(NOT_CONVERGED)
    work.running[0] = int(remaining > 0 and work.status[0] == 0 and neighborStatus[0] == 0)


@wp.kernel
def _combineStatus(firstDensity: wp.array(dtype=int), firstNeighbors: wp.array(dtype=int),
                   density: wp.array(dtype=int), neighbors: wp.array(dtype=int)):
    density[0] = density[0] | firstDensity[0]
    neighbors[0] = neighbors[0] | firstNeighbors[0]


@wp.kernel
def _copyFixedDensity(fields: DensitySupportFields, fixedParent: wp.array(dtype=int)):
    i = wp.tid()
    j = fixedParent[i]
    if j >= 0:
        fields.rho[i] = fields.rho[j]
        fields.omega[i] = fields.omega[j]
        fields.h[i] = fields.h[j]
        fields.support[i] = fields.support[j]
        fields.drho[i] = fields.drho[j]
        fields.dh[i] = fields.dh[j]


class ResidentMonaghan(ABC):
    """Own the grid, active rows and convergence for a fixed-storage stage.

    A specialization supplies the particle moments for one sweep. Its extra
    device inputs participate in the graph key, like the common fields.
    """

    def __init__(self, neighbors, radius, maxIterations, *, fixed=False):
        self.neighbors, self.radius, self.maxIterations = neighbors, radius, maxIterations
        self.n, self.device = neighbors.n, neighbors.device
        self.fixed = fixed
        self.work = SupportIteration()
        self.work.entryH = wp.empty(self.n, dtype=scalar_t, device=self.device)
        self.work.active = wp.empty(self.n, dtype=int, device=self.device)
        for name in ('activeCount', 'remaining', 'sweeps', 'running', 'status'):
            setattr(self.work, name, wp.zeros(1, dtype=int, device=self.device))
        self.status = self.work.status
        self._noParents = wp.empty(0, dtype=int, device=self.device)
        self._graphKey = self._graph = None

    def saveStatus(self):
        return wp.clone(self.status), wp.clone(self.neighbors.status)

    def includeStatus(self, previous):
        wp.launch(_combineStatus, 1, inputs=[*previous, self.status, self.neighbors.status], device=self.device)

    def auxiliaryFields(self, state):
        return ()

    @abstractmethod
    def sweep(self, positions, fields, adjacency, *auxiliary):
        """Evaluate active rows, store moments and call acceptDensitySupport."""

    def _prepareSweepNeighbors(self, positions, fields):
        """Build the stage grid and return the adjacency provider for each sweep."""
        grid = self.neighbors
        grid.buildGrid(positions, fields.support)
        return lambda: grid.collect(fields.support)

    def _enqueue(self, positions, fields, parents, auxiliary):
        work, grid = self.work, self.neighbors
        wp.launch(_startRows, self.n, inputs=[fields, work, self.radius, parents], device=self.device)
        wp.launch(_startControl, 1, inputs=[work, self.n], device=self.device)
        sweepNeighbors = self._prepareSweepNeighbors(positions, fields)

        def iteration():
            wp.launch(_startSweep, 1, inputs=[work], device=self.device)
            self.sweep(positions, fields, sweepNeighbors(), *auxiliary)
            if self.fixed:
                wp.launch(_copyFixedDensity, self.n, inputs=[fields, parents], device=self.device)
            wp.launch(_finishSweep, 1, inputs=[work, grid.status, self.maxIterations], device=self.device)

        wp.capture_while(work.running, iteration)
        if self.fixed:
            grid.collect(fields.support)

    def refresh(self, state, out):
        """Solve in place. Initial and isolated calls also use a device loop."""
        args = (state.masses, state.densities, state.smoothingLengths, state.supports,
                state.omega, out.drhodt, out.dhdt)
        positions = wp.from_torch(state.positions, requires_grad=False)
        fields = DensitySupportFields()
        for name, tensor in zip(('mass', 'rho', 'h', 'support', 'omega', 'drho', 'dh'), args, strict=True):
            setattr(fields, name, wp.from_torch(tensor, requires_grad=False))
        parents = wp.from_torch(state.fixedParent) if self.fixed else self._noParents
        auxiliary = self.auxiliaryFields(state)
        if self.device.is_cuda and not self.device.is_capturing:
            key = (positions.ptr, parents.ptr, *(t.data_ptr() for t in args), *(a.ptr for a in auxiliary))
            if key != self._graphKey:
                with wp.ScopedCapture(device=self.device, apic=False) as capture:
                    self._enqueue(positions, fields, parents, auxiliary)
                self._graph, self._graphKey = capture.graph, key
            wp.capture_launch(self._graph)
        else:
            self._enqueue(positions, fields, parents, auxiliary)
        return self.neighbors.adjacency
