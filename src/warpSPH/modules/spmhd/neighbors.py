"""Fixed-capacity Warp MHD neighborhoods over Core's resident compact hash."""

from itertools import product
from math import isfinite
from typing import Any

import warp as wp

from warpSPHCore import DomainDescription, SupportScheme
from warpSPHCore.coreOperations._jvpCommon import buildDomainState
from warpSPHCore.dataTypes import adjacencyData, domainData
from warpSPHCore.kernels.kernelFunctions.cubicSpline import cubicSpline_k, cubicSpline_dkdq
from warpSPHCore.kernels.kernelFunctions.quinticSpline import quinticSpline_k, quinticSpline_dkdq
from warpSPHCore.radiusSearch.csr import validateEdgeCapacity, validateParticleCounts
from warpSPHCore.math.wp_distance import computeDistanceVec, project_mod
from warpSPHCore.radiusSearch.compactHash import buildFixed, makeHashMapSlots
from warpSPHCore.radiusSearch.grid_util import checkOffset
from warpSPHCore.type_config import index_t, offset_t, scalar_t, vecArray_t

from ...configurations.spmhd import spmhdDomain

# Two warps per block distribute the long, independent neighbor rows over
# more SMs. Use one launch size throughout these modules so Warp need not
# compile separate variants of the particle kernels for setup and stepping.
PARTICLE_BLOCK_SIZE = 64

wp.set_module_options({'block_dim': PARTICLE_BLOCK_SIZE, 'enable_backward': False, 'fuse_fp': False})

CAPACITY_EXCEEDED = 1
SUPPORT_EXCEEDED = 2
INVALID_GRID = 4

_TABLE_BINS = 4000
_KERNEL_PI = 3.141592653589
PHANTOM_PI = 3.1415926536  # Phantom v1.0 physcon.f90.
_M6_NORM = 1. / (120. * PHANTOM_PI)
_vec2 = wp.types.vector(length=2, dtype=scalar_t)
_int64x3 = wp.types.vector(length=3, dtype=wp.int64)


@wp.struct
class KernelTable:
    w: wp.array(dtype=scalar_t)
    gradient: wp.array(dtype=scalar_t)
    radius: scalar_t
    radiusSquared: scalar_t
    step: scalar_t
    inverseStep: scalar_t
    w0: scalar_t
    analyticM6: bool
    analyticNorm: scalar_t


@wp.kernel
def _fillTable(table: KernelTable, dim: int, quintic: bool, norm: scalar_t):
    i = wp.tid()
    # Core evaluates against r / support, while the release interpolates
    # values and slopes in (r / smoothing length)^2. Convert the polynomial
    # scale and derivative once at initialization, retaining deck constants.
    q = wp.sqrt(scalar_t(i) * table.step) / table.radius
    if quintic:
        w = scalar_t(243.) * quinticSpline_k(q, dim)
        g = scalar_t(81.) * quinticSpline_dkdq(q, dim)
    else:
        w = scalar_t(2.) * cubicSpline_k(q, dim)
        g = cubicSpline_dkdq(q, dim)
    table.w[i] = norm * w
    table.gradient[i] = norm * g


def makeKernelTable(dim, ikernel, device):
    """Build the planar table or select the analytic Phantom M6 kernel."""
    if dim not in (1, 2, 3) or ikernel not in (0, 3) or (dim == 3 and ikernel != 3):
        raise ValueError('SPMHD supports cubic and quintic on lines and planes, and M6 quintic in 3D')
    table = KernelTable()
    table.analyticM6 = dim == 3
    if table.analyticM6:
        table.radius = 3.
        table.radiusSquared = 9.
        table.analyticNorm = _M6_NORM
        table.w0 = 66. * _M6_NORM
        table.w = wp.empty(0, dtype=scalar_t, device=device)
        table.gradient = wp.empty_like(table.w)
        return table

    table.w = wp.empty(_TABLE_BINS + 1, dtype=scalar_t, device=device)
    table.gradient = wp.empty_like(table.w)
    quintic = ikernel == 3
    radius = 3. if quintic else 2.
    norm = ((1. / 120. if dim == 1 else 7. / (478. * _KERNEL_PI)) if quintic
            else (0.66666666666 if dim == 1 else 10. / (7. * _KERNEL_PI)))
    table.radius = radius
    table.radiusSquared = radius * radius
    step = radius * radius / _TABLE_BINS
    table.step = step
    table.inverseStep = 1. / step
    table.w0 = norm * (66. if quintic else 1.)
    wp.launch(_fillTable, _TABLE_BINS + 1, block_dim=PARTICLE_BLOCK_SIZE,
              inputs=[table, dim, quintic, scalar_t(norm)], device=device)
    return table


@wp.func
def kernelValueGradient(q2: scalar_t, table: KernelTable):
    """Return dimensionless (W, radial dW/dq) including both compact cutoffs."""
    if q2 >= table.radiusSquared:
        return scalar_t(0.), scalar_t(0.)
    if table.analyticM6:
        if q2 == scalar_t(0.):
            return table.w0, scalar_t(0.)
        # Core's quintic acts on r / support. Phantom M6 uses r / h,
        # including its normalization 1/(120 pi); support = 3h.
        normalizedRadius = wp.sqrt(q2) / scalar_t(3.)
        norm = table.analyticNorm
        return (norm * scalar_t(243.) * quinticSpline_k(normalizedRadius, 3),
                norm * scalar_t(81.) * quinticSpline_dkdq(normalizedRadius, 3))
    index = wp.min(int(q2 * table.inverseStep), wp.static(_TABLE_BINS - 1))
    delta = q2 - scalar_t(index) * table.step
    w = table.w[index]
    g = table.gradient[index]
    return (w + (table.w[index + 1] - w) * table.inverseStep * delta,
            g + (table.gradient[index + 1] - g) * table.inverseStep * delta)


def warpView(value, dtype=None):
    """Zero-copy Warp view of a contiguous solver field or Core work buffer."""
    if not isinstance(value, wp.array):
        return wp.from_torch(value, dtype=dtype, requires_grad=False)
    if dtype is None or value.dtype == dtype:
        return value
    return wp.array(ptr=value.ptr, shape=(value.shape[0],), dtype=dtype, device=value.device)


@wp.func
def pairGeometry(positions: vecArray_t, i: int, slot: index_t, domain: domainData):
    """Decode a physical or virtual CSR neighbor and return (j, x_i-x_j, image)."""
    n = positions.shape[0]
    j = int(slot % index_t(n))
    image = int(slot // index_t(n))
    xj = positions[j]
    if image == 1:
        wall = domain.domainMin[0]
        xj[0] = wall - (xj[0] - wall)
    elif image == 2:
        wall = domain.domainMax[0]
        xj[0] = wall - (xj[0] - wall)
    return j, computeDistanceVec(positions[i], xj, domain), image


@wp.kernel
def _initializeOffsets(offsets: wp.array(dtype=offset_t), capacity: int):
    i = wp.tid()
    offsets[i] = offset_t(i) * offset_t(capacity)


@wp.kernel
def _pack1D(x: wp.array2d(dtype=scalar_t), position: wp.array2d(dtype=scalar_t),
            reflectedLeft: wp.array(dtype=_vec2), reflectedRight: wp.array(dtype=_vec2),
            domain: domainData, reflecting: bool):
    i = wp.tid()
    xi = x[i, 0]
    position[i, 0] = xi
    position[i, 1] = scalar_t(0.)
    if reflecting:
        xmin = domain.domainMin[0]
        xmax = domain.domainMax[0]
        reflectedLeft[i] = _vec2(xmin - (xi - xmin), scalar_t(0.))
        reflectedRight[i] = _vec2(xmax - (xi - xmax), scalar_t(0.))


@wp.kernel
def _packPeriodic(x: wp.array2d(dtype=scalar_t), position: wp.array2d(dtype=scalar_t), domain: domainData):
    i, d = wp.tid()
    position[i, d] = x[i, d]
    if domain.periodicity[d]:
        position[i, d] = project_mod(x[i, d], domain.domainMin[d], domain.domainMax[d])


@wp.func
def _needsExtraCell(x: scalar_t, lo: scalar_t, hi: scalar_t, width: scalar_t, cells: int, radius: scalar_t):
    # Core's last periodic cell can be shorter than the rest when the box is
    # rectangular. A seam pair can then straddle one intervening short cell.
    lastWidth = (hi - lo) - scalar_t(cells - 1) * width
    return lastWidth < radius and wp.min(x - lo, hi - x) < radius


@wp.struct
class _VolumeSeams:
    z: wp.array(dtype=wp.vec3i)
    xz: wp.array(dtype=wp.vec3i)
    yz: wp.array(dtype=wp.vec3i)
    xyz: wp.array(dtype=wp.vec3i)


@wp.kernel
def _collect(
    positions: vecArray_t, sortedPositions: vecArray_t,
    sortedIds: wp.array(dtype=int), offsets: wp.array(dtype=wp.vec3i), cells: wp.array(dtype=int),
    xSeam: wp.array(dtype=wp.vec3i), ySeam: wp.array(dtype=wp.vec3i), xySeam: wp.array(dtype=wp.vec3i),
    hashTable: wp.array(dtype=wp.vec2i), cellTable: wp.array(dtype=_int64x3),
    cellWidth: wp.array(dtype=scalar_t), gridDomain: domainData,
    gridStatus: wp.array(dtype=int), supports: wp.array(dtype=scalar_t), maxSupport: scalar_t,
    reflectedLeft: vecArray_t, reflectedRight: vecArray_t,
    reflecting: bool, capacity: int, csr: adjacencyData, status: wp.array(dtype=int), volumeSeams: Any,
):
    i = wp.tid()
    csr.numNeighbors[i] = 0
    if gridStatus[0] != 0:
        wp.atomic_or(status, 0, wp.static(INVALID_GRID))
        return
    si = supports[i]
    if si <= scalar_t(0.) or si > maxSupport or not wp.isfinite(si):
        wp.atomic_or(status, 0, wp.static(SUPPORT_EXCEEDED))
        return

    count = int(0)
    queryCount = int(3) if reflecting else int(1)
    for image in range(queryCount):
        query = positions
        if image == 1:
            query = reflectedLeft
        elif image == 2:
            query = reflectedRight
        xi = query[i]
        if image == 1 and xi[0] < gridDomain.domainMin[0] - maxSupport:
            continue
        if image == 2 and xi[0] > gridDomain.domainMax[0] + maxSupport:
            continue
        stencil = offsets
        extendX = gridDomain.periodicity[0] and _needsExtraCell(
            xi[0], gridDomain.domainMin[0], gridDomain.domainMax[0], cellWidth[0], cells[0], maxSupport)
        extendY = gridDomain.periodicity[1] and _needsExtraCell(
            xi[1], gridDomain.domainMin[1], gridDomain.domainMax[1], cellWidth[0], cells[1], maxSupport)
        if extendX and extendY:
            stencil = xySeam
        elif extendX:
            stencil = xSeam
        elif extendY:
            stencil = ySeam
        if wp.static(len(xi) == 3):
            extendZ = gridDomain.periodicity[2] and _needsExtraCell(
                xi[2], gridDomain.domainMin[2], gridDomain.domainMax[2], cellWidth[0], cells[2], maxSupport)
            if extendZ:
                if extendX and extendY:
                    stencil = volumeSeams.xyz
                elif extendX:
                    stencil = volumeSeams.xz
                elif extendY:
                    stencil = volumeSeams.yz
                else:
                    stencil = volumeSeams.z
        for o in range(stencil.shape[0]):
            begin, countInCell = checkOffset(i, query, cells, wp.static(len(xi)), o, stencil, hashTable, cellTable,
                                             gridDomain.periodicity, gridDomain.domainMin, gridDomain.domainMax,
                                             cellWidth[0])
            for k in range(countInCell):
                candidate = begin + k
                j = sortedIds[candidate]
                if image == 0 and i == j:
                    continue
                xj = sortedPositions[candidate]
                if image == 1 and xj[0] <= gridDomain.domainMin[0]:
                    continue
                if image == 2 and xj[0] >= gridDomain.domainMax[0]:
                    continue
                dx = computeDistanceVec(xi, xj, gridDomain)
                sj = supports[j]
                cutoff = wp.max(si, sj)
                if wp.dot(dx, dx) < cutoff * cutoff:
                    if count < capacity:
                        slot = index_t(j) + index_t(image) * index_t(positions.shape[0])
                        csr.neighborList[csr.neighborOffsets[i] + offset_t(count)] = slot
                    count += 1
    if count > capacity:
        wp.atomic_or(status, 0, wp.static(CAPACITY_EXCEEDED))
    csr.numNeighbors[i] = wp.min(count, capacity)


def _collectorOverload(vectorType, volumeSeamsType):
    positions = wp.array(dtype=vectorType)
    return wp.overload(_collect, {
        'positions': positions,
        'sortedPositions': positions,
        'reflectedLeft': positions,
        'reflectedRight': positions,
        'volumeSeams': volumeSeamsType,
    })


# Register both variants before Warp loads the module for a graph capture.
_collect2D = _collectorOverload(_vec2, int)
_collect3D = _collectorOverload(wp.types.vector(length=3, dtype=scalar_t), _VolumeSeams)


class SPMHDNeighbors:
    """Core typed hash and fixed-stride CSR, all backed by persistent Warp arrays."""

    def __init__(self, state, config, *, maxSupport, neighborsPerParticle=128, boundedCandidates=False,
                 domain=None):
        wp.init()
        positions = warpView(state.positions)
        self.n, self.dim = positions.shape
        self.device = positions.device
        self.capacity = int(neighborsPerParticle)
        self.maxSupport = float(maxSupport)
        self.reflecting = config.dim == 1 and config.reflecting
        if self.dim != config.dim or self.dim not in (1, 2, 3) or self.n == 0:
            raise ValueError('SPMHD neighborhoods require a nonempty line, plane or volume state')
        if boundedCandidates and self.dim != 3:
            raise ValueError('Fixed-bound SPMHD candidates require the periodic 3D wave model')
        validateParticleCounts(self.n, self.n * (3 if self.reflecting else 1))
        validateEdgeCapacity(0, self.n * self.capacity)
        if self.capacity <= 0:
            raise ValueError('Invalid fixed neighbor capacity')
        if not isfinite(self.maxSupport) or self.maxSupport <= 0.:
            raise ValueError('Need a finite positive SPMHD support bound')
        if any(periodic and self.maxSupport >= 0.5*(hi-lo)
               for lo, hi, periodic in zip(config.xmin, config.xmax, config.periodic, strict=True)):
            raise ValueError('SPMHD minimum-image support must fit inside half the shortest period')
        if self.reflecting and self.maxSupport >= config.xmax[0] - config.xmin[0]:
            raise ValueError('SPMHD reflecting support must fit inside the tube length')

        if domain is None:
            domain = spmhdDomain(config, device=state.positions.device, dtype=state.positions.dtype)
        self.domain = buildDomainState(domain)
        gridDomain = self.domain
        if self.dim == 1:
            # Core's resident 2D grid indexes one nonperiodic dummy cell in y.
            gridDomain = buildDomainState(DomainDescription(
                domain.min.new_tensor((*config.xmin, -0.5 * self.maxSupport)),
                domain.max.new_tensor((*config.xmax, 0.5 * self.maxSupport)),
                domain.periodic.new_zeros(2), 2))
        self.gridDomain = gridDomain
        gridDim = gridDomain.dim
        typedDomain = DomainDescription(gridDomain.domainMin, gridDomain.domainMax, gridDomain.periodicity, gridDim)
        radius = wp.array([self.maxSupport], dtype=scalar_t, device=self.device)
        self.slots = makeHashMapSlots(self.n, typedDomain, radius, device=self.device, dtype=scalar_t,
                                     mode=SupportScheme.SuperSymmetric)
        self.table = makeKernelTable(self.dim, config.ikernel, self.device)
        vector = wp.types.vector(length=gridDim, dtype=scalar_t)
        self._positions = warpView(self.slots.positions, vector)
        self._sortedPositions = warpView(self.slots.sortedPositions, vector)
        self._offsets = warpView(self.slots.cellOffsets, wp.vec3i)
        def seamStencil(axes):
            offsets = []
            if self.dim > 1:
                widths = tuple(2 if axis in axes else 1 for axis in 'xyz'[:gridDim])
                offsets = [(*cell, *((0,) * (3 - gridDim)))
                           for cell in product(*(range(-r, r + 1) for r in widths))]
            return wp.array(offsets, dtype=wp.vec3i, device=self.device)

        self._seams = tuple(seamStencil(axes) for axes in ('x', 'y', 'xy'))
        # NDSPMHD's 2D grid uses only the three direct stencil arguments.
        # Its specialization never reads the extra volume argument.
        self._collector = _collect2D
        self._volumeSeams = 0
        if gridDim == 3:
            self._collector = _collect3D
            self._volumeSeams = _VolumeSeams()
            for axes in ('z', 'xz', 'yz', 'xyz'):
                setattr(self._volumeSeams, axes, seamStencil(axes))
        self._hashTable = warpView(self.slots.hashTableBuffer, wp.vec2i)
        self._cellTable = warpView(self.slots.sortedCellTable, _int64x3)
        self._left = wp.empty(self.n if self.reflecting else 0, dtype=vector, device=self.device)
        self._right = wp.empty_like(self._left)

        self.adjacency = adjacencyData()
        self.adjacency.neighborOffsets = wp.empty(self.n, dtype=offset_t, device=self.device)
        self.adjacency.neighborList = wp.empty(self.n * self.capacity, dtype=index_t, device=self.device)
        self.adjacency.numNeighbors = wp.zeros(self.n, dtype=int, device=self.device)
        self.status = wp.zeros(1, dtype=int, device=self.device)
        self._candidateSupports = (
            wp.full(self.n, self.maxSupport, dtype=scalar_t, device=self.device) if boundedCandidates else None
        )
        wp.launch(_initializeOffsets, self.n, block_dim=PARTICLE_BLOCK_SIZE,
                  inputs=[self.adjacency.neighborOffsets, self.capacity], device=self.device)

    def buildGrid(self, positions, supports):
        """Build the static-shape spatial lookup once for this stage geometry."""
        self.status.zero_()
        if self.dim == 1:
            wp.launch(_pack1D, self.n, block_dim=PARTICLE_BLOCK_SIZE,
                      inputs=[positions, self.slots.positions, self._left, self._right,
                              self.domain, self.reflecting], device=self.device)
        else:
            wp.launch(_packPeriodic, (self.n, self.dim), block_dim=PARTICLE_BLOCK_SIZE,
                      inputs=[positions, self.slots.positions, self.domain],
                      device=self.device)
        wp.copy(self.slots.supports, supports)
        buildFixed(self.slots, backend='warp')

    def collectBounded(self):
        """Collect an ordered superset for all valid supports at this stage."""
        if self._candidateSupports is None:
            raise ValueError('Fixed-bound SPMHD candidates are disabled')
        return self.collect(self._candidateSupports)

    def collect(self, supports):
        """Refresh directed row counts using current supports without reallocating."""
        slots = self.slots
        wp.launch(self._collector, self.n, block_dim=PARTICLE_BLOCK_SIZE,
                  inputs=[self._positions, self._sortedPositions, slots.sortIndex, self._offsets, slots.numCellsT,
                          *self._seams, self._hashTable, self._cellTable, slots.hCell, self.gridDomain, slots.status,
                          supports, scalar_t(self.maxSupport), self._left, self._right, self.reflecting,
                          self.capacity, self.adjacency, self.status, self._volumeSeams],
                  device=self.device)
        return self.adjacency
