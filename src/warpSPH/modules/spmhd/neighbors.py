"""Fixed-capacity Warp MHD neighborhoods over Core's resident compact hash."""

from math import isfinite

import warp as wp

from warpSPHCore import DomainDescription, SupportScheme
from warpSPHCore.dataTypes import adjacencyData, domainData
from warpSPHCore.math.wp_distance import computeDistanceVec, project_mod
from warpSPHCore.radiusSearch.compactHash import buildFixed, makeHashMapSlots
from warpSPHCore.radiusSearch.grid_util import checkOffset
from warpSPHCore.type_config import index_t, offset_t, scalar_t, vecArray_t

wp.set_module_options({'enable_backward': False, 'fuse_fp': False})

CAPACITY_EXCEEDED = 1
SUPPORT_EXCEEDED = 2
INVALID_GRID = 4

_TABLE_BINS = 4000
_KERNEL_PI = 3.141592653589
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


@wp.kernel
def _fillTable(table: KernelTable, quintic: bool, norm: scalar_t):
    i = wp.tid()
    q2 = scalar_t(i) * table.step
    q = wp.sqrt(q2)
    w = scalar_t(0.)
    g = scalar_t(0.)
    if quintic:
        a = wp.max(scalar_t(1.) - q, scalar_t(0.))
        b = wp.max(scalar_t(2.) - q, scalar_t(0.))
        c = wp.max(scalar_t(3.) - q, scalar_t(0.))
        a4 = a * a * a * a
        b4 = b * b * b * b
        c4 = c * c * c * c
        if q < scalar_t(1.):
            q4 = q2 * q2
            w = scalar_t(66.) - scalar_t(60.) * q2 + scalar_t(30.) * q4 - scalar_t(10.) * q4 * q
        else:
            w = c4 * c - scalar_t(6.) * b4 * b
        g = -scalar_t(5.) * c4 + scalar_t(30.) * b4 - scalar_t(75.) * a4
    elif q < scalar_t(1.):
        w = scalar_t(1.) - scalar_t(1.5) * q2 + scalar_t(0.75) * q * q2
        g = -scalar_t(3.) * q + scalar_t(2.25) * q2
    elif q < scalar_t(2.):
        d = scalar_t(2.) - q
        w = scalar_t(0.25) * d * d * d
        g = -scalar_t(0.75) * d * d
    table.w[i] = norm * w
    table.gradient[i] = norm * g


def makeKernelTable(dim, ikernel, device):
    """Allocate and fill independently tabulated W and W' in v2.1 q² units."""
    if dim not in (1, 2) or ikernel not in (0, 3):
        raise ValueError('SPMHD kernel tables support cubic and quintic in one or two dimensions')
    table = KernelTable()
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
    wp.launch(_fillTable, _TABLE_BINS + 1, inputs=[table, quintic, scalar_t(norm)], device=device)
    return table


@wp.func
def kernelValueGradient(q2: scalar_t, table: KernelTable):
    """Return dimensionless (W, radial dW/dq) including both compact cutoffs."""
    if q2 >= table.radiusSquared:
        return scalar_t(0.), scalar_t(0.)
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


def _domain(lo, hi, periodic, device):
    result = domainData()
    result.domainMin = wp.array(lo, dtype=scalar_t, device=device)
    result.domainMax = wp.array(hi, dtype=scalar_t, device=device)
    result.periodicity = wp.array(periodic, dtype=wp.bool, device=device)
    result.dim = len(lo)
    return result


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
    position[i, d] = project_mod(x[i, d], domain.domainMin[d], domain.domainMax[d])


@wp.func
def _needsExtraCell(x: scalar_t, lo: scalar_t, hi: scalar_t, width: scalar_t, cells: int, radius: scalar_t):
    # Core's last periodic cell can be shorter than the rest when the box is
    # rectangular. A seam pair can then straddle one intervening short cell.
    lastWidth = (hi - lo) - scalar_t(cells - 1) * width
    return lastWidth < radius and wp.min(x - lo, hi - x) < radius


@wp.kernel
def _collect(
    positions: wp.array(dtype=_vec2), sortedPositions: wp.array(dtype=_vec2),
    sortedIds: wp.array(dtype=int), offsets: wp.array(dtype=wp.vec3i), cells: wp.array(dtype=int),
    xSeam: wp.array(dtype=wp.vec3i), ySeam: wp.array(dtype=wp.vec3i), xySeam: wp.array(dtype=wp.vec3i),
    hashTable: wp.array(dtype=wp.vec2i), cellTable: wp.array(dtype=_int64x3),
    cellWidth: wp.array(dtype=scalar_t), gridDomain: domainData,
    gridStatus: wp.array(dtype=int), supports: wp.array(dtype=scalar_t), maxSupport: scalar_t,
    reflectedLeft: wp.array(dtype=_vec2), reflectedRight: wp.array(dtype=_vec2),
    reflecting: bool, capacity: int, csr: adjacencyData, status: wp.array(dtype=int),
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
        if gridDomain.periodicity[0]:
            extendX = _needsExtraCell(xi[0], gridDomain.domainMin[0], gridDomain.domainMax[0],
                                      cellWidth[0], cells[0], maxSupport)
            extendY = _needsExtraCell(xi[1], gridDomain.domainMin[1], gridDomain.domainMax[1],
                                      cellWidth[0], cells[1], maxSupport)
            if extendX and extendY:
                stencil = xySeam
            elif extendX:
                stencil = xSeam
            elif extendY:
                stencil = ySeam
        for o in range(stencil.shape[0]):
            begin, countInCell = checkOffset(i, query, cells, 2, o, stencil, hashTable, cellTable,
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


class SPMHDNeighbors:
    """Core typed hash and fixed-stride CSR, all backed by persistent Warp arrays."""

    def __init__(self, state, config, *, maxSupport, neighborsPerParticle=128):
        wp.init()
        positions = warpView(state.positions)
        self.n, self.dim = positions.shape
        self.device = positions.device
        self.capacity = int(neighborsPerParticle)
        self.maxSupport = float(maxSupport)
        self.reflecting = config.dim == 1 and config.reflecting
        if self.dim != config.dim or self.dim not in (1, 2) or not 0 < self.n < (2**31 - 1) // 3:
            raise ValueError('SPMHD neighborhoods require a nonempty one- or two-dimensional particle state')
        if self.capacity <= 0 or self.n * self.capacity >= 2**31:
            raise ValueError('Invalid fixed neighbor capacity')
        if not isfinite(self.maxSupport) or self.maxSupport <= 0.:
            raise ValueError('Need a finite positive SPMHD support bound')
        if self.dim == 2 and any(self.maxSupport >= 0.5 * (hi - lo) for lo, hi in zip(config.xmin, config.xmax)):
            raise ValueError('SPMHD minimum-image support must fit inside half the shortest period')
        if self.reflecting and self.maxSupport >= config.xmax[0] - config.xmin[0]:
            raise ValueError('SPMHD reflecting support must fit inside the tube length')

        periodic = (self.dim == 2,) * self.dim
        self.domain = _domain(config.xmin, config.xmax, periodic, self.device)
        gridDomain = self.domain
        if self.dim == 1:
            # Core's resident 2D grid indexes one nonperiodic dummy cell in y.
            gridDomain = _domain((*config.xmin, -0.5 * self.maxSupport),
                                 (*config.xmax, 0.5 * self.maxSupport), (False, False), self.device)
        self.gridDomain = gridDomain
        typedDomain = DomainDescription(gridDomain.domainMin, gridDomain.domainMax, gridDomain.periodicity, 2)
        radius = wp.array([self.maxSupport], dtype=scalar_t, device=self.device)
        self.slots = makeHashMapSlots(self.n, typedDomain, radius, device=self.device, dtype=scalar_t,
                                     mode=SupportScheme.SuperSymmetric)
        self.table = makeKernelTable(self.dim, config.ikernel, self.device)
        self._positions = warpView(self.slots.positions, _vec2)
        self._sortedPositions = warpView(self.slots.sortedPositions, _vec2)
        self._offsets = warpView(self.slots.cellOffsets, wp.vec3i)
        self._seams = tuple(
            wp.array([(i, j, 0) for i in range(-rx, rx + 1) for j in range(-ry, ry + 1)]
                     if self.dim == 2 else [], dtype=wp.vec3i, device=self.device)
            for rx, ry in ((2, 1), (1, 2), (2, 2))
        )
        self._hashTable = warpView(self.slots.hashTableBuffer, wp.vec2i)
        self._cellTable = warpView(self.slots.sortedCellTable, _int64x3)
        self._left = wp.empty(self.n if self.reflecting else 0, dtype=_vec2, device=self.device)
        self._right = wp.empty_like(self._left)

        self.adjacency = adjacencyData()
        self.adjacency.neighborOffsets = wp.empty(self.n, dtype=offset_t, device=self.device)
        self.adjacency.neighborList = wp.empty(self.n * self.capacity, dtype=index_t, device=self.device)
        self.adjacency.numNeighbors = wp.zeros(self.n, dtype=int, device=self.device)
        self.status = wp.zeros(1, dtype=int, device=self.device)
        wp.launch(_initializeOffsets, self.n, inputs=[self.adjacency.neighborOffsets, self.capacity], device=self.device)

    def buildGrid(self, positions, supports):
        """Build the static-shape spatial lookup once for this stage geometry."""
        self.status.zero_()
        if self.dim == 1:
            wp.launch(_pack1D, self.n, inputs=[positions, self.slots.positions, self._left, self._right,
                                               self.domain, self.reflecting], device=self.device)
        else:
            wp.launch(_packPeriodic, (self.n, 2), inputs=[positions, self.slots.positions, self.domain],
                      device=self.device)
        wp.copy(self.slots.supports, supports)
        buildFixed(self.slots, backend='warp')

    def collect(self, supports):
        """Refresh directed row counts using current supports without reallocating."""
        slots = self.slots
        wp.launch(_collect, self.n,
                  inputs=[self._positions, self._sortedPositions, slots.sortIndex, self._offsets, slots.numCellsT,
                          *self._seams, self._hashTable, self._cellTable, slots.hCell, self.gridDomain, slots.status,
                          supports, scalar_t(self.maxSupport), self._left, self._right, self.reflecting,
                          self.capacity, self.adjacency, self.status],
                  device=self.device)
        return self.adjacency
