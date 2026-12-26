"""Device-side initial conditions for NDSPMHD v2.1 planar examples and shock tubes."""
import math

import torch
import warp as wp
from warpSPHCore import get_torch_precision
from warpSPHCore.type_config import scalar_t as Real

from ..systems.spmhd import SPMHDState
from ..utils.cudaGraph import forkedStream

Vec = wp.types.vector(3, Real)
# setup_params uses a different value of pi than kernelND.
_PI = 3.1415926536


def latticeShape(width, height, spacing, *, periodic=True):
    """Release close-packed geometry requires even row counts across a periodic seam."""
    columns = int(.999*width/spacing) + 1
    rows = int(.999*height/(math.sqrt(.75)*spacing)) + 1
    return columns, 2*(rows//2) if periodic else rows


@wp.func
def translatedPosition(i: int, nx: int, dx: Real, dy: Real, xmin: Real, ymin: Real):
    # The Cartesian setup adds its row offset after the translated column.
    row = i // nx
    offset = Real(.25)*dx
    if row % 2:
        offset += Real(.5)*dx
    return xmin + Real(i % nx)*dx + offset, ymin + Real(row)*dy + dy/Real(6.)


@wp.kernel(enable_backward=False)
def _periodic(nx: int, ny: int, wave: bool, dx: Real, dy: Real, cosine: Real,
              sine: Real, tau: Real, b0: Real, equilibrium: bool, columnShift: Real, forceFree: bool,
              positions: wp.array2d(dtype=Real),
              velocity: wp.array(dtype=Vec), field: wp.array(dtype=Vec)):
    i = wp.tid()
    if wave:
        row = i // nx
        column = i % nx
        x = (Real(column) + Real(0.25) + Real(0.5)*Real(row % 2))*dx
        y = Real(row)*dy + dy/Real(6)
        if equilibrium:
            shift = columnShift
            if column % 2:
                shift = -shift
            x += shift
            velocity[i] = Vec()
            field[i] = Vec(Real(1), Real(0), Real(0))
        else:
            angle = tau * (cosine*x + sine*y)
            b = Real(0.1)*wp.sin(angle)
            vertical = Real(0.1)*wp.cos(angle)
            if forceFree:
                velocity[i] = Vec()
                field[i] = Vec(-b*sine, b*cosine, vertical)
            else:
                velocity[i] = Vec(-b*sine, b*cosine, vertical)
                field[i] = Vec(cosine-b*sine, sine+b*cosine, vertical)
        positions[i, 0] = x
        positions[i, 1] = y
    else:
        # The source fills the lower left quadrant with y varying fastest.
        quadrant = i // (nx*ny)
        index = i % (nx*ny)
        x = (Real(index // ny) + Real(0.5))*dx - Real(0.5)
        y = (Real(index % ny) + Real(0.5))*dy - Real(0.5)
        vx = -wp.sin(tau*(y + Real(0.5)))
        vy = wp.sin(tau*(x + Real(0.5)))
        if quadrant % 2 != 0:
            x = -x
            vy = -vy
        if quadrant >= 2:
            y = -y
            vx = -vx
        positions[i, 0] = x
        positions[i, 1] = y
        velocity[i] = Vec(vx, vy, Real(0))
        field[i] = Vec(-b0*wp.sin(tau*(y+Real(0.5))),
                       b0*wp.sin(Real(2)*tau*(x+Real(0.5))), Real(0))


@wp.kernel(enable_backward=False)
def _tube(nLeft: int, lo: Real, dx: Real, dxRight: Real, mass: Real, gamma: Real,
          left: Vec, right: Vec, vLeft: Vec, vRight: Vec, bz: Real, bx: Real,
          hfact: Real, first: int, last: int, x: wp.array2d(dtype=Real),
          v: wp.array(dtype=Vec), b: wp.array(dtype=Vec), rho: wp.array(dtype=Real),
          energy: wp.array(dtype=Real), h: wp.array(dtype=Real), supports: wp.array(dtype=Real),
          parent: wp.array(dtype=wp.int32), kind: wp.array(dtype=wp.int32)):
    i = wp.tid()
    pos = lo + (Real(i) + Real(0.5))*dx
    if i >= nLeft:
        pos = (Real(i - nLeft) + Real(0.5))*dxRight
    data = left
    vel = vLeft
    if pos > Real(0):
        data = right
        vel = vRight
    elif pos == Real(0):
        data = Real(0.5)*(left + right)
    x[i, 0] = pos
    v[i] = vel
    b[i] = Vec(bx, data[2], bz)
    rho[i] = data[0]
    energy[i] = data[1] / ((gamma-Real(1))*data[0])
    hi = hfact*mass/data[0]
    h[i] = hi
    supports[i] = Real(2)*hi
    if i < first or i > last:
        kind[i] = 1
        parent[i] = wp.clamp(i, first, last)


def _allocate(c, n, device, mass, density=1., pressure=1.):
    real = dict(dtype=get_torch_precision(), device=device)
    ids = torch.arange(n, device=device, dtype=torch.int32)
    def scalar(value=0.):
        return torch.full((n,), value, **real)
    h = c.hfact*(mass/density)**(1./c.dim)
    return SPMHDState(
        positions=torch.empty((n, c.dim), **real), velocities=torch.empty((n, 3), **real),
        field=torch.empty((n, 3), **real), supports=scalar(c.radius*h), masses=scalar(mass),
        densities=scalar(density), kinds=torch.zeros_like(ids), materials=torch.zeros_like(ids),
        UIDs=ids, UIDcounter=n, internalEnergies=scalar(pressure/((c.gamma-1.)*density)),
        cleaning=scalar(), viscosity=scalar(c.alphaMin), resistivity=scalar(c.alphaBMin),
        smoothingLengths=scalar(h), omega=scalar(1.), fixedParent=torch.full_like(ids, -1))


def _uniformPlane(config, device, pressure=1.):
    lx, ly = (hi-lo for lo, hi in zip(config.xmin, config.xmax, strict=True))
    nx, ny = latticeShape(lx, ly, config.psep)
    if min(nx, ny) < 2:
        raise ValueError(f'Insufficient periodic resolution for {config.case}')
    count = nx*ny
    state = _allocate(config, count, device, lx*ly/count, pressure=pressure)
    return state, (nx, lx/nx, ly/ny)


# rho, pressure, transverse field, transverse velocity and z velocity.
_SHOCKS = {
    'mshk1': ((1., 1., 1., 0., 0.), (.125, .1, -1., 0., 0.), 0.),
    'mshk3': ((1.08, .95, 1.015541, .01, .5), (1., 1., 1.128379, 0., 0.), .5641896),
    'mshk7': ((1., 20., 1.410474, 0., 0.), (1., 1., 1.410474, 0., 0.), 0.),
}


def _sampleTube(c, device):
    left, right, bz = _SHOCKS[c.case]
    dx = c.psep
    lo, hi = c.xmin[0], c.xmax[0]
    nominalRight = dx*left[0]/right[0]
    if left[0] != right[0]:
        nl, nr = int(-lo/dx), int(hi/nominalRight)
        if min(nl, nr) < 4:
            raise ValueError('Need at least four rows on each side of the jump')
        n, dx, dr = nl+nr, -lo/nl, hi/nr
        mass = -lo*left[0]/nl
    else:
        n = nl = int((hi-lo)/dx)
        if n < 8:
            raise ValueError('Insufficient shock tube resolution')
        mass, dr = left[0]*(hi-lo)/n, dx
    first, last = 0, n-1
    if not c.reflecting:
        strip = 2.2*c.hfact
        first = math.ceil(strip*c.psep/dx - .5)
        origin = 0. if nl != n else lo
        last = math.floor((hi-strip*nominalRight-origin)/dr - .5) + (nl if nl != n else 0)
        if first >= last:
            raise ValueError('Inflow strips overlap')
    s = _allocate(c, n, device, mass)
    wp.launch(_tube, dim=n, device=str(device), inputs=[
        nl, lo, dx, dr, mass, c.gamma, Vec(*left[:3]), Vec(*right[:3]),
        Vec(c.vxLeft, *left[3:]), Vec(c.vxRight, *right[3:]), bz, c.backgroundBx,
        c.hfact, first, last, wp.from_torch(s.positions), wp.from_torch(s.velocities, dtype=Vec),
        wp.from_torch(s.field, dtype=Vec), wp.from_torch(s.densities), wp.from_torch(s.internalEnergies),
        wp.from_torch(s.smoothingLengths), wp.from_torch(s.supports),
        wp.from_torch(s.fixedParent), wp.from_torch(s.kinds)])
    return s


def _samplePeriodic(c, device):
    lx, ly = (b-a for a, b in zip(c.xmin, c.xmax))
    b0 = 1./math.sqrt(4.*_PI)
    angle = 30.*_PI/180.
    wave = c.case == 'mstable'
    equilibrium = c.equilibriumBeta is not None
    if wave:
        nx, ny = latticeShape(lx, ly, c.psep)
        count = nx*ny
        rho = 1.
        pressure = .5*c.equilibriumBeta if equilibrium else .1
    elif c.case == 'morstang':
        nx, ny = int(.5*lx/c.psep), int(.5*ly/c.psep)
        count = 4*nx*ny
        pressure = .5*b0*b0*(10./3.)
        rho = c.gamma*pressure
    else:
        raise ValueError(f'Unknown periodic SPMHD deck {c.case}')
    if min(nx, ny) < 2:
        raise ValueError('Insufficient periodic resolution')
    s = _allocate(c, count, device, rho*lx*ly/count, rho, pressure)
    scale = 1 if wave else 2
    columnShift = .01*c.psep if c.perturbed else 0.
    wp.launch(_periodic, dim=count, device=str(device), inputs=[
        nx, ny, wave, lx/(scale*nx), ly/(scale*ny),
        math.cos(angle), math.sin(angle), 2.*_PI, b0, equilibrium, columnShift, c.ohmicEta is not None,
        wp.from_torch(s.positions),
        wp.from_torch(s.velocities, dtype=Vec), wp.from_torch(s.field, dtype=Vec)])
    return s


def sampleSPMHD(config, device='cuda'):
    """Build primitive B and gas variables. The scheme owns density and B/rho conversion."""
    c = config
    device = torch.device(device)
    if device.type != 'cuda':
        raise ValueError('The SPMHD examples require a CUDA device')
    wp.init()
    with forkedStream({}, "SPMHD sampling", device=device):
        if c.phantom:
            from .spmhd_phantom import samplePhantomWave
            return samplePhantomWave(c, device)
        if c.dim == 1:
            return _sampleTube(c, device)
        if c.case == 'mrotor':
            from .spmhd_rotor import sampleRotor
            return sampleRotor(c, device)
        if c.case == 'kh':
            from .spmhd_layer import sampleLayer
            return sampleLayer(c, device)
        if c.case == 'mblast':
            from .spmhd_blast import sampleBlast
            return sampleBlast(c, device)
        if c.case == 'msheet':
            from .spmhd_sheet import sampleSheet
            return sampleSheet(c, device)
        if c.case == 'jadvect':
            from .spmhd_loop import sampleLoop
            return sampleLoop(c, device)
        if c.case == 'mshk1-2d':
            from .spmhd_brio2d import sampleSPMHDBrio2D
            return sampleSPMHDBrio2D(c, device)
        return _samplePeriodic(c, device)
