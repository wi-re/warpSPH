"""Device-side initial conditions on the Phantom v1.0-20180313 close-packed lattice."""
import math
import re
import sys

import warp as wp
from warpSPHCore.type_config import scalar_t as Real

from ..configurations.spmhd import PHANTOM_SEED_CASES
from ..modules.spmhd.neighbors import PHANTOM_PI
from .spmhd import Vec, _allocate

wp.set_module_options({'enable_backward': False, 'fuse_fp': False})

XMIN = (-1.5, -.75, -.75)
XMAX = (1.5, .75, .75)
WAVE_NUMBER = 2. * PHANTOM_PI  # Unit wavelength.
DENSITY_AMPLITUDE = 1.e-4
PRESSURE = 3./5.
BACKGROUND_BY = 1.5
ALFVEN_AMPLITUDE = .1
ALFVEN_PRESSURE = .1
SEED_AMPLITUDE = 1.e-4
SEED_VZ = .1
SEED_WAVE_NUMBER = WAVE_NUMBER / (XMAX[0] - XMIN[0])

# Columns of transform_vec in Phantom's setup_alfvenwave.f90.
_SIN_A, _COS_A = 2./3., math.sqrt(5.)/3.
_SIN_B, _COS_B = 2./math.sqrt(5.), 1./math.sqrt(5.)
ALFVEN_BASIS = ((_COS_A*_COS_B, _COS_A*_SIN_B, _SIN_A),
                (-_SIN_B, _COS_B, 0.),
                (-_SIN_A*_COS_B, -_SIN_A*_SIN_B, _COS_A))
ALFVEN_ORIGIN = sum(lower*direction for lower, direction in zip(XMIN, ALFVEN_BASIS[0], strict=True))
_QUADRATURE_CELLS = 1024


def phantomWaveResolution(case):
    """Extract the longitudinal resolution from a Phantom volume deck name."""
    if case in PHANTOM_SEED_CASES:
        return int(case.removeprefix('seed'))
    match = re.fullmatch(r'(?:fast|slow|alfven)([1-9][0-9]*)', case)
    if match is None or int(match[1]) < 8:
        raise ValueError(f'Unknown Phantom v1.0 wave deck {case}')
    return int(match[1])


def phantomWaveMode(case):
    """Return phase speed and (vx, vy, By, u) amplitudes for the release setup."""
    phantomWaveResolution(case)
    if case.startswith('alfven'):
        raise ValueError('Use ALFVEN_BASIS for the circularly polarized wave')
    if case in PHANTOM_SEED_CASES:
        raise ValueError('The seeded divergence experiment has no release wave mode')
    speed = 2. if case.startswith('fast') else .5
    # setup_alfvenwave.get_amplitudes, with rho0 = Bx0 = cs = 1.
    term = speed*speed - 1.
    vx = speed*DENSITY_AMPLITUDE
    return speed, vx, -vx*BACKGROUND_BY/term, speed*BACKGROUND_BY*vx/term, PRESSURE*DENSITY_AMPLITUDE


def phantomWaveGeometry(nx):
    """Particle counts in the fixed periodic box with Phantom's FCC layer ordering."""
    if nx < 8:
        raise ValueError('The Phantom linear wave requires nx >= 8')
    dx = (XMAX[0]-XMIN[0])/nx
    # set_unifdis('closepacked') rounds the number of transverse rows down to
    # full repeats of its two-row and three-layer patterns.
    edge = 1.-sys.float_info.epsilon
    ny = int(edge*(XMAX[1]-XMIN[1])/(dx*math.sqrt(.75))) + 1
    nz = int(edge*(XMAX[2]-XMIN[2])/(dx*math.sqrt(6.)/3.)) + 1
    return nx, 2*(ny//2), 3*(nz//3)


def _stretchMass(length):
    """Integral used for the normalization in the release's stretchmap."""
    step = length/_QUADRATURE_CELLS
    previous = total = 0.
    for i in range(_QUADRATURE_CELLS):
        # The release starts trapezoidal integration with a zero left endpoint.
        sample = (1.+DENSITY_AMPLITUDE*math.cos(WAVE_NUMBER*(XMIN[0]+(i+1)*step-XMIN[0])))*step
        total += .5*(sample+previous)
        previous = sample
    return total


@wp.func
def _profile(x: Real, xmin: Real, waveNumber: Real, amplitude: Real):
    return Real(1.) + amplitude*wp.cos(waveNumber*(x-xmin))


@wp.func
def _mass(x: Real, xmin: Real, waveNumber: Real, amplitude: Real):
    step = (x-xmin)/Real(_QUADRATURE_CELLS)
    previous = Real(0.)
    total = Real(0.)
    for i in range(1, wp.int32(_QUADRATURE_CELLS)+1):
        sample = _profile(xmin+Real(i)*step, xmin, waveNumber, amplitude)*step
        total = total + Real(.5)*(sample+previous)
        previous = sample
    return total


@wp.func
def _stretch(x: Real, xmin: Real, xmax: Real, waveNumber: Real, amplitude: Real,
             stretchMass: Real):
    # Preserve the release's residual evaluation order and stopping tolerance.
    target = stretchMass/(xmax-xmin)*(x-xmin)
    residual = _mass(x, xmin, waveNumber, amplitude) - target
    lower = xmin
    upper = xmax
    iteration = int(0)
    bisect = bool(False)
    while wp.abs(residual/stretchMass) > Real(1.e-9) and iteration < 100:
        residual = _mass(x, xmin, waveNumber, amplitude) - target
        iteration = iteration + 1
        if bisect:
            if residual > Real(0.):
                upper = x
            else:
                lower = x
            x = Real(.5)*(lower+upper)
        else:
            previous = x
            x = previous - residual/_profile(previous, xmin, waveNumber, amplitude)
            if wp.abs(x) < Real(.8)*wp.abs(previous):
                x = Real(.8)*previous
            elif wp.abs(x) > Real(1.2)*wp.abs(previous):
                x = Real(1.2)*previous
            if x > xmax or x < xmin or iteration > 30:
                x = Real(.5)*(lower+upper)
                bisect = True
    return x


@wp.func
def _latticePosition(i: int, nx: int, ny: int, lo: Vec, spacing: Vec):
    column = i % nx
    row = (i // nx) % ny
    layer = i // (nx*ny)
    dx, dy, dz = spacing[0], spacing[1], spacing[2]
    halfDx = Real(.5)*dx
    thirdDy = (Real(1.)/Real(3.))*dy
    xStart = lo[0] + Real(.5)*halfDx
    yStart = lo[1] + Real(.5)*thirdDy
    oldLayer = layer % 3
    yStart = yStart + Real(oldLayer)*thirdDy
    if (row+oldLayer) % 2 == 1:
        xStart = xStart + halfDx
    return Vec(xStart+Real(column)*dx, yStart+Real(row)*dy,
               lo[2]+Real(.5)*dz+Real(layer)*dz)


@wp.func
def _storeSupport(i: int, seed: Real, radius: Real,
                  h: wp.array(dtype=Real), supports: wp.array(dtype=Real)):
    # The setup dump carries h in FP32. Phantom starts from that stored seed.
    stored = Real(wp.float32(seed))
    h[i] = stored
    supports[i] = radius*stored
    return stored


@wp.func
def _seedSupport(i: int, seed: Real, hfact: Real, radius: Real, mass: Real,
                 h: wp.array(dtype=Real), supports: wp.array(dtype=Real), density: wp.array(dtype=Real)):
    length = _storeSupport(i, seed, radius, h, supports)/hfact
    density[i] = mass/(length*length*length)


@wp.kernel
def _wave(nx: int, ny: int, lo: Vec, spacing: Vec, xmax: Real, hfact: Real,
          radius: Real, mass: Real, waveNumber: Real, amplitude: Real, stretchMass: Real,
          velocityAmplitude: Vec, magneticAmplitude: Real, backgroundBy: Real,
          energy: Real, energyAmplitude: Real,
          positions: wp.array2d(dtype=Real), velocities: wp.array(dtype=Vec),
          field: wp.array(dtype=Vec), density: wp.array(dtype=Real), u: wp.array(dtype=Real),
          h: wp.array(dtype=Real), supports: wp.array(dtype=Real)):
    i = wp.tid()
    position = _latticePosition(i, nx, ny, lo, spacing)
    x = _stretch(position[0], lo[0], xmax, waveNumber, amplitude, stretchMass)
    positions[i, 0] = x
    positions[i, 1] = position[1]
    positions[i, 2] = position[2]
    phase = wp.cos(waveNumber*(x-lo[0]))
    velocities[i] = phase*velocityAmplitude
    field[i] = Vec(Real(1.), backgroundBy+magneticAmplitude*phase, Real(0.))
    u[i] = energy+energyAmplitude*phase

    stretchMean = stretchMass/(xmax-lo[0])
    seed = hfact*spacing[0]*wp.pow(stretchMean/(Real(1.)+amplitude*phase), Real(1.)/Real(3.))
    _seedSupport(i, seed, hfact, radius, mass, h, supports, density)


@wp.kernel
def _alfven(nx: int, ny: int, lo: Vec, spacing: Vec, hfact: Real, radius: Real, mass: Real,
            waveNumber: Real, amplitude: Real, origin: Real, energy: Real,
            e1: Vec, e2: Vec, e3: Vec, positions: wp.array2d(dtype=Real),
            velocities: wp.array(dtype=Vec), field: wp.array(dtype=Vec), density: wp.array(dtype=Real),
            u: wp.array(dtype=Real), h: wp.array(dtype=Real), supports: wp.array(dtype=Real)):
    i = wp.tid()
    position = _latticePosition(i, nx, ny, lo, spacing)
    angle = waveNumber*(wp.dot(position, e1)-origin)
    b2 = amplitude*wp.sin(angle)
    b3 = amplitude*wp.cos(angle)
    positions[i, 0] = position[0]
    positions[i, 1] = position[1]
    positions[i, 2] = position[2]
    velocities[i] = b2*e2 + b3*e3
    field[i] = (e1 + b2*e2) + b3*e3
    u[i] = energy
    _seedSupport(i, hfact*spacing[0], hfact, radius, mass, h, supports, density)


@wp.kernel
def _divergenceSeed(nx: int, ny: int, lo: Vec, spacing: Vec, hfact: Real, radius: Real,
                    waveNumber: Real, amplitude: Real, vz: Real, positions: wp.array2d(dtype=Real),
                    velocities: wp.array(dtype=Vec), field: wp.array(dtype=Vec),
                    h: wp.array(dtype=Real), supports: wp.array(dtype=Real)):
    i = wp.tid()
    position = _latticePosition(i, nx, ny, lo, spacing)
    positions[i, 0] = position[0]
    positions[i, 1] = position[1]
    positions[i, 2] = position[2]
    velocities[i] = Vec(Real(0.), Real(0.), vz)
    field[i] = Vec(amplitude*wp.sin(waveNumber*(position[0]-lo[0])), Real(0.), Real(0.))
    _storeSupport(i, hfact*spacing[0], radius, h, supports)


def samplePhantomWave(config, device):
    """Sample primitive variables on the release lattice before the density solve."""
    c = config
    if c.xmin != XMIN or c.xmax != XMAX:
        raise ValueError('The Phantom wave uses the fixed [-1.5,1.5] × [-.75,.75]² box')
    resolution = phantomWaveResolution(c.case)
    if not math.isclose(c.psep, (XMAX[0]-XMIN[0])/resolution, rel_tol=1.e-14):
        raise ValueError('The Phantom wave deck requires psep = 3 / nx')
    shape = phantomWaveGeometry(resolution)
    lengths = tuple(b-a for a, b in zip(XMIN, XMAX, strict=True))
    spacing = tuple(length/count for length, count in zip(lengths, shape, strict=True))
    count = math.prod(shape)
    mass = math.prod(lengths)/count
    oblique = c.case.startswith('alfven')
    pressure = ALFVEN_PRESSURE if oblique else PRESSURE
    s = _allocate(c, count, device, mass, pressure=pressure)
    primitive = [wp.from_torch(s.positions), wp.from_torch(s.velocities, dtype=Vec),
                 wp.from_torch(s.field, dtype=Vec)]
    support = [wp.from_torch(s.smoothingLengths), wp.from_torch(s.supports)]
    nx, ny = shape[:2]
    lo, intervals = Vec(*XMIN), Vec(*spacing)
    if c.case in PHANTOM_SEED_CASES:
        wp.launch(_divergenceSeed, dim=count, device=str(device), inputs=[
            nx, ny, lo, intervals, c.hfact, c.radius, SEED_WAVE_NUMBER, SEED_AMPLITUDE,
            SEED_VZ, *primitive, *support])
        return s
    outputs = [*primitive, wp.from_torch(s.densities), wp.from_torch(s.internalEnergies), *support]
    energy = pressure/(c.gamma-1.)
    if oblique:
        wp.launch(_alfven, dim=count, device=str(device), inputs=[
            nx, ny, lo, intervals, c.hfact, c.radius, mass, WAVE_NUMBER, ALFVEN_AMPLITUDE,
            ALFVEN_ORIGIN, energy, *(Vec(*vector) for vector in ALFVEN_BASIS), *outputs])
    else:
        _, dvx, dvy, dby, du = phantomWaveMode(c.case)
        wp.launch(_wave, dim=count, device=str(device), inputs=[
            nx, ny, lo, intervals, XMAX[0], c.hfact, c.radius, mass,
            WAVE_NUMBER, DENSITY_AMPLITUDE, _stretchMass(lengths[0]),
            Vec(dvx, dvy, 0.), dby, BACKGROUND_BY, energy, du, *outputs])
    return s
