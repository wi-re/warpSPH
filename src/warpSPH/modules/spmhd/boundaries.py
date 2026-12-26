"""NDSPMHD inflow strips copy the closest mobile row, preserving drift."""
import torch
import warp as wp
from warpSPHCore import castTorchToWarpAsBuiltins
from warpSPHCore.type_config import scalar_t as Real

from ...math import getPeriodicPositions

Vector = wp.types.vector(3, Real)


@wp.kernel(enable_backward=False)
def _copyPrimitive(parent: wp.array(dtype=wp.int32), due: wp.array(dtype=wp.int32),
                   conditional: bool, mass: wp.array(dtype=Real), rho: wp.array(dtype=Real),
                   h: wp.array(dtype=Real), support: wp.array(dtype=Real),
                   b: wp.array(dtype=Vector), u: wp.array(dtype=Real),
                   alpha: wp.array(dtype=Real), alphaB: wp.array(dtype=Real),
                   omega: wp.array(dtype=Real)):
    i = wp.tid()
    j = parent[i]
    if j >= 0 and (not conditional or due[0] != 0):
        mass[i] = mass[j]
        rho[i] = rho[j]
        h[i] = h[j]
        support[i] = support[j]
        b[i] = b[j]
        u[i] = u[j]
        alpha[i] = alpha[j]
        alphaB[i] = alphaB[j]
        omega[i] = omega[j]


@wp.kernel(enable_backward=False)
def _copyRates(parent: wp.array(dtype=wp.int32), due: wp.array(dtype=wp.int32),
               conditional: bool, dv: wp.array(dtype=Vector), db: wp.array(dtype=Vector),
               du: wp.array(dtype=Real), da: wp.array(dtype=Real), daB: wp.array(dtype=Real),
               drho: wp.array(dtype=Real), dh: wp.array(dtype=Real), divB: wp.array(dtype=Real)):
    i = wp.tid()
    j = parent[i]
    if j >= 0 and (not conditional or due[0] != 0):
        dv[i] = dv[j]
        db[i] = db[j]
        du[i] = du[j]
        da[i] = da[j]
        daB[i] = daB[j]
        drho[i] = drho[j]
        dh[i] = dh[j]
        divB[i] = divB[j]
    elif j >= 0:
        # ratesND_mhd.f90:805-808 clears these after the density sweep.
        # Output calls conservative2primitive and mirrors the real rates.
        drho[i] = Real(0.)
        dh[i] = Real(0.)
        divB[i] = Real(0.)


def launchFixed(state, rates=None, outputDue=None):
    """Parents are always mobile, so all reads are independent of the writes."""
    parent = wp.from_torch(state.fixedParent)
    # The unconditional startup case never dereferences the unused flag.
    due = parent if outputDue is None else wp.from_torch(outputDue)
    args = [parent, due, outputDue is not None]
    values = (state.masses, state.densities, state.smoothingLengths, state.supports,
              state.field, state.internalEnergies, state.viscosity, state.resistivity, state.omega)
    wp.launch(_copyPrimitive, dim=len(state.positions), inputs=args + list(map(castTorchToWarpAsBuiltins, values)),
              device=parent.device)
    if rates is not None:
        values = (rates.dvdt, rates.dbdt, rates.dudt, rates.dalphadt,
                  rates.dalphaBdt, rates.drhodt, rates.dhdt, rates.divergence)
        wp.launch(_copyRates, dim=len(state.positions), inputs=args + list(map(castTorchToWarpAsBuiltins, values)),
                  device=parent.device)


def fixedDrift(state, velocity, acceleration):
    """The reference drifts inflow rows using their nearest mobile row."""
    parent = state.fixedParent
    rows = torch.arange(len(parent), dtype=parent.dtype, device=parent.device)
    source = torch.where(parent >= 0, parent, rows)
    return velocity.index_select(0, source), acceleration.index_select(0, source)


def holdFixed(state, initial, *, density=False):
    """Hold the inflow primitive values while shared integration drifts x."""
    fixed = state.fixedParent >= 0
    names = ('velocities', 'field', 'internalEnergies', 'smoothingLengths',
             'viscosity', 'resistivity', 'cleaning')
    if density:
        names += ('densities',)
    for name in names:
        current, previous = getattr(state, name), getattr(initial, name)
        # Disabled fields can still share the incoming read-only storage. The
        # fixed-row Warp primitive copy may write resistivity in the predictor.
        if current is previous and (density or name == 'cleaning'):
            continue
        mask = fixed[:, None] if current.ndim == 2 else fixed
        setattr(state, name, torch.where(mask, previous, current))


def reflectState(state, domain):
    """Reflect native tube positions and normal velocity at either endpoint."""
    x = state.positions[:, 0]
    low, high = domain.min[0], domain.max[0]
    left, right = x < low, x > high
    crossed = left | right
    state.positions = torch.where(left, low + (low - x), torch.where(right, high - (x - high), x))[:, None]
    normal = state.velocities[:, 0]
    normal.copy_(torch.where(crossed, -normal, normal))
    return crossed


def periodicPositions(state, domain):
    """Use Core wrapping while retaining the release's exact upper endpoint."""
    x = state.positions
    crossed = (x < domain.min) | (x > domain.max)
    return torch.where(crossed, getPeriodicPositions(x, domain), x)
