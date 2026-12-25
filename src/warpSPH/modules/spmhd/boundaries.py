"""NDSPMHD inflow strips copy the closest mobile row, preserving drift."""
import warp as wp
from warpSPHCore.type_config import scalar_t as Real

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
               drho: wp.array(dtype=Real), dh: wp.array(dtype=Real)):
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
    elif j >= 0:
        # ratesND_mhd.f90:805-808 clears these after the density sweep.
        # Output calls conservative2primitive and mirrors the real rates.
        drho[i] = Real(0.)
        dh[i] = Real(0.)


def launchFixed(state, rates=None, outputDue=None):
    """Parents are always mobile, so all reads are independent of the writes."""
    parent = wp.from_torch(state.fixedParent)
    # The unconditional startup case never dereferences the unused flag.
    due = parent if outputDue is None else wp.from_torch(outputDue)
    args = [parent, due, outputDue is not None]
    def view(t):
        return wp.from_torch(t, dtype=Vector if t.ndim == 2 else Real)
    values = (state.masses, state.densities, state.smoothingLengths, state.supports,
              state.field, state.internalEnergies, state.viscosity, state.resistivity, state.omega)
    wp.launch(_copyPrimitive, dim=len(state.positions), inputs=args + list(map(view, values)),
              device=parent.device)
    if rates is not None:
        values = (rates.dvdt, rates.dbdt, rates.dudt, rates.dalphadt,
                  rates.dalphaBdt, rates.drhodt, rates.dhdt)
        wp.launch(_copyRates, dim=len(state.positions), inputs=args + list(map(view, values)),
                  device=parent.device)
