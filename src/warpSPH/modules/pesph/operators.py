"""Two neighbour passes for both PESPH variants, using the core operator API.

The first pass gathers n, y, their support derivatives and mass density at
h_i. The second evaluates the conservative per-side force and conjugate
thermal work. Kernel evaluation, periodicity, adjacency/grid traversal and
autograd launching use warpSPHCore. No pair arrays survive either pass.

Native sums/force declarations load without reference kernels.
"""
from __future__ import annotations

from dataclasses import replace
from warpSPHCore import (Corrections, ExtraKind, ExtraSpec, OperationProperties, OperatorSpec,
    OutputSpec, RowRole, ShapeOf, SPHContext, SupportScheme, launchOperator)
from warpSPHCore._backend import BACKEND
from warpSPHCore.profiling import record_function
from .thermodynamics import PressureSums, closePressure, pressureWeights
from .chunked import pesphInputs

if BACKEND == "warp":
    from ._warp_operators import _SUMS, _FORCE
else:
    from .native.nt_pesph import declaration
    _SUMS = declaration(0, (ExtraSpec('weights', ExtraKind.TENSOR, RowRole.REFERENCE),))
    _FORCE = declaration(1, tuple(ExtraSpec(prefix + name, ExtraKind.TENSOR, role)
                 for name in ('Velocities', 'Weights', 'Factors', 'GradH')
                 for prefix, role in (('query', RowRole.QUERY), ('reference', RowRole.REFERENCE)))
           + (ExtraSpec('rowStart', ExtraKind.SCALAR, RowRole.ROW_START),))


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _warp_operators
    return getattr(_warp_operators, name)


def _context(state, config, adjacency, supportMode=SupportScheme.Gather):
    return SPHContext(
        query=state, reference=state, domain=config.domain, adjacency=adjacency,
        properties=OperationProperties(kernel=config.kernel, supportMode=supportMode,
                                       n_h=getattr(config, 'n_h', None),
                                       calibrateNormalization=getattr(config, 'calibrateNormalization', False)),
        corrections=Corrections(volumes=(None, None), crk=None, gradH=None, renorm=None),
    )


def computePressureSums(state, config, weights, adjacency=None):
    """Gather at each h_i, including self; list must cover max(h_i,h_j)."""
    with record_function('warpSPH[PESPH pressure sums]'):
        from ...native import backend
        selected = _SUMS
        if backend() == 'native':
            from .native.nt_pesph import native_spec
            selected = native_spec(selected, 0)
        return PressureSums(*launchOperator(selected, _context(state, config, adjacency), weights=weights))


def computeNumberDensityConstraint(state, config, adjacency, *, continuation=None):
    """Use the pressure kernel's own n and dn/dh in its support constraint.

    Core density and legacy pressure sums can round periodic displacements
    differently. Solving one discrete sum and checking the other can reject
    a converged state, even with otherwise valid mixed backend selection.
    Remove only the optional constant lattice calibration, as in the guard.
    """
    sums = computePressureSums(state, config, state.masses, adjacency)
    if continuation is not None:
        from .reflected import completeReflectedPressureSums
        completeReflectedPressureSums(state, config, adjacency, continuation, sums, weights=None)
    n, dn = sums.numberDensity, sums.numberSupportDerivative
    if getattr(config, 'calibrateNormalization', False):
        from warpSPHCore.util.latticeDensity import latticeDensityFactor
        factor = latticeDensityFactor(config.kernel, float(config.n_h), int(config.dim))
        n, dn = n / factor, dn / factor
    return n, dn


def computePressureState(state, config, schemeConfig, adjacency=None, *, continuation=None):
    """One shared sum pass and variant-specific thermodynamic closure."""
    weights = pesphInputs(adjacency, lambda: pressureWeights(state, schemeConfig.variant, schemeConfig.gamma))
    sums = computePressureSums(state, config, weights, adjacency)
    if continuation is not None:
        from .reflected import completeReflectedPressureSums
        completeReflectedPressureSums(state, config, adjacency, continuation, sums, weights=weights)
    return pesphInputs(adjacency, lambda: closePressure(
        state, sums, weights, schemeConfig.variant, schemeConfig.gamma,
        adaptive=schemeConfig.adaptiveSupportCorrections))


def computePressureForce(state, pressure, config, adjacency=None):
    """Return conservative acceleration and specific pdV work for either variant."""
    with record_function('warpSPH[PESPH pressure force]'):
        from ...native import backend
        selected = _FORCE
        if backend() == 'native':
            from .native.nt_pesph import native_spec
            selected = native_spec(selected, 1)
        return launchOperator(selected, _context(state, config, adjacency, SupportScheme.SuperSymmetric),
                              queryVelocities=state.velocities, referenceVelocities=state.velocities,
                              queryWeights=pressure.weights, referenceWeights=pressure.weights,
                              queryFactors=pressure.pressureFactors, referenceFactors=pressure.pressureFactors,
                              queryGradH=pressure.gradH, referenceGradH=pressure.gradH, rowStart=0)


def computeUnitPressureForce(state, pressure, config, adjacency):
    """Evaluate the gas force per unit pressure at the live weights and grad-h."""
    unit = replace(pressure, pressureFactors=pressure.pressureFactors / pressure.pressures)
    acceleration, _ = computePressureForce(state, unit, config, adjacency)
    return acceleration[:, 0] * state.masses
