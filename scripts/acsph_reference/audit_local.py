"""Independent wall-flux and velocity-closure diagnostics for static Lobovsky fixtures."""


def fluid_side_wall_diffusion(view, config, scheme, adjacency, renormalization, p):
    """Probe AC-2L wall flux using two copies of the fluid-side gradient."""
    from warpSPH.modules.density.gradRhoL import computeGradRhoL
    from warpSPH.modules.deltaSPH import computeScalarFieldDiffusion
    from warpSPH.enumTypes import DensityDiffusionScheme
    from warpSPHCore import (GradientScheme, OperationDirection, OperationProperties,
                             SupportScheme, WarpOperation, warpOperation)
    grad = computeGradRhoL(view, config, scheme, adjacency, renormalization, field=p)
    original = computeScalarFieldDiffusion(view, config, adjacency,
        DensityDiffusionScheme.deltaSPH, gradFieldL=grad, field=p)
    correction = warpOperation(view,
        OperationProperties(kernel=config.kernel, operation=WarpOperation.Divergence,
            supportMode=SupportScheme.SuperSymmetric,
            operationMode=OperationDirection.BoundaryToFluid,
            gradientMode=GradientScheme.Difference),
        queryValues=grad, domain=config.domain, adjacency=adjacency)
    return original + correction


def reference_wall_velocities(view, config, scheme, adjacency):
    """Static Lobovsky walls: fluid Shepard at the wall, particle-derived normal.

    Source noSlipHash3D + FREE_SLIP; intentionally scoped to this static fixture.
    It is a diagnostic alternative to mDBC's reflected-ghost sampling location.
    """
    import torch
    from warpSPHCore import (GradientScheme, OperationDirection, OperationProperties,
                             SupportScheme, WarpOperation, warpOperation)
    def op(operation, mode, values):
        return warpOperation(view,
            OperationProperties(kernel=config.kernel, operation=operation,
                supportMode=SupportScheme.SuperSymmetric, operationMode=mode,
                gradientMode=GradientScheme.Naive),
            queryValues=values, domain=config.domain, adjacency=adjacency)
    ones = torch.ones_like(view.pressures)
    den = op(WarpOperation.Interpolate, OperationDirection.FluidToBoundary, ones)
    average = op(WarpOperation.Interpolate, OperationDirection.FluidToBoundary, view.velocities)/den.clamp_min(1e-30)[:, None]
    normal = -op(WarpOperation.Gradient, OperationDirection.BoundaryToBoundary, ones)
    length = normal.norm(dim=-1)
    normal = torch.where((length > 1e-6)[:, None], normal/length.clamp_min(1e-30)[:, None], 0.)
    # Reflection is invariant under n -> -n, so the source's inward-normal
    # flip is unnecessary here. Its zero-normal wall value is exactly zero.
    velocity = average - 2*(average*normal).sum(-1)[:, None]*normal
    velocity = torch.where(((den > 0) & (length > 1e-6))[:, None], velocity, 0.)
    return torch.where((view.kinds == 1)[:, None], velocity, view.velocities)


def install_consistent_wall_velocity():
    """Static-fixture source closure at entry, every RK stage and shifting.

    The old source control patches only dualTime's imported alias. Preserve
    that historical control; this opt-in path also replaces the step-entry
    alias and refreshes wall velocities from the accepted fluid field before
    Michel shifting. Shared boundary implementations remain untouched.
    """
    import importlib
    from warpSPH.modules.artificialCompressible import dualTime
    from warpSPH.systems import artificialCompressible as system_module
    step_module = importlib.import_module('warpSPH.schemes.incompressible.artificialCompressible')
    step_module.computeBoundaryVelocities = reference_wall_velocities
    dualTime.computeBoundaryVelocities = reference_wall_velocities
    original_shift = system_module.solveShifting

    def shift(**kwargs):
        from warpSPHCore import buildVerletList, SupportScheme
        from warpSPH.configurations.compute import neighborSearchOptions
        state, config = kwargs['systemState'], kwargs['config']
        adjacency = buildVerletList(state, config.domain,
            verletScale=config.verletScale, supportMode=SupportScheme.SuperSymmetric,
            priorNeighborhood=kwargs['adjacency'], verbose=False, **neighborSearchOptions(config))
        state.velocities = reference_wall_velocities(state, config, kwargs['schemeConfig'], adjacency)
        return original_shift(**dict(kwargs, adjacency=adjacency))

    system_module.solveShifting = shift
