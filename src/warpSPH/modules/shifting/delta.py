"""Delta-SPH displacement from the shared concentration-gradient operator.

The Sun preset uses the printed Eq. (7) at uniform spacing. Its acoustic
CFL times Mach factor is written as dt * Umax / h (Sun 2017 Sec. 3),
so it also follows a prescribed step shorter than the acoustic limit.
"""

# 17. If finalize, compute shifting and update positions and velocities

from warpSPHCore import *
import torch

from warpSPH.sample.wp_deltaShift import computeDeltaShiftWarp

__all__ = ['computeDeltaShift', 'computeDeltaShiftWarp']

    # for i in tqdm(range(shiftIters), leave = False):

def _hostDx(config):
    """`config.dx` as a Python float, read back once per config (a run constant)."""
    dx = config.dx
    if not isinstance(dx, torch.Tensor):
        return dx
    cached = getattr(config, '_hostDxValue', None)
    if cached is None or cached[0] is not dx:
        cached = (dx, dx.cpu().item())
        config._hostDxValue = cached
    return cached[1]

def computeDeltaShift(currentState, config, schemeConfig, domain, adjacency, iters = -1, *, dt=None):
    original_positions = currentState.positions.clone()
    original_densities = currentState.densities.clone()
    for i in range(schemeConfig.shiftProperties.iterations if iters == -1 else iters):
            
        # adjacency = buildVerletList(
        #     currentState, 
        #     config.domain, verletScale = config.verletScale, supportMode = SupportScheme.SuperSymmetric,
        #     priorNeighborhood = adjacency,
        #     verbose = False)


        # currentState.densities =warpOperation(
        #     currentState,
        #     operationProperties = OperationProperties(
        #         operation=WarpOperation.Density,
        #         kernel = config.kernel, 
        #         supportMode = SupportScheme.Gather
        #     ),
        #     domain = domain,
        #     adjacency = adjacency
        # )
        # display(currentState)

        eq7 = getattr(schemeConfig.shiftProperties, 'sun2017Eq7Shift', False)

        c0 = schemeConfig.fluid.fixedSoundSpeed if schemeConfig.fluid.fixedSoundSpeed is not None else 1.0

        velocity_magnitudes = torch.linalg.vector_norm(currentState.velocities, dim=-1)
        # max over the finite magnitudes (NaN when there are none), without the
        # data-dependent-size gather: same value, no host sync
        finite = torch.isfinite(velocity_magnitudes)
        v_max = torch.where(
            finite.any(),
            torch.where(finite, velocity_magnitudes, torch.full_like(velocity_magnitudes, float('-inf'))).max(),
            torch.full_like(velocity_magnitudes[0], float('nan')))
        c_max = v_max / c0
        # NaN (no finite velocities) compares False against 1e-6 just like the
        # `if` it replaces, so c_max is left as NaN in that case -- same as before.
        c_max = torch.where(c_max < 1e-6, torch.full_like(c_max, 0.1), c_max)
        # print(f'Iteration {i}, max velocity: {v_max.item()}, min support: {h_min.item()}, c_max: {c_max.item()}')


        shift = computeDeltaShiftWarp(
            currentState,
            operationProperties = OperationProperties(
                operation=WarpOperation.Density,
                kernel = config.kernel, 
                supportMode = SupportScheme.Gather
            ),
            referenceParticles = currentState,
            domain = domain,
            # supportMode = SupportScheme.Gather,
            # kernel = KernelFunctions.Wendland2,
            # operationMode = OperationDirection.AllToAll,
            adjacency = adjacency,

            # `c_max` only feeds the kernel's unused `shiftScaling` (the Mach
            # scaling is applied below, on the device), so it is not read back
            # to the host; `dx` is a run constant, read once per run
            CFL = schemeConfig.shiftProperties.CFL, computeMach = schemeConfig.shiftProperties.computeMach, c_max = 0.0,
            rho0 = 1.0, dx = _hostDx(config), sun2017=eq7,
            # Sun's R = 0.2 (Eq. 7, Monaghan's tensile-control value) under
            # `sun2017Eq7Shift`; `computeDeltaShiftWarp`'s own historical
            # default is 0.25. `n = 4` agrees either way.
            **({'R': 0.2} if eq7 else {})
        ) #* schemeConfig.fluid.fixedSoundSpeed * config.dt
        if eq7:
            # The raw sum carries half of the printed mean-density weight.
            # Multiply by 2(2h)^2 with h = H/2, and use CFL Ma = dt Umax / h.
            step = config.dt if dt is None else dt
            if step is None:
                # Initial packing may run before the first physical step is set.
                scalingDeltaPlus = -2.0 * schemeConfig.shiftProperties.CFL * c_max * currentState.supports**2
            else:
                scalingDeltaPlus = -4.0 * step * v_max * currentState.supports
        else:
            kernelScale = float(sphKernelScale(config.kernel.value, config.dim))
            h = currentState.supports / kernelScale
            scalingDeltaPlus = -schemeConfig.shiftProperties.CFL * c_max * 2.0 * h**2

        shift = shift * scalingDeltaPlus.unsqueeze(-1)

        # print(f'Iteration {i}, shift magnitude: {shift.norm(dim=1).mean().item()}, max: {shift.norm(dim=1).max().item()} [dx: {config.dx.item()}/dt: {config.dt}/mean support: {currentState.supports.mean().item()}]')

        # print(f'Iteration {i}, shift magnitude: {shift.norm(dim=1).mean().item()}, max: {shift.norm(dim=1).max().item()} [dx: {config.dx.item()}/dt: {config.dt}/mean support: {currentState.supports.mean().item()}]')
        currentState.positions = currentState.positions + shift

    delta = currentState.positions - original_positions
    currentState.positions = original_positions
    currentState.densities = original_densities

    return delta, adjacency