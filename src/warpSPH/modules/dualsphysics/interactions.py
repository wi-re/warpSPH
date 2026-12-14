"""DualSPHysics CPU sampled-particle interaction sweeps for a single RHS evaluation."""
import torch
from warpSPHCore import OperationDirection

from ..deltaSPH import computeDensityDiffusion, computeVelocityDiffusion
from ..momentum import computeMomentum
from ..pressure import computePressureForceSurfaceAware


def cpuInteractionRates(state, config, scheme, adjacency, *, renormalization=None,
                        stageLoads=None, boundaryVelocitiesPrepared=True, wallKinds=None, time=None):
    """Stock JSphCpu::Interaction_ForcesFluid writes DDT only on active sweeps.

    The pressure and viscosity accelerations in the predicate are their sum
    for this sweep, before external forcing. ViscDt is the largest positive
    (v_i-v_j)·(x_i-x_j)/(r²+η²) in the same sweep. Shifting writes every
    sweep and bypasses this function in the caller.
    """
    def sweep(direction):
        walls = direction == OperationDirection.BoundaryToFluid
        densityRate = computeMomentum(state, config, scheme, adjacency, operationMode=direction)
        pressure = computePressureForceSurfaceAware(
            state, config, scheme, adjacency, renormalizationState=renormalization,
            stageLoads=stageLoads if walls else None, operationMode=direction)
        viscosity, maxRate = computeVelocityDiffusion(
            state, config, scheme, adjacency, operationMode=direction, wall=walls,
            boundaryVelocitiesPrepared=boundaryVelocitiesPrepared, wallKinds=wallKinds,
            time=time, viscousRate=True)
        writes = (densityRate != 0) | ((pressure + viscosity) != 0).any(dim=1) | (maxRate > 0)
        return densityRate, pressure, viscosity, writes

    fluidRho, fluidPressure, fluidViscosity, fluidWrites = sweep(OperationDirection.FluidToFluid)
    wallRho, wallPressure, wallViscosity, wallWrites = sweep(OperationDirection.BoundaryToFluid)
    # Bit 0 selects the fluid sweep. Bit 1 selects the sampled-wall sweep.
    writes = fluidWrites.to(torch.int32) | (wallWrites.to(torch.int32) << 1)
    diffusion = computeDensityDiffusion(state, config, scheme, adjacency, None, None, sweepWrites=writes)
    return fluidRho + wallRho, fluidPressure + wallPressure, fluidViscosity + wallViscosity, diffusion
