"""Storage routing only; numerical policy and fallback implementations are unchanged."""
import torch
from ...enumTypes import EnergyScheme


def useRecomputedWork(system, state, scheme, wall, stage, index):
    """Default native eager path; retain the reference route in other contexts."""
    return (getattr(scheme, 'crkPairStorage', 'recompute') == 'recompute'
            and scheme.compatibleEnergy and scheme.energyScheme == EnergyScheme.CRK
            and wall is None
            and getattr(scheme, 'crkEnergyPartition', 'native') == 'native'
            and getattr(scheme, 'crkEnergyPredictor', 'raw') == 'raw'
            and getattr(scheme, 'crkEvolution', 'summation') == 'summation'
            and getattr(scheme, 'crkDensityPolicy', 'legacy') == 'legacy'
            and getattr(scheme, 'crkViscosityGradient', 'current') == 'current'
            and getattr(scheme, 'materials', None) is None
            and getattr(scheme, 'stepMode', 'eager') in (None, 'eager')
            and not getattr(scheme, 'supportSolveOnGrid', False)
            and not getattr(scheme, 'inPlaceAdjacency', False)
            and system.pairWork is not None and system.pairWork.weights is not None
            and index is not None
            and not any(v.requires_grad or torch.autograd.forward_ad.unpack_dual(v).tangent is not None
                        for v in vars(state).values() if isinstance(v, torch.Tensor))
            and not stage.volumes.requires_grad)


def derivativeInputs(*values):
    """An external force or differentiable dt may introduce AD after force routing."""
    return any(isinstance(v, torch.Tensor) and
               (v.requires_grad or torch.autograd.forward_ad.unpack_dual(v).tangent is not None)
               for v in values)


def canSeedPairWork(pairWork, state, config, scheme, adjacency, stage, index, dt):
    """An eager flat Warp stage can fill its first work buffer in the force sweep."""
    from warpSPHCore import AdjacencyList
    from warpSPHCore._backend import BACKEND
    from warpSPHCore.autograd.lanes import neighborLanes
    from ...native import backend

    if (BACKEND != 'warp' or backend() != 'warp' or not isinstance(adjacency, AdjacencyList)
            or adjacency.paddedJ.numel() <= 1 or pairWork.weights[index] == 0 or pairWork.work is not None
            or pairWork.conservative or pairWork.halfVelocity is not None or not pairWork.consistent
            or (pairWork.adjacency is not None and pairWork.adjacency is not adjacency)
            or getattr(getattr(config, 'compute', None), 'execution', 'eager') != 'eager'
            or (state.positions.is_cuda and torch.cuda.is_current_stream_capturing())):
        return False
    # The in-place CUDA partition has its own lane layout. An explicit
    # lane count pins both the flat and chunked sweeps for bitwise replay.
    # Only an override makes the scalar and tiled defaults resolve alike.
    if state.positions.is_cuda and neighborLanes(default=1) == neighborLanes(default=32):
        return False
    # User boundary callbacks can inspect or mutate the stage state between
    # force evaluation and work partition. Keep the existing sweep there.
    if scheme.boundaryConditions:
        return False
    crk = stage.crkState
    return not derivativeInputs(dt, stage.volumes, stage.velocityGradient,
                                crk.A, crk.B, crk.gradA, crk.gradB)
