"""The CRK correction terms A, B, grad A, grad B (Frontiere et al. 2017, Eqs. 12-13 and their derivatives) from the kernel moments, as one warp
kernel, and the factors pipeline around it (`crkFactors`).

The native backend fuses the coefficient solve and its first-order VJP/JVP.
Higher derivatives compose explicit analytic product rules around a native
small-matrix pseudoinverse. The Warp backend uses the shared Torch algebra
when AD is active and its fused kernel for inference. The reference's neighbor,
determinant and scale-relative Schur limiters return the identity correction.

    M = pinv(m_2),  mv = M m_1
    A      = 1 / (m_0 - m_1 . mv)                                          (Eq. 12)
    B      = -mv                                                           (Eq. 13)
    gradA_k = -A^2 (dm_0_k - 2 sum_i dm_1_ki mv_i + sum_lm mv_l dm_2_klm mv_m)
    gradB_ki = -sum_j M_ij dm_1_kj + sum_lm M_il dm_2_klm mv_m

with `k` the differentiation axis (the layout `crk/kernel.py` documents).
The gradient equations above use the symmetry of the physical moment matrix.
Native AD also preserves the reference's general matrix perturbations. A particle
with fewer than two neighbours, an absolute determinant below 1e-14, or a
nonfinite/nonpositive scale-degenerate Schur complement gets the identity
correction (A = 1, the rest 0).
"""
import torch
from warpSPHCore._backend import BACKEND
if BACKEND == "warp":
    from ._warp_terms import wp, computeCRKTermsTorch, torchWarpStream, _crkTermsKernel

__all__ = ['computeCRKTerms', 'crkFactors']


def computeCRKTerms(m_0, m_1, m_2, dm_0dgamma, dm_1dgamma, dm_2dgamma, num_nbrs, supports,
                    *, status=None, invalid_bit=0):
    """Return `(A, B, gradA, gradB)` with the selected backend's AD path."""
    from ...native import backend
    if backend() == 'native':
        from .native.nt_terms import compute_terms
        return compute_terms(m_0, m_1, m_2, dm_0dgamma, dm_1dgamma, dm_2dgamma, num_nbrs)
    fields=(m_0,m_1,m_2,dm_0dgamma,dm_1dgamma,dm_2dgamma)
    if m_0.shape[0] == 0 or torch._C._are_functorch_transforms_active() or any(
        t.requires_grad or torch.autograd.forward_ad.unpack_dual(t).tangent is not None for t in fields):
        return computeCRKTermsTorch(*fields,num_nbrs,supports)
    n, dim = m_1.shape
    A = torch.empty_like(m_0)
    B, gradA = torch.empty_like(m_1), torch.empty_like(m_1)
    gradB = torch.empty(n, dim, dim, dtype=m_0.dtype, device=m_0.device)
    w = lambda t, shape=None: wp.from_torch((t if shape is None else t.reshape(shape)).contiguous())
    nn = num_nbrs if num_nbrs.dtype == torch.int32 else num_nbrs.to(torch.int32)
    with torchWarpStream(m_0.device):
        wp.launch(_crkTermsKernel, dim=n, device=wp.device_from_torch(m_0.device),
                  inputs=[w(m_0), w(m_1), w(m_2, (n, dim * dim)), w(dm_0dgamma), w(dm_1dgamma, (n, dim * dim)),
                          w(dm_2dgamma, (n, dim ** 3)), w(nn), dim, dim * torch.finfo(m_0.dtype).eps,
                          w(status) if status is not None else None, invalid_bit,
                          w(A), w(B), w(gradA), w(gradB.view(n, dim * dim))])
    return A, B, gradA, gradB


def crkFactors(queryParticles, domain, kernel, adjacency=None, *, densityPolicy='legacy', volumes=None, computeDensity=True,
               continuation=None):
    """`warpSPHCore.crk.computeCRKFactors` with the terms from the kernel: `(apparentVolume, crkDensity, CRKState)`."""
    from warpSPHCore import CRKState, OperationDirection, OperationProperties, SupportScheme
    from warpSPHCore.crk import (_computeCRKDensity_stateBackend,
        _computeCRKMoments_stateBackend, _computeCRKVolume_stateBackend)
    mode = OperationDirection.AllToAll
    if continuation is not None:
        from warpSPHBoundaries.fluxbridge import INVALID
        from .analytic import completedVolumes, completeMoments, completedDensity
        apparentArea = completedVolumes(queryParticles, domain, kernel, adjacency, continuation)
    else:
        apparentArea = volumes if volumes is not None else _computeCRKVolume_stateBackend(
            queryParticles, OperationProperties(kernel=kernel, supportMode=SupportScheme.Gather, operationMode=mode), domain,
            adjacency=adjacency, referenceParticles=None)
    m_0, m_1, m_2, dm_0, dm_1, dm_2, numNeighbors = _computeCRKMoments_stateBackend(
        queryParticles, OperationProperties(kernel=kernel, supportMode=SupportScheme.Scatter, operationMode=mode), domain,
        queryVolumes=apparentArea, referenceVolumes=apparentArea, adjacency=adjacency, referenceParticles=None)
    moments = (m_0, m_1, m_2, dm_0, dm_1, dm_2)
    fit_args = {}
    if continuation is not None:
        completeMoments(queryParticles, domain, kernel, adjacency, continuation, apparentArea, moments, numNeighbors)
        fit_args = dict(status=continuation.status, invalid_bit=INVALID)
    A, B, gradA, gradB = computeCRKTerms(*moments, numNeighbors, queryParticles.supports, **fit_args)
    state = CRKState(A=A, B=B, gradA=gradA, gradB=gradB)
    if not computeDensity:
        crkDensity = queryParticles.densities
    elif continuation is not None:
        crkDensity = completedDensity(queryParticles, domain, kernel, adjacency, apparentArea, state, continuation)
    elif densityPolicy == 'legacy':
        crkDensity = _computeCRKDensity_stateBackend(
            queryParticles, OperationProperties(kernel=kernel, supportMode=SupportScheme.Scatter, operationMode=mode), domain,
            crkState=state, queryVolumes=apparentArea, referenceVolumes=apparentArea, adjacency=adjacency, referenceParticles=None)
    else:
        from .materialDensity import materialDensity
        crkDensity = materialDensity(queryParticles, domain, kernel, apparentArea, state, adjacency, densityPolicy)
    return apparentArea, crkDensity, state
