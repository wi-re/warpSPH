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
import warp as wp

from warpSPHCore import scalar_t
from warpSPHCore.crk import computeCRKTermsWarp as computeCRKTermsTorch
from warpSPHCore.autograd.stream import torchWarpStream

from ...linalg import loadPadded3x3, symmetricPinv3

__all__ = ['computeCRKTerms', 'crkFactors']


@wp.func
def _det(M: wp.mat33f if scalar_t == wp.float32 else wp.mat33d, dim: int):
    d = M[0, 0]
    if dim == 2:
        d = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    elif dim == 3:
        d = wp.determinant(M)
    return d


@wp.kernel
def _crkTermsKernel(m0: wp.array(dtype=scalar_t), m1: wp.array2d(dtype=scalar_t), m2: wp.array2d(dtype=scalar_t),
                    dm0: wp.array2d(dtype=scalar_t), dm1: wp.array2d(dtype=scalar_t), dm2: wp.array2d(dtype=scalar_t),
                    numNeighbors: wp.array(dtype=wp.int32), dim: int, rtol: scalar_t,
                    status: wp.array(dtype=wp.int32), invalid_bit: int,
                    A: wp.array(dtype=scalar_t), B: wp.array2d(dtype=scalar_t), gradA: wp.array2d(dtype=scalar_t),
                    gradB: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    M2 = loadPadded3x3(m2, i, dim)
    Minv = symmetricPinv3(M2, rtol)
    mv = wp.vector(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
    for a in range(3):
        if a < dim:
            for b in range(3):
                if b < dim:
                    mv[a] = mv[a] + Minv[a, b] * m1[i, b]
    projection = scalar_t(0.0)
    for a in range(3):
        if a < dim:
            projection = projection + m1[i, a] * mv[a]
    denom = m0[i] - projection
    tolerance = scalar_t(32.0) * (rtol / scalar_t(dim)) * (wp.abs(m0[i]) + wp.abs(projection))
    singular = wp.abs(_det(M2, dim)) < scalar_t(1.0e-14) or not wp.isfinite(denom) or denom <= tolerance
    if singular or numNeighbors[i] < 2:
        if status:
            wp.atomic_or(status, 0, invalid_bit)
        A[i] = scalar_t(1.0)
        for k in range(3):
            if k < dim:
                B[i, k] = scalar_t(0.0)
                gradA[i, k] = scalar_t(0.0)
                for a in range(3):
                    if a < dim:
                        gradB[i, k * dim + a] = scalar_t(0.0)
        return
    Ai = scalar_t(1.0) / denom
    A[i] = Ai
    for a in range(3):
        if a < dim:
            B[i, a] = -mv[a]
    for k in range(3):
        if k < dim:
            t2 = scalar_t(0.0)
            t4 = scalar_t(0.0)
            for a in range(3):
                if a < dim:
                    t2 = t2 + dm1[i, k * dim + a] * mv[a]
                    for b in range(3):
                        if b < dim:
                            t4 = t4 + mv[a] * dm2[i, (k * dim + a) * dim + b] * mv[b]
            gradA[i, k] = -Ai * Ai * (dm0[i, k] - scalar_t(2.0) * t2 + t4)
            for a in range(3):
                if a < dim:
                    g = scalar_t(0.0)
                    for b in range(3):
                        if b < dim:
                            g = g - Minv[a, b] * dm1[i, k * dim + b]
                            for c in range(3):
                                if c < dim:
                                    g = g + Minv[a, b] * dm2[i, (k * dim + b) * dim + c] * mv[c]
                    gradB[i, k * dim + a] = g


