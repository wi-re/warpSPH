"""Builds the Owen (1998) psi/psiH/N_H lookup table by evaluating kernel sums on a lattice, for a range of target neighbor counts.

``computePsi`` evaluates, for each sampled ``n_h`` in ``[n_min, n_max]``
(``nLUT`` uniform samples), a kernel-weighted sum over an idealized regular
lattice with spacing set so it has that neighbor count (a static +/-20-cell
window in each active dimension), giving the ``psi_0``/``psi_0_H`` statistics
and the reference neighbor volume ratio ``N_H``. ``generatePSILut_warp``
drives this for dimensions 1-3 in one call and always computes in
``torch.float64`` (independent of the caller's configured precision) since
the table is built once and reused.
"""
from __future__ import annotations
from warpSPHCore import KernelFunctions

__all__ = ['generatePSILut_warp']


def generatePSILut_warp(kernel: KernelFunctions, n_min: float, n_max: float,
                        nLut: int, table: str = 'lattice'):
    from ...native import backend
    if backend() == 'native':
        from .native.nt_support import lattice
        return lattice(kernel, n_min, n_max, nLut, table)
    from ._warp_psi import generatePSILut_warp as generate
    return generate(kernel, n_min, n_max, nLut, table)


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _warp_psi
    return getattr(_warp_psi, name)
