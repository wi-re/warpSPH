"""Forward-only native execution primitives for the qualified ACSPH pathway."""
import torch
from dataclasses import replace
from warpSPHCore.native._checks import check_execution
from ....native._build import build


def arithmetic(inputs, coefficients, mode, out):
    check_execution(*inputs, out)
    return build().ac_arithmetic(list(inputs), list(coefficients), mode, out)


def select_rows(positions, supports, kinds, cells, candidate, selected, source_cells):
    if positions.is_cuda and torch.version.hip is not None:
        raise NotImplementedError('Native ACSPH stable compaction currently supports CPU and CUDA warp32')
    check_execution(positions, supports, cells)
    build().ac_select_rows([positions, supports, kinds, cells, candidate.edgeOffsets,
        candidate.numNeighbors, candidate.paddedJ, selected.numNeighbors,
        selected.paddedJ], source_cells)
    return selected


# Native host tokens match the five temporal C++ modes. The Warp host retains
# its original kernel objects; neither host imports the other's declarations.
_rk,_bdf,_bdf_differences,_bdf_increment,_rk_three=range(5)


def launch(kernel,inputs,out):
    tensors=[a for a in inputs if isinstance(a,torch.Tensor)]
    coefficients=[float(a) for a in inputs if not isinstance(a,torch.Tensor)]
    return arithmetic(tensors,coefficients,kernel,out)


def rk(a,b,factor):
    return launch(_rk,[a,b,factor],torch.empty_like(a))


def rk_three(base,slopes,weights):
    return launch(_rk_three,[base,*slopes,*weights],torch.empty_like(base))


class StageTraversal:
    """Native-host stable CSR selection; scratch never becomes restart state."""
    def __init__(self,candidate,*,narrow_indices=True):
        self.candidate=compact_indices(candidate) if narrow_indices else candidate
        candidate=self.candidate
        self.selected=replace(candidate,paddedI=None,
            paddedJ=torch.empty_like(candidate.paddedJ),
            numNeighbors=torch.empty_like(candidate.numNeighbors))

    def select(self,positions,supports,kinds,cells,*,source_cells=True):
        return select_rows(positions,supports,kinds,cells,self.candidate,self.selected,source_cells)


def compact_indices(candidate):
    """Lossless native scratch encoding; offsets and candidate order stay fixed.

    The declared reference count proves every valid ID fits. Keep wide storage
    when that bound does not fit, without a device maximum read or host sync.
    """
    if max(candidate.numRows,candidate.numCols)<=torch.iinfo(torch.int32).max and candidate.paddedJ.dtype==torch.int64:
        return replace(candidate,paddedI=None,paddedJ=candidate.paddedJ.to(torch.int32))
    return candidate
