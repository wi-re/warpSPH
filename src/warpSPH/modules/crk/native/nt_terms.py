"""Fused primal coefficient solve reusing core's symmetric pseudoinverse."""
import torch
from warpSPHCore.native._checks import check_execution
from ....native._build import build


def compute_terms(*moments):
    check_execution(*moments)
    values = [v.contiguous() for v in moments[:6]]
    values.append(moments[6].to(torch.int32).contiguous())
    return tuple(build().crk_terms(values))
