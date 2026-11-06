"""Fused CRK coefficient solve with native first-order derivative products."""
import torch
from warpSPHCore.native._checks import check_execution
from .nt_terms_ad import apply


def compute_terms(*moments):
    check_execution(*moments[:6],allow_reverse=True,allow_forward=True)
    return apply((*moments[:6],moments[6].to(torch.int32).contiguous()))
