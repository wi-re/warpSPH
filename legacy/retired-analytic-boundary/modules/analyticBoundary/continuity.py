"""Wall continuity contraction with unchanged per-precision equations."""
import torch


def continuityTorch(G, wallVelocity, rho, velocity, pinned):
    """Sequential body sum of the existing free-slip mirror continuity term."""
    out=torch.zeros_like(rho)
    for b in range(len(G)):
        wall=torch.where(pinned[b],torch.zeros_like(wallVelocity[b]),wallVelocity[b])
        relative=velocity-wall
        if velocity.dtype==torch.float32:
            out=out+(rho+rho)*(relative*G[b]).sum(1)
        else:
            magnitude=G[b].norm(dim=1)
            normal=G[b]/magnitude.clamp_min(1e-300)[:,None]
            out=out+2*rho*(relative*normal).sum(1)*magnitude
    return out


def continuity(*values,backend='native',threads=128):
    """G/W [B,N,D], rho [N], v [N,D], pinned bool[B] -> owned [N].

    Native CUDA FP32/64 supports D=2/3 and first-order products of all four
    continuous tensors. Geometry and support remain live through G/W. Pinned
    membership is discrete. Native errors propagate without an AD fallback.
    """
    if backend=='torch':return continuityTorch(*values)
    if backend!='native':raise ValueError('continuity backend must be native or torch')
    from .native.nt_continuity import apply
    return apply(values,threads)
