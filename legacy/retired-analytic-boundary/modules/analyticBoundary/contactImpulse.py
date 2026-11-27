"""Selected-wall rigid velocity and the existing mDBC normal impulse.

Geometry supplies distance/normal, near/coverage and selected body IDs. This
contraction does not evaluate geometry or change any coverage/contact policy.
"""
import torch
from .noPenetration import _normalImpulse


def _selectedVelocityTorch(x,d,n,centers,velocity,omega,index,pinned):
    if not len(centers):return torch.zeros_like(x)
    body=index.clamp_min(0)
    r=(x-d[:,None]*n)-centers[body]
    if x.shape[1]==2:
        spin=omega[body,None]*torch.stack((-r[:,1],r[:,0]),-1)
    else:
        w=omega[body]
        spin=torch.stack((w[:,1]*r[:,2]-w[:,2]*r[:,1],w[:,2]*r[:,0]-w[:,0]*r[:,2],w[:,0]*r[:,1]-w[:,1]*r[:,0]),-1)
    return torch.where(((index>=0)&~pinned[body])[:,None],velocity[body]+spin,torch.zeros_like(x))


def contactImpulseTorch(x,v,d,n,centers,velocity,omega,spacing,near,covered,index,pinned):
    """Readable parity: F=-f*vn*n, f=3-4*clamp(.5+d/dx,.25,1)."""
    uw=_selectedVelocityTorch(x,d,n,centers,velocity,omega,index,pinned)
    return _normalImpulse(v,uw,d,n,near,covered,spacing.reshape(()))


def contactImpulse(*values,backend='native',threads=128):
    """Twelve live inputs; owned velocity correction [N,D], D=2 or 3.

    Eight continuous inputs precede bool near/coverage, int64 body IDs and bool
    pinned flags. Spacing is a prevalidated positive finite scalar. Nonnegative
    IDs must identify a body; negative is missing. Native supports CUDA FP32/64
    first-order products, with no AD/launch-error fallback.
    """
    if backend=='torch':return contactImpulseTorch(*values)
    if backend!='native':raise ValueError('contactImpulse backend must be native or torch')
    from .native.nt_contact import apply
    return apply(values,threads)
