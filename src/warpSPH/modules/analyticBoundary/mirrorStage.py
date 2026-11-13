"""Complete local mirror viscosity: scale, project, mask, sum and check coverage."""
import torch


def mirrorStageTorch(v,W,L,rho,coefficient,lapScale,kinds,policy,normals,covered,*,approachOnly=False):
    total=torch.zeros_like(v);parts=[];failures=[]
    for b in range(len(W)):
        relative=v-torch.where((policy[b]&2)!=0,torch.zeros_like(v),W[b])
        speed=(relative*normals[b]).sum(-1,keepdim=True)
        if approachOnly:speed=speed.clamp_max(0)
        free=(policy[b]&1)!=0
        relative=torch.where(free,speed*normals[b],relative)
        lap=lapScale*L[b]
        part=((coefficient*lap)/rho)[:,None]*relative
        total=total+part;parts.append(part)
        needs=L[b]!=0 if v.dtype==torch.float32 else lap!=0
        failures.append(free&~covered[b]&needs)
    parts=torch.stack(parts) if parts else v.new_empty((0,*v.shape))
    fluid=(kinds==0)[:,None]
    failure=torch.stack(failures).any() if failures else kinds.new_zeros((),dtype=torch.bool)
    return torch.where(fluid,total,0),torch.where(fluid[None],parts,0),failure


def mirrorStage(v,W,L,rho,coefficient,lapScale,kinds,policy,normals,covered,*,approachOnly=False,backend='native',threads=128):
    """Owned total [N,D], parts [B,N,D] and scalar bool coverage failure.

    Normals/covered are sequences of B live strided [N,D]/bool[N] tensors, so
    the native path needs no stack/copy. Policy int32[B] bits: freeSlip=1,
    pinned=2. Kinds int32[N], fluid=0. All floats share CUDA FP32/64, D=2/3.
    Coefficient/lapScale have one element. Higher-order AD is unsupported.
    This low-level API reports status; the scheme owner consumes it before
    accepting eager or captured results. No validation/AD-error fallback.
    """
    if backend=='torch':return mirrorStageTorch(v,W,L,rho,coefficient,lapScale,kinds,policy,normals,covered,approachOnly=approachOnly)
    if backend!='native':raise ValueError('mirrorStage backend must be native or torch')
    from .native.nt_mirror_stage import apply
    return apply((v,W,L,rho,coefficient,lapScale,kinds,policy,*normals,*covered),approachOnly,threads)
