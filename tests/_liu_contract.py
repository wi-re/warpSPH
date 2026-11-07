"""Small observation-point Liu system with independent physical reference roles."""
from dataclasses import replace
import os, math
import torch
import warpSPHCore as sph
from _sum_contract import case as sum_case
from warpSPH.modules.liu.wp_mat import computeLiuMatricesWarp


def case(dimension=2,kernel=None,correction=True,volume=True):
    q,r,d,p,g,v,states,_=sum_case(dimension,kernel=kernel)
    v=(*v,torch.eye(dimension,device=v[0].device,dtype=v[0].dtype).repeat(3,1,1).mul(1.1).requires_grad_())
    # Keep the legacy reference query prefix large enough for all observations.
    def run(values,backend='native',adjacency=g,properties=p):
        _,ref,domain=states(values)
        crk=sph.CRKState(*values[10:14]) if correction else None
        prior=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:return computeLiuMatricesWarp(values[0],ref,values[16],properties,domain,referenceVolumes=values[15] if volume else None,adjacency=adjacency,crkState=crk,renormalizationState=values[17] if correction else None)
        finally:
            if prior is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=prior
    return q,r,d,p,g,v,run


def oracle(v,d,correction=True,volume=True):
    D=v[0].shape[1];dx=v[0][:,None]-v[1][None];length=v[9]-v[8]
    dx=torch.where(d.periodic,dx-length*torch.floor((dx+length/2)/length),dx)
    r=dx.norm(dim=-1);h=v[3][None];z=r/h;t=(1-z).clamp_min(0);power=3 if D==1 else 4;C=(1.25,7/math.pi,21/(2*math.pi))[D-1]
    w=C*t**power*(1+power*z)/h**D
    g=(-C*power*(power+1)*t**(power-1)/h**(D+2))[...,None]*dx
    if correction:
        A,B,GA,GB=v[10:14];p=1+(B[:,None]*dx).sum(-1);aw=A[:,None]*w
        g=aw[...,None]*B[:,None]+(A[:,None]*p)[...,None]*g+(p*w)[...,None]*GA[:,None]+aw[...,None]*torch.einsum('ndc,nmc->nmd',GB,dx)
        g=torch.einsum('nde,nme->nmd',v[17],g);w=A[:,None]*p*w
    V=v[15] if volume else v[5]/v[7];vw=V[None]*w;vg=V[None,:,None]*g
    vec=torch.cat(((vw*v[16][None]).sum(1)[:,None],(vg*v[16][None,:,None]).sum(1)),1)
    top=torch.cat((vw.sum(1)[:,None],-(vw[...,None]*dx).sum(1)),1)
    lower=torch.cat((vg.sum(1)[:,:,None],-(V[None,:,None,None]*dx[:,:,:,None]*g[:,:,None,:]).sum(1)),2)
    mat=torch.cat((top[:,None],lower),1)
    return vw.sum(1),vec,mat


def close(a,b):
    tol=4e-5 if a.dtype==torch.float32 else 5e-10
    torch.testing.assert_close(a,b,rtol=tol,atol=tol,equal_nan=True)
