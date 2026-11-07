"""Tilted wall contacts with smooth saturated and ramped branches."""
from dataclasses import replace
import os
import torch
import warpSPHCore as sph
from _sum_contract import case as sum_case
from _liu_contract import close
from warpSPH.modules.mdbc.wp_nopenshift import computeMdbcNoPenShiftWarp


def case(dimension=2,kernel=None,correction=True):
    q,r,d,p,g,v,states,_=sum_case(dimension,kernel=kernel);v=list(v)
    def leaf(x):return x.detach().requires_grad_()
    v[0]=leaf(v[0].new_tensor([[-.03,.02,.01],[.08,-.02,-.03],[.13,.01,.04]])[:,:dimension]+v[0].new_tensor([4.]+[0.]*(dimension-1)))
    v[1]=leaf(v[1].new_tensor([[0.,.03,-.01],[.01,-.04,.02],[-.02,.02,-.03],[.03,-.01,.01]])[:,:dimension])
    v[2]=leaf(torch.full_like(v[2],1.1));v[3]=leaf(torch.full_like(v[3],1.2));v[4]=leaf(torch.full_like(v[4],.8));v[10]=leaf(torch.ones_like(v[10]))
    v.append(leaf(torch.eye(dimension,device=v[0].device,dtype=v[0].dtype).repeat(3,1,1)*1.1))
    v.extend(leaf(v[0].new_tensor(x)[:,:dimension]) for x in ([[-.8,.1,-.1],[-.7,-.1,.1],[-.9,.2,.1]],[[0.,.01,-.01],[.02,0.,.01],[-.01,.02,0.],[.01,-.01,.02]],[[-.23,-.07,.04],[-.19,.08,-.03],[-.26,-.09,.02],[-.21,.04,-.05]],[[.01,.02,.03],[.02,-.01,.01],[.01,.02,-.01]]))
    v=tuple(v)
    def run(values,backend='native',adjacency=g,properties=p):
        qi,rj,domain=states(values);crk=sph.CRKState(*values[10:14]) if correction else None
        prior=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:return computeMdbcNoPenShiftWarp(qi,properties,domain,queryVelocities=values[18],referenceVelocities=values[19],queryOffsets=values[21],referenceOffsets=values[20],queryVolumes=values[14],referenceVolumes=values[15],adjacency=adjacency,referenceParticles=rj,crkState=crk,renormalizationState=values[17] if correction else None)
        finally:
            if prior is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=prior
    return q,r,d,p,g,v,run


def oracle(v,d):
    D=v[0].shape[1];dx=v[0][:,None]-v[1][None];L=v[9]-v[8];dx=torch.where(d.periodic,dx-L*torch.floor((dx+L/2)/L),dx)
    length=v[20].norm(dim=-1)+1e-12;normal=-v[20]/length[:,None];gap=(dx*normal[None]).sum(-1);vn=((v[18][:,None]-v[19][None])*normal[None]).sum(-1)
    spacing=v[4].pow(1/D);active=(dx.norm(dim=-1)<1.25*spacing[:,None])&(gap<.75*length[None])&(length[None]<1.75*spacing[:,None])&(vn<0)
    factor=3-4*(gap/(length[None]+1e-12)).clamp(.25,1)
    out=(-factor[...,None]*vn[...,None]*normal[None]*active[...,None]).sum(1)/(active.sum(1)[:,None]+1e-12)
    return out,active.sum(1).int()[:,None].expand(-1,D)
