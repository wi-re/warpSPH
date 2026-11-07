"""Expanded-path arithmetic bounds at the singular viscosity pole only.

Compute positive path sums before cancellation, not a tolerance on the final
small residual. Smooth checks and NaN/Inf matching keep their strict policy.
"""
import torch
from decimal import Decimal,localcontext


def viscosity_bounds(v,seed):
    D=v[0].shape[1];data=[x.detach().abs().double().cpu() for x in v]
    # The boundary fixture is nonperiodic and uses all reference edges.
    delta=(v[0].detach()[:,None]-v[1].detach()[None]).double().cpu();x=delta.abs().requires_grad_()
    h=data[3][None];r=delta.norm(dim=-1);q=r/h;eps=1e-7 if v[0].dtype==torch.float32 else 1e-15
    # Viscosity normalization: constants are rounded to the tested precision.
    C=float(torch.tensor((15/(2*torch.pi),10/(9*torch.pi),15/(2*torch.pi))[D-1],dtype=v[0].dtype))
    f=q**3/2+q*q+1/(2*q)+1;first=3*q*q/2+1/(2*q*q)+2*q;second=1/q**3+3*q+2
    W=(C*f/h**D).requires_grad_();G=(x.detach()/r.clamp_min(eps)[...,None]*(C*first/h**(D+1))[...,None]).requires_grad_()
    A,B,GA,GB,L,V,Q=[data[k].requires_grad_() for k in (10,11,12,13,17,15,16)]
    p=1+(B[:,None]*x).sum(-1);aw=A[:,None]*W
    cg=aw[...,None]*B[:,None]+(A[:,None]*p)[...,None]*G+(p*W)[...,None]*GA[:,None]+aw[...,None]*torch.einsum('ndc,nmc->nmd',GB,x)
    cg=torch.einsum('nde,nme->nmd',L,cg);cw=A[:,None]*p*W
    vw=V[None]*cw;vg=V[None,:,None]*cg
    outputs=(vw.sum(1),torch.cat(((vw*Q[None]).sum(1)[:,None],(vg*Q[None,:,None]).sum(1)),1),torch.cat((torch.cat((vw.sum(1)[:,None],(vw[...,None]*x).sum(1)),1)[:,None],torch.cat((vg.sum(1)[:,:,None],(V[None,:,None,None]*x[:,:,:,None]*cg[:,:,None,:]).sum(1)),2)),1))
    bx,bw,bg,*fields=torch.autograd.grad(outputs,(x,W,G,A,B,GA,GB,L,V,Q),tuple(z.detach().abs().double().cpu() for z in seed))
    xx=x.detach()[..., :,None]*x.detach()[...,None,:];eye=torch.eye(D)[None,None]
    H=xx/(r*r+eps*eps*h*h)[...,None,None]*(C*second/h**(D+2))[...,None,None]+(xx/(r**3+eps**3*h**3)[...,None,None]+eye/(r+eps*eps*h)[...,None,None])*(C*first/h**(D+1))[...,None,None]
    wx=G.detach();wh=C/h**(D+1)*(D*f+q*first);gh=x.detach()/r.clamp_min(eps)[...,None]*(C/h**(D+2)*(q*second+(D+1)*first))[...,None]
    bx=bx+bw[...,None]*wx+torch.einsum('nmde,nmd->nme',H,bg);bh=bw*wh+(bg*gh).sum(-1)
    result=[torch.zeros_like(z) for z in data];result[0]=bx.sum(1);result[1]=bx.sum(0);result[3]=bh.sum(0)
    for k,z in zip((10,11,12,13,17,15,16),fields):result[k]=z
    u=torch.finfo(v[0].dtype).eps;gamma=256*u/(1-256*u)
    return tuple((2*gamma*z).to(t) for z,t in zip(result,v)),tuple((gamma*z.detach()).to(v[0]) for z in outputs)


def viscosity_decimal_values(v):
    """Independent 90-digit literal primal equation; no backend calls."""
    D=v[0].shape[1];n=len(v[0]);result=[[],[],[]]
    with localcontext() as ctx:
        ctx.prec=90
        number=lambda z:Decimal.from_float(float(z))
        C=number(torch.tensor((15/(2*torch.pi),10/(9*torch.pi),15/(2*torch.pi))[D-1],dtype=v[0].dtype));eps=number(1e-7 if v[0].dtype==torch.float32 else 1e-15)
        for i in range(n):
            sh=Decimal(0);vec=[Decimal(0)]*(D+1);mat=[Decimal(0)]*((D+1)**2)
            for j in range(len(v[1])):
                x=[number(v[0][i,c].detach())-number(v[1][j,c].detach()) for c in range(D)];h=number(v[3][j].detach());r=sum(z*z for z in x).sqrt();q=r/h
                w=C*(-q**3/2+q*q+1/(2*q)-1)/h**D;slope=-3*q*q/2-1/(2*q*q)+2*q
                G=[z/max(r,eps)*C*slope/h**(D+1) for z in x];A=number(v[10][i].detach());B=[number(z) for z in v[11][i].detach()];p=1+sum(a*b for a,b in zip(B,x));aw=A*w
                raw=[aw*B[c]+A*p*G[c]+p*w*number(v[12][i,c].detach())+aw*sum(number(v[13][i,c,e].detach())*x[e] for e in range(D)) for c in range(D)]
                grad=[sum(number(v[17][i,c,e].detach())*raw[e] for e in range(D)) for c in range(D)];w=A*p*w;V=number(v[15][j].detach());Q=number(v[16][j].detach());sh+=V*w;vec[0]+=V*Q*w;mat[0]+=V*w
                for c in range(D):
                    vec[c+1]+=V*Q*grad[c];mat[(c+1)*(D+1)]+=V*grad[c];mat[c+1]-=V*x[c]*w
                    for e in range(D):mat[(c+1)*(D+1)+e+1]-=V*(x[c]*grad[e])
            result[0].append(float(sh));result[1].extend(map(float,vec));result[2].extend(map(float,mat))
    return tuple(v[0].new_tensor(z).reshape(shape) for z,shape in zip(result,((n,),(n,D+1),(n,D+1,D+1))))
