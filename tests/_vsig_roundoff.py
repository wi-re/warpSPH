"""Independent 90-digit 1D alias VJP and positive path error bounds.

Only the floating-point cancellation of two position paths is bounded. Every
component is checked against the literal selected-pair equation; other tests
keep their ordinary tolerances. 32 epsilon accounts for the short scalar
pullback paths and at most fourteen alias additions in this seven-row fixture.
"""
from decimal import Decimal,localcontext
import torch


def decimal_alias_1d_products(v,ctx,seed,sound,maximum=False):
    data=[t.detach().cpu() for t in v];x,h,vel,cs=data[0][:,0],data[2],data[8][:,0],data[10]
    lo,hi=data[12][0],data[13][0];periodic=bool(ctx.domain.periodic[0]);eps_t=x.new_tensor(1e-14)
    exact=[[Decimal(0)]*t.numel() for t in data];positive=[[Decimal(0)]*t.numel() for t in data]
    with localcontext() as dec:
        dec.prec=90
        number=lambda z:Decimal.from_float(float(z))
        epsilon=number(eps_t);length=number(hi)-number(lo)
        for i in range(len(x)):
            best=0.;winner=-1;winding=0
            start=int(ctx.adjacency.edgeOffsets[i]);count=int(ctx.adjacency.numNeighbors[i])
            for j in ctx.adjacency.paddedJ[start:start+count].tolist():
                raw=x[i]-x[j];turn=int(torch.floor(raw/(hi-lo)+.5)) if periodic else 0;dx=raw-turn*(hi-lo);r=dx.abs()
                mode=ctx.properties.supportMode
                support=h[i] if mode==type(mode).Gather else h[j] if mode==type(mode).Scatter else .5*(h[i]+h[j]) if mode==type(mode).MeanSymmetric else torch.maximum(h[i],h[j])
                if i!=j and bool(r>=support):continue
                mu=(vel[i]-vel[j])*dx/(r+eps_t*h[i]);value=float(cs[i]+cs[j]-3*mu) if maximum else 0. if bool(mu>0) else float((.5*(cs[i]+cs[j]) if sound else 1)-mu)
                if (maximum and winner<0) or value>best:best=value;winner=j;winding=turn
            if winner<0:continue
            j=winner;dx=number(x[i])-number(x[j])-Decimal(winding)*length;r=abs(dx);dv=number(vel[i])-number(vel[j]);den=r+epsilon*number(h[i]);n=dv*dx;s=number(seed[i]);sign=Decimal(0) if r==0 else dx/r
            factor=Decimal(3) if maximum else Decimal(1)
            gx=-s*factor*(dv/den-n*sign/(den*den));gv=-s*factor*dx/den;gh=s*factor*n*epsilon/(den*den)
            bx=abs(s)*factor*(abs(dv)/den+abs(n*sign)/(den*den));bv=abs(s*factor*dx/den);bh=abs(s*factor*n*epsilon/(den*den))
            def add(slot,at,value,magnitude):
                exact[slot][at]+=value;positive[slot][at]+=magnitude
            add(0,i,gx,bx);add(0,j,-gx,bx);add(8,i,gv,bv);add(8,j,-gv,bv);add(2,i,gh,bh)
            add(12,0,Decimal(winding)*gx,Decimal(abs(winding))*bx);add(13,0,-Decimal(winding)*gx,Decimal(abs(winding))*bx)
            if sound:
                divisor=Decimal(1) if maximum else Decimal(2)
                add(10,i,s/divisor,abs(s)/divisor);add(10,j,s/divisor,abs(s)/divisor)
    unit=torch.finfo(v[0].dtype).eps;gamma=32*unit/(1-32*unit)
    def tensor(values,like):return torch.tensor([float(z) for z in values],device=like.device,dtype=torch.float64).reshape(like.shape)
    return tuple(tensor(e,t) for e,t in zip(exact,v)),tuple(tensor(b,t)*gamma for b,t in zip(positive,v))


def assert_alias_roundoff(v,ctx,seed,sound,*products,maximum=False):
    exact,bounds=decimal_alias_1d_products(v,ctx,seed,sound,maximum)
    for product in products:
        for actual,target,bound in zip(product,exact,bounds):
            assert torch.isfinite(actual).all()
            assert bool(((actual.double()-target).abs()<=bound).all()), (actual,target,bound)
    return exact,bounds
