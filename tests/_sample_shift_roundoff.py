"""90-digit sampling-shift products for two pinned FP32 cancellation controls.

The unsigned derivative paths include both custom-Hessian terms before their
cancellation. gamma_n uses twice the counted scalar path plus four additions per
visited edge and a64-operation allowance for reduction. This is an independent
absolute roundoff bound at the seeded fixture, not a changed smooth tolerance.
Only aliased positions or the pinned mean-support reference entry use it; all
other Native/Warp components keep the ordinary global budget.
"""
from decimal import Decimal,localcontext
import torch
from _delta_density_roundoff import Jet


def products(v,ctx,seed,*,alias=False,weighted=False,volume=False,correction=True,renorm=True,directions=None):
    D=ctx.domain.dim;data=[x.detach().cpu().flatten() for x in v];weights=seed.detach().cpu().flatten();dt=v[0].dtype
    exact=[[Decimal(0)]*len(x) for x in data];positive=[[Decimal(0)]*len(x) for x in data];values=[];jvp=[];jp=[];largest=0;edges=0
    with localcontext() as dec:
        dec.prec=90
        num=lambda x:Decimal.from_float(float(x))
        scalar=lambda x:num(torch.tensor(x,dtype=dt))
        epsilon=scalar(1e-7 if dt==torch.float32 else 1e-15)
        pi=torch.tensor(__import__('math').pi,dtype=dt);C=num(torch.tensor(1.25,dtype=dt) if D==1 else torch.tensor(7.,dtype=dt)/pi if D==2 else torch.tensor(21.,dtype=dt)/(torch.tensor(2.,dtype=dt)*pi));ks=scalar((1.620185,1.897367,1.936492)[D-1]);R=scalar(.2);power=3 if D==1 else 4
        def field(k,at):return Jet.leaf(num(data[k][at]),(k,at))
        def primitive(value,args,jac,magnitudes=None):
            keys=set().union(*(a.d.keys() for a in args));m=jac if magnitudes is None else magnitudes
            return Jet(value,{k:sum((g*a.d.get(k,0) for a,g in zip(args,jac)),Decimal(0)) for k in keys},{k:sum((abs(g)*a.p.get(k,0) for a,g in zip(args,m)),Decimal(0)) for k in keys})
        def root(a,n):
            value=dec.power(a.v,Decimal(1)/n);partial=(Decimal(1)/n)*dec.power(a.v,Decimal(1)/n-1);Jet.operations+=4
            return primitive(value,[a],[partial])
        def kernel(x,H):
            nonlocal largest
            rr=sum((z.v*z.v for z in x),Decimal(0));radius=rr.sqrt();q=radius/H.v
            if q>1:return Jet(0),[Jet(0) for _ in x]
            den=max(radius,epsilon);radial=primitive(radius,x,[z.v/den for z in x]);z=radial/H;t=1-z if 0<q<1 else Jet(1 if q==0 else 0)
            W=C*t.power(power)*(1+power*z)/H.power(D)
            first=-power*(power+1)*q*(1-q)**(power-1)
            second=-power*(power+1)*(1-q)**(power-2)*(1-power*q)
            second_abs=power*(power+1)*abs(1-q)**(power-2)*(1+power*abs(q))
            k1=C*first/H.v**(D+1);k2=C*second/H.v**(D+2);g=[]
            for a in range(D):
                Hx=[];Px=[]
                for b in range(D):
                    A=x[a].v*x[b].v/(radius*radius+epsilon*epsilon*H.v*H.v)
                    if q<epsilon and a==b:A=Decimal(1)
                    b0=-x[a].v*x[b].v/(radius**3+epsilon**3*H.v**3);b1=1/(radius+epsilon*epsilon*H.v) if a==b else Decimal(0)
                    Hx.append(A*k2+(b0+b1)*k1);Px.append(abs(A)*C*second_abs/H.v**(D+2)+(abs(b0)+abs(b1))*abs(k1))
                gh=-(x[a].v/den)*C*(q*second+(D+1)*first)/H.v**(D+2)
                ph=abs(x[a].v/den)*C*(abs(q)*second_abs+(D+1)*abs(first))/H.v**(D+2)
                g.append(primitive(x[a].v/den*first*(C/H.v**(D+1)),[*x,H],[*Hx,gh],[*Px,ph]))
            Jet.operations+=64*D*D
            return W,g
        for i in range(len(v[0])):
            total=[Jet(0) for _ in range(D)];begin=int(ctx.adjacency.edgeOffsets[i]);count=int(ctx.adjacency.numNeighbors[i])
            for j in ctx.adjacency.paddedJ[begin:begin+count].tolist():
                Jet.operations=0;edges+=1;x=[]
                for a in range(D):
                    q=field(0,i*D+a);r=field(0 if alias else 1,j*D+a);lo=field(8,a);hi=field(9,a)
                    raw=v[0][i,a].detach()-v[0 if alias else 1][j,a].detach();length=v[9][a].detach()-v[8][a].detach();turn=int(torch.floor(raw/length+.5)) if bool(ctx.domain.periodic[a]) else 0
                    x.append(q-r+turn*(lo-hi))
                h=field(2,i);hr=field(2 if alias else 3,j);mode=ctx.properties.supportMode.value
                H=h if mode==11 else hr if mode==12 else (h+hr)/2 if mode==13 else h if h.v>hr.v else hr
                if mode in (14,15):
                    wa,ga=kernel(x,h);wb,gb=kernel([-z for z in x] if mode==15 else x,hr);W=(wa+wb)/2;G=[(a-b if mode==15 else a+b)/2 for a,b in zip(ga,gb)]
                else:W,G=kernel(x,H)
                if correction:
                    A=field(10,i);B=[field(11,i*D+a) for a in range(D)];GA=[field(12,i*D+a) for a in range(D)];poly=1+sum((a*b for a,b in zip(B,x)),Jet(0))
                    G=[(A*W)*B[a]+(A*poly)*G[a]+(poly*W)*GA[a]+(A*W)*sum((field(13,i*D*D+a*D+b)*x[b] for b in range(D)),Jet(0)) for a in range(D)];W=A*poly*W
                if renorm:G=[sum((field(14,i*D*D+a*D+b)*G[b] for b in range(D)),Jet(0)) for a in range(D)]
                mass=field(4 if alias else 5,j);rho=field(6,i);rrho=field(6 if alias else 7,j);q0=(root(mass,D)/ks)/H;t0=1-q0 if 0<q0.v<1 else Jet(0 if q0.v>=1 else 1);W0=C*t0.power(power)*(1+power*q0)/H.power(D)
                weight=(field(18,j) if volume else mass/rrho) if weighted else .5*mass/(rho+rrho)
                scale=(1+R*(W/W0).power(4))*weight;total=[a+scale*b for a,b in zip(total,G)];largest=max(largest,Jet.operations)
            for a,y in enumerate(total):
                values.append(y.v);s=num(weights[i*D+a]);
                for (k,at),g in y.d.items():exact[k][at]+=s*g
                for (k,at),g in y.p.items():positive[k][at]+=abs(s)*g
                if directions is not None:
                    t=[z.detach().cpu().flatten() for z in directions];jvp.append(sum((g*num(t[k][at]) for (k,at),g in y.d.items()),Decimal(0)));jp.append(sum((g*abs(num(t[k][at])) for (k,at),g in y.p.items()),Decimal(0)))
    n=2*largest+4*edges+64;eps=torch.finfo(dt).eps;gamma=n*eps/(1-n*eps)
    def tensor(x,shape):return torch.tensor([float(z) for z in x],dtype=torch.float64,device=v[0].device).reshape(shape)
    return dict(exact=tuple(tensor(x,y.shape) for x,y in zip(exact,v)),bound=tuple(tensor(x,y.shape)*gamma for x,y in zip(positive,v)),primal=tensor(values,seed.shape),jvp=tensor(jvp,seed.shape) if directions is not None else None,jvp_bound=tensor(jp,seed.shape)*gamma if directions is not None else None,operations=n,gamma=gamma)
