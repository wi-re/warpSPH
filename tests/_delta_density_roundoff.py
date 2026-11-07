"""90-digit 1D diffusion VJP and positive-path FP32 error bounds.

This oracle evaluates the literal flux and declared regularized kernel Jacobian.
Its unsigned derivative paths quantify cancellation, rather than setting a
relative tolerance from the small final residual. Native/Warp comparisons keep
the ordinary smooth tolerance; this bound is only an independent oracle check.
"""
from decimal import Decimal,localcontext
import torch


class Jet:
    operations=0
    def __init__(self,v,d=None,p=None):self.v=Decimal(v);self.d=d or {};self.p=p or {}
    @classmethod
    def leaf(cls,value,key):return cls(value,{key:Decimal(1)},{key:Decimal(1)})
    @staticmethod
    def number(x):return x if isinstance(x,Jet) else Jet(x)
    def __add__(a,b):
        b=Jet.number(b);Jet.operations+=1;keys=a.d.keys()|b.d.keys()
        return Jet(a.v+b.v,{k:a.d.get(k,0)+b.d.get(k,0) for k in keys},{k:a.p.get(k,0)+b.p.get(k,0) for k in keys})
    __radd__=__add__
    def __neg__(a):return Jet(-a.v,{k:-x for k,x in a.d.items()},a.p.copy())
    def __sub__(a,b):return a+-Jet.number(b)
    def __rsub__(a,b):return Jet.number(b)+-a
    def __mul__(a,b):
        b=Jet.number(b);Jet.operations+=1;keys=a.d.keys()|b.d.keys()
        return Jet(a.v*b.v,{k:b.v*a.d.get(k,0)+a.v*b.d.get(k,0) for k in keys},{k:abs(b.v)*a.p.get(k,0)+abs(a.v)*b.p.get(k,0) for k in keys})
    __rmul__=__mul__
    def __truediv__(a,b):
        b=Jet.number(b);Jet.operations+=1;keys=a.d.keys()|b.d.keys()
        return Jet(a.v/b.v,{k:a.d.get(k,0)/b.v-a.v*b.d.get(k,0)/(b.v*b.v) for k in keys},{k:a.p.get(k,0)/abs(b.v)+abs(a.v)*b.p.get(k,0)/(b.v*b.v) for k in keys})
    def __rtruediv__(a,b):return Jet.number(b)/a
    def absolute(a):return a if a.v>0 else -a if a.v<0 else Jet(0)
    def power(a,n):
        result=Jet(1)
        for _ in range(n):result=result*a
        return result


def decimal_products(v,ctx,seed,alias,correction,use_field,scheme,velocity=None):
    assert ctx.domain.dim==1 and ctx.properties.kernel.value in (0,20) and not ctx.properties.calibrateNormalization
    assert not ctx.query.kinds.count_nonzero() and not ctx.reference.kinds.count_nonzero()
    data=[x.detach().cpu().flatten() for x in v];weights=seed.detach().cpu().flatten()
    exact=[[Decimal(0)]*len(x) for x in data];positive=[[Decimal(0)]*len(x) for x in data]
    periodic=bool(ctx.domain.periodic[0]);mode=ctx.properties.supportMode.value;largest=0;edges=0
    with localcontext() as dec:
        dec.prec=90
        number=lambda x:Decimal.from_float(float(x))
        scalar=lambda x:number(v[0].new_tensor(x).cpu())
        epsilon=scalar(1e-14);eps=scalar(1e-7);rho0=scalar(1.3);c0=scalar(2.1)
        def field(k,at):return Jet.leaf(number(data[k][at]),(k,at))
        def kernel(dx,H):
            nonlocal largest
            x,h=dx.v,H.v;r=abs(x);q=r/h
            if q>1:return Jet(0),Jet(0)
            radial=dx.absolute();z=radial/H;t=1-z if 0<q<1 else Jet(1 if q==0 else 0)
            if ctx.properties.kernel.value==0:
                C=Decimal('1.25');w=C/H*t.power(3)*(1+3*z)
                first=-12*q*(1-q)**2;second=-12*(3*q*q-4*q+1);second_abs=12*(3*q*q+4*abs(q)+1)
            else:
                C=Decimal('1.09375');w=C/H*(1-z*z).power(3)
                first=-6*q*(1-q*q)**2;second=-6+36*q*q-30*q**4;second_abs=6+36*q*q+30*q**4
            den=max(r,eps);k1=C*first/h**2;k2=C*second/h**3
            A=1 if q<eps else x*x/(r*r+eps*eps*h*h)
            b0=-x*x/(r**3+eps**3*h**3);b1=1/(r+eps*eps*h)
            gx=A*k2+(b0+b1)*k1
            gh=-(x/den)*C*(q*second+2*first)/h**3
            px=abs(A)*C*second_abs/h**3+(abs(b0)+abs(b1))*abs(k1)
            ph=abs(x/den)*C*(abs(q)*second_abs+2*abs(first))/h**3
            keys=dx.d.keys()|H.d.keys();Jet.operations+=64
            g=Jet(x/den*first*(C/h**2),{k:gx*dx.d.get(k,0)+gh*H.d.get(k,0) for k in keys},{k:px*dx.p.get(k,0)+ph*H.p.get(k,0) for k in keys})
            return w,g
        for i in range(len(v[0])):
            begin=int(ctx.adjacency.edgeOffsets[i]);count=int(ctx.adjacency.numNeighbors[i])
            for j in ctx.adjacency.paddedJ[begin:begin+count].tolist():
                Jet.operations=0;edges+=1
                x=field(0,i);y=field(0 if alias else 1,j);lo=field(12,0);hi=field(13,0)
                turn=int(torch.floor((v[0][i,0].detach()-v[0 if alias else 1][j,0].detach())/(v[13][0].detach()-v[12][0].detach())+.5)) if periodic else 0
                dx=x-y+turn*(lo-hi);r=dx.absolute();h=field(2,i);rh=field(2 if alias else 3,j)
                if mode in (14,15):
                    wi,gi=kernel(dx,h);wj,gj=kernel(-dx if mode==15 else dx,rh);W=(wi+wj)/2;g=(gi-gj if mode==15 else gi+gj)/2
                else:
                    H=h if mode==11 else rh if mode==12 else (h+rh)/2 if mode==13 else h if h.v>rh.v else rh
                    W,g=kernel(dx,H)
                if correction in ('crk','all'):
                    A=field(18,i);B=field(19,i);GA=field(20,i);GB=field(21,i);poly=1+B*dx
                    g=(A*W)*B+(A*poly)*g+(poly*W)*GA+(A*W)*(GB*dx)
                if correction in ('renorm','all'):g=field(22,i)*g
                volume=field(16 if alias else 17,j) if correction in ('volume','all') else field(4 if alias else 5,j)/field(6 if alias else 7,j)
                if velocity is not None:
                    import warpSPHCore as sph
                    inviscid,approach,morris,alpha,c_s,nu=velocity
                    rhoi=field(6,i);rhoj=field(6 if alias else 7,j);dv=field(8,i)-field(8 if alias else 9,j)
                    mu=dv*dx/(dx*dx+epsilon*h*h)
                    if approach and mu.v>0:mu=Jet(0)
                    factor=scalar(alpha)*scalar(c_s)*h/scalar(float(sph.sphKernel_xi(ctx.properties.kernel.value,1))) if inviscid else 6*scalar(nu)
                    value=volume*mu*factor*g/((rhoi+rhoj)/2)
                    if morris and not inviscid:value=(volume*scalar(nu)*(rhoi+rhoj)/rhoi)*(dx*g)/(dx*dx+scalar(.0025)*h*h)*dv
                else:
                    fi=field(14 if use_field else 6,i);fj=field((14 if use_field else 6) if alias else (15 if use_field else 7),j)
                    s=scheme.value
                    gradients=field(10,i)+field(10 if alias else 11,j) if s in (0,3,5) else field(8,i)+field(8 if alias else 9,j) if s in (1,4) else Jet(0)
                    if s in (3,4):psi=-gradients
                    elif s==6:psi=-2*rho0*((fj-fi)/fi)*dx/(r*r+scalar(.01)*h*h)
                    else:
                        difference=fj-fi
                        if s==7:difference=difference+rho0*field(23,0)*dx/(c0*c0)
                        flux=2*difference*(dx/(r+epsilon*h))/(r+epsilon*h)
                        psi=-gradients-flux if s in (0,1) else gradients-flux if s==5 else -flux
                    value=volume*psi*g
                largest=max(largest,Jet.operations);weight=number(weights[i])
                for (k,at),d in value.d.items():exact[k][at]+=weight*d;positive[k][at]+=abs(weight)*value.p[(k,at)]
    # Each scalar graph operation costs at most one primal and four pullback
    # operations. The 64-operation kernel budget above bounds its closed-form
    # value/custom-partial evaluation; all row contributions then accumulate.
    operations=5*largest+edges+2;unit=torch.finfo(v[0].dtype).eps;gamma=operations*unit/(1-operations*unit)
    def tensor(values,like):return torch.tensor([float(x) for x in values],device=like.device,dtype=torch.float64).reshape(like.shape)
    return tuple(tensor(x,t) for x,t in zip(exact,v)),tuple(tensor(x,t)*gamma for x,t in zip(positive,v)),operations


def assert_products(v,ctx,seed,alias,correction,use_field,scheme,*products,velocity=None):
    exact,bounds,operations=decimal_products(v,ctx,seed,alias,correction,use_field,scheme,velocity)
    for product in products:
        for actual,target,bound in zip(product,exact,bounds):
            assert actual.isfinite().all()
            assert bool(((actual.double()-target).abs()<=bound).all()), (actual,target,bound,operations)
    return exact,bounds
