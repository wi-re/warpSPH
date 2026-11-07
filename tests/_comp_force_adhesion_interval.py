"""Independent 90-digit support VJP with FP32 arithmetic intervals.

Adhesion's fractional polynomial and a small summed support bar are conditioned.
Only the qualified nonalias, all-correction, term-7 FP32 fixture uses this oracle;
ordinary tolerances remain on every other component and configuration.

Primal and declared kernel support partials are evaluated with interval rounding.
Separate mul/add intervals also enclose FMA contraction. powf gets 10u: CUDA12.9
lists 4 ULP, with room for the table's comparison-to-rounded-result convention:
https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#standard-functions
The final gamma bound covers reordering the bounded scalar derivative paths
into reverse accumulation, including the per-reference atomic sum.
"""
from decimal import Decimal,localcontext
import torch
D=Decimal
U=D(2)**-24
TINY=D(2)**-150


class Interval:
    def __init__(self,c,lo=None,hi=None):
        self.c=D(c);self.lo=self.c if lo is None else D(lo);self.hi=self.c if hi is None else D(hi)
    @staticmethod
    def number(x):return x if isinstance(x,Interval) else Interval(x)
    @staticmethod
    def rounded(c,lo,hi,cost=1):
        error=D(cost)*U*max(abs(lo),abs(hi))/(1-D(cost)*U)+TINY
        return Interval(c,lo-error,hi+error)
    @staticmethod
    def hull(a,b):return Interval(a.c,min(a.lo,b.lo),max(a.hi,b.hi))
    def magnitude(self):return max(abs(self.lo),abs(self.hi))
    def minimum(self):
        assert not self.lo<=0<=self.hi,'interval denominator contains zero'
        return min(abs(self.lo),abs(self.hi))
    def __neg__(a):return Interval(-a.c,-a.hi,-a.lo)
    def __add__(a,b):
        if isinstance(b,Jet):return NotImplemented
        b=Interval.number(b);return Interval.rounded(a.c+b.c,a.lo+b.lo,a.hi+b.hi)
    __radd__=__add__
    def __sub__(a,b):
        if isinstance(b,Jet):return NotImplemented
        return a+-Interval.number(b)
    def __rsub__(a,b):return Interval.number(b)+-a
    def __mul__(a,b):
        if isinstance(b,Jet):return NotImplemented
        b=Interval.number(b);bounds=[x*y for x in (a.lo,a.hi) for y in (b.lo,b.hi)]
        return Interval.rounded(a.c*b.c,min(bounds),max(bounds))
    __rmul__=__mul__
    def __truediv__(a,b):
        if isinstance(b,Jet):return NotImplemented
        b=Interval.number(b);b.minimum();bounds=[x/y for x in (a.lo,a.hi) for y in (b.lo,b.hi)]
        return Interval.rounded(a.c/b.c,min(bounds),max(bounds))
    def __rtruediv__(a,b):return Interval.number(b)/a
    def sqrt(a):
        assert a.lo>0
        return Interval.rounded(a.c.sqrt(),a.lo.sqrt(),a.hi.sqrt())
    def fractional(a,quarter):
        assert a.lo>0
        def power(x):
            fourth=x.sqrt().sqrt();return fourth if quarter==1 else fourth*fourth*fourth
        return Interval.rounded(power(a.c),power(a.lo),power(a.hi),10)
    def power(a,n):
        result=Interval(1)
        for _ in range(n):result=result*a
        return result


class Jet:
    nodes=0
    def __init__(self,v,d=None,positive=None):self.v=Interval.number(v);self.d=d or {};self.p=positive or {}
    @staticmethod
    def number(x):return x if isinstance(x,Jet) else Jet(x)
    @staticmethod
    def leaf(value,key=None):
        Jet.nodes+=1
        return Jet(value,{key:Interval(1)} if key is not None else {},{key:D(1)} if key is not None else {})
    def __neg__(a):return Jet(-a.v,{k:-x for k,x in a.d.items()},a.p.copy())
    def __add__(a,b):
        b=Jet.number(b);Jet.nodes+=1;keys=a.d.keys()|b.d.keys()
        return Jet(a.v+b.v,{k:a.d.get(k,Interval(0))+b.d.get(k,Interval(0)) for k in keys},{k:a.p.get(k,0)+b.p.get(k,0) for k in keys})
    __radd__=__add__
    def __sub__(a,b):return a+-Jet.number(b)
    def __rsub__(a,b):return Jet.number(b)+-a
    def __mul__(a,b):
        b=Jet.number(b);Jet.nodes+=1;keys=a.d.keys()|b.d.keys()
        return Jet(a.v*b.v,{k:a.d.get(k,Interval(0))*b.v+a.v*b.d.get(k,Interval(0)) for k in keys},{k:a.p.get(k,0)*b.v.magnitude()+a.v.magnitude()*b.p.get(k,0) for k in keys})
    __rmul__=__mul__
    def __truediv__(a,b):
        b=Jet.number(b);Jet.nodes+=1;keys=a.d.keys()|b.d.keys();minimum=b.v.minimum()
        direct=-(a.v/(b.v*b.v));quotient=-(a.v/b.v)/b.v;db=Interval.hull(direct,quotient)
        return Jet(a.v/b.v,{k:a.d.get(k,Interval(0))/b.v+db*b.d.get(k,Interval(0)) for k in keys},{k:a.p.get(k,0)/minimum+a.v.magnitude()*b.p.get(k,0)/(minimum*minimum) for k in keys})
    def __rtruediv__(a,b):return Jet.number(b)/a


def support_products(values,ctx,seed,p):
    assert ctx.domain.dim==3 and ctx.properties.kernel.value==42
    assert not ctx.properties.calibrateNormalization and not ctx.query.kinds.count_nonzero() and not ctx.reference.kinds.count_nonzero()
    assert len(seed)==4 and p.viscosityTerm==7
    data=[x.detach().cpu().flatten() for x in values];weights=[x.detach().cpu() for x in seed];nr=len(values[3]);result=[Interval(0) for _ in range(nr)];positive=[D(0)]*nr;edge_counts=[0]*nr;largest=0
    with localcontext() as context:
        context.prec=90
        number=lambda x:D.from_float(float(x))
        scalar=lambda x:Interval(number(values[0].new_tensor(x).cpu()))
        C=scalar(.007);epsilon=scalar(1e-14)
        def field(k,at,active=None):return Jet.leaf(Interval(number(data[k][at])),active)
        def const(k,at):return Interval(number(data[k][at]))
        def dot(a,b):return sum((x*y for x,y in zip(a,b)),Jet(0))
        def kernel(dx,r,H):
            h=H.v;q=r/h
            # The branch must be frozen throughout its rounding interval.
            if q.hi<=D('.5') or q.lo>1:
                Jet.nodes+=16
                return Jet(0),[Jet(0) for _ in range(3)]
            assert q.lo>D('.5') and q.hi<=1,'Adhesion branch interval is ambiguous'
            q2=q*q;b=-4*q2+6*q-2;c=2*q2-3*q+1
            shape=b.fractional(1);power=b.fractional(3)
            first=(6-8*q)/(4*power);second=(16*q2-24*q+11)/(8*power*c)
            W=C*shape/h.power(3)
            # Analytic value reverse and its taped polynomial equivalent.
            analytic=-C*(3*shape+q*first)/h.power(4)
            taped=(-C*3*shape/h.power(4))+(C/h.power(3))*(D('.25')*b.fractional(1)/b)*((-4*q)*(-q/h)+(-4*q)*(-q/h)+6*(-q/h))
            wh=Interval.hull(analytic,taped)
            w=Jet(W,{k:wh*d for k,d in H.d.items()},{k:wh.magnitude()*z for k,z in H.p.items()});Jet.nodes+=4
            g=[];mix=q*second+4*first
            for x in dx:
                direction=x/r;value=direction*(first*(C/h.power(4)))
                warp=direction*((-C/h.power(5))*mix)
                native=(-direction*C*mix)/(h.power(3)*h*h)
                gh=Interval.hull(warp,native)
                g.append(Jet(value,{k:gh*d for k,d in H.d.items()},{k:gh.magnitude()*z for k,z in H.p.items()}));Jet.nodes+=4
            return w,g
        for i in range(len(values[0])):
            start=int(ctx.adjacency.edgeOffsets[i]);count=int(ctx.adjacency.numNeighbors[i])
            for edge in range(start,start+count):
                j=int(ctx.adjacency.paddedJ[edge]);Jet.nodes=64;edge_counts[j]+=1;dx=[]
                for c in range(3):
                    delta=const(0,i*3+c)-const(1,j*3+c)
                    if bool(ctx.domain.periodic[c]):
                        length=const(13,c)-const(12,c);turn=int(((delta.c+length.c/2)/length.c).to_integral_value(rounding='ROUND_FLOOR'))
                        delta=delta-turn*length
                    dx.append(delta)
                r=sum((x*x for x in dx),Interval(0)).sqrt();hi=field(2,i);hj=field(3,j,j)
                def gradient(H):
                    W,g=kernel(dx,r,H);A=field(18,i);B=[field(19,i*3+c) for c in range(3)];GA=[field(20,i*3+c) for c in range(3)];GB=[field(21,i*9+c) for c in range(9)]
                    poly=1+dot(B,dx);Aw=A*W
                    raw=[Aw*B[c]+(A*poly)*g[c]+(poly*W)*GA[c]+Aw*sum((GB[c*3+d]*dx[d] for d in range(3)),Jet(0)) for c in range(3)]
                    return [sum((field(22,i*9+c*3+d)*raw[d] for d in range(3)),Jet(0)) for c in range(3)]
                gi=gradient(hi);gj=gradient(hj);rho=field(6,i);rrho=field(7,j);mass=field(5,j);fallback=mass/rrho;volume=field(17,j)
                vi=[field(8,i*3+c) for c in range(3)];vj=[field(9,j*3+c) for c in range(3)];velocity=[b-a for a,b in zip(vi,vj)];ux=dot([a-b for a,b in zip(vi,vj)],dx)
                Pi=field(28,i);Pj=field(29,j);ci=field(24,i);cj=field(25,j);ai=field(26,i);aj=field(27,j);rhobar=(rho+rrho)*D('.5');hbar=(hi+hj)*D('.5')
                def pi():
                    alpha=(ai+aj)*D('.5');linear=alpha*scalar(p.C_l);quadratic=Jet(scalar(p.C_q)) if p.betaMode==1 else alpha*scalar(p.C_q)
                    if p.betaMode!=1 and p.scaleBeta:quadratic=quadratic*linear
                    value=rrho/rhobar*(linear*((ci+cj)*D('.5'))-quadratic*(ux/(r+epsilon*hbar)))
                    return Jet(0) if p.monaghanSwitch and ux.v.c>0 else value
                pii=pi()*(rhobar/rho);pij=pi()*(rhobar/rrho);pt=Pi/(rho*rho)/field(36,i);ptj=Pj/(rrho*rrho)/field(37,j)
                mu=-ux/(r+epsilon*hi);ap=[];av=[]
                for c in range(3):
                    gm=(gi[c]+gj[c])*D('.5');ap.append(-(pt*gm+ptj*gm)*mass);av.append(-D('.5')*(pii*gm+pij*gm)*volume*mu)
                speed=dot(velocity,gi);heat=-volume*pt*rrho*speed-D('.5')*volume*pii*mu*speed
                loss=Jet(0)
                for c in range(3):
                    bp=Interval(number(weights[0][i,c]))+Interval(number(weights[1][edge,c]));bv=Interval(number(weights[0][i,c]))+Interval(number(weights[2][edge,c]));loss=loss+bp*ap[c]+bv*av[c]
                loss=loss+Interval(number(weights[3][i]))*heat;largest=max(largest,Jet.nodes)
                result[j]=result[j]+loss.d.get(j,Interval(0));positive[j]+=loss.p.get(j,D(0))
        # Each recorded scalar node has at most two products/two additions in
        # reverse. Leaf accumulation and initial cotangent sums are included.
        assert largest<=4096
        # Native records normalization multiplies (8), duplicated Pi means
        # (8), unit coefficient multiplies (4) and active unary nodes.
        # A 64-node margin bounds these beyond this independently grouped DAG.
        operations=4*(largest+64)+max(edge_counts,default=0)+16;gamma=D(operations)*U/(1-D(operations)*U)
        centers=[float(x.c) for x in result];bounds=[float(max(abs(x.lo-x.c),abs(x.hi-x.c))+gamma*z) for x,z in zip(result,positive)]
    return torch.tensor(centers,device=values[0].device,dtype=torch.float64),torch.tensor(bounds,device=values[0].device,dtype=torch.float64),dict(nodes=largest,operations=operations)


def assert_support_products(v,ctx,seed,p,*gradients):
    center,bound,budget=support_products(v,ctx,seed,p)
    for gradient in gradients:
        error=(gradient.double()-center).abs()
        assert bool((error<=bound).all()),dict(error=error.tolist(),bound=bound.tolist(),center=center.tolist(),budget=budget)
    return center,bound,budget
