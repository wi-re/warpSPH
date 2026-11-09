"""Independent one-dimensional acoustic force/work differential equations."""
from dataclasses import replace
import math
import pytest
import torch
import warpSPHCore as sph
from test_nativeGodunovAD import case, gradients, close


def equation(v, ctx, params, kernel, limiter):
    x,h,m,rho,vel,P,J,G,A,lo,hi=v
    # Scalar parameters are rounded exactly as the public configured ABI.
    rounded=lambda z:float(torch.tensor(z,dtype=sph.get_torch_precision()))
    gamma,dt,crit,fold=map(rounded,(1.4,.01,float(params.reconstructionEtaCrit),float(params.reconstructionEtaFold)))
    def taper(dx,i,j):
        eta=torch.minimum((dx/h[i]).abs(),(dx/h[j]).abs())
        return torch.exp(-((eta-crit)/fold)**2) if bool((eta<crit).detach()) else eta*0+1
    def phi(a,b,t):
        ri=a/b if bool((b.abs()>1e-30).detach()) else a*0+1
        rj=b/a if bool((a.abs()>1e-30).detach()) else b*0+1
        r=torch.minimum(ri,rj)
        return (torch.where(r>0,4*r/(1+r)**2,r*0)*t).clamp(0,1)
    def states(qi,qj,di,dj):
        def limited(d):
            if not bool(((qi-qj)*d>0).detach()):return d*0
            mag=torch.minimum(torch.minimum(2*(qi-qj).abs(),.5*(qi-qj+d).abs()),2*d.abs())
            return mag if bool((d>0).detach()) else -mag
        return qi-.5*limited(di),qj+.5*limited(dj)
    acc=[];work=[]
    for i in range(len(x)):
        force=x[i,0]*0;energy=force
        start=int(ctx.adjacency.edgeOffsets[i]);count=int(ctx.adjacency.numNeighbors[i])
        for jtensor in ctx.adjacency.paddedJ[start:start+count]:
            j=int(jtensor)
            if i==j:continue
            dx=x[i,0]-x[j,0];length=hi[0]-lo[0]
            if bool(ctx.domain.periodic[0]):dx=dx-torch.floor((dx/length).detach()+.5)*length
            r=dx.abs();n=dx/(r+1e-14*h[i]);uj=(vel[j,0]-vel[i,0])*n
            ur=uj*0;ul=uj;rr,rl,pr,pl=rho[i],rho[j],P[i],P[j]
            if limiter==0:
                t=taper(dx,i,j);f=phi(J[i,0,0]*.25*dx**2,J[j,0,0]*.25*dx**2,t)
                ur=-.5*f*J[i,0,0]*dx*n;ul=(vel[j,0]-vel[i,0]+.5*f*J[j,0,0]*dx)*n
                def scalar(q,gradient):
                    a,b=gradient[i]*dx,gradient[j]*dx;f=phi(a,b,t)
                    low=torch.where(q[i]<q[j],q[i],q[j]);high=torch.where(q[i]>q[j],q[i],q[j])
                    def clamp(v):
                        v=torch.where(v>low,v,low)
                        return torch.where(v<high,v,high)
                    return clamp(q[i]-.5*f*a),clamp(q[j]+.5*f*b)
                rr,rl=scalar(rho,G[:,0,0]);pr,pl=scalar(P,G[:,1,0])
            else:
                ur,ul=states(uj*0,uj,n*J[i,0,0]*dx,n*J[j,0,0]*dx)
                rr,rl=states(rho[i],rho[j],G[i,0,0]*dx,G[j,0,0]*dx)
                pr,pl=states(P[i],P[j],G[i,1,0]*dx,G[j,1,0]*dx)
                if bool((float(params.shockSwitchC)*uj>torch.minimum((gamma*P[i]/rho[i]).sqrt(),(gamma*P[j]/rho[j]).sqrt())).detach()):
                    ur,ul,rr,rl,pr,pl=uj*0,uj,rho[i],rho[j],P[i],P[j]
            zr,zl=(gamma*pr*rr).sqrt(),(gamma*pl*rl).sqrt()
            pressure=((zr*pl+zl*pr+zl*zr*(ul-ur))/(zr+zl)).clamp_min(0)
            speed=(zl*ul+zr*ur+pl-pr)/(zr+zl)
            def gradient(H):
                q=r/H
                if bool((q>1).detach()):return q*0
                if kernel==sph.KernelFunctions.HOCT4:
                    d1=q*0-2.154228492776 if bool((q<=.214108111463).detach()) else -4*(1-q)**3-12.8*(.75-q).clamp_min(0)**3+75.2*(.5-q).clamp_min(0)**3
                    C=2.0684349363
                else:
                    d1=-1.5*q**2-.5/q**2+2*q;C=15/(2*math.pi)
                return dx/r*C*d1/H**2
            F=gradient(h[i])/rho[i]**2+gradient(h[j])/rho[j]**2
            force=force-m[j]*pressure*F
            energy=energy-m[j]*pressure*(speed-dt*A[i,0]*n)*n*F
        acc.append(force);work.append(energy)
    return torch.stack(acc)[:,None],torch.stack(work)


@pytest.mark.parametrize('kernel',[sph.KernelFunctions.HOCT4,sph.KernelFunctions.ViscosityKernel])
@pytest.mark.parametrize('backend',['native','warp'])
def test_conditioned_kernel_force_work_independent_products(kernel,backend):
    k=list(sph.KernelFunctions).index(kernel)
    ctx,p,v,run=case(1,k%6,k%4,kernel=kernel)
    props=replace(ctx.properties,calibrateNormalization=False,n_h=1.6,supportMode=list(sph.SupportScheme)[k%len(sph.SupportScheme)])
    exact=tuple(x.detach().double().requires_grad_() for x in v)
    for weighted in (False,True):
        ref=equation(exact,ctx,p,kernel,k%4)
        out=run(v,backend=backend,properties=props)
        seed=tuple(x.detach().sin()*.1+.2 if weighted else torch.ones_like(x) for x in out)
        actual=gradients(out,v,seed)
        expected=gradients(ref,exact,tuple(s.double() for s in seed))
        for a,b in zip(actual,expected):close(a,b.to(a))
        if backend=='native':
            directions=tuple(x.detach().cos()*.007 for x in v)
            with torch.autograd.forward_ad.dual_level():
                tangents=tuple(torch.autograd.forward_ad.unpack_dual(x).tangent for x in run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,directions)),properties=props))
            close(sum((t.double()*s).sum() for t,s in zip(tangents,seed)).to(v[0]),sum((g*t).sum() for g,t in zip(expected,directions)).to(v[0]))


@pytest.mark.parametrize('backend',['native','warp'])
@pytest.mark.parametrize('exact_contact',[False,True])
def test_rounded_density_clamp_contacts_and_exact_tie_convention(backend,exact_contact):
    ctx,p,v,run=case(1,0,0,kernel=sph.KernelFunctions.ViscosityKernel)
    # Exact FP32 inputs of the inherited CUDA pairs 1<->3. No RNG/device math
    # is involved in constructing this regression.
    samples=[[[.963020920753479],[.008725871331989765]],
        [1.1176707744598389,1.0391978025436401],[1.2476052045822144,.41173413395881653],
        [1.172980785369873,1.2876813411712646],[[-.3625938892364502],[.2778280973434448]],
        [.4771531820297241,1.027821660041809],[[[.004069781396538019]],[[.022367149591445923]]],
        [[[.06741146743297577],[.12519271671772003]],[[.00061081099556759],[.0011343632359057665]]],
        [[-.07251878082752228],[.055565621703863144]]]
    with torch.no_grad():
        for x,data in zip(v,samples):x[[1,3]]=x.new_tensor(data)
        if exact_contact:v[7][:,0].zero_()
    adjacency=replace(ctx.adjacency,numNeighbors=torch.zeros_like(ctx.adjacency.numNeighbors),edgeOffsets=torch.zeros_like(ctx.adjacency.edgeOffsets),paddedJ=ctx.adjacency.paddedJ.new_tensor([3,1]),numEdges=2)
    adjacency.numNeighbors[[1,3]]=1;adjacency.edgeOffsets[3]=1
    props=replace(ctx.properties,calibrateNormalization=False)
    output=run(v,backend=backend,adjacency=adjacency,properties=props)
    seed=tuple(torch.ones_like(x) for x in output)
    actual=gradients(output,v,seed)[7][:,0]
    exact=tuple(x.detach().double().requires_grad_() for x in v)
    reference=equation(exact,replace(ctx,adjacency=adjacency),p,sph.KernelFunctions.ViscosityKernel,0)
    expected=gradients(reference,exact,tuple(s.double() for s in seed))[7][:,0]
    close(actual,expected.to(actual))
    if exact_contact:assert torch.count_nonzero(actual)==0
    if backend=='native':
        directions=tuple(torch.zeros_like(x) for x in v);directions[7][3,0,0]=1
        with torch.autograd.forward_ad.dual_level():
            tangents=tuple(torch.autograd.forward_ad.unpack_dual(x).tangent for x in run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,directions)),adjacency=adjacency,properties=props))
        close(sum(x.sum() for x in tangents),actual[3,0])
