"""Fixed-CSR neighbor-sum fixtures and an independent positive-Wendland gate."""
from dataclasses import replace
import os,math
import torch
import warpSPHCore as sph
from warpSPH.modules.util.wp_sum import warpSum


def case(dimension=2,rank=0,kernel=None,support=None,crk=True):
    device=os.environ.get('WARPSPH_TEST_DEVICE','cpu');dtype=sph.get_torch_precision()
    def state(points):
        x=torch.tensor(points,device=device,dtype=dtype)[:,:dimension].clone()
        h=torch.linspace(.63,1.1,len(x),device=device,dtype=dtype)
        return sph.ParticleState(x,h,h*.7,torch.arange(len(x),device=device,dtype=torch.int32)%3,h+1)
    q=state([[.1,.17,-.11],[.6,-.2,.15],[-.3,.21,.27]])
    r=state([[-.1,.15,.3],[.45,.13,-.15],[.81,-.1,.07],[-.47,.2,-.24]])
    d=sph.DomainDescription(q.positions.new_full((dimension,),-1),q.positions.new_full((dimension,),1),torch.tensor([True]+[False]*(dimension-1),device=device),dimension)
    q=replace(q,positions=q.positions+q.positions.new_tensor([4.]+[0.]*(dimension-1)))
    p=sph.OperationProperties(kernel=kernel or sph.KernelFunctions.Wendland2,supportMode=support or sph.SupportScheme.KernelMeanSymmetric,operationMode=sph.OperationDirection.TrueAllToToAll)
    g=sph.AdjacencyList(None,torch.arange(4,device=device,dtype=sph.get_torch_index_dtype()).repeat(3),torch.full((3,),4,device=device,dtype=torch.int32),torch.arange(3,device=device,dtype=sph.get_torch_offset_dtype())*4,3,4)
    A=q.supports.new_tensor([1.,-.7,.6]);B=q.positions.cos()*.3
    values=tuple(x.detach().requires_grad_() for x in (q.positions,r.positions,q.supports,r.supports,q.masses,r.masses,q.densities,r.densities,d.min,d.max,A,B,B*.1,A[:,None,None]*torch.eye(dimension,device=device,dtype=dtype)[None]*.2,
        A.new_tensor([.3,.4,.5]),r.supports*.3,torch.arange(4*dimension**rank,device=device,dtype=dtype).reshape(4,*([dimension]*rank)).cos()))
    def states(v):return replace(q,positions=v[0],supports=v[2],masses=v[4],densities=v[6]),replace(r,positions=v[1],supports=v[3],masses=v[5],densities=v[7]),replace(d,min=v[8],max=v[9])
    def run(v,properties=p,adjacency=g,backend='native'):
        qi,rj,domain=states(v);correction=sph.CRKState(v[10],v[11],v[12],v[13]) if crk else None
        prior=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:return warpSum(qi,properties,domain,v[16],queryVolumes=v[14],referenceVolumes=v[15],adjacency=adjacency,referenceParticles=rj,crkState=correction)
        finally:
            if prior is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=prior
    return q,r,d,p,g,values,states,run


def oracle(v,d,p,g,qkind,rkind,crk=True):
    dx=v[0][:,None]-v[1][None];L=v[9]-v[8]
    dx=torch.where(d.periodic,(dx+L/2).remainder(L)-L/2,dx);r=dx.norm(dim=-1)
    hi,hj=v[2][:,None],v[3][None];mode=p.supportMode.value
    active=(r<hi)|(r<hj) if mode in (14,15) else r<(hi if mode==11 else hj if mode==12 else (hi+hj)/2 if mode==13 else torch.maximum(hi,hj))
    if crk:active&=(v[10][:,None]*(1+(v[11][:,None]*dx).sum(-1)))>0
    def query(kind,mode):return mode in (0,9) or kind==(0 if mode in (1,3,6,11) else 1 if mode in (2,4,8,12) else 2) if mode<13 else kind!=2
    def reference(kind,mode):return True if mode==0 else kind!=2 if mode in (9,10,11,12) else kind==(0 if mode in (1,2,5,13) else 1 if mode in (3,4,7,14) else 2)
    rows=[]
    for i in range(len(v[0])):
        ids=g.paddedJ[int(g.edgeOffsets[i]):int(g.edgeOffsets[i])+int(g.numNeighbors[i])].long()
        keep=active[i,ids]&query(qkind[i],p.operationMode.value)
        keep&=torch.tensor([bool(reference(rkind[j],p.operationMode.value)) for j in ids],device=ids.device)
        # A typed serial fold matches the declared field dtype, including integer
        # wrap, boolean addition and per-add half rounding in native extensions.
        result=torch.zeros_like(v[16][0])
        for j in ids[keep]:result=(result+v[16][j]).to(v[16].dtype)
        rows.append(result)
    return torch.stack(rows)
