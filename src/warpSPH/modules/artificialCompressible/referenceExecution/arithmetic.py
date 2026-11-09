"""Precision-typed pure Warp source BDF and fused RK arithmetic for private qualification."""
import torch,warp as wp
from warpSPHCore.type_config import scalar_t

@wp.kernel
def _rk(a:wp.array(dtype=scalar_t),b:wp.array(dtype=scalar_t),factor:scalar_t,out:wp.array(dtype=scalar_t)):
    i=wp.tid();out[i]=a[i]+factor*b[i]

@wp.kernel
def _bdf(a:wp.array(dtype=scalar_t),b:wp.array(dtype=scalar_t),c:wp.array(dtype=scalar_t),
         u:scalar_t,v:scalar_t,w:scalar_t,out:wp.array(dtype=scalar_t)):
    i=wp.tid();out[i]=a[i]*u+b[i]*v+c[i]*w


@wp.kernel
def _bdf_differences(x:wp.array(dtype=scalar_t),xp:wp.array(dtype=scalar_t),xpp:wp.array(dtype=scalar_t),alpha:scalar_t,gamma:scalar_t,out:wp.array(dtype=scalar_t)):
    i=wp.tid();out[i]=alpha*(x[i]-xp[i])-gamma*(xp[i]-xpp[i])

@wp.kernel
def _bdf_increment(step:wp.array(dtype=scalar_t),previous:wp.array(dtype=scalar_t),alpha:scalar_t,gamma:scalar_t,out:wp.array(dtype=scalar_t)):
    i=wp.tid();out[i]=alpha*step[i]-gamma*previous[i]

@wp.kernel
def _rk_three(base:wp.array(dtype=scalar_t),a:wp.array(dtype=scalar_t),b:wp.array(dtype=scalar_t),c:wp.array(dtype=scalar_t),wa:scalar_t,wb:scalar_t,wc:scalar_t,out:wp.array(dtype=scalar_t)):
    i=wp.tid();increment=wa*a[i]+wb*b[i]+wc*c[i];out[i]=base[i]+increment


def launch(kernel,inputs,out):
    from ....native import backend
    if backend()=='native':
        from ..native.nt_runtime import arithmetic
        modes={_rk:0,_bdf:1,_bdf_differences:2,_bdf_increment:3,_rk_three:4}
        tensors=[a for a in inputs if isinstance(a,torch.Tensor)]
        coefficients=[float(a) for a in inputs if not isinstance(a,torch.Tensor)]
        return arithmetic(tensors,coefficients,modes[kernel],out)
    flat=[wp.from_torch(a.reshape(-1),dtype=scalar_t) if isinstance(a,torch.Tensor) else scalar_t(a) for a in inputs]
    if not out.is_cuda:
        wp.launch(kernel,dim=out.numel(),inputs=[*flat,wp.from_torch(out.reshape(-1),dtype=scalar_t)],device=str(out.device))
        return out
    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
        wp.launch(kernel,dim=out.numel(),inputs=[*flat,wp.from_torch(out.reshape(-1),dtype=scalar_t)],device=str(out.device))
    return out

def rk(a,b,factor):return launch(_rk,[a,b,factor],torch.empty_like(a))
def bdf(a,b,c,dt,previous):
    u=(2*dt+previous)/((dt+previous)*dt)
    v=-(dt+previous)/(dt*previous)
    w=dt/((dt+previous)*previous)
    return launch(_bdf,[a,b,c,u,v,w],torch.empty_like(a))

def rk_three(base,slopes,weights):
    return launch(_rk_three,[base,*slopes,*weights],torch.empty_like(base))
