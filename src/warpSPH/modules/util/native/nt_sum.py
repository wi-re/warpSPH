"""Unweighted neighbor sums with frozen admission and owned field products."""
from dataclasses import dataclass,fields,is_dataclass
import math
import torch
from torch.autograd import forward_ad
from torch.autograd.function import once_differentiable
from warpSPHCore.native._inputs import prepare_geometry,prepare_adjacency,materialize_cotangent
from warpSPHCore.native._topology import CSRTopology
from ....native._build import build


def trailing(value):
    return (math.prod(value.shape[1:]),) if value.ndim==4 else tuple(value.shape[1:])


def _tensors(value):
    if isinstance(value,torch.Tensor):yield value
    elif is_dataclass(value):
        for field in fields(value):yield from _tensors(getattr(value,field.name))
    elif isinstance(value,(tuple,list)):
        for item in value:yield from _tensors(item)


@dataclass
class _Spec:
    inputs:list
    correction:list
    topology:CSRTopology
    options:tuple
    rows:int
    reference_density:object
    use_volume:bool

    def metadata(self):
        return tuple(x for x in (*self.inputs,*self.correction,self.reference_density) if isinstance(x,torch.Tensor))

    def zero_bars(self,volume=False):
        csc=self.topology.transpose()
        bars=build().neighbor_sum_zero_vjp(self.inputs,self.correction,[csc.edgeOffsets,csc.numNeighbors,csc.paddedJ],*self.options)
        length=bars[4].sum(0)
        extra=[None,None]
        if volume:
            extra=([torch.zeros_like(self.inputs[4]),torch.zeros_like(self.reference_density) if self.reference_density is not None else torch.zeros_like(self.inputs[4])]
                if self.use_volume else build().neighbor_unused_volume_zero_vjp(self.inputs,self.reference_density,[csc.edgeOffsets,csc.numNeighbors,csc.paddedJ],*self.options[2:]))
        return [*bars[:4],-length,length,*bars[5:],*extra]

    def run(self,values,reverse=False):
        csc=self.topology.transpose() if reverse else None
        return build().neighbor_sum(self.inputs,self.correction,materialize_cotangent(values),
            [] if csc is None else [csc.edgeOffsets,csc.numNeighbors,csc.paddedJ],*self.options,reverse)


class _Sum(torch.autograd.Function):
    @staticmethod
    def forward(ctx,spec,*values):
        ctx.spec,ctx.token,ctx.size=spec,spec.topology.token(),len(values)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(*values,*spec.metadata());ctx.save_for_forward(*values,*spec.metadata())
        output=spec.run(values[0])
        return output.reshape(spec.rows,*trailing(values[0]))

    @staticmethod
    @once_differentiable
    def backward(ctx,cotangent):
        values=ctx.saved_tensors[:ctx.size]
        if cotangent is None:return (None,)*(ctx.size+1)
        if ctx.spec.topology.token()!=ctx.token:raise RuntimeError('CSR topology changed before native neighbor-sum reverse')
        if forward_ad.unpack_dual(cotangent).tangent is not None:
            raise NotImplementedError('Neighbor-sum reverse is first-order, matching the Warp bridge')
        field_bar=ctx.spec.run(cotangent.reshape(ctx.spec.rows,*values[0].shape[1:]),True) if ctx.needs_input_grad[1] else None
        zero=ctx.spec.zero_bars(volume=any(ctx.needs_input_grad[10:12])) if any(ctx.needs_input_grad[2:12]) else None
        return None,field_bar,*(None if v is None or not ctx.needs_input_grad[k+2] else zero[k] if k<10 else torch.zeros_like(v) for k,v in enumerate(values[1:]))

    @staticmethod
    def jvp(ctx,_spec,*directions):
        values=ctx.saved_tensors[:ctx.size]
        if not values[0].is_floating_point():return None
        direction=torch.zeros_like(values[0]) if directions[0] is None else directions[0]
        # Gate derivatives are zero. Retain explicit zero dependencies on both
        # physical metadata and its supplied directions in the native extension.
        return _Sum.apply(ctx.spec,direction,*values[1:],values[0],*directions[1:])


def launch(ctx,extras):
    q=ctx.query;r=q if ctx.reference is None else ctx.reference;c=ctx.corrections
    geometry=prepare_geometry(q,r,ctx.domain,allow_reverse=True,allow_forward=True)
    adjacency=ctx.adjacency
    if type(adjacency).__name__ in ('CompactHashMap','SearchIndex'):adjacency=None
    topology=adjacency if isinstance(adjacency,CSRTopology) else None
    adjacency=prepare_adjacency(q,r,ctx.domain,ctx.properties,adjacency);topology=topology or CSRTopology(adjacency)
    mass=r.masses if r.masses is not None else r.positions.new_ones(len(r.positions))
    inputs=[*geometry[:4],mass,q.kinds,r.kinds,*geometry[4:],adjacency.edgeOffsets,adjacency.numNeighbors,adjacency.paddedJ,None,None,None,None]
    primal=lambda v:forward_ad.unpack_dual(v).primal.contiguous() if isinstance(v,torch.Tensor) else v
    inputs=[primal(v) for v in inputs]
    crk=c.crk[0] if isinstance(c.crk,tuple) else c.crk
    correction=[primal(getattr(crk,name,None)) for name in ('A','B')]
    state=[]
    for particle in (q,r):
        state.extend(getattr(particle,name,None) for name in ('positions','supports','masses','densities','kinds'))
    state.extend(_tensors((ctx.domain,c)))
    state=tuple(x for x in state if isinstance(x,torch.Tensor))
    scale=1.
    if ctx.properties.calibrateNormalization:
        from warpSPHCore.util.latticeDensity import latticeDensityFactor
        scale=latticeDensityFactor(ctx.properties.kernel,float(ctx.properties.n_h),ctx.domain.dim)
    options=(float(scale),ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value)
    spec=_Spec(inputs,correction,topology,options,len(q.positions),primal(r.densities),any(v is not None for v in c.volumes))
    active=(q.positions,r.positions,q.supports,r.supports,ctx.domain.min,ctx.domain.max,getattr(crk,'A',None),getattr(crk,'B',None),r.masses,r.densities)
    values=(extras['queryValues'],*active,*state)
    tracked=values[0].is_floating_point() and any(isinstance(v,torch.Tensor) and
        (forward_ad.unpack_dual(v).tangent is not None or (torch.is_grad_enabled() and v.requires_grad)) for v in values)
    if not tracked:return spec.run(primal(values[0])).reshape(spec.rows,*trailing(values[0]))
    return _Sum.apply(spec,*values)
