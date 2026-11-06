"""First-order native AD for adaptive support on fixed supplied/search topology.

The Warp reference has first-order reverse paths, no registered support JVP,
and no higher-order graph. Native adds a matching VJP and an explicit JVP.
Shared gradient accumulation uses atomics normally and ordered serial traversal
when Torch deterministic algorithms are requested. Row-chunk AD retains the
shared dispatcher's inherited unsupported contract.
"""
from dataclasses import dataclass
import torch
from ....native._build import build


@dataclass(frozen=True)
class Options:
    weighted: bool
    tabulated: bool
    step: float
    normalization: float
    kernel: int
    support: int
    direction: int
    width: float
    radius: int
    grids: int
    mode: int = 1

    @property
    def slots(self):
        if self.mode==0:return (0,1,2,3,4,7,8,18)
        return (0, 1, 2, 3, 7, 8) + ((4, 17, 18, 19) if self.weighted else ()) + ((22,) if self.tabulated else ())


def _contiguous(flat):
    return [t.contiguous() if t is not None else None for t in flat]


def _with_topology(options, flat):
    if options.grids or flat[10] is not None:
        return flat
    # Resolve discrete search inside Function.forward, where transform wrappers
    # have been removed. The returned CSR is saved with this linearization.
    from types import SimpleNamespace
    from warpSPHCore import SupportScheme
    from warpSPHCore.radiusSearch.native.wrapper import radiusSearch
    with torch.no_grad():
        query=SimpleNamespace(positions=flat[0].detach(),supports=flat[2].detach())
        reference=SimpleNamespace(positions=flat[1].detach(),supports=flat[3].detach())
        domain=SimpleNamespace(min=flat[7].detach(),max=flat[8].detach(),periodic=flat[9],dim=flat[0].shape[1])
        adjacency=radiusSearch(query,domain,reference,SupportScheme(options.support))
    result=list(flat)
    result[10:13]=(adjacency.edgeOffsets,adjacency.numNeighbors,adjacency.paddedJ)
    return tuple(result)


def _primal(options, flat, cache):
    f = _contiguous(_with_topology(options, flat))
    return tuple(build().support_moments(f[:17], f[17:23], options.mode, options.weighted,
        options.tabulated, options.step, options.normalization, options.kernel,
        options.support, options.direction, f[23:], options.width, options.radius, cache))


def _product(options, flat, sums, bars, directions, mask, jvp):
    f = _contiguous(flat)
    return tuple(build().support_moment_product(f[:17], f[17:23], list(sums),
        _contiguous(bars), _contiguous(directions[:23]), mask, jvp,
        torch.are_deterministic_algorithms_enabled(), options.weighted,
        options.tabulated, options.step, options.normalization, options.kernel,
        options.support, options.direction, f[23:], options.width, options.radius, options.mode))


class _Batchable(torch.autograd.Function):
    @classmethod
    def vmap(cls, info, in_dims, *args):
        # Reference torch.func transforms are unsupported; native supports
        # modern batches by slicing before entering the opaque kernel.
        if info.batch_size == 0:
            def shape(index):
                a, d = args[index], in_dims[index]
                return a.shape if d is None else a.shape[:d]+a.shape[d+1:]
            if cls is _Vjp:
                mask = args[1]
                values = tuple(args[i+2].new_empty((0,)+shape(i+2)) if mask & (1 << i) else None
                               for i in range(23))
            else:
                values = tuple(args[1].new_empty((0, shape(1)[0])) for _ in range(4 if cls is _Moments else 1 if cls is _Omega else 2))
                if cls in (_Moments,_Omega) and not args[0].grids and args[11] is None:
                    values += (torch.empty((0,shape(1)[0]),device=args[1].device,dtype=torch.int64),
                               torch.empty((0,shape(1)[0]),device=args[1].device,dtype=torch.int32),
                               torch.empty((0,0),device=args[1].device,dtype=torch.int64))
            return values, tuple(None if a is None else 0 for a in values)
        result = [cls.apply(*(a if d is None else a.select(d, i) for a, d in zip(args, in_dims)))
                  for i in range(info.batch_size)]
        columns=list(zip(*result))
        if (cls is _Moments and len(columns)==7) or (cls is _Omega and len(columns)==4):
            # Auto-search CSR edge lengths can differ across batch slices.
            # Only these nondifferentiable, caller-hidden outputs need padding;
            # each slice's backward retains its original unpadded CSR.
            index=6 if cls is _Moments else 3
            width=max(t.numel() for t in columns[index])
            columns[index]=tuple(torch.nn.functional.pad(t,(0,width-t.numel()),value=-1) for t in columns[index])
        return tuple(None if values[0] is None else torch.stack(values) for values in columns), tuple(
            None if a is None else 0 for a in result[0])


class _Vjp(_Batchable):
    @staticmethod
    def forward(options, mask, *args):
        n = 23+options.grids
        if any(t is not None and torch._C._functorch.is_legacy_batchedtensor(t) for t in args):
            raise NotImplementedError('Legacy batched support AD is unsupported by the reference and native operator')
        return _product(options, args[:n], args[n:n+2], args[n+2:], (None,)*n, mask, False)

    @staticmethod
    def setup_context(ctx, inputs, output):
        pass

    @staticmethod
    def backward(ctx, *bars):
        raise NotImplementedError('Support products are first-order, matching the Warp reverse contract')

    @staticmethod
    def jvp(ctx, *directions):
        raise NotImplementedError('Higher-order support products are unsupported by the reference and native operator')


class _Jvp(_Batchable):
    @staticmethod
    def forward(options, *args):
        n = 23+options.grids
        return _product(options, args[:n], args[n:n+2], (None, None), args[n+2:], 0, True)

    @staticmethod
    def setup_context(ctx, inputs, output):
        pass

    @staticmethod
    def backward(ctx, *bars):
        raise NotImplementedError('Support products are first-order, matching the Warp reverse contract')

    @staticmethod
    def jvp(ctx, *directions):
        raise NotImplementedError('Higher-order support products are unsupported by the reference and native operator')


class _Moments(_Batchable):
    @staticmethod
    def forward(options, *flat):
        automatic=not options.grids and flat[10] is None
        fixed=_with_topology(options,flat)
        values=_primal(options,fixed,True)
        return (*values,*fixed[10:13]) if automatic else values

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.options = inputs[0]
        ctx.mask = sum(1 << i for i in ctx.options.slots if ctx.needs_input_grad[i+1])
        ctx.automatic=len(output)==7
        flat=list(inputs[1:])
        if ctx.automatic:flat[10:13]=output[4:]
        ctx.save_for_backward(*flat, *output[2:4])
        ctx.save_for_forward(*flat, *output[2:4])
        ctx.mark_non_differentiable(*output[2:])
        ctx.set_materialize_grads(False)

    @staticmethod
    def backward(ctx, bar0, bar1, *_):
        saved = ctx.saved_tensors
        if any(t is not None and torch.autograd.forward_ad.unpack_dual(t).tangent is not None
               for t in (*saved, bar0, bar1)):
            raise NotImplementedError('Higher-order support products are unsupported by the reference and native operator')
        gradients = _Vjp.apply(ctx.options, ctx.mask, *saved, bar0, bar1)
        return (None, *gradients, *((None,)*ctx.options.grids))

    @staticmethod
    def jvp(ctx, _options, *directions):
        directions = tuple(d if i in ctx.options.slots else None for i, d in enumerate(directions))
        result = _Jvp.apply(ctx.options, *ctx.saved_tensors, *directions)
        return (*result, *((None,)*(5 if ctx.automatic else 2)))


class _Omega(_Batchable):
    @staticmethod
    def forward(options,*flat):
        automatic=not options.grids and flat[10] is None
        fixed=_with_topology(options,flat)
        values=_primal(options,fixed,False)
        return (*values,*fixed[10:13]) if automatic else values

    @staticmethod
    def setup_context(ctx,inputs,output):
        ctx.options=inputs[0]
        ctx.mask=sum(1 << i for i in ctx.options.slots if ctx.needs_input_grad[i+1])
        ctx.automatic=len(output)==4
        flat=list(inputs[1:])
        if ctx.automatic:flat[10:13]=output[1:]
        # Product ABI shares the two-cache layout with Owen; omega's linear
        # finalization does not read either cache value or allocate extra sums.
        ctx.save_for_backward(*flat,output[0],output[0])
        ctx.save_for_forward(*flat,output[0],output[0])
        if ctx.automatic:ctx.mark_non_differentiable(*output[1:])
        ctx.set_materialize_grads(False)

    @staticmethod
    def backward(ctx,bar,*_):
        saved=ctx.saved_tensors
        if any(t is not None and torch.autograd.forward_ad.unpack_dual(t).tangent is not None for t in (*saved,bar)):
            raise NotImplementedError('Higher-order support products are unsupported by the reference and native operator')
        gradients=_Vjp.apply(ctx.options,ctx.mask,*saved,bar,None)
        return (None,*gradients,*((None,)*ctx.options.grids))

    @staticmethod
    def jvp(ctx,_options,*directions):
        directions=tuple(d if i in ctx.options.slots else None for i,d in enumerate(directions))
        result=_Jvp.apply(ctx.options,*ctx.saved_tensors,*directions)
        return (result[0],*((None,)*(3 if ctx.automatic else 0)))


def _apply(options,geometry,fields,grid,entry):
    flat=(*geometry,*fields,*grid)
    active=torch._C._are_functorch_transforms_active() or any(
        flat[i] is not None and ((torch.is_grad_enabled() and flat[i].requires_grad) or
            torch.autograd.forward_ad.unpack_dual(flat[i]).tangent is not None)
        for i in options.slots)
    return entry.apply(options,*flat) if active else _primal(options,flat,False)


def moments(options,geometry,fields,grid):
    return _apply(options,geometry,fields,grid,_Moments)[:2]


def omega(options,geometry,fields,grid):
    return _apply(options,geometry,fields,grid,_Omega)[0]
