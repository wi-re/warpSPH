"""Copy a fixed dual-time solve for diagnostics; never rebuild its topology.

Construction-only region/body objects contain initializer closures. Exclude
those metadata lists from the diagnostic configuration; the solve uses the
already materialized wall/ghost state, forces and contact/bounce topology.
The immediate reloaded-input control must reproduce the original solve.
"""
import copy
from dataclasses import MISSING, fields, is_dataclass, replace
from types import SimpleNamespace


def load_checkpoint(path, *, map_location='cpu'):
    """Read a complete checkpoint, including a losslessly archived ``.pt.zst``.

    A logical .pt path also finds its .pt.zst archive when the raw file has
    been removed after verification. Ordinary raw checkpoints need only Torch;
    compressed checkpoints additionally require the optional zstd command.
    """
    from pathlib import Path
    import io
    import shutil
    import subprocess
    import torch
    path=Path(path)
    if not path.exists() and Path(str(path)+'.zst').exists():
        path=Path(str(path)+'.zst')
    if path.suffix!='.zst':
        try:
            return torch.load(path,map_location=map_location,weights_only=False)
        except FileNotFoundError:
            # An archiver may finish between the existence check and open.
            archive=Path(str(path)+'.zst')
            if not archive.exists():
                raise
            path=archive
    executable=shutil.which('zstd')
    if executable is None:
        raise RuntimeError('Reading this archived checkpoint requires the optional zstd command')
    try:
        raw=subprocess.run([executable,'--decompress','--stdout','--quiet',str(path)],
            check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE).stdout
    except subprocess.CalledProcessError as error:
        raise ValueError('Cannot decode archived checkpoint '+str(path)) from error
    return torch.load(io.BytesIO(raw),map_location=map_location,weights_only=False)


def _saved_attributes(value):
    """Read additive dataclass defaults from checkpoints predating new slots.

    Required fields have no fallback: missing physical state must still fail.
    Existing stored values always win, including explicit None and signed zero.
    """
    defaults = {f.name: f for f in fields(value)} if is_dataclass(value) else {}
    names = defaults.keys() | getattr(value, '__dict__', {}).keys()
    for name in sorted(names):
        if hasattr(value, name):
            yield name, getattr(value, name)
        else:
            field = defaults[name]
            if field.default is not MISSING:
                yield name, field.default
            elif field.default_factory is not MISSING:
                yield name, field.default_factory()
            else:
                raise ValueError(f'Checkpoint lacks required field {type(value).__name__}.{name}')


def map_tensors(value, *, device, dtype=None, memo=None):
    import torch
    if memo is None:
        memo = {}
    if id(value) in memo:
        return memo[id(value)]
    if isinstance(value, torch.Tensor):
        result = value.detach().to(device=device, dtype=dtype if dtype is not None and value.is_floating_point() else value.dtype).clone()
        memo[id(value)] = result
        return result
    if dtype is not None and isinstance(value, torch.dtype) and value.is_floating_point:
        return dtype
    if isinstance(value, dict):
        result = {}; memo[id(value)] = result
        result.update({k: map_tensors(v, device=device, dtype=dtype, memo=memo) for k,v in value.items()})
        return result
    if isinstance(value, (list, tuple)):
        values = [map_tensors(v, device=device, dtype=dtype, memo=memo) for v in value]
        result = values if isinstance(value,list) else type(value)(*values) if hasattr(value,'_fields') else tuple(values)
        memo[id(value)] = result
        return result
    if is_dataclass(value) and not isinstance(value,type) or isinstance(value,SimpleNamespace):
        result=copy.copy(value);memo[id(value)]=result
        for name, child in _saved_attributes(value):
            object.__setattr__(result,name,map_tensors(child,device=device,dtype=dtype,memo=memo))
        return result
    return value


def solve_payload(problem, x0, v0, p0):
    config=copy.copy(problem.config)
    scheme=copy.copy(problem.schemeConfig)
    for owner in (config,scheme):
        for name in ('regions','rigidBodies'):
            if hasattr(owner,name):setattr(owner,name,[])
    return dict(problem=replace(problem,config=config,schemeConfig=scheme),
                x0=x0,v0=v0,p0=p0,
                excludedConstructionMetadata=['config/scheme regions and rigidBodies lists'])


def equation_residuals(problem, x0, result):
    """Dimensionful final equation residuals, distinct from the stopping norm."""
    import torch
    from warpSPH.modules.artificialCompressible import dualTime
    from warpSPH.modules.artificialCompressible.workingState import workingState
    from warpSPH.modules.artificialCompressible.pressureSmoothing import computePressureSmoothing
    if problem.schemeConfig.acParams.incrementalPositions:
        previous=problem.previousPositionStep
        if previous is None:previous=problem.history[0]-problem.history[1]
        problem=replace(problem,positionOrigin=x0,
            positionLow=problem.positionLow if problem.positionLow is not None else torch.zeros_like(x0),
            previousPositionStep=previous)
        q=result.positionStep
    else:q=result.positions
    x=dualTime.positionCoordinates(problem,q)
    v,p=result.velocities,result.pressures
    view=workingState(problem.state,x,v,p)
    flags=dualTime.surfaceAt(problem,view)
    view.pressures=dualTime.closedWallPressure(problem,view,flags)
    diffusion=computePressureSmoothing(view,problem.config,problem.schemeConfig,problem.adjacency,
        flags.renormalization,pressures=view.pressures)
    view.velocities=dualTime.computeBoundaryVelocities(view,problem.config,problem.schemeConfig,problem.adjacency)
    rP,rV=dualTime.spatialResidual(view,problem.config,problem.schemeConfig,problem.adjacency,
        problem.k1,problem.k2,diffusion,problem.bodyForce,problem.nu,
        unilateralWall=problem.schemeConfig.acParams.cavitationProjection=='wall',
        taper=flags.taper,preparedViscosity=problem.preparedViscosity)
    bx,bv=dualTime.bdfSource(problem,q,v)
    position=dualTime.bounceVelocities(problem.bounce,x,v)-bx
    residuals={'position_m_per_s':position,'momentum_m_per_s2':rV-bv,'pressure_Pa_per_s':rP}
    report={}
    for name,values in residuals.items():
        fluid=values.index_select(0,problem.fluidIndex)
        squared=fluid.square().sum(-1) if fluid.ndim==2 else fluid.square()
        top_values,order=squared.topk(10);top=problem.fluidIndex[order]
        report[name]=dict(rms=float(squared.mean().sqrt()),maximum=float(squared.max().sqrt()),
            top1SquaredFraction=float(top_values[0]/squared.sum().clamp_min(1e-300)),
            topUIDs=problem.state.UIDs[top].cpu().tolist(),topValues=values[top].cpu().tolist())
    report['metricWithoutBounce']=float(dualTime.convergenceMetricDevice(v-bx,v,problem.fluidIndex,problem.nFluid,problem.schemeConfig))
    report['metricWithBounce']=float(dualTime.convergenceMetricDevice(position,v,problem.fluidIndex,problem.nFluid,problem.schemeConfig))
    return report


def tensor_fingerprints(value):
    """Hash every saved tensor's exact bits, including scalars and signed zero.

    Walk dataclass fields and dynamic attributes (including slot-based owners).
    Non-tensor metadata is intentionally outside this comparison; controllers,
    physical clocks and exit reasons need their own exact comparison as well.
    """
    import hashlib
    import torch
    result = {}
    active = set()

    def visit(item, path):
        if isinstance(item, torch.Tensor):
            host = item.detach().cpu().contiguous()
            result[path] = dict(shape=list(host.shape), dtype=str(host.dtype),
                sha256=hashlib.sha256(host.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())
            return
        if id(item) in active:
            return
        active.add(id(item))
        try:
            if isinstance(item, dict):
                children = item.items()
            elif isinstance(item, (list, tuple)):
                children = enumerate(item)
            elif is_dataclass(item) and not isinstance(item, type) or isinstance(item, SimpleNamespace):
                children = _saved_attributes(item)
            else:
                return
            for name, child in children:
                visit(child, path + '/' + str(name))
        finally:
            active.remove(id(item))

    visit(value, '')
    return result


def checkpoint_metadata(value):
    """Normalize complete saved metadata; compare tensor bits separately.

    This is the metadata walk qualified on the same-frame Q4 restart. Preserve
    enum, NumPy and Warp scalar types, since plain JSON coercion hides changes.
    """
    import hashlib
    from enum import Enum
    import numpy as np
    import torch
    if isinstance(value, torch.Tensor):
        return {'tensor': 'compared separately'}
    if isinstance(value, Enum):
        return {'enum': type(value).__module__+'.'+type(value).__qualname__, 'value': checkpoint_metadata(value.value)}
    if isinstance(value, (torch.dtype, torch.device)):
        return {'type': type(value).__name__, 'value': str(value)}
    if isinstance(value, np.generic):
        return {'numpyScalar': str(value.dtype), 'value': checkpoint_metadata(value.item())}
    if isinstance(value, np.ndarray):
        return {'numpyArray': str(value.dtype), 'shape': list(value.shape), 'sha256': hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()}
    if isinstance(value, dict):
        return {str(k): checkpoint_metadata(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)):
        return [checkpoint_metadata(v) for v in value]
    if is_dataclass(value) and not isinstance(value,type) or isinstance(value,SimpleNamespace):
        return {k: checkpoint_metadata(v) for k,v in _saved_attributes(value)}
    if type(value).__module__.startswith('warp.') and hasattr(value,'value'):
        return {'type': type(value).__module__+'.'+type(value).__qualname__, 'value': checkpoint_metadata(value.value)}
    if value is None or isinstance(value,(str,int,float,bool)):
        return value
    raise TypeError(type(value))
