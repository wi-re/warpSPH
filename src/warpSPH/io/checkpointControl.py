"""Accepted restart controls shared by the runner's per-state HDF5 files."""

import math

import h5py
import numpy as np
import torch

from .hdf5 import loadState


VERSION = 1
DOMAIN_ATTRS = tuple((name, 'particleDomain_' + name) for name in ('min', 'max', 'periodic'))
CONTROL_ATTRS = {'checkpointControlVersion', 'completedSteps', 'checkpointIntegrator',
                 'checkpointSampleCount', 'checkpointResolution', 'nextDt', 'projectionNominalDt',
                 'particlePrecision', 'scheme', 'time',
                 *(attr for _, attr in DOMAIN_ATTRS)}


def checkpointControl(ctx, completed):
    controls = dict(checkpointControlVersion=VERSION, completedSteps=completed,
                    checkpointIntegrator=ctx.integrator.identifier.name)
    if ctx.spec.particleOrder == 'input':
        sample = ctx.scratch.get('checkpointSample')
        if sample is None:
            sample = dict(particlePrecision=str(ctx.dtype), checkpointResolution=ctx.config.nx,
                          checkpointSampleCount=ctx.scratch['initialParticleCount'])
            sample.update({attr: getattr(ctx.config.domain, name).detach().cpu().numpy().copy()
                           for name, attr in DOMAIN_ATTRS})
            ctx.scratch['checkpointSample'] = sample
        controls.update(sample)
    nominal = ctx.scratch.get('projectionNominalDt')
    if nominal is not None:
        controls['projectionNominalDt'] = nominal
    return controls


def _clock(attrs, key, *, allowZero=False):
    value = attrs.get(key)
    if (not isinstance(value, (int, float, np.integer, np.floating))
            or isinstance(value, bool) or not math.isfinite(value) or value < 0
            or (value == 0 and not allowZero)):
        raise ValueError(f'checkpoint {key} is invalid')
    return float(value)


def readCheckpointControl(file, ctx):
    """Read the new controls without guessing a historical frame's step index."""
    attrs = file.attrs
    if 'checkpointControlVersion' not in attrs:
        return False
    if attrs['checkpointControlVersion'] != VERSION:
        raise ValueError('unsupported checkpoint control version')
    if attrs.get('checkpointIntegrator') != ctx.integrator.identifier.name:
        raise ValueError('checkpoint integrator does not match the requested driver')
    uid_layout = 'particleLayoutVersion' in attrs
    if uid_layout != (ctx.spec.particleOrder == 'morton'):
        raise ValueError('checkpoint particle order does not match the requested layout')
    if not uid_layout:
        if attrs.get('particlePrecision') != str(ctx.dtype):
            raise ValueError('checkpoint precision does not match the requested configuration')
        if (attrs.get('checkpointResolution') != ctx.config.nx
                or attrs.get('checkpointSampleCount') != ctx.scratch['initialParticleCount']):
            raise ValueError('checkpoint sampling does not match the requested configuration')
        for name, attr in DOMAIN_ATTRS:
            if not np.array_equal(attrs.get(attr), getattr(ctx.config.domain, name).detach().cpu().numpy()):
                raise ValueError('checkpoint domain does not match the requested configuration')
        ctx.config.dt = _clock(attrs, 'nextDt')
    completed = attrs.get('completedSteps')
    if (not isinstance(completed, np.integer) or completed < 0
            or ctx.spec.resumeStepOffset not in (0, completed)):
        raise ValueError('checkpoint completed-step offset is incompatible')
    ctx.spec.resumeStepOffset = int(completed)
    if 'projectionNominalDt' in attrs:
        ctx.scratch['projectionNominalDt'] = _clock(attrs, 'projectionNominalDt')
    return not uid_layout


def restoreInputState(file, system, config, scheme):
    """Read an input-order state, allowing its particle roster to have evolved."""
    from warpSPHIntegrators.state.fields import integrated_field_names
    from .export import schemeAttribute
    from .particleLayout import withTemplateBodies

    if not isinstance(file.get('state'), h5py.Group):
        raise ValueError('restart requires a per-state HDF5 checkpoint')
    if not isinstance(file['state'].get('UIDs'), h5py.Dataset):
        raise ValueError('checkpoint is missing particle UIDs')
    if file.attrs.get('scheme') != schemeAttribute(scheme):
        raise ValueError('checkpoint scheme does not match the requested solver')
    time = _clock(file.attrs, 'time', allowZero=True)
    template = system.state
    state = loadState(file['state'], config.device, type(template))
    positions = state.positions
    if positions.ndim != template.positions.ndim or positions.shape[1:] != template.positions.shape[1:]:
        raise ValueError('checkpoint particle dimensions differ from the sampled configuration')
    integrated = set(integrated_field_names(template))
    fields = integrated | set(integrated_field_names(state)) | {'positions', 'velocities', 'supports', 'masses', 'densities'}
    for name in sorted(fields):
        value = getattr(state, name, None)
        if value is None:
            if name in integrated:
                raise ValueError(f'checkpoint is missing integrated field {name}')
            continue
        sampled = getattr(template, name, None)
        if name in ('bodyPoses', 'bodyVelocities') and sampled is not None:
            expected, dtype = sampled.shape, sampled.dtype
        else:
            tail = value.shape[1:] if sampled is None else sampled.shape[1:]
            expected, dtype = (len(positions), *tail), config.dtype
        if value.shape != expected:
            raise ValueError(f'checkpoint {name} shape differs from the particle axis')
        if value.dtype != dtype or not bool(torch.isfinite(value).all()):
            raise ValueError(f'checkpoint {name} has invalid precision or non-finite data')
    for name in ('UIDs', 'kinds', 'materials', 'emitters', 'bodyIDs'):
        value = getattr(state, name, None)
        if (value is not None and
                (value.shape != positions.shape[:1] or value.dtype not in (torch.int32, torch.int64))):
            raise ValueError(f'checkpoint {name} requires integer labels on the particle axis')
    ids = state.UIDs
    if bool((ids < 0).any()) or ids.unique().numel() != ids.numel():
        raise ValueError('checkpoint requires unique nonnegative particle UIDs')
    if ids.numel() and int(state.UIDcounter) <= int(ids.max()):
        raise ValueError('checkpoint UID counter does not cover its particle roster')
    system.state = withTemplateBodies(state, template)
    system.t = time
