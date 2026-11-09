"""Import declared fresh particle fields for matched-precision experiments.

This imports no time integration, shift, surface or solver history. Complete
restarts use the separate checkpoint pathway and preserve their saved precision.
"""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

PARTICLE_FIELDS = ('positions', 'velocities', 'pressures', 'supports',
                   'masses', 'densities', 'kinds')


def initialize_fields(ctx, system, control, case, out):
    from warpSPHCore import buildVerletList, SupportScheme
    from warpSPH.configurations.compute import neighborSearchOptions

    histories = ('positionsPrev', 'positionsPrev2', 'velocitiesPrev',
                 'velocitiesPrev2', 'positionLow', 'positionStep', 'dtPrev')
    if float(system.t) != 0 or any(getattr(system, k, None) is not None for k in histories):
        raise ValueError('Initial fields require fresh time zero and empty histories')
    if set(control) != {'path', 'sha256'}:
        raise ValueError('Initial fields require an explicit path and SHA256')
    path = Path(control['path'])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != control['sha256']:
        raise ValueError('Initial fields checksum differs')
    with np.load(path, allow_pickle=False) as saved:
        required = {*PARTICLE_FIELDS, 'schema', 'case', 'domain_min', 'domain_max', 'periodic'}
        if set(saved.files) != required or str(saved['schema']) != 'acsph-initial-fields-1':
            raise ValueError('Invalid initial fields schema')
        if str(saved['case']) != case:
            raise ValueError('Initial fields case differs')
        fields = {}
        for name in PARTICLE_FIELDS:
            target = getattr(system.state, name)
            value = torch.as_tensor(saved[name].copy(), device=target.device, dtype=target.dtype)
            if value.shape != target.shape or not bool(torch.isfinite(value).all()):
                raise ValueError('Invalid initial field ' + name)
            if name == 'kinds' and not torch.equal(value, target):
                raise ValueError('Initial particle identity/order differs')
            if name in ('supports', 'masses', 'densities') and not bool((value > 0).all()):
                raise ValueError('Initial field must be positive: ' + name)
            fields[name] = value
        domain = ctx.config.domain
        lower = torch.as_tensor(saved['domain_min'].copy(), device=domain.min.device, dtype=domain.min.dtype)
        upper = torch.as_tensor(saved['domain_max'].copy(), device=domain.max.device, dtype=domain.max.dtype)
        periodic = torch.as_tensor(saved['periodic'].copy(), device=domain.periodic.device, dtype=domain.periodic.dtype)
        if (not torch.equal(periodic, domain.periodic)
                or not torch.allclose(lower, domain.min, rtol=1e-7, atol=1e-7)
                or not torch.allclose(upper, domain.max, rtol=1e-7, atol=1e-7)):
            raise ValueError('Initial fields domain differs')
    # Validate everything before mutating state; preserve existing tensor owners.
    for name, value in fields.items():
        getattr(system.state, name).copy_(value)
    ctx.config.domain = replace(domain, min=lower, max=upper, periodic=periodic)
    system.domain = ctx.config.domain
    system.adjacency = buildVerletList(system.state, ctx.config.domain,
        verletScale=ctx.config.verletScale, supportMode=SupportScheme.Gather,
        verbose=False, **neighborSearchOptions(ctx.config))
    record = dict(path=str(path.resolve()), sha256=digest, case=case,
        precision=str(system.state.positions.dtype), freshHistories=True,
        particles=len(system.state.positions), domainImported=True,
        policy='Saved initial particle fields/domain converted exactly to target dtype; fresh histories and rebuilt adjacency')
    (Path(out) / 'initial-fields-import.json').write_text(json.dumps(record, indent=2) + '\n')
