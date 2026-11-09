"""A precision comparison imports fresh ICs, never foreign solver histories."""
from pathlib import Path
from types import SimpleNamespace as NS
import hashlib
import sys

import numpy as np
import pytest
import torch
from warpSPHCore import DomainDescription

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from acsph_reference.initial_fields import initialize_fields


def fixture(tmp_path):
    fields = dict(positions=np.array([[.1,.2],[.3,.4]], dtype='f4'),
        velocities=np.array([[.25,-.5],[.125,.75]], dtype='f4'),
        pressures=np.array([.2,.4], dtype='f4'), supports=np.full(2,.1,dtype='f4'),
        masses=np.ones(2,dtype='f4'), densities=np.ones(2,dtype='f4'),
        kinds=np.zeros(2,dtype='i4'), domain_min=np.zeros(2,dtype='f4'),
        domain_max=np.ones(2,dtype='f4'), periodic=np.ones(2,dtype=bool),
        schema=np.array('acsph-initial-fields-1'),case=np.array('tgv-wc'))
    path=tmp_path/'initial.npz';np.savez(path,**fields)
    control=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    state=NS(**{k:torch.zeros_like(torch.from_numpy(v),dtype=torch.int32 if k=='kinds' else torch.float64)
        for k,v in fields.items() if k in ('positions','velocities','pressures','supports','masses','densities','kinds')})
    domain=DomainDescription(torch.zeros(2,dtype=torch.float64),torch.ones(2,dtype=torch.float64),torch.ones(2,dtype=torch.bool),2)
    system=NS(state=state,t=0.,adjacency=None,domain=domain)
    ctx=NS(config=NS(domain=domain,verletScale=1.,compute=NS(neighborBackend='warp')))
    return fields,control,ctx,system


def test_import_promotes_saved_values_exactly_and_rebuilds_without_histories(tmp_path,monkeypatch):
    fields,control,ctx,system=fixture(tmp_path);owner=system.state.positions;built=[]
    def build(state,domain,**kwargs):
        assert torch.equal(state.positions,torch.from_numpy(fields['positions']).double())
        built.append(domain);return 'rebuilt'
    monkeypatch.setattr('warpSPHCore.buildVerletList',build)
    initialize_fields(ctx,system,control,'tgv-wc',tmp_path)
    assert system.state.positions is owner and system.adjacency=='rebuilt'
    assert system.domain is ctx.config.domain is built[0]
    assert torch.equal(system.state.velocities,torch.from_numpy(fields['velocities']).double())
    assert system.t==0 and not hasattr(system,'positionsPrev')


@pytest.mark.parametrize('fault',['history','checksum','case','identity'])
def test_import_rejects_history_checksum_case_or_identity_before_mutation(tmp_path,monkeypatch,fault):
    fields,control,ctx,system=fixture(tmp_path);before=system.state.positions.clone()
    monkeypatch.setattr('warpSPHCore.buildVerletList',lambda *a,**k:pytest.fail('invalid IC rebuilt adjacency'))
    if fault=='history':system.positionsPrev=torch.zeros_like(before)
    elif fault=='checksum':control['sha256']='0'*64
    elif fault=='identity':system.state.kinds[0]=1
    with pytest.raises(ValueError):
        initialize_fields(ctx,system,control,'other' if fault=='case' else 'tgv-wc',tmp_path)
    assert torch.equal(system.state.positions,before)
