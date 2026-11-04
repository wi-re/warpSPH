"""Actual wide reference IDs and CSR offsets, with sparse CPU backing storage."""
import os
import sys
import pytest
import torch
import warpSPHCore as sph
from warpSPH.modules.shifting.wp_michelUChar import computeUCharWarp


@pytest.mark.skipif(sys.maxsize<=2**32 or sys.platform!='linux',reason='64-bit sparse mmap storage')
@pytest.mark.skipif(os.environ.get('WARPSPH_TEST_DEVICE','cpu')!='cpu',reason='CPU sparse-file addressing test')
@pytest.mark.parametrize('dim',[1,3])
@pytest.mark.parametrize('direction',[sph.OperationDirection.TrueAllToToAll,sph.OperationDirection.FluidToFluid])
def test_wide_offsets_reference_ids_and_characteristic_velocity(tmp_path,monkeypatch,dim,direction):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    n=2**31+3;begin=2**31+7
    # Only pages containing the two live references and edges are touched.
    # Logical extents are large; physical test storage stays below 1 MiB.
    path=tmp_path/'fields.bin'
    widths=(dim,1,1,1,1,dim,1)
    with path.open('wb')as f:f.truncate(n*sum(widths)*4)
    storage=torch.from_file(str(path),shared=True,size=n*sum(widths),dtype=torch.float32)
    pieces=storage.split([n*w for w in widths])
    x,h,m,rho,values,velocity,kinds=pieces
    x=x.view(n,dim);velocity=velocity.view(n,dim);kinds=kinds.view(torch.int32)
    for at,position,speed,kind in ((1,.6,.5,0),(n-1,.4,2.,1)):
        x[at]=.5;x[at,0]=position;h[at]=.8;m[at]=rho[at]=1.;values[at]=speed
        velocity[at]=0.;velocity[at,0]=speed;kinds[at]=kind
    q=sph.ParticleState(torch.full((1,dim),.5),torch.ones(1),torch.ones(1),
                        torch.zeros(1,dtype=torch.int32),torch.ones(1))
    r=sph.ParticleState(x,h,m,kinds,rho)
    edgefile=tmp_path/'edges.bin'
    with edgefile.open('wb')as f:f.truncate((begin+2)*8)
    ids=torch.from_file(str(edgefile),shared=True,size=begin+2,dtype=torch.int64)
    ids[begin:]=torch.tensor([n-1,1])
    adjacency=sph.AdjacencyList(None,ids,torch.tensor([2],dtype=torch.int32),
        torch.tensor([begin],dtype=torch.int64),1,n)
    domain=sph.DomainDescription(torch.zeros(dim),torch.ones(dim),torch.zeros(dim,dtype=torch.bool),dim)
    properties=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2,
        supportMode=sph.SupportScheme.Gather,operationMode=direction)
    # An equivalent small layout preserves neighbor order and keeps both
    # reference IDs distinct from query row zero for the characteristic speed.
    active=torch.tensor([n-1,1])
    def compact(field):
        result=torch.zeros((4,*field.shape[1:]),dtype=field.dtype)
        result[torch.tensor([3,1])]=field[active]
        return result
    small=sph.ParticleState(*(compact(t)for t in (x,h,m,kinds,rho)))
    local=sph.AdjacencyList(None,torch.tensor([3,1]),torch.tensor([2],dtype=torch.int32),
        torch.tensor([0]),1,4,numEdges=2)
    from warpSPHCore.coreOperations.native.wrapper import sphOperation
    for operation in (sph.WarpOperation.Interpolate,sph.WarpOperation.Gradient):
        from dataclasses import replace
        prop=replace(properties,operation=operation)
        a=sphOperation(q,prop,domain,queryValues=torch.zeros(1),referenceValues=values,
            referenceParticles=r,adjacency=adjacency,backend='native')
        b=sphOperation(q,prop,domain,queryValues=torch.zeros(1),referenceValues=compact(values),
            referenceParticles=small,adjacency=local,backend='native')
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    if dim==3:
        for rank in (1,2):
            axes=(dim,)*rank;components=dim**rank
            fieldfile=tmp_path/f'field-rank{rank}.bin'
            with fieldfile.open('wb')as f:f.truncate(n*components*4)
            field=torch.from_file(str(fieldfile),shared=True,size=n*components,dtype=torch.float32).view(n,*axes)
            for at,base in ((1,.5),(n-1,2.)):
                field[at]=(torch.arange(components,dtype=torch.float32)*.01+base).reshape(axes)
            for operation in (sph.WarpOperation.Interpolate,sph.WarpOperation.Gradient):
                prop=replace(properties,operation=operation);qvalue=torch.zeros((1,*axes))
                a=sphOperation(q,prop,domain,queryValues=qvalue,referenceValues=field,
                    referenceParticles=r,adjacency=adjacency,backend='native')
                b=sphOperation(q,prop,domain,queryValues=qvalue,referenceValues=compact(field),
                    referenceParticles=small,adjacency=local,backend='native')
                torch.testing.assert_close(a,b,rtol=0,atol=0)
    characteristic=computeUCharWarp(q,properties,domain,referenceParticles=r,adjacency=adjacency,
        queryVelocities=torch.zeros((1,dim)),referenceVelocities=velocity)
    torch.testing.assert_close(characteristic,torch.tensor([2. if direction==sph.OperationDirection.TrueAllToToAll else .5]),rtol=0,atol=0)
    assert sum(p.stat().st_blocks for p in tmp_path.glob('*.bin'))*512<1024**2
