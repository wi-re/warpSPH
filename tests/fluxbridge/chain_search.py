"""Whole typed geometry/search/field path; numerical oracles stay here."""
from importlib import import_module
import json
from pathlib import Path
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture
from warpSPHBoundaries.fluxbridge import (
    Geometry,Evaluator,FieldEvaluator,PolynomialField,Request,DeviceSearch,DeviceAdjacency,
    ResistanceMaterial,monomials,
)

DEVICES=['cpu']+(['cuda:0'] if wp.is_cuda_available() else [])
TYPES=[('float32',1e-5),('float64',1e-10)]


def search_for(geo,q,h,grid=None):
    grid=ParticleHashFixture(q,h,precision=geo.precision,device=geo.device) if grid is None else grid
    search=DeviceSearch(geo,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,
                        cell_capacity=max(1,geo.element_count*1024),device=geo.device)
    return search,grid



def reject(*args,**kwargs):raise AssertionError('host numerical operation, readback, sync or allocation')


class BlockNumerics:
    def __getattr__(self,name):reject()


def block(patch,device,allocations=False):
    from warpSPHBoundaries.validation.execution import install_blocks
    install_blocks(patch.setattr,device,allocations)
    for short in ('geometry','evaluate','fields','field_plan','plan','triangle_plan','device_search','device_adjacency','material_plan','material','affine'):
        module=import_module('warpSPHBoundaries.fluxbridge.'+short)
        if hasattr(module,'np'):patch.setattr(module,'np',BlockNumerics())
    patch.setattr(wp.array,'numpy',reject)
    patch.setattr(wp,'synchronize',reject);patch.setattr(wp,'synchronize_device',reject)
    if allocations:
        patch.setattr(device.get_allocator(),'allocate',reject)
        patch.setattr(wp.utils,'array_scan',reject);patch.setattr(wp.utils,'radix_sort_pairs',reject)


