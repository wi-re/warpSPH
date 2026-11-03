"""Expanded compatible-energy partitions, sharing CRK entropy physics."""
from dataclasses import replace
from warpSPHCore.native._row_dispatch import Kernel
from warpSPHCore.native._inputs import prepare_geometry, prepare_adjacency
from warpSPHCore.native._checks import check_execution
from ....native._build import build
from ...crk.native.nt_accel import _gamma


def _launch(ctx,e):
    q=ctx.query
    r=q if ctx.reference is None else ctx.reference
    fields=[q.masses,q.densities,r.densities,e['queryVelocities'],e['referenceVelocities'],
            e['queryEnergies'],e['referenceEnergies'],e['queryPressures'],e['referencePressures'],
            e['pairWisePressureAccel'],e['pairWiseViscosityAccel'],e['dt'],e['gamma'],
            _gamma(e['materialTable'],e['queryMaterials']),_gamma(e['materialTable'],e['referenceMaterials'])]
    check_execution(*fields)
    fields=[v.contiguous() if v is not None else None for v in fields]
    g=prepare_geometry(q,r,ctx.domain)
    a=prepare_adjacency(q,r,ctx.domain,ctx.properties,ctx.adjacency)
    inputs=[*g[:4],r.masses,q.kinds,r.kinds,*g[4:],a.edgeOffsets,a.numNeighbors,a.paddedJ,None,None,None,None]
    return build().compatible_balance(inputs,fields,ctx.properties.operationMode.value,int(e['energyScheme']))


def balance_spec(original):
    return replace(original,kernel=Kernel('frontend.native.compatible.balance',_launch),tiledKernel=None)
