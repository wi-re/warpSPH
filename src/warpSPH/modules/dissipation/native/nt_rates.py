"""Shared native viscosity, conjugate heating and thermal conduction."""
from dataclasses import replace
from warpSPHCore import CompactHashMap
from warpSPHCore.native._checks import check_execution
from warpSPHCore.native._inputs import prepare_geometry,prepare_adjacency
from warpSPHCore.native._row_dispatch import Kernel,output
from ....native._build import build


def _launch(ctx,e,mode=0):
    q=ctx.query;r=q if ctx.reference is None else ctx.reference;c=ctx.corrections
    p=e.get('viscosityParams',e.get('conductivityParams'))
    crk=c.crk[0] if isinstance(c.crk,tuple) else c.crk
    volume=c.volumes[1] if c.volumes[1] is not None else c.volumes[0]
    L=c.renorm
    if hasattr(L,'renormalizationMatrices'):L=L.renormalizationMatrices
    def optional(name,switch):return e[name] if e[switch] else None
    velocity=mode!=2 and p.velocityPairPolicy!=0;balsara=mode!=2 and (p.velocityPairPolicy==3 or p.balsaraPairLimiter)
    state=mode!=2 and p.riemannReconstruction and p.viscosityTerm==13
    fields=[q.densities,r.densities,volume,
        *(getattr(crk,k) if crk is not None else None for k in ('A','B','gradA','gradB')),L,
        e['queryVelocities'],e['referenceVelocities'],optional('queryCs','individualCs'),optional('referenceCs','individualCs'),
        optional('queryAlphas','viscositySwitch'),optional('referenceAlphas','viscositySwitch'),
        optional('queryPressures','explicitPressure'),optional('referencePressures','explicitPressure'),
        e.get('queryEnergies') if mode==2 else None,e.get('referenceEnergies') if mode==2 else None,
        e.get('queryVelocityTensor') if velocity else None,e.get('referenceVelocityTensor') if velocity else None,
        e.get('queryBalsara') if balsara else None,e.get('referenceBalsara') if balsara else None,
        e.get('queryStateGradients') if state else None,e.get('referenceStateGradients') if state else None]
    check_execution(*fields);fields=[f.contiguous() if f is not None else None for f in fields]
    g=prepare_geometry(q,r,ctx.domain);a=prepare_adjacency(q,r,ctx.domain,ctx.properties,None if isinstance(ctx.adjacency,CompactHashMap) else ctx.adjacency)
    inputs=[*g[:4],r.masses,q.kinds,r.kinds,*g[4:],a.edgeOffsets,a.numNeighbors,a.paddedJ,None,None,None,None]
    normalization=1.
    if ctx.properties.calibrateNormalization:
        from warpSPHCore.util.latticeDensity import latticeDensityFactor
        normalization=latticeDensityFactor(ctx.properties.kernel,float(ctx.properties.n_h),ctx.domain.dim)
    params=[p.c_s,p.C_l,p.C_q,p.Cu_l,p.Cu_q,p.reconstructionEtaCrit,p.reconstructionEtaFold,p.reconstructionBalsaraPower,normalization,p.thermalConductivity]
    flags=[p.viscosityTerm,p.betaMode,p.riemannSolver,p.scaleBeta,p.monaghanSwitch,p.correctXi,mode,p.velocityPairPolicy,p.limiterType,p.balsaraPairLimiter,state,p.thermalConductivityTerm,0]
    return build().dissipation_rates(inputs,fields,list(map(float,params)),list(map(int,flags)),ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value)


def _heating(ctx,e):return _launch(ctx,e,1)
def _conduction(ctx,e):return _launch(ctx,e,2)


def native_spec(original,mode=0):
    return replace(original,kernel=Kernel('frontend.native.dissipation.'+('viscosity','heating','conductivity')[mode],(_launch,_heating,_conduction)[mode]),
        tiledKernel=None,outputs=(output(lambda ctx,e:(ctx.domain.dim,)) if mode==0 else output(),),queryOnlyCRK=True)
