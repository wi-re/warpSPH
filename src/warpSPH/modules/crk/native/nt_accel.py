"""CRK force/work adapters; shared core owned-row dispatch retains global J."""
from dataclasses import replace
import torch
from warpSPHCore.native._checks import check_execution
from warpSPHCore.native._inputs import prepare_geometry, prepare_adjacency
from warpSPHCore.native._row_dispatch import Kernel, output
from warpSPHCore.autograd import OutputSpec, ExtraSpec, ExtraKind, RowRole


def _gamma(table, ids):
    if table.numel() == 0:
        return None
    valid = (ids >= 0) & (ids < table.numel())
    return torch.where(valid, table[ids.long().clamp(0, table.numel()-1)], torch.nan)


def _launch(ctx, e, *, work=False):
    q = ctx.query
    r = q if ctx.reference is None else ctx.reference
    c = ctx.corrections
    properties = ctx.properties
    qc, rc = c.crk if isinstance(c.crk, tuple) else (c.crk, c.crk)
    if qc is None or rc is None:
        raise ValueError('CRK force requires query and reference corrections')
    qv, rv = c.volumes
    rv = qv if rv is None else rv
    if qv is None or rv is None:
        raise ValueError('CRK force requires query and reference volumes')
    renorm = c.renorm
    if renorm is not None and hasattr(renorm, 'renormalizationMatrices'):
        renorm = renorm.renormalizationMatrices
    def optional(name, switch):
        return e[name] if e[switch] else None
    fields = [q.masses, q.densities, r.densities, qv, rv,
              qc.A, qc.B, qc.gradA, qc.gradB, rc.A, rc.B, rc.gradA, rc.gradB,
              e['queryVelocities'], e['referenceVelocities'],
              e['queryVelocityTensor'], e['referenceVelocityTensor'],
              optional('queryCs', 'individualCs'), optional('referenceCs', 'individualCs'),
              optional('queryAlphas', 'viscositySwitch'), optional('referenceAlphas', 'viscositySwitch'),
              e['queryPressures'] if work else optional('queryPressures', 'explicitPressure'),
              e['referencePressures'] if work else optional('referencePressures', 'explicitPressure'), renorm,
              e.get('half'), e.get('finalHalf'), e.get('dt'), e.get('work'),
              _gamma(e['materialTable'], e['queryMaterials']) if work else None,
              _gamma(e['materialTable'], e['referenceMaterials']) if work else None]
    check_execution(*fields,allow_reverse=True,allow_forward=True)
    fields = [v.contiguous() if v is not None and k != 27 else v for k, v in enumerate(fields)]
    geometry = prepare_geometry(q, r, ctx.domain,allow_reverse=True,allow_forward=True)
    adjacency = prepare_adjacency(q, r, ctx.domain, properties, ctx.adjacency)
    inputs = [*geometry[:4], r.masses, q.kinds, r.kinds, *geometry[4:],
              adjacency.edgeOffsets, adjacency.numNeighbors, adjacency.paddedJ, None, None, None, None]
    normalization=1.
    if properties.calibrateNormalization:
        from warpSPHCore.util.latticeDensity import latticeDensityFactor
        normalization=latticeDensityFactor(properties.kernel,float(properties.n_h),ctx.domain.dim)
    av, crk = e['conductivityParams'], e['crkViscosityParams']
    parameters = [av.c_s, av.C_l, av.C_q, crk.eta_crit, crk.eta_fold, crk.viscosityKernelScale,
                  float(e.get('gamma', 5/3)), float(e.get('weight', 1)), normalization]
    flags = [av.betaMode == 1, av.scaleBeta, crk.enableVanLeerLimiter, crk.enableCRKLimiter,
             crk.forceVanLeerOff, crk.forceVanLeerOn, crk.meanVolumeWeights, crk.oneSidedWork, crk.limiterType,
             crk.monotonePairVelocity, e['explicitPressure']]
    from .nt_accel_ad import Options,force
    options=Options(tuple(map(float,parameters)),tuple(map(int,flags)),properties.kernel.value,
        properties.operationMode.value,int(work),e.get('rowStart',0),e['calculateDudt'] and not work,
        e['retainPairs'],e.get('add',False),e.get('reduce',False))
    result=force(options,inputs,fields)
    from ...adaptiveSupport.native.nt_support import _unused_gradients
    # Warp's struct wrapper returns zero gradients for unused particle and
    # correction fields and for unused energies/disabled optional inputs.
    ignored=(q,r,c,e.get('queryEnergies'),e.get('referenceEnergies'),
        *(e.get(k) for k in ('queryCs','referenceCs') if not e['individualCs']),
        *(e.get(k) for k in ('queryAlphas','referenceAlphas') if not e['viscositySwitch']),
        *(e.get(k) for k in ('queryPressures','referencePressures') if not e['explicitPressure']))
    result=_unused_gradients(result,ignored,used=(*inputs,*fields))
    return result[3] if work else tuple(result)


def force_spec(original):
    vector = output(lambda ctx, e: (ctx.domain.dim,))
    scratch = replace(vector, shape=1, chunkScratch=True)
    return replace(original, kernel=Kernel('frontend.native.crk.force', _launch), tiledKernel=None,
                   outputs=(vector, scratch, scratch, output()), queryOnlyCRK=False)


def _work(ctx, e):
    return _launch(ctx, e, work=True)


def work_spec(original):
    extras = tuple(ExtraSpec(e.name, ExtraKind.TENSOR, RowRole.REPLICATED)
                   if e.name == 'materialTable' else e for e in original.extras)
    return replace(original, kernel=Kernel('frontend.native.crk.work', _work), tiledKernel=None,
                   outputs=(output(),), extras=extras, queryOnlyCRK=False)


def force_declaration(extras):
    from warpSPHCore.autograd import OperatorSpec
    vector = output(lambda ctx, e: (ctx.domain.dim,))
    scratch = replace(vector, shape=1, chunkScratch=True)
    return OperatorSpec(kernel=Kernel('frontend.native.crk.force', _launch),
        outputs=(vector, scratch, scratch, output()), extras=extras, queryOnlyCRK=False)


def work_declaration(extras):
    from warpSPHCore.autograd import OperatorSpec
    return work_spec(OperatorSpec(kernel=Kernel('frontend.native.crk.work', _work),
        blockDim=128, rowChunked=True, defaultNeighborLanes=1, extras=extras,
        outputs=(output(),), queryOnlyCRK=False))
