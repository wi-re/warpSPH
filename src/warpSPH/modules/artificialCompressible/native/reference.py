"""Torch host interface to the reference C++/CUDA primal operators.

No Warp declarations are needed by the native host. Scalar policies, tensor
roles and stage ownership match the retained reference interface explicitly.
"""
import copy
import torch
from warpSPHCore import (SPHContext,OperationProperties,SupportScheme,
    OperationDirection,OperatorSpec,ExtraSpec,ExtraKind,buildVerletList)
from warpSPHCore.native._row_dispatch import Kernel
from ....configurations.compute import neighborSearchOptions
from .nt_reference import launch_operator


def _spec(key,tensors=(),scalars=()):
    return OperatorSpec(kernel=Kernel(key,None),outputs=(),
        extras=tuple(ExtraSpec(n,ExtraKind.TENSOR) for n in tensors)+
               tuple(ExtraSpec(n,ExtraKind.SCALAR) for n in scalars))


_CELL_TENSORS=('cellPositions',)
_CELL_SCALARS=('cells','cellOrigin','nx','ny','stableDistance')
_CLOSURES=_spec('_closures',_CELL_TENSORS+('velocities','pressures','priorLambda','priorEdges','bodyForce'),_CELL_SCALARS)
_MOMENTS=_spec('_moments',_CELL_TENSORS+('pressures',),_CELL_SCALARS)
_MOMENT_DIAGNOSTICS=_spec('_moment_diagnostics',_CELL_TENSORS+('pressures',),_CELL_SCALARS+('compensatedNormal',))
_RESIDUAL=_spec('_residual',_CELL_TENSORS+('velocities','pressures','wallNormal','wallAverage','fluidDiv','velocityLap','pressureGrad','pressureLap','edges','frozenSwitch'),_CELL_SCALARS+('freezeSwitch',))
_FIELDS=_spec('_surface_fields')
_CONE=_spec('_surface_cone',('lambdas','normals'))
_SOURCE_CONE=_spec('_surface_cone_source_arithmetic',('lambdas','normals','cellPositions'),('normalizedAngles','sourceCells','stableDistance'))
_VICINITY=_spec('_surface_vicinity',('raw',))
_SHIFT=_spec('_kernel',('velocities','pressures','lambdas','edges','normals','cellPositions'),('dx','dt','pairMultiplicity','remapMultiplicity','useSourceCells','projectionClamp','cohesionAngles','cohesionTerm','regularizationTerm','adjustedLimiter'))


def context(state,config,adjacency):
    return SPHContext(query=state,properties=OperationProperties(kernel=config.kernel,
        supportMode=SupportScheme.Gather,operationMode=OperationDirection.AllToAll),
        domain=config.domain,adjacency=adjacency)


def cell_arguments(state,cell_positions=None,origin=(-.05,-.05),grid=(1024,512),stable_distance=False):
    return dict(cellPositions=state.positions if cell_positions is None else cell_positions,
        cells=cell_positions is not None,cellOrigin=origin,nx=int(grid[0]),ny=int(grid[1]),stableDistance=stable_distance)


def closures(state,config,adjacency,prior_lambda,prior_edges,body_force,*,compute_precision='source',**cell_args):
    return launch_operator(_CLOSURES,context(state,config,adjacency),compute_precision=compute_precision,
        velocities=state.velocities,pressures=state.pressures,priorLambda=prior_lambda,
        priorEdges=prior_edges,bodyForce=body_force,**cell_arguments(state,**cell_args))


def moments(state,config,adjacency,*,compute_precision='source',promote_channels='all',normal_sum='source',**cell_args):
    """Select diagnostic output channels without promoting persistent state.

    Partial promotion evaluates both arithmetics on the same candidate CSR;
    only the named outputs feed the solver. Normal-sum compensation changes
    no moment matrix, pressure reconstruction, threshold or physical formula.
    """
    if promote_channels not in ('all','surface','pressure'):
        raise ValueError('Unknown promoted moment channels')
    if normal_sum not in ('source','compensated'):
        raise ValueError('Unknown normal sum')
    if promote_channels!='all' and compute_precision!='float64':
        raise ValueError('Partial moment promotion requires float64 arithmetic')
    if normal_sum!='source' and (compute_precision!='source' or promote_channels!='all'):
        raise ValueError('Normal compensation is a separate source-precision diagnostic')
    def evaluate(precision):
        spec=_MOMENTS if normal_sum=='source' else _MOMENT_DIAGNOSTICS
        extra={} if normal_sum=='source' else {'compensatedNormal':True}
        return launch_operator(spec,context(state,config,adjacency),compute_precision=precision,
            pressures=state.pressures,**extra,**cell_arguments(state,**cell_args))[:4]
    promoted=evaluate(compute_precision)
    if promote_channels=='all':return promoted
    original=evaluate('source')
    return (promoted[:2]+original[2:]) if promote_channels=='surface' else (original[:2]+promoted[2:])


def moment_diagnostics(state,config,adjacency,*,compute_precision='source',normal_sum='source',**cell_args):
    """Return ordinary fields followed by raw normal, matrix rows and raw grad."""
    if normal_sum not in ('source','compensated'):raise ValueError('Unknown normal sum')
    return launch_operator(_MOMENT_DIAGNOSTICS,context(state,config,adjacency),compute_precision=compute_precision,
        pressures=state.pressures,compensatedNormal=normal_sum=='compensated',**cell_arguments(state,**cell_args))


def raw_surface(state,config,adjacency,lambdas,normals,*,compute_precision='source'):
    return launch_operator(_CONE,context(state,config,adjacency),compute_precision=compute_precision,lambdas=lambdas,normals=normals)


def source_raw_surface(state,config,adjacency,lambdas,normals,*,cell_positions,
                       normalized_angles=False,source_cells=True,stable_distance=False,compute_precision='source'):
    return launch_operator(_SOURCE_CONE,context(state,config,adjacency),compute_precision=compute_precision,
        lambdas=lambdas,normals=normals,cellPositions=cell_positions,
        normalizedAngles=normalized_angles,sourceCells=source_cells,stableDistance=stable_distance)


def residual_terms(state,config,adjacency,wall_normal,wall_average,fluid_div,velocity_lap,
                   pressure_grad,pressure_lap,edges,frozen_switch=None,*,compute_precision='source',**cell_args):
    return launch_operator(_RESIDUAL,context(state,config,adjacency),compute_precision=compute_precision,velocities=state.velocities,
        pressures=state.pressures,wallNormal=wall_normal,wallAverage=wall_average,
        fluidDiv=fluid_div,velocityLap=velocity_lap,pressureGrad=pressure_grad,
        pressureLap=pressure_lap,edges=edges,
        frozenSwitch=torch.zeros_like(state.pressures) if frozen_switch is None else frozen_switch,
        freezeSwitch=frozen_switch is not None,**cell_arguments(state,**cell_args))


def momentum_jst(state,terms,velocity_lap,beta):
    _,_,_,_,second,fourth,distance,_,switch,_=terms
    h=state.supports/2
    eps2=.01*switch.clamp(max=10)
    eps4=(.005-.1*eps2).clamp(min=0)
    q=((distance-h)/h).clamp(0,1)
    weight=(1-q).pow(4)*(4*q+1)
    near=distance<=2*h
    ep2=weight*torch.maximum(eps2,eps4)+(1-weight)*eps2
    ep4=(1-weight)*eps4
    lap=torch.where(near[:,None],second,velocity_lap)
    a2=torch.where(near,ep2,eps2)*beta*h
    a4=torch.where(near,ep4,eps4)*beta*h.pow(3)
    return a2[:,None]*lap-a4[:,None]*fourth


def reference_surface(stage0,accepted,config,*,stage_adjacency=None,accepted_adjacency=None):
    def ctx(state,adjacency):
        if adjacency is None:
            adjacency=buildVerletList(state,config.domain,verletScale=config.verletScale,
                supportMode=SupportScheme.Gather,verbose=False,**neighborSearchOptions(config))
        return context(state,config,adjacency)
    stage=ctx(stage0,stage_adjacency)
    lambdas,normals=launch_operator(_FIELDS,stage)
    raw=launch_operator(_CONE,stage,lambdas=lambdas,normals=normals)
    edges=launch_operator(_VICINITY,ctx(accepted,accepted_adjacency),raw=raw)
    return lambdas,normals,edges


def shift_and_remap(state,config,*,dt,lambdas,edges,normals,pair_multiplicity=1,
                   cell_positions=None,projection_clamp=False,remap_multiplicity=None,
                   cohesion_angles=False,allow_periodic=False,cohesion_term=True,
                   regularization_term=True,adjusted_limiter=False,compute_precision='source'):
    if state.positions.shape[1]!=2 or (bool(config.domain.periodic.any()) and not allow_periodic):
        raise ValueError('dynGPUSPH shift compatibility is a closed/free-surface 2D reference path')
    if remap_multiplicity is None:remap_multiplicity=pair_multiplicity
    if pair_multiplicity<=0 or remap_multiplicity<=0:
        raise ValueError('Positive shift/remap pair multiplicities required')
    search=copy.copy(state);search.supports=2*state.supports
    adjacency=buildVerletList(search,config.domain,verletScale=config.verletScale,
        supportMode=SupportScheme.Gather,verbose=False,**neighborSearchOptions(config))
    wall=state.kinds==1
    lambdas=torch.where(wall,torch.ones_like(lambdas),lambdas)
    edges=torch.where(state.kinds==0,edges.to(torch.int32),torch.zeros_like(state.kinds))
    return launch_operator(_SHIFT,context(search,config,adjacency),compute_precision=compute_precision,
        velocities=state.velocities,pressures=state.pressures,lambdas=lambdas,
        edges=edges,normals=normals,dx=float(config.dx),dt=float(dt),
        pairMultiplicity=float(pair_multiplicity),remapMultiplicity=float(remap_multiplicity),
        cellPositions=state.positions if cell_positions is None else cell_positions,
        useSourceCells=cell_positions is not None,projectionClamp=projection_clamp,
        cohesionAngles=cohesion_angles,cohesionTerm=cohesion_term,
        regularizationTerm=regularization_term,adjustedLimiter=adjusted_limiter)
