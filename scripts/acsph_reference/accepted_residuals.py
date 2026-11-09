"""Observe coherent ACSPH equations at a combined RK state, without advancing it.

Uses the qualified source operators and explicit pair/cell policies. Surface,
closure and diffusion inputs are refreshed as at an ordinary stage-zero evaluation.
The source controller instead reads the preceding last RK-stage position/pressure
residual. These observations do not select an iteration or modify temporal history.
"""
from dataclasses import replace
import torch
from warpSPH.modules.artificialCompressible import dyngpusphOperators as ops
from warpSPH.modules.artificialCompressible.dualTime import positionCoordinates
from warpSPH.modules.artificialCompressible.workingState import workingState
from warpSPH.modules.artificialCompressible.wallClosure import bounceVelocities
from warpSPH.modules.artificialCompressible.surfaceFlags import diffusionTaper
from warpSPH.modules.artificialCompressible.referenceExecution.traversal import StageTraversal
from warpSPH.modules.artificialCompressible.referenceExecution.cone import raw_surface


def accepted_equations(reference, problem, x0, state, candidate, cells):
    """Return dimensionful equation residuals at one stored combined state.

    The normal pseudo-time acoustic coefficients are used even for states from
    the two warmup iterations. No extra RK sweep or shift/remap is performed.
    """
    if reference.pressure_balance != 'source':
        raise ValueError('Accepted-equation observer currently requires source pressure balance')
    q,v,p,prior_lambda,prior_normal,prior_edges,switch=state[:7]
    if problem.schemeConfig.acParams.incrementalPositions:
        previous=problem.previousPositionStep
        if previous is None:previous=problem.history[0]-problem.history[1]
        problem=replace(problem,positionOrigin=x0,
            positionLow=problem.positionLow if problem.positionLow is not None else torch.zeros_like(x0),
            previousPositionStep=previous)
    coordinates=positionCoordinates(problem,q)
    view=workingState(problem.state,coordinates,v,p)
    adjacency=candidate
    if reference.compact:
        adjacency=StageTraversal(candidate).select(coordinates,view.supports,view.kinds,cells,
            source_cells=reference.cell_membership=='source')
    membership=cells if reference.cell_membership=='source' else None
    closed,wall_normal,average,divF,lapV=ops.closures(view,problem.config,adjacency,
        prior_lambda,prior_edges,problem.bodyForce,cell_positions=membership,
        stable_distance=reference.stable_distance)
    view.pressures=closed
    lam,norm,grad,lap=ops.moments(view,problem.config,adjacency,
        cell_positions=membership,stable_distance=reference.stable_distance)
    norm=torch.where((view.kinds==1)[:,None],wall_normal,norm)
    edges=raw_surface(view,problem.config,adjacency,lam,norm,cell_positions=cells,
        normalized_angles=reference.cone_angles=='normalized',
        source_cells=reference.cell_membership=='source',stable_distance=reference.stable_distance)
    terms=ops.residual_terms(view,problem.config,adjacency,wall_normal,average,divF,lapV,
        grad,lap,edges,frozen_switch=switch,cell_positions=membership,
        stable_distance=reference.stable_distance)
    beta=.75*(view.supports/2)/problem.dtau
    viscous=problem.nu[:,None]*terms[2]
    acoustic=(beta*view.supports/2)[:,None]*terms[3]
    jst=ops.momentum_jst(view,terms,lapV,beta)
    momentum=terms[1]+viscous+problem.bodyForce+acoustic+jst
    pressure=-beta.square()*view.densities*terms[0]+(.1*view.supports/2*beta)*terms[7]*diffusionTaper(lam)
    bx,bv=reference.source_bdf(problem,q,v)
    if reference.shift_history=='source':bx=bx-getattr(problem.schemeConfig,'_dyngpusphShiftBDF',torch.zeros_like(v))
    position=bounceVelocities(problem.bounce,coordinates,v)-bx
    return dict(position=position,momentum=momentum-bv,pressure=pressure,
        closedPressure=closed,pressureForce=terms[1],bodyForce=problem.bodyForce,
        viscous=viscous,acoustic=acoustic,jst=jst,bdfPosition=bx,bdfVelocity=bv,
        coordinates=coordinates,velocities=v)
