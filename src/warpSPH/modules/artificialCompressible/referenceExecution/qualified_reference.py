"""Explicit private r2 execution path. No runtime rewriting or module rebinding.

Absolute-position source arithmetic is the qualified default. Explicit position
controls isolate BDF/RK rounding and compensated displacement unknowns. The solver owns
its control/workspace; accepted BDF/shift/surface histories remain on the problem.
The old runtime and its overlays are an independent, immutable oracle.
"""
import copy
import json
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path
import torch
from warpSPHCore.profiling import record_function
from warpSPHCore import buildVerletList, SupportScheme
from warpSPH.configurations.compute import neighborSearchOptions
from warpSPHCore._backend import BACKEND
if BACKEND=='native':
    from ..native import reference as ops
    from ..native import nt_runtime as arithmetic
    from ..native.reference import source_raw_surface as raw_surface
else:
    from warpSPH.modules.artificialCompressible import dyngpusphOperators as ops
    from . import arithmetic
    from .cone import raw_surface
from warpSPH.modules.artificialCompressible.workingState import workingState
from warpSPH.modules.artificialCompressible.surfaceFlags import diffusionTaper
from warpSPH.modules.artificialCompressible.wallClosure import bounceVelocities
from warpSPH.modules.artificialCompressible.referenceMotion import referenceMotionBudget
from warpSPH.modules.artificialCompressible.dyngpusphReference import validate
from .point_implicit import point_implicit_factors, POINT_IMPLICIT_POLICIES

@dataclass(frozen=True)
class CoverageControl:
    max_attempts: int = 4
    max_scale: float = 8.
    initial_scale: float = 2.

    def __post_init__(self):
        if self.max_attempts < 1 or not (0 < self.initial_scale <= self.max_scale):
            raise ValueError('Invalid coverage bounds')

@dataclass
class SolveWorkspace:
    pressure_index: torch.Tensor
    traversal: object = None

    @classmethod
    def from_problem(cls, problem, x):
        physical=(problem.state.kinds!=2).nonzero().squeeze(1)
        positions=x.index_select(0,physical)
        cells=torch.floor((positions+positions.new_tensor([.05,.05]))/.003).long()
        hashed=(cells[:,0]&1023)+1024*(cells[:,1]&511)
        order=torch.argsort(hashed,stable=True)
        kinds=problem.state.kinds.index_select(0,physical)
        fluid_positions=(kinds.index_select(0,order)==0).nonzero().squeeze(1)
        return cls(physical.index_select(0,fluid_positions))

class QualifiedReference:
    def __init__(self, output, coverage=CoverageControl(), *, capture_coverage_failure=False, compact=False, pressure_trim="source", cone_angles="source", point_implicit="source", shift_history="source", cell_membership="source", position_bdf="source", position_update="source", position_form="absolute", pressure_balance="source", geometry_rounding="source", field_rounding="source", capture_first_iteration=False,pair_distance="source",capture_last_iteration=False,capture_iteration_states=False,capture_stage_zero=False,convergence_sample="last-stage",native_precision_stage="source",native_normal_sum="source",acoustic_damping=True,stage_observer=None):
        if pair_distance not in ('source','stable-periodic'):raise ValueError('Unknown pair-distance arithmetic')
        if native_precision_stage not in ("source","closures","surface","residual","shift","moments","reconstruction","cone"):
            raise ValueError("Unknown native precision stage")
        if native_precision_stage!="source" and BACKEND!="native":
            raise ValueError("Stage precision ablation requires native host")
        if native_normal_sum not in ("source","compensated"):raise ValueError("Unknown native normal sum")
        if native_normal_sum!="source" and (BACKEND!="native" or native_precision_stage!="source"):
            raise ValueError("Normal compensation requires source-precision native execution")
        if type(acoustic_damping) is not bool:
            raise ValueError("Acoustic damping must be an explicit boolean")
        # D2: inherited dynGPUSPH momentum addition, absent from final paper
        # Eq. 25. Default-on preserves the qualified source arithmetic.
        self.acoustic_damping=acoustic_damping
        self.stage_observer=stage_observer
        self.native_normal_sum=native_normal_sum
        self.native_precision_stage=native_precision_stage
        self.stable_distance=pair_distance=='stable-periodic'
        if convergence_sample not in ("last-stage", "combined-position"):
            raise ValueError("Unknown convergence sample")
        self.convergence_sample=convergence_sample
        self.capture_stage_zero=capture_stage_zero
        self.capture_iteration_states=capture_iteration_states
        self.capture_last_iteration=capture_last_iteration
        self.capture_first_iteration=capture_first_iteration
        self.output=Path(output)
        self.output.mkdir(parents=True,exist_ok=True)
        self.coverage=coverage
        self.compact=compact
        self.capture_coverage_failure=capture_coverage_failure
        if cell_membership not in ("source", "live"):
            raise ValueError("Unknown cell-membership selection")
        self.cell_membership=cell_membership
        if shift_history not in ("source", "relabel"):
            raise ValueError("Unknown shift-history selection")
        self.shift_history=shift_history
        if pressure_trim not in ("source", "stable-id"):
            raise ValueError("Unknown pressure-trim selection")
        self.pressure_trim=pressure_trim
        if cone_angles not in ("source", "normalized"):
            raise ValueError("Unknown cone-angle selection")
        self.cone_angles=cone_angles
        if point_implicit not in POINT_IMPLICIT_POLICIES:
            raise ValueError("Unknown point-implicit treatment")
        self.point_implicit=point_implicit
        if position_bdf not in ('source','differences') or position_update not in ('source','combined') or position_form not in ('absolute','incremental'):
            raise ValueError('Unknown position arithmetic selection')
        self.position_bdf=position_bdf
        self.position_update=position_update
        self.position_form=position_form
        if pressure_balance not in ('source','sum64','pair64','gradient64') or geometry_rounding not in ('source','float32'):
            raise ValueError('Unknown precision diagnostic policy')
        self.pressure_balance=pressure_balance
        self.geometry_rounding=geometry_rounding
        if field_rounding not in ('source','pressure32','velocity32','fields32'):raise ValueError('Unknown field-rounding diagnostic')
        self.field_rounding=field_rounding
        self.lastTraversal=None

    def solve(self, problem, x0, v0, p0, verbose=False):
        from ....native import backend
        if backend()=='native' and self.pressure_balance!='source':
            raise NotImplementedError('Native ACSPH pressure-rounding diagnostics are not implemented')
        if self.stage_observer is not None and getattr(problem.schemeConfig,'cudaGraph',False):
            raise ValueError('Read-only stage observation requires eager diagnostic execution')
        if problem.positionOrigin is not None:
            raise ValueError('Reference entry must carry physical world coordinates')
        if bool(problem.schemeConfig.acParams.incrementalPositions)!=(self.position_form=='incremental'):
            raise ValueError('Position form must agree with the declared incremental configuration')
        if (self.geometry_rounding=='float32' or self.field_rounding!='source') and x0.dtype!=torch.float64:
            raise ValueError('FP32 geometry-rounding diagnostic requires FP64 arithmetic')
        workspace=SolveWorkspace.from_problem(problem,x0)
        scale=self.coverage.initial_scale
        expand_bounce=False
        for attempt in range(self.coverage.max_attempts):
            try:
                result=self.solve_trial(problem,x0,v0,p0,workspace=workspace,
                    candidate_scale=scale,expand_bounce=expand_bounce,verbose=verbose)
                problem.schemeConfig._dyngpusphSolveDiagnostics.update(
                    coverageAttempts=attempt+1,candidateScale=scale,explicitConeCells=True)
                return result
            except RuntimeError as error:
                if not str(error).startswith('Reference solve exceeded certified candidate motion:'):
                    raise
                motion=dict(problem.schemeConfig._dyngpusphMotionDiagnostics)
                displacement=motion['maximumMotion']
                if not math.isfinite(displacement) or attempt+1>=self.coverage.max_attempts:
                    raise
                R=float(problem.state.supports.min())
                proposed=max(scale*1.5,(R+2*1.25*displacement)/(R*float(problem.config.verletScale)))
                if proposed>self.coverage.max_scale:
                    raise RuntimeError(f'Coverage widening would require scale{proposed:.6g}>{self.coverage.max_scale}; original: {error}') from error
                record=dict(unix=time.time(),attempt=attempt+1,oldScale=scale,newScale=proposed,
                    motion=motion,reason=str(error),policy='Discard unaccepted physical trial; same dt, BDF history, source frozen cells, wall normals and inputs; widen candidate lists then recapture.')
                with (self.output/'coverage-rebuilds.jsonl').open('a') as f:
                    f.write(json.dumps(record)+'\n')
                print('COVERAGE REBUILD',json.dumps(record),flush=True)
                scale=proposed
                expand_bounce=True
                problem.schemeConfig._dyngpusphGraphValidated=False

    def source_bdf(self,problem,x,v):
        xp,xpp,vp,vpp=problem.history
        def rate(a,b,c):
            return arithmetic.launch(arithmetic._bdf,[a,b,c,*problem.bdf],torch.empty_like(a))
        if problem.positionOrigin is not None:
            dx=arithmetic.launch(arithmetic._bdf_increment,[x,problem.previousPositionStep,problem.bdf[0],problem.bdf[2]],torch.empty_like(x))
        elif self.position_bdf=='differences':
            dx=arithmetic.launch(arithmetic._bdf_differences,[x,xp,xpp,problem.bdf[0],problem.bdf[2]],torch.empty_like(x))
        else:dx=rate(x,xp,xpp)
        # Keep source velocity arithmetic fixed in every position-only control.
        return dx,rate(v,vp,vpp)

    def residual_metrics(self,workspace,position_residual,pressure_residual,velocities,fluid_index,n,dt,rho0,c0,trim=False):
        """Native 1/N norms, always also report full untrimmed diagnostics."""
        vmax=velocities.index_select(0,fluid_index).double().square().sum(-1).max().sqrt().clamp(1e-5,.1*c0)
        v2=position_residual.index_select(0,fluid_index).double().square().sum(-1)
        p2=pressure_residual.index_select(0,fluid_index).double().square()
        if trim:
            count=min(n,int(.95*n+.5))
            v2=torch.sort(v2).values[:count];p2=torch.sort(p2).values[:count]
        else:count=n
        if trim:
            # Q2: pressure residuals and fluid_index share accepted particle
            # storage. The source sorted-mask index intentionally remains the
            # default for historical replay/equivalence controls.
            pressure_index=fluid_index if self.pressure_trim=="stable-id" else workspace.pressure_index
            p2=pressure_residual.index_select(0,pressure_index).double().square().sort().values[:count]
        return torch.stack((torch.log10(v2.sum().sqrt()/(count*vmax)),
            torch.log10(p2.sum().sqrt()/count*dt/(rho0*.01*c0*c0))))


    def iteration(self,problem,x,v,p,prior_lambda,prior_normal,prior_edges,frozen_switch,*,warmup,initialize_switch,
                  cell_positions,adjacency,workspace,track_motion=False):
        """Pure tensor map: every evolving surface/sensor field is an input/output.

        Graph validation therefore qualifies the same auxiliary state consumed by
        the next iteration and remap; there are no Python stage-counter side effects.
        """
        from warpSPH.modules.artificialCompressible.dualTime import positionCoordinates
        dt=problem.dtau*problem.schemeConfig.acParams.dtOverDtau
        dtau=problem.dtau/(2 if warmup else 1)
        beta=.75*(problem.state.supports/2)/dtau
        prior_shift=getattr(problem.schemeConfig,'_dyngpusphShiftBDF',torch.zeros_like(v))
        dx_bdf,dv_bdf=self.source_bdf(problem,x,v)
        if self.shift_history=="source":
            dx_bdf=dx_bdf-prior_shift
        slopes=[[],[],[]];tab=problem.tableau
        stages=3
        lam,norm,edges=prior_lambda,prior_normal,prior_edges
        switch=frozen_switch
        pressure_grad=pressure_lap=None
        frozen_diffusion=None
        factors,final_factors=point_implicit_factors(tab,dtau,dt,problem.bdf[0],self.point_implicit)
        motion=x.new_zeros(()) if track_motion else None
        from ....native import backend
        preselected_native=backend()=='native' and workspace.traversal is not None
        precision=lambda *stages: ({"compute_precision":"float64"} if self.native_precision_stage in stages else {})
        moment_precision=precision("surface","moments","reconstruction")
        if self.native_precision_stage in ("moments","reconstruction"):
            moment_precision["promote_channels"]="surface" if self.native_precision_stage=="moments" else "pressure"
        if self.native_normal_sum!="source":moment_precision["normal_sum"]=self.native_normal_sum
        for s in range(stages):
            xs,vs,ps=x,v,p
            for l in range(s):
                a=float(tab.a[s,l])*factors[s]
                if a:
                    xs=arithmetic.rk(xs,slopes[0][l],factors[s]*dtau*float(tab.a[s,l]))
                    vs=arithmetic.rk(vs,slopes[1][l],factors[s]*dtau*float(tab.a[s,l]))
                    ps=arithmetic.rk(ps,slopes[2][l],factors[s]*dtau*float(tab.a[s,l]))
                    if self.field_rounding in ('pressure32','fields32'):ps=ps.float().double()
                    if self.field_rounding in ('velocity32','fields32'):vs=vs.float().double()
            if self.geometry_rounding=='source':coords=positionCoordinates(problem,xs)
            else:
                from .precision import geometry_coordinates
                coords=geometry_coordinates(problem,xs,self.geometry_rounding)
            if track_motion:
                motion=torch.maximum(motion,(coords-cell_positions).norm(dim=-1).max())
            view=workingState(problem.state,coords,vs,ps)
            # Live mode uses the certified candidate superset and physical
            # cutoff directly, with no additional source-cell rejection.
            membership_positions=None if self.cell_membership=="live" else cell_positions
            stage_adjacency=(workspace.traversal.select(coords,view.supports,view.kinds,cell_positions,
                source_cells=self.cell_membership=="source")
                if workspace.traversal is not None else adjacency)
            # Native compaction has already applied this exact frozen-cell
            # predicate, preserving order and duplicates. Avoid its four floor
            # divisions again in each closure/moment/residual interaction.
            # Keep explicit frozen cells for the separate cone classification.
            pair_membership_positions=None if preselected_native else membership_positions
            # Native closes walls before refreshing stage-zero lambda/raw flags.
            if self.stage_observer is not None:
                closure_lambda,closure_edges=lam,edges
            closed,wall_normal,average,divF,lapV=ops.closures(view,problem.config,stage_adjacency,
                lam,edges,problem.bodyForce,cell_positions=pair_membership_positions,stable_distance=self.stable_distance,**precision("closures"))
            if self.field_rounding in ('pressure32','fields32'):closed=closed.float().double()
            view.pressures=closed
            if s==0:
                lam,norm,pressure_grad,pressure_lap=ops.moments(view,problem.config,stage_adjacency,cell_positions=pair_membership_positions,stable_distance=self.stable_distance,**moment_precision)
                norm=torch.where((view.kinds==1)[:,None],wall_normal,norm)
                edges=raw_surface(view,problem.config,stage_adjacency,lam,norm,cell_positions=cell_positions,normalized_angles=self.cone_angles=="normalized",source_cells=self.cell_membership=="source",stable_distance=self.stable_distance,**precision("surface","cone"))
            terms=ops.residual_terms(view,problem.config,stage_adjacency,wall_normal,average,divF,lapV,
                pressure_grad,pressure_lap,edges,
                frozen_switch=None if initialize_switch and s==0 else switch,cell_positions=pair_membership_positions,stable_distance=self.stable_distance,**precision("residual"))
            edges=terms[9]
            if initialize_switch and s==0:switch=terms[8]
            if s==0:
                frozen_diffusion=(.1*view.supports/2*beta)*terms[7]*diffusionTaper(lam)
            rP=-beta.square()*view.densities*terms[0]+frozen_diffusion
            acoustic=(beta*view.supports/2)[:,None]*terms[3] if self.acoustic_damping else torch.zeros_like(vs)
            if self.pressure_balance=='source':
                rV=terms[1]+problem.nu[:,None]*terms[2]+problem.bodyForce+acoustic+ops.momentum_jst(view,terms,lapV,beta)
            else:
                from .precision import pressure_balance
                balanced=pressure_balance(view,problem.config,stage_adjacency,problem.bodyForce,
                    self.pressure_balance,cell_positions=membership_positions,stable_distance=self.stable_distance)
                rV=balanced+problem.nu[:,None]*terms[2]+acoustic+ops.momentum_jst(view,terms,lapV,beta)
            vposition=bounceVelocities(problem.bounce,coords,vs)
            kx=torch.where(problem.fluidRows,vposition-dx_bdf,0.)
            kv=torch.where(problem.fluidRows,rV-dv_bdf,0.)
            kp=torch.where(problem.fluid,rP,0.)
            if s==0 and self.capture_stage_zero:self.stage_zero=(kx,kv,kp)
            if self.stage_observer is not None:
                # Read-only diagnostics own their copies. Never run host observers
                # during graph capture; ordinary execution has no observer.
                self.stage_observer(problem=problem,stage=s,positions=coords,
                    velocities=vs,input_pressures=ps,closed_pressures=closed,
                    closure_lambda=closure_lambda,closure_edges=closure_edges,
                    lambdas=lam,normals=norm,edges=edges,
                    wall_normals=wall_normal,wall_average=average,
                    fluid_divergence=divF,velocity_laplacian=lapV,
                    pressure_gradient=pressure_grad,pressure_laplacian=pressure_lap,
                    terms=terms,beta=beta,frozen_diffusion=frozen_diffusion,
                    slopes=(kx,kv,kp),adjacency=stage_adjacency)
            slopes[0].append(kx);slopes[1].append(kv);slopes[2].append(kp)
        xN,vN,pN=x,v,p
        for s in range(stages):
            b=float(tab.b[s])*factors[s]
            if self.position_update=='source':
                xN=arithmetic.rk(xN,slopes[0][s],final_factors[s]*dtau*float(tab.b[s]))
            vN=arithmetic.rk(vN,slopes[1][s],final_factors[s]*dtau*float(tab.b[s]))
            pN=arithmetic.rk(pN,slopes[2][s],final_factors[s]*dtau*float(tab.b[s]))
            if self.field_rounding in ('pressure32','fields32'):pN=pN.float().double()
            if self.field_rounding in ('velocity32','fields32'):vN=vN.float().double()
        if self.position_update=='combined':
            xN=arithmetic.rk_three(x,slopes[0],[final_factors[s]*dtau*float(tab.b[s]) for s in range(stages)])
        # Native writes the last-stage closure into accepted P_np1, without a wall
        # pressure increment. Preserve it for the external Taylor remap.
        pN=torch.where(problem.state.kinds==1,closed,pN)
        with record_function('[ACSPH] residual reductions'):
            metric=self.residual_metrics(workspace,slopes[0][-1],slopes[2][-1],vN,problem.fluidIndex,problem.nFluid,
                dt,float(problem.schemeConfig.fluid.restDensity),float(problem.schemeConfig.fluid.fixedSoundSpeed))
        # T8 changes only the position-row stopping sample. RK updates and the
        # original last-stage pressure gate remain fixed. Both metrics are kept.
        position_sample=slopes[0][-1]
        source_metric=None
        if self.convergence_sample=="combined-position":
            source_metric=metric
            dx_check,_=self.source_bdf(problem,xN,vN)
            if self.shift_history=="source":
                dx_check=dx_check-getattr(problem.schemeConfig,'_dyngpusphShiftBDF',torch.zeros_like(vN))
            position_sample=torch.where(problem.fluidRows,
                bounceVelocities(problem.bounce,positionCoordinates(problem,xN),vN)-dx_check,0.)
            metric=self.residual_metrics(workspace,position_sample,slopes[2][-1],vN,
                problem.fluidIndex,problem.nFluid,dt,
                float(problem.schemeConfig.fluid.restDensity),float(problem.schemeConfig.fluid.fixedSoundSpeed))
        out=(xN,vN,pN,lam,norm,edges,switch,metric,position_sample,slopes[2][-1])
        if track_motion:
            motion=torch.maximum(motion,(positionCoordinates(problem,xN)-cell_positions).norm(dim=-1).max())
            out=(*out,motion)
        if source_metric is not None:return (*out,source_metric)
        return out


    def solve_trial(self,problem,x0,v0,p0,*,workspace,candidate_scale,expand_bounce,verbose=False):
        from warpSPH.modules.artificialCompressible.dualTime import DualTimeResult,positionCoordinates
        from warpSPH.utils.cudaGraph import GraphedTensorFunction
        validate(problem)
        scheme=problem.schemeConfig;ac=scheme.acParams
        # Rebuild once per physical step. The actual CSR cutoff includes the
        # configured Verlet margin; certify every RK geometry against that list.
        search=copy.copy(problem.state);search.supports=candidate_scale*search.supports
        with record_function('[ACSPH] candidate build'):
            adjacency=buildVerletList(search,problem.config.domain,verletScale=problem.config.verletScale,
                supportMode=SupportScheme.Gather,verbose=False,**neighborSearchOptions(problem.config))
        if self.capture_first_iteration:self.diagnostic_candidate=adjacency
        if self.compact:
            if BACKEND=='native':
                from ..native.nt_runtime import StageTraversal
            else:
                from .traversal import StageTraversal
            workspace.traversal=StageTraversal(adjacency)
            adjacency=workspace.traversal.candidate
            self.lastTraversal=workspace.traversal
        cells=x0.clone()
        support=float(problem.state.supports.min())
        bounce_cutoff=None
        if problem.bounce is not None:
            old=problem.adjacency
            drift=(cells-old.queryPositions).norm(dim=-1) if old.queryPositions is not None else torch.zeros_like(p0)
            fluid_drift=float(drift[problem.state.kinds==0].max())
            wall_drift=float(drift[problem.state.kinds==1].max()) if bool((problem.state.kinds==1).any()) else 0.
            bounce_cutoff=float(old.querySupports.min())-fluid_drift-wall_drift
        if expand_bounce and problem.bounce is not None:
            pi,pj=(a.long() for a in adjacency.livePairs())
            keep=(problem.state.kinds[pi]==0)&(problem.state.kinds[pj]==1)
            problem=replace(problem,bounce=replace(problem.bounce,pi=pi[keep],pj=pj[keep]))
            bounce_cutoff=float(adjacency.querySupports.min())
        budget=referenceMotionBudget(support,float(adjacency.querySupports.min()),
            bounceCutoff=bounce_cutoff,dx=float(problem.config.dx))
        budget=replace(budget,cone=math.inf)
        x,v,p=x0,v0,p0
        if ac.incrementalPositions:
            low=problem.positionLow if problem.positionLow is not None else torch.zeros_like(x0)
            previous=problem.previousPositionStep
            if previous is None:previous=problem.history[0]-problem.history[1]
            problem=replace(problem,positionOrigin=x0,positionLow=low,previousPositionStep=previous)
            x=torch.zeros_like(x0)
        previous=getattr(scheme,'_dyngpusphSurface',None)
        if previous is None:
            # cudaMemset(isurf,1) gives a tiny positive double, effectively zero;
            # wall lambda is set to one by the first moment pass.
            lam=torch.zeros_like(p);norm=torch.zeros_like(v);edges=torch.zeros_like(p)
        else:lam,norm,edges=previous
        switch=torch.zeros_like(p)
        if self.capture_iteration_states:self.iteration_states=[]
        graphs=[];graph=None;history=[];trimmed=False;reason='iteration-cap';maximum_motion=0.
        def normal(*state):
            return self.iteration(problem,*state,warmup=False,initialize_switch=False,cell_positions=cells,adjacency=adjacency,workspace=workspace,track_motion=True)
        for m in range(ac.maxPseudoIterations):
            inputs=(x,v,p,lam,norm,edges,switch)
            if m<3:
                with record_function('[ACSPH] physical warmup'):
                    out=self.iteration(problem,*inputs,warmup=m<2,initialize_switch=m==0,cell_positions=cells,adjacency=adjacency,workspace=workspace,track_motion=True)
            else:
                if graph is None and getattr(scheme,'cudaGraph',False) and x.is_cuda and getattr(scheme,'_acsphGraphDisabled',None) is None:
                    graph=GraphedTensorFunction(normal,'dynGPUSPH reference pseudo-iteration',
                        validate=not getattr(scheme,'_dyngpusphGraphValidated',False));graphs.append(graph)
                with record_function('[ACSPH] capture or replay' if graph is not None else '[ACSPH] eager iteration'):
                    out=graph(*inputs) if graph is not None else normal(*inputs)
                if graph is not None:
                    if graph.disabled is not None:scheme._acsphGraphDisabled=graph.disabled
                    else:scheme._dyngpusphGraphValidated=True
            if self.capture_iteration_states:self.iteration_states.append((inputs,out))
            if m==0 and self.capture_first_iteration:self.first_iteration=out
            x,v,p,lam,norm,edges,switch,metric,last_position,last_pressure,motion=out[:11]
            # Share the existing convergence read; motion tracking stays graphable.
            observed=(metric,motion.reshape(1).to(metric.dtype))
            if self.convergence_sample=="combined-position":observed=(*observed,out[11])
            with record_function('[ACSPH] convergence read'):
                values=torch.cat(observed).detach().cpu().tolist()
            full=values[:2];maximum_motion=max(maximum_motion,values[2])
            scheme._dyngpusphMotionDiagnostics=dict(maximumMotion=maximum_motion,
                limit=budget.limit,pairLimit=budget.pair,coneLimit=None,bounceLimit=budget.bounce,
                iteration=m+1)
            if not math.isfinite(values[2]) or maximum_motion>=budget.limit:
                if self.capture_coverage_failure:
                    # These are unaccepted trial fields, never restart state.
                    # Copy only after a guard has already fired; ordinary solves
                    # and every numerical decision above are unchanged.
                    payload=dict(schema='reference-unaccepted-trial-1',
                        step=getattr(scheme,'_dyngpusphSolveNumber',0)+1,
                        iteration=m+1,candidateScale=candidate_scale,
                        motion=dict(scheme._dyngpusphMotionDiagnostics),
                        fullResiduals=full,history=history,bdf=problem.bdf,positionForm=self.position_form,
                        dtau=problem.dtau,positions=positionCoordinates(problem,x).detach().cpu(),
                        positionUnknown=x.detach().cpu(),
                        positionOrigin=problem.positionOrigin.detach().cpu() if problem.positionOrigin is not None else None,
                        velocities=v.detach().cpu(),pressures=p.detach().cpu(),
                        frozenCells=cells.detach().cpu(),UIDs=problem.state.UIDs.detach().cpu(),
                        kinds=problem.state.kinds.detach().cpu(),masses=problem.state.masses.detach().cpu(),
                        inputPositions=x0.detach().cpu(),inputVelocities=v0.detach().cpu(),
                        inputPressures=p0.detach().cpu(),
                        positionResidual=last_position.detach().cpu(),pressureResidual=last_pressure.detach().cpu(),
                        lambdas=lam.detach().cpu(),normals=norm.detach().cpu(),edges=edges.detach().cpu())
                    torch.save(payload,self.output/f'unaccepted-step-{payload["step"]:06d}-scale-{candidate_scale:.6f}-iteration-{m+1:03d}.pt')
                raise RuntimeError(f'Reference solve exceeded certified candidate motion: '
                    f'{maximum_motion:.9g} m >= {budget.limit:.9g} m at iteration {m+1}')
            if any(math.isnan(value) or value == float('inf') for value in full):
                raise FloatingPointError('Nonfinite dynGPUSPH reference residual')
            checked=full
            if trimmed:
                checked=self.residual_metrics(workspace,last_position,last_pressure,v,problem.fluidIndex,problem.nFluid,
                    problem.dtau*ac.dtOverDtau,float(scheme.fluid.restDensity),float(scheme.fluid.fixedSoundSpeed),trim=True).cpu().tolist()
            history.append(dict(iteration=m+1,epsilonV=full[0],epsilonP=full[1],
                checkedV=checked[0],checkedP=checked[1],trimmed=trimmed))
            if self.convergence_sample=="combined-position":
                history[-1].update(sourceStageEpsilonV=values[3],sourceStageEpsilonP=values[4])
            if m+1>=ac.minPseudoIterations and checked[0]<ac.epsilonV and checked[1]<ac.epsilonV+1:
                reason='trimmed-residuals' if trimmed else 'full-residuals';break
            # Native plateau mechanism, retaining full diagnostics even after
            # selecting a trimmed norm. Pressure indexing is an explicit
            # experimental choice; full diagnostics always use actual fluid rows.
            if m>=5:
                recent=history[-5:]
                vr=[r['checkedV'] for r in recent];pr=[r['checkedP'] for r in recent]
                if all(math.isfinite(a) for a in vr+pr):
                    if max(vr)-min(vr)<.001*sum(map(abs,vr))/5:trimmed=True
                    if max(pr)-min(pr)<.0005*sum(map(abs,pr))/5 and checked[0]<ac.epsilonV:
                        reason='pressure-plateau';break
        # Optional observer retains the actual last-stage residuals, including
        # graph-replayed tensors; no recomputed or extra pseudo-iteration.
        if self.capture_last_iteration:
            self.last_inputs=inputs
            self.last_iteration=out
        scheme._dyngpusphSurface=(lam.detach(),norm.detach(),edges.detach())
        scheme._dyngpusphCellPositions=cells
        scheme._dyngpusphSolveDiagnostics=dict(iterations=m+1,epsilonV=full[0],epsilonP=full[1],
            checkedV=checked[0],checkedP=checked[1],exitReason=reason,trimmed=trimmed,
            graphCaptured=any(g.graph is not None for g in graphs),graphReplays=sum(g.replays for g in graphs),
            graphDisabled=getattr(scheme,'_acsphGraphDisabled',None),history=history)
        if self.convergence_sample=="combined-position":
            scheme._dyngpusphSolveDiagnostics.update(convergenceSample=self.convergence_sample,
                sourceStageEpsilonV=values[3],sourceStageEpsilonP=values[4])
        coordinates=positionCoordinates(problem,x)
        if problem.positionOrigin is not None:
            low=(problem.positionOrigin-coordinates)+(problem.positionLow+x)
            result=DualTimeResult(coordinates,v,p,m+1,full[0],x,low)
        else:result=DualTimeResult(coordinates,v,p,m+1,full[0])
        result.referenceFields=dict(velocities=v,pressures=p,lambdas=lam,normals=norm,edges=edges)
        result.epsilonP=full[1];result.exitReason=reason
        return result
