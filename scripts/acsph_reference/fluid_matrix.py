"""Explicit cross-case qualification of the promising matched ACSPH variant.

The periodic extension is experimental and requires live physical neighbors.
It does not alter the frozen Lobovsky execution or generic ACSPH defaults.
"""
from dataclasses import fields
from pathlib import Path
import json
import math

VARIANT = dict(remap_count='single', shift_count='single', cohesion_angles='validated',
               shift_history='relabel', cell_membership='live', pressure_trim='stable-id',
               cone_angles='source', projection_clamp='source', point_implicit='source',
               shift_cache='source')


def make_plan(classic_plan):
    plan = classic_plan(('artificialCompressible',))
    plan.update(profile='acsph-promising', version=10,
        candidate=VARIANT, shifting='Explicitly active in every runnable row, including periodic and hydrostatic controls; generic case shift-off choices are superseded by this scheme qualification.', qualification='New combined variant: completion, stability, convergence and accuracy are separate verdicts. No outcome-driven tuning.',
        periodic_extension='Explicit opt-in; minimum-image pair operators; translate accepted positions and both BDF position histories by the same image offset; no periodic CSR compaction.')
    for row in plan['rows']:
        row['acsph_variant'] = dict(VARIANT)
        row['qualification_stop_policy']=dict(startupSteps=30,consecutivePostStartupCaps=50)
        row['spec'].update(device='cuda', adaptiveDt=True, pipelineOutputs=False,
                           minDt=1e-5, maxDt=.01)
        row['notes'] = 'Promising combined port, FP32; BDF2/SSPRK3; velocity/pressure targets -5.5/-4.5; source point coefficient, cone and projection; case geometry/viscosity/endpoints retained.'
        if row['boundary']=='analytic':
            row['skip']='Matched port has no qualified analytic-wall or rotating-wall closure; not executed as another scheme.'
    return plan



class DiagnosticExecution:
    """Observe declared solves without replacing their numerical implementation."""
    def __init__(self, options, steps, *, offset=0, trace_phases=False):
        self.options=options
        self.steps=frozenset(steps)
        self.count=offset
        self.trace_phases=trace_phases

    def __getattr__(self, name):
        return getattr(self.options,name)

    def solve(self, problem, x0, v0, p0, verbose=False):
        self.count+=1
        payload=None
        if self.count in self.steps:
            from acsph_reference.diagnostic_state import solve_payload,map_tensors
            payload=solve_payload(problem,x0,v0,p0)
            delattr(payload['problem'].schemeConfig,'_dyngpusphExecution')
            payload=map_tensors(payload,device='cpu')
        if self.trace_phases:
            import torch
            f=problem.state.kinds==0
            energy=lambda v:float((.5*problem.state.masses[f].double()*v[f].double().square().sum(-1)).sum())
            before=energy(v0)
        result=self.options.solve(problem,x0,v0,p0,verbose)
        if self.trace_phases:
            self.phase_energy=dict(step=self.count,preSolve=before,postSolve=energy(result.velocities))
        if payload is not None:
            import torch
            payload['result']=map_tensors(result,device='cpu')
            payload['diagnostics']=dict(problem.schemeConfig._dyngpusphSolveDiagnostics)
            torch.save(payload,self.options.output/f'solve-capture-{self.count:06d}.pt')
        return result


def wrap_histories(system, domain, *, policy='source'):
    """Change periodic coordinate image consistently at an accepted boundary."""
    import torch
    if policy not in ('source','compensated'):
        raise ValueError('Unknown periodic wrap policy')
    x = system.state.positions
    span = domain.max-domain.min
    outside=domain.periodic & ((x<domain.min) | (x>=domain.max))
    wrapped = torch.where(outside, torch.remainder(x-domain.min,span)+domain.min,x)
    offset = wrapped-x
    if policy=='compensated':
        # Use a genuine box translation, rather than the rounded difference
        # between the remainder-based image and x. Only single-image crossings
        # are qualified: multiplying the span by arbitrary integers would need
        # its own product-error accounting.
        images=torch.round(offset/span)
        if bool((images.abs()>1).any()):
            raise ValueError('Compensated periodic wrap requires single-image crossings')
        offset=images*span
        def two_sum(a,b):
            high=a+b
            virtual_b=high-a
            low=(a-(high-virtual_b))+(b-virtual_b)
            return high,low
        high,error=two_sum(x,offset)
        low=getattr(system,'positionLow',None)
        if low is None:
            raise ValueError('Compensated periodic wrap requires incremental position history')
        total_low=low+error
        high,new_low=two_sum(high,total_low)
        system.state.positions=torch.where(outside,high,x)
        system.positionLow=torch.where(outside,new_low,low)
    else:
        system.state.positions = wrapped
    for name in ('positionsPrev','positionsPrev2'):
        value = getattr(system,name,None)
        if value is not None:
            setattr(system,name,value+offset)


def matched_viscosity(row):
    """Explicit native coefficient; absent rows keep historical matrix behavior."""
    control=row.get('acsph_viscosity')
    if control is None:return None
    required={'physicalNu','alpha','h','soundSpeed','effectiveNu'}
    if set(control)!=required:raise ValueError('Explicit matched viscosity needs physicalNu/alpha/h/soundSpeed/effectiveNu')
    values={k:float(v) for k,v in control.items()}
    if not all(math.isfinite(v) for v in values.values()) or min(values.values())<0 or values['h']<=0:
        raise ValueError('Invalid explicit matched viscosity')
    expected=max(values['physicalNu'],values['alpha']*values['h']*values['soundSpeed']/8)
    if not math.isclose(values['effectiveNu'],expected,rel_tol=1e-12,abs_tol=0.):
        raise ValueError('Declared matched viscosity differs from native effective coefficient')
    return values


def configure(ctx, row, out):
    from warpSPHCore import sphKernel_xi
    from warpSPH.configurations.moduleConfigurations.shifting import ShiftingScheme,ShiftingProjectionScheme
    from warpSPH.modules.artificialCompressible.referenceExecution import ExecutionOptions
    sc=ctx.schemeConfig; p=sc.acParams
    periodic=bool(ctx.config.domain.periodic.any())
    from warpSPH.native import backend
    neighbor_backend=row.get('acsph_neighbor_backend',backend())
    if neighbor_backend not in ('warp','native'):
        raise ValueError('ACSPH neighbor backend must be warp or native')
    ctx.config.compute.neighborBackend=neighbor_backend
    p.referenceModel='dyngpusph-static-2d'; p.incrementalPositions=row['acsph_variant'].get('position_form','absolute')=='incremental'
    p.rkStages=3; p.cflTau=.75*float(sphKernel_xi(ctx.config.kernel.value,2))/2
    p.cflT=.4; p.dtOverDtau=2.; p.epsilonV=-5.5
    p.maxPseudoIterations=200; p.minPseudoIterations=1; p.convergenceCheckSchedule='every'
    p.referenceSoundSpeedForViscosity=None
    viscosity=matched_viscosity(row)
    if viscosity is not None:
        p.nu=viscosity['effectiveNu']
        # The declared c0 is a physical comparison input. Do not rederive it
        # from a unit-normalized FP32 noise field whose max can round below 1.
        p.uChar=viscosity['soundSpeed']/10

    p.cavitationProjection='off'; p.isolatedZeroPressure=False; p.bdfShiftCorrection=False
    p.wallBounceBack=row['boundary']=='particles'; p.wallBounceTarget='position'; p.wallBounceRamp=.5
    p.wallPressureEdgeRelax='lambda'; p.diffusionLambdaTaper=True; p.redetectSurfacePerIteration=True
    sc.noPenetrationShift=False; sc.dt_accelerationConstraint=False
    sc.shiftProperties.active=True
    sc.shiftProperties.scheme=ShiftingScheme.michel2022
    sc.shiftProperties.projectionScheme=ShiftingProjectionScheme.michel2022
    sc._dyngpusphShiftPairMultiplicity=3
    diagnostic=row.get('acsph_diagnostic',{})
    unknown=set(diagnostic)-{'capture_steps','shift_active','wall_bounce_ramp','trace_phases'}
    if unknown:raise ValueError(f'Unknown ACSPH diagnostic controls: {sorted(unknown)}')
    if 'shift_active' in diagnostic:sc.shiftProperties.active=bool(diagnostic['shift_active'])
    if 'wall_bounce_ramp' in diagnostic:p.wallBounceRamp=float(diagnostic['wall_bounce_ramp'])
    options=ExecutionOptions(Path(out), compact=not periodic,
        allow_periodic=periodic, capture_coverage_failure=True, **row['acsph_variant'])
    steps=diagnostic.get('capture_steps',[])
    trace=diagnostic.get('trace_phases',False)
    offset=int(row.get('spec',{}).get('resumeStepOffset',0))
    sc._dyngpusphExecution=DiagnosticExecution(options,steps,offset=offset,trace_phases=trace) if steps or trace else options


def validate_restart(saved, row, dtype):
    """A same-policy complete restart, never a precision/model promotion."""
    if saved.get('schema')!='reference-motion-1' or 'matrixRow' not in saved:
        raise ValueError('Complete matrix reference-motion-1 checkpoint required')
    source=saved['matrixRow']
    for key in ('case','scheme','boundary','precision','params','scheme_settings','acsph_variant','qualification_stop_policy','acsph_viscosity','acsph_neighbor_backend','acsph_initial_fields','acsph_wrap'):
        if source.get(key)!=row.get(key):raise ValueError(f'Restart changes {key}')
    clean=lambda spec:{k:v for k,v in spec.items() if k not in ('resumeStepOffset','nSteps')}
    if clean(source['spec'])!=clean(row['spec']):raise ValueError('Restart changes case specification')
    physical=lambda diag:{k:v for k,v in diag.items() if k not in ('capture_steps','trace_phases')}
    if physical(source.get('acsph_diagnostic',{}))!=physical(row.get('acsph_diagnostic',{})):
        raise ValueError('Restart changes physical diagnostic controls')
    if int(row['spec'].get('resumeStepOffset',0))!=saved['step']:
        raise ValueError('Restart absolute step offset differs from checkpoint')
    if saved['system']['state'].positions.dtype!=dtype:raise ValueError('Restart precision differs')
    required={'state','adjacency','domain','t','positionsPrev','positionsPrev2','velocitiesPrev','velocitiesPrev2','dtPrev','positionLow','positionStep'}
    if not required.issubset(saved['system']):raise ValueError('Restart is missing complete histories')
    if row['acsph_variant'].get('position_form')=='incremental' and any(saved['system'][k] is None for k in ('positionLow','positionStep')):
        raise ValueError('Compensated restart is missing low coordinate/displacement history')
    if saved['clock'].get('policy')!='adaptive' or saved['clock']['nextDt']<=0:
        raise ValueError('Restart requires a nonterminal saved adaptive clock')


def restore_forcing(ctx, saved):
    """Restore time-dependent case inputs before the first restarted RHS."""
    import torch
    from warpSPH.configurations.moduleConfigurations.gravity import GravityType
    record=saved.get('resolvedScheme',{}).get('gravityConfig')
    if record is None:
        raise ValueError('Complete restart is missing gravity configuration')
    gravity=ctx.schemeConfig.gravityConfig
    gravity.active=record['active']
    gravity.type=GravityType[record['type']]
    gravity.magnitude=record['magnitude']
    for name in ('direction','origin'):
        target=getattr(gravity,name)
        value=torch.as_tensor(record[name],device=ctx.config.device,dtype=ctx.config.dtype)
        if isinstance(target,torch.Tensor) and target.shape==value.shape:
            target.copy_(value)
        else:
            setattr(gravity,name,value)
    ctx.scratch.update(saved.get('caseScratch',{}))
    # Legacy complete checkpoints already store the gravity input, but predate
    # the scalar diagnostic export. Reconstruct only that diagnostic from the
    # unchanged case table; the RHS uses the exact saved direction above.
    if saved['matrixRow']['case']=='sloshingTank' and 'rollAngle' not in saved.get('caseScratch',{}):
        from warpSPH.cases.freeSurface.sloshingTank import _rollAngle
        ctx.scratch['rollAngle']=_rollAngle(ctx,float(saved['system']['t']))


def initialize(ctx, system, row, out):
    import torch
    if row.get('acsph_initial_fields') and not row.get('acsph_restart'):
        from .initial_fields import initialize_fields
        initialize_fields(ctx,system,row['acsph_initial_fields'],row['case'],out)
    sc=ctx.schemeConfig; p=sc.acParams
    expected_shift=row.get('acsph_diagnostic',{}).get('shift_active',True)
    if bool(sc.shiftProperties.active)!=expected_shift:
        raise RuntimeError('ACSPH shift state differs from declared matrix/diagnostic control')
    # The reference metric needs an explicit reference velocity/c0 on every case.
    u=p.uChar if p.uChar is not None else getattr(ctx,'velocityScale',None)
    u=float(u or 1.)
    sc.fluid.fixedSoundSpeed=10*u; p.uChar=u
    viscosity=matched_viscosity(row)
    if viscosity is not None:
        half_support=system.state.supports/2
        if not bool((half_support==half_support[0]).all()) or not math.isclose(float(half_support[0]),viscosity['h'],rel_tol=1e-7):
            raise ValueError('Actual initial support differs from declared matched viscosity')
        if not math.isclose(10*u,viscosity['soundSpeed'],rel_tol=1e-12) or p.nu!=viscosity['effectiveNu']:
            raise ValueError(f'Actual c0/viscosity differs from declared matched viscosity: c0={10*u:.17g}, nu={p.nu:.17g}; declared c0={viscosity["soundSpeed"]:.17g}, nu={viscosity["effectiveNu"]:.17g}')

    ctx.scratch['acsphMatrixSystem']=system
    ctx.scratch['acsphMatrixInitialKE']=float((.5*system.state.masses[system.state.kinds==0].double()*system.state.velocities[system.state.kinds==0].double().square().sum(-1)).sum())
    from warpSPH.native import backend
    (Path(out)/'variant.json').write_text(json.dumps(dict(options=row['acsph_variant'],
        executionBackend=backend(),neighborBackend=ctx.config.compute.neighborBackend,
        periodicExtension=bool(ctx.config.domain.periodic.any()),
        referenceVelocity=u, referenceSoundSpeed=10*u, nu=float(p.nu), matchedViscosity=viscosity,
        cflT=p.cflT, dtOverDtau=p.dtOverDtau,
        epsilonV=p.epsilonV, pressureGate=p.epsilonV+1,
        initialDt=float(ctx.config.dt), minDt=float(ctx.config.minDt), maxDt=float(ctx.config.maxDt),
        startup='Ordinary case BDF1 then variable-step BDF2; no foreign Lobovsky history.',
        shiftActive=bool(sc.shiftProperties.active),wallBounceBack=bool(p.wallBounceBack),
        wallBounceRamp=float(p.wallBounceRamp),incrementalPositions=bool(p.incrementalPositions),diagnostic=row.get('acsph_diagnostic',{})),indent=2)+'\n')
    offset=0
    if row.get('acsph_restart'):
        from acsph_reference.diagnostic_state import map_tensors,tensor_fingerprints,load_checkpoint
        saved=load_checkpoint(row['acsph_restart'],map_location='cpu')
        validate_restart(saved,row,ctx.config.dtype)
        saved=map_tensors(saved,device=ctx.config.device)
        for name,value in saved['system'].items():setattr(system,name,value)
        ctx.config.domain=saved['configDomain']
        if len(sc.rigidBodies)!=len(saved['bodies']):raise ValueError('Restart body count differs')
        for body,record in zip(sc.rigidBodies,saved['bodies']):
            for name,value in record.items():setattr(body,name,value)
        for name,value in saved['schemeDynamic'].items():setattr(sc,name,value)
        sc._dyngpusphGraphValidated=False
        ctx.config.dt=saved['clock']['nextDt']
        ctx.scratch.update(saved.get('matrixControl',{}))
        restore_forcing(ctx,saved)
        offset=saved['step']
        # Older qualified checkpoints predate explicit guard-counter export.
        # This predecessor solve must have converged; capped histories require
        # their saved counter rather than guessing/resetting it.
        if not saved.get('matrixControl') and sc._dyngpusphSolveDiagnostics['exitReason']=='iteration-cap':
            raise ValueError('Capped restart requires complete guard counters')
        ctx.scratch['acsphMatrixSystem']=system
        equal=tensor_fingerprints(saved['system'])==tensor_fingerprints({k:getattr(system,k) for k in saved['system']})
        if not equal:raise RuntimeError('Restored tensor bits differ before first step')
        (Path(out)/'restart-restore.json').write_text(json.dumps(dict(passed=True,step=offset,time=float(system.t),allSystemTensorBits=equal,gravityConfigurationRestored=True,nextDt=float(ctx.config.dt)))+'\n')
    checkpoint(ctx,system,offset,row,out)


def checkpoint(ctx, system, step, row, out):
    if not row.get('output_policy', {}).get('completeCheckpoints', True):
        return
    import torch
    from acsph_reference.diagnostic_state import map_tensors
    sc=ctx.schemeConfig
    import copy
    parameters=copy.copy(sc)
    parameters.regions=[];parameters.rigidBodies=[]
    if hasattr(parameters,'_dyngpusphExecution'):delattr(parameters,'_dyngpusphExecution')
    from warpSPH.configurations.artificialCompressible import artificialCompressibleConfigToDict
    from warpSPH.configurations.simulationConfig import configurationToDict
    data=dict(resolvedScheme=artificialCompressibleConfigToDict(parameters),resolvedSimulation=configurationToDict(ctx.config),schema='reference-motion-1',step=step,experiments=row['acsph_variant'],
        matrixControl={k:ctx.scratch[k] for k in ('acsphMatrixInitialKE','acsphMatrixConsecutiveCaps') if k in ctx.scratch},
        caseScratch={k:ctx.scratch[k] for k in ('rollAngle',) if k in ctx.scratch},
        matrixRow=row, clock=dict(policy='adaptive',nextDt=float(ctx.config.dt)),
        system={name:getattr(system,name) for name in ('state','adjacency','domain','t',
            'positionsPrev','velocitiesPrev','positionsPrev2','velocitiesPrev2','dtPrev','positionStep','positionLow')},
        configDomain=ctx.config.domain,
        bodies=[{f.name:getattr(b,f.name) for f in fields(b) if not callable(getattr(b,f.name))} for b in sc.rigidBodies],
        schemeDynamic={k:v for k,v in vars(sc).items() if k.startswith(('_acsph','_dyngpusph')) and k!='_dyngpusphExecution'})
    target=Path(out)/f'checkpoint-{step:06d}.pt'; tmp=target.with_suffix('.pending')
    torch.save(map_tensors(data,device='cpu'),tmp);tmp.replace(target)
    print(f'MATRIX_COMPLETE_CHECKPOINT step={step} t={float(system.t):.12g}',flush=True)


def accepted(ctx, system, step, row, out):
    import torch
    if bool(ctx.config.domain.periodic.any()):
        wrap_histories(system,ctx.config.domain,policy=row.get('acsph_wrap','source'))
    shifted=hasattr(ctx.schemeConfig,'_dyngpusphShift')
    expected_shift=row.get('acsph_diagnostic',{}).get('shift_active',True)
    if shifted!=expected_shift:
        raise RuntimeError('Executed shift/remap differs from declared matrix/diagnostic control')
    d=dict(getattr(ctx.schemeConfig,'_dyngpusphSolveDiagnostics',{}))
    d['externalShiftRemapExecuted']=shifted
    d.update(step=step,t=float(system.t),dt=float(system.dtPrev))
    f=system.state.kinds==0
    ke=float((.5*system.state.masses[f].double()*system.state.velocities[f].double().square().sum(-1)).sum())
    d['kineticEnergy']=ke
    execution=ctx.schemeConfig._dyngpusphExecution
    if getattr(execution,'trace_phases',False):
        phase=dict(execution.phase_energy,t=float(system.t),postRemap=ke)
        phase.update(solveChange=phase['postSolve']-phase['preSolve'],remapChange=ke-phase['postSolve'])
        with (Path(out)/'phase-energy.jsonl').open('a') as handle:handle.write(json.dumps(phase)+'\n')
    with (Path(out)/'solver-history.jsonl').open('a') as handle:
        handle.write(json.dumps(d)+'\n')
    ctx.scratch['acsphMatrixAcceptedStep']=step
    ctx.scratch['acsphMatrixSystem']=system
    if step>row['qualification_stop_policy']['startupSteps']:
        count=ctx.scratch.get('acsphMatrixConsecutiveCaps',0)+1 if d['exitReason']=='iteration-cap' else 0
        ctx.scratch['acsphMatrixConsecutiveCaps']=count
    control=row.get('acsph_peak_control')
    if control:
        from acsph_reference.qualification_screen import QualificationScreen
        screen=ctx.scratch.get('acsphPeakScreen')
        if screen is None:
            screen=QualificationScreen([Path(control)])
            ctx.scratch['acsphPeakScreen']=screen
        speed=float(system.state.velocities[f].norm(dim=-1).max())
        within_reference=screen.times[0]<=float(system.t)<=screen.times[-1]
        detail=screen.check(float(system.t),speed,d['iterations'],d['exitReason'])
        if row.get('acsph_screen_overlap_only') and not within_reference:
            detail['flags']=[]
        selected=detail['flags'] if row.get('acsph_screen_iterations') else [flag for flag in detail['flags'] if flag=='paired peak speed']
        if selected:
            observe_only=row.get('acsph_screen_observe_only',False)
            first=Path(out)/('first-paired-flag.json' if observe_only else 'first-numerical-failure.json')
            if not first.exists():
                checkpoint(ctx,system,step,row,out)
                first.write_text(json.dumps(dict(reason='Paired numerical screening flag; retain state for review, not proof of blow-up',step=step,t=float(system.t),**detail),indent=2)+'\n')
            if not observe_only:
                raise RuntimeError('ACSPH paired numerical screening flag: '+', '.join(selected))
    if step>row['qualification_stop_policy']['startupSteps']:
        if count>=row['qualification_stop_policy']['consecutivePostStartupCaps']:
            checkpoint(ctx,system,step,row,out)
            first=Path(out)/'first-numerical-failure.json'
            first.write_text(json.dumps(dict(reason='Sustained nonconvergence: 50 consecutive capped solves after first30 startup steps',
                firstPostStartupCapStep=step-count+1,stopStep=step,t=float(system.t),epsilonV=d['epsilonV'],epsilonP=d['epsilonP'],
                checkedV=d['checkedV'],checkedP=d['checkedP']),indent=2)+'\n')
            raise RuntimeError('ACSPH matrix qualification failed: sustained post-startup iteration caps')
    # Observation times never alter dt: retain the first accepted complete
    # state crossing each requested time, including on same-policy restarts.
    crossed_time=any(float(system.t)-float(system.dtPrev)<float(t)<=float(system.t)
        for t in row.get('acsph_checkpoint_times',()))
    if crossed_time or step in (1,2,3,10,30) or step%500==0 or step in row.get('acsph_checkpoint_steps',()):
        checkpoint(ctx,system,step,row,out)
    # Preserve a decisive periodic-domain instability rather than wait for NaNs.
    initial=ctx.scratch['acsphMatrixInitialKE']
    if row['boundary']=='periodic' and initial>0 and ke>2*initial:
        checkpoint(ctx,system,step,row,out)
        (Path(out)/'first-numerical-failure.json').write_text(json.dumps(dict(
            reason='Unforced viscous periodic flow kinetic energy exceeds twice its initial value',
            step=step,t=float(system.t),kineticEnergy=ke,initialKineticEnergy=initial),indent=2)+'\n')
        raise RuntimeError('ACSPH matrix numerical instability: unforced periodic kinetic energy >2x initial')


def diagnostic(ctx, system, row):
    d=getattr(ctx.schemeConfig,'_dyngpusphSolveDiagnostics',{})
    result={key:d.get(value) for key,value in (
        ('acsphIterations','iterations'),('acsphEpsilonV','epsilonV'),('acsphEpsilonP','epsilonP'),
        ('acsphCheckedV','checkedV'),('acsphCheckedP','checkedP'),('acsphExitReason','exitReason'))}
    if row['test']=='tgv':
        import torch
        from warpSPH.cases.periodic.tgvWeaklyCompressible import wavenumber,phase
        x=system.state.positions; k=wavenumber(ctx); ph=phase(ctx)
        a=k*x[:,0]+ph; b=k*x[:,1]+ph
        exact=torch.stack((a.cos()*b.sin(),-a.sin()*b.cos()),-1)
        exact*=float(ctx.param('uMag'))*math.exp(-2*float(ctx.schemeConfig.acParams.nu)*k*k*float(system.t))
        result['tgvVelocityRelativeL2']=float((system.state.velocities-exact).norm()/exact.norm())
        pressure=-(float(ctx.schemeConfig.fluid.restDensity)*float(ctx.param('uMag'))**2/4)*(2*a).cos()
        pressure+=-(float(ctx.schemeConfig.fluid.restDensity)*float(ctx.param('uMag'))**2/4)*(2*b).cos()
        pressure*=math.exp(-4*float(ctx.schemeConfig.acParams.nu)*k*k*float(system.t))
        actual=system.state.pressures
        result['tgvPressureRelativeL2']=float(((actual-actual.mean())-(pressure-pressure.mean())).norm()/(pressure-pressure.mean()).norm())
    return result
