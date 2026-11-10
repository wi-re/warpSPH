#!/usr/bin/env python3
"""Bounded matched-port runs, defaulting to adaptive post-remap maximum speed.

Freezes/imports an explicit runtime; never rewrites or rebinds solver functions.
Uses ordinary VisPy/progress/watchdogs and native completed-step publication.
Restarts require the full reference-motion-1 checkpoint, not movie snapshots.
"""
from pathlib import Path
from dataclasses import fields, replace
import argparse, hashlib, json, math, os, sys, time


def validate_restart_execution(saved, backend, position_form, pair_distance):
    """A saved trajectory cannot silently switch arithmetic or representation."""
    if saved is None:
        return
    if saved.get('executionBackend','warp') != backend:
        raise ValueError('Restart execution backend differs; use fresh ICs for a native/Warp comparison')
    controls=saved.get('experiments',{})
    for key,value,default in [('positionForm',position_form,'absolute'),
                              ('pairDistance',pair_distance,'source')]:
        if controls.get(key,default)!=value:
            raise ValueError('Restart changes '+key+'; use fresh ICs for this experiment')

def main(*, accepted_observer=None):
    """Run the declared policy; an optional read-only observer sees accepted steps.

    The observer runs after controller/guard recording and checkpoint handling.
    It must not modify state, histories, the clock or numerical configuration.
    """
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runtime',type=Path,required=True)
    ap.add_argument('--reference',type=Path,required=True)
    ap.add_argument('--precision',choices=('float32','float64'),default='float32',
        help='Fresh original ICs use this precision; checkpoint promotion is rejected')
    ap.add_argument('--backend',choices=('warp','native'),default='warp',
        help='Explicit host/operator/neighbor backend; default preserves historical controls')
    ap.add_argument('--source-root',type=Path,
        help='Frozen common source root when dependency checkouts are siblings of --runtime')
    ap.add_argument('--position-form',choices=('absolute','incremental'),
        help='Fresh-IC position arithmetic experiment; inherit a complete restart choice')
    ap.add_argument('--pair-distance',choices=('source','stable-periodic'),
        help='Explicit pair displacement arithmetic; inherit a complete restart choice')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--label',help='Explicit local viewer label for a control or candidate')
    limit=ap.add_mutually_exclusive_group()
    limit.add_argument('--steps',type=int,help='Absolute accepted-step limit; defaults to 30')
    limit.add_argument('--t-limit',type=float,help='Physical end time; adaptive runs only')
    ap.add_argument('--clock-policy',choices=('adaptive','replay'),default='adaptive',
        help='adaptive: actual maximum remapped fluid speed; replay: historical performance control')
    ap.add_argument('--iteration-screen',choices=('stop','record'),default='stop',
        help='record logs iteration-cost deviations; new caps still stop')
    ap.add_argument('--peak-screen',choices=('stop','record'),default='stop',
        help='record logs repeated peak deviations while iteration/new-cap screening still stops')
    ap.add_argument('--screen-control',type=Path,nargs='+',help='Frozen control progress JSONL; use the two adjacent physical-time samples as the screening envelope')
    ap.add_argument('--shift-cache',choices=('source','decay'),default=None,
        help='DG-11: recompute the source shift derivative on inactive fluid rows; history frame is unchanged')
    ap.add_argument('--trace-energy',action='store_true',help='Read-only base/input/post-solve/accepted energy trace for a bounded event replay')
    ap.add_argument('--track-uid',type=int,help='Diagnostic only: read one particle before/after solve and after finalization')
    ap.add_argument('--checkpoint',type=Path)
    ap.add_argument('--first-entry',type=Path,help='Captured numerical problem at a phase-specific restart boundary')
    ap.add_argument('--compact',action='store_true')
    ap.add_argument('--cpu-profile',action='store_true',help='Bounded CPU operator/stage profile, up to100 accepted steps; throughput is instrumented')
    ap.add_argument('--capture-coverage-failure',action='store_true',help='Save unaccepted trial tensors only after a certified-motion guard fires; never a restart checkpoint')
    ap.add_argument('--cell-membership',choices=('source','live'),default=None,
        help='Q7 experiment: current stage/remap cell membership; unchanged certified candidate coverage and physical support')
    ap.add_argument('--shift-history',choices=('source','relabel'),default=None,
        help='Q4 experiment: relabel BDF position history using actual applied shift; fresh IC or same-frame complete restart only')
    ap.add_argument('--cohesion-angles',choices=('source','validated'),default=None,
        help='Q1b experiment: normalize finite cohesion-angle inputs; invalid directions veto cohesion; retain hard cutoff')
    ap.add_argument('--remap-count',choices=('source','single'),default=None,
        help='Q5 gradient-count-only experiment; keep diagonal Taylor form')
    ap.add_argument('--shift-count',choices=('source','single'),default=None,
        help='Q5 shift/average/collision counting experiment; independent of remap gradients')
    ap.add_argument('--point-implicit',choices=('source','source-3over2','source-bdf','row-source','row-implicit','none'),default=None,
        help='Q3 experiment: isolate literal/BDF coefficient, RK placement, their combination, or no scaling')
    ap.add_argument('--projection-clamp',choices=('source','distance'),default=None,
        help='Q1c experiment: correct source clamp argument order in surface projection')
    ap.add_argument('--cone-angles',choices=('source','normalized'),default=None,
        help='Q1a experiment: normalize finite cone directions, clamp acos and include exact alignment')
    ap.add_argument('--pressure-trim',choices=('source','stable-id'),default=None,
        help='Q2 experiment: correct fluid selection in trimmed pressure residuals; inherit saved choice on restart')
    ap.add_argument('--checkpoint-steps',type=int,nargs='*',default=[1,2,3,10,30,500,1000])
    ap.add_argument('--capture-steps',type=int,nargs='*',default=[1,2,3,30])
    args=ap.parse_args()
    if args.steps is None and args.t_limit is None:args.steps=30
    if args.steps is not None and args.steps<1:ap.error('--steps must be positive')
    if args.t_limit is not None and (not math.isfinite(args.t_limit) or args.t_limit<=0):ap.error('--t-limit must be finite and positive')
    if args.t_limit is not None and args.clock_policy=='replay':ap.error('--t-limit uses the adaptive policy; replay uses --steps')
    if args.first_entry is not None and args.clock_policy!='replay':ap.error('--first-entry is a historical replay control; select --clock-policy replay')
    if args.cpu_profile and args.t_limit is not None:ap.error('--cpu-profile requires a bounded --steps window')
    if args.cpu_profile:os.environ['WARPSPHCORE_PROFILING']='1'
    runtime=args.runtime.resolve();out=args.out.resolve()
    sys.path[:0]=[str(runtime/'src'),str(runtime/'scripts/acsph_reference')]
    for k in ['WARPSPHCORE_BACKEND','WARPSPHCORE_OPERATORS','WARPSPH_FRONTEND_OPERATORS']:os.environ[k]=args.backend
    for k,v in dict(VISPY_APP='egl',PYOPENGL_PLATFORM='egl',MPLCONFIGDIR='/tmp/acsph-performance-mpl').items():os.environ.setdefault(k,v)
    from warpSPHBootstrap import bootstrap
    bootstrap(precision=args.precision,initWarp=args.backend=='warp')
    import torch
    import warpSPH.runner as runner
    from diagnostic_state import map_tensors,load_checkpoint
    from warpSPH.modules.artificialCompressible.referenceExecution import ExecutionOptions
    import compare_lobovsky
    from timestep_diagnostics import compare_recorded_timestep, source_timestep_estimate
    from live_run import run_published
    torch.set_num_threads(4)
    restored=load_checkpoint(args.checkpoint,map_location='cpu') if args.checkpoint else None
    if restored is not None and restored.get('schema')!='reference-motion-1':raise ValueError('Complete reference-motion-1 checkpoint required')
    if restored is not None and restored['system']['state'].positions.dtype!=getattr(torch,args.precision):
        raise ValueError('Checkpoint precision differs; a clean precision check requires original ICs or a same-precision checkpoint')
    saved_experiments=restored.get('experiments',{'pressureTrim':'source'}) if restored else {'pressureTrim':'source'}
    position_form=args.position_form or saved_experiments.get('positionForm','absolute')
    pair_distance=args.pair_distance or saved_experiments.get('pairDistance','source')
    validate_restart_execution(restored,args.backend,position_form,pair_distance)
    pressure_trim=args.pressure_trim or saved_experiments['pressureTrim']
    cone_angles=args.cone_angles or saved_experiments.get('coneAngles','source')
    projection_clamp=args.projection_clamp or saved_experiments.get('projectionClamp','source')
    point_implicit=args.point_implicit or saved_experiments.get('pointImplicit','source')
    shift_cache=args.shift_cache or saved_experiments.get('shiftCache','source')
    cell_membership=args.cell_membership or saved_experiments.get('cellMembership','source')
    shift_history=args.shift_history or saved_experiments.get('shiftHistory','source')
    from warpSPH.modules.artificialCompressible.referenceExecution.shift_history import validate_history_restart
    validate_history_restart(shift_history,saved_experiments.get('shiftHistory','source'),restored['step'] if restored else 0)
    cohesion_angles=args.cohesion_angles or saved_experiments.get('cohesionAngles','source')
    remap_count=args.remap_count or saved_experiments.get('remapCount','source')
    shift_count=args.shift_count or saved_experiments.get('shiftCount','source')
    experiments=dict(shiftCache=shift_cache,cellMembership=cell_membership,shiftHistory=shift_history,cohesionAngles=cohesion_angles,pressureTrim=pressure_trim,coneAngles=cone_angles,projectionClamp=projection_clamp,pointImplicit=point_implicit,remapCount=remap_count,shiftCount=shift_count,positionForm=position_form,pairDistance=pair_distance)
    clocks=json.loads((args.reference/'result.json').read_text())['steps']
    controls=[float(line.split('#')[0]) for line in (args.reference/'input_values.dat').read_text().splitlines()]
    h=.00075*controls[10]
    clock_parameters=dict(h=h,nu=max(controls[3],controls[4]*h*controls[2]/8),
        cfl=controls[9],min_dt=controls[7],max_dt=controls[8])
    target_time=args.t_limit if args.t_limit is not None else controls[12]
    offset=restored['step'] if restored else 0
    if args.cpu_profile and args.steps-offset>100:ap.error('--cpu-profile is limited to100 accepted steps')
    if args.steps is not None and not 0<=offset<args.steps:ap.error('Step limit must follow the restored step')
    if args.t_limit is not None and restored and args.t_limit<=float(restored['system']['t']):ap.error('Time limit must follow the restored time')
    if args.clock_policy=='replay':
        if args.steps>len(clocks):ap.error('Replay step limit exceeds the reference sequence')
        expected=0. if offset==0 else clocks[offset-1]['t']
        if restored and float(restored['system']['t'])!=expected:ap.error('Replay requires a checkpoint on the reference clock; use adaptive for an adaptive checkpoint')
    fixture_steps=min(args.steps or len(clocks),len(clocks))
    if args.first_entry is not None and restored is None:ap.error('--first-entry requires --checkpoint')
    first_entry=load_checkpoint(args.first_entry,map_location='cpu') if args.first_entry else None
    from qualification_screen import QualificationScreen,record_first_observation
    screen=QualificationScreen(args.screen_control) if args.screen_control else None
    rows=[];started=time.perf_counter()
    # Verify the frozen Python source set, then record imported codebase paths.
    import warpSPH,warpSPHCore,warpSPHIntegrators,warpSPHPlotting
    imports={m.__name__:str(Path(m.__file__).resolve()) for m in [warpSPH,warpSPHCore,warpSPHIntegrators,warpSPHPlotting]}
    source_root=args.source_root.resolve() if args.source_root else runtime
    assert all(Path(path).is_relative_to(source_root) for path in imports.values()),imports
    source_manifest={str(f.relative_to(source_root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in source_root.rglob('*.py')}
    expected_manifest=source_root/'SOURCE_MANIFEST.json'
    if expected_manifest.exists():assert json.loads(expected_manifest.read_text())==source_manifest,'Frozen runtime source manifest differs'
    receipt=dict(traceEnergy=args.trace_energy,cpuProfile=args.cpu_profile,captureCoverageFailure=args.capture_coverage_failure,runtime=str(runtime),pythonSources=source_manifest,imports=imports,compact=args.compact,precision=args.precision,epsilonV=-5.5,pressureGate=-4.5,clockPolicy=args.clock_policy,clockParameters=clock_parameters,requestedSteps=args.steps,requestedTime=args.t_limit,experiments=experiments,parentExperiments=saved_experiments)
    receipt.update(executionBackend=args.backend,sourceRoot=str(source_root))
    if screen:receipt['screening']=dict(sources=screen.sources,envelope='maximum over adjacent bracketing control times; no step-index matching',peak='max(1.30*control, control+0.05 m/s)',iterations='max(2*control, control+10); new caps')
    if screen:receipt['screening']['peakAction']=args.peak_screen
    if screen:receipt['screening']['iterationAction']=args.iteration_screen
    options=ExecutionOptions(out,capture_coverage_failure=args.capture_coverage_failure,shift_cache=shift_cache,cell_membership=cell_membership,shift_history=shift_history,cohesion_angles=cohesion_angles,compact=args.compact,pressure_trim=pressure_trim,cone_angles=cone_angles,projection_clamp=projection_clamp,point_implicit=point_implicit,remap_count=remap_count,shift_count=shift_count,position_form=position_form,pair_distance=pair_distance)
    def trace_particle(phase,step,state,scheme,x=None,v=None,p=None,**extra):
        if args.track_uid is None:return
        matches=(state.UIDs==args.track_uid).nonzero().reshape(-1)
        if matches.numel()!=1:raise ValueError('Tracked UID must identify one particle')
        i=int(matches.item())
        values=dict(step=step,phase=phase,uid=args.track_uid,
            position=(state.positions if x is None else x)[i].detach().cpu().tolist(),
            velocity=(state.velocities if v is None else v)[i].detach().cpu().tolist(),
            pressure=float((state.pressures if p is None else p)[i]),**extra)
        for key in ('_dyngpusphShift','_dyngpusphShiftBDF'):
            value=getattr(scheme,key,None)
            if value is not None:values[key]=value[i].detach().cpu().tolist()
        surface=getattr(scheme,'_dyngpusphSurface',None)
        if surface is not None:values['surface']=[value[i].detach().cpu().tolist() for value in surface]
        with (out/'uid-trace.jsonl').open('a') as log:log.write(json.dumps(values)+'\n')
    def trace_energy(phase,step,state,x=None,v=None):
        fluid=state.kinds==0
        positions=(state.positions if x is None else x)[fluid].double()
        velocities=(state.velocities if v is None else v)[fluid].double()
        mass=state.masses[fluid].double()
        values=torch.stack((.5*(mass*velocities.square().sum(-1)).sum(),
            (9.81*mass*positions[:,1]).sum())).detach().cpu().tolist()
        with (out/'phase-energy.jsonl').open('a') as log:
            log.write(json.dumps(dict(step=step,phase=phase,kineticEnergy=values[0],potentialEnergy=values[1],mechanicalEnergy=sum(values)))+'\n')
    class RecordedExecution:
        def __getattr__(self,name):return getattr(options,name)
        @property
        def shift_cache(self):return options.shift_cache
        @property
        def cell_membership(self):return options.cell_membership
        @property
        def shift_history(self):return options.shift_history
        @property
        def cohesion_angles(self):return options.cohesion_angles
        @property
        def remap_count(self):return options.remap_count
        @property
        def shift_count(self):return options.shift_count
        @property
        def projection_clamp(self):return options.projection_clamp
        def solve(self,problem,x0,v0,p0,verbose=False):
            step=getattr(problem.schemeConfig,'_dyngpusphSolveNumber',0)+1
            if first_entry is not None and step==offset+1:
                saved=map_tensors(first_entry,device=problem.state.positions.device)
                expected=saved['problem']
                equality={k:torch.equal(a,saved[k]) for k,a in [('x0',x0),('v0',v0),('p0',p0)]}
                equality['bdf']=problem.bdf==expected.bdf
                equality['history']=all(torch.equal(a,b) for a,b in zip(problem.history,expected.history))
                (out/'phase-restore-audit.json').write_text(json.dumps(equality,indent=2)+'\n')
                assert all(equality.values()),equality
                for field in fields(problem.state):setattr(problem.state,field.name,getattr(expected.state,field.name))
                problem=replace(expected,state=problem.state,config=problem.config,schemeConfig=problem.schemeConfig)
            if step in args.capture_steps:
                from diagnostic_state import solve_payload
                payload=solve_payload(problem,x0,v0,p0)
                delattr(payload['problem'].schemeConfig,'_dyngpusphExecution')
                torch.save(map_tensors(payload,device='cpu'),out/f'solve-entry-{step:06d}.pt')
            if args.trace_energy:
                trace_energy('base-state',step,problem.state)
                trace_energy('solver-input',step,problem.state,x0,v0)
            trace_particle('pre-solve',step,problem.state,problem.schemeConfig,x0,v0,p0,bdf=list(problem.bdf),dtau=problem.dtau)
            result=options.solve(problem,x0,v0,p0,verbose)
            if args.trace_energy:trace_energy('post-solve',step,problem.state,result.positions,result.velocities)
            trace_particle('post-solve',step,problem.state,problem.schemeConfig,result.positions,result.velocities,result.pressures)
            problem.schemeConfig._dyngpusphSolveNumber=step
            return result
    execution=RecordedExecution()
    def checkpoint(ctx,system,step):
        data=dict(schema='reference-motion-1',step=step,experiments=experiments,executionBackend=args.backend,
            clock=dict(policy=args.clock_policy,parameters=clock_parameters,nextDt=float(ctx.config.dt),
                sample='accepted-post-remap' if args.clock_policy=='adaptive' else 'recorded-reference'),
            system={name:getattr(system,name) for name in ('state','adjacency','domain','t',
                'positionsPrev','velocitiesPrev','positionsPrev2','velocitiesPrev2','dtPrev','positionStep','positionLow')},
            configDomain=ctx.config.domain,
            bodies=[{f.name:getattr(b,f.name) for f in fields(b) if not callable(getattr(b,f.name))} for b in ctx.schemeConfig.rigidBodies],
            schemeDynamic={k:v for k,v in vars(ctx.schemeConfig).items() if k.startswith(('_acsph','_dyngpusph')) and k!='_dyngpusphExecution'})
        target=out/f'checkpoint-{step:06d}.pt';pending=target.with_suffix('.pending')
        torch.save(map_tensors(data,device='cpu'),pending);pending.replace(target)
        print('COMPLETE CHECKPOINT',step,float(system.t),flush=True)
    def transform(case):
        old_config=case.configureScheme;old_init=case.initialConditions;old_accept=case.acceptedStep;old_dt=case.timestep
        def configure(ctx):
            old_config(ctx);ctx.config.compute.neighborBackend=args.backend
            ctx.schemeConfig._dyngpusphExecution=execution
            ctx.config.adaptiveDt=args.clock_policy=='adaptive'
            (out/'runtime-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
        def initialize(ctx,system):
            old_init(ctx,system)
            if restored:
                saved=map_tensors(restored,device=ctx.device)
                for k,v in saved['system'].items():setattr(system,k,v)
                ctx.config.domain=saved['configDomain']
                assert len(ctx.schemeConfig.rigidBodies)==len(saved['bodies'])
                for body,record in zip(ctx.schemeConfig.rigidBodies,saved['bodies']):
                    for k,v in record.items():setattr(body,k,v)
                for k,v in saved['schemeDynamic'].items():setattr(ctx.schemeConfig,k,v)
                ctx.schemeConfig._dyngpusphGraphValidated=False
                ctx.scratch['completed']=offset
                ctx.schemeConfig._dyngpusphSolveNumber=offset
                initial=out/'snapshots/000000.bin'
                if initial.exists():initial.rename(out/'construction-initial.bin')
            ctx.scratch['lastAcceptedTime']=float(system.t)
            if args.clock_policy=='adaptive':
                state=system.state;velocity=state.velocities[state.kinds==0]
                speed=float(velocity.norm(dim=-1).max())
                ctx.config.dt=source_timestep_estimate(speed,float(system.dtPrev),**clock_parameters)['rampLimited']
                saved_clock=restored.get('clock',{}) if restored else {}
                if saved_clock.get('policy')=='adaptive':
                    if saved_clock['parameters']!=clock_parameters or saved_clock['nextDt']!=ctx.config.dt:
                        raise ValueError('Adaptive restart policy or next timestep differs from the complete checkpoint')
            else:ctx.config.dt=clocks[offset]['dt']
            checkpoint(ctx,system,offset)
        def timestep(ctx,system):
            # Called on the accepted state AFTER finalization and remapping.
            # Replay is an explicit historical control; adaptive is the default.
            state=system.state;fluid=state.kinds==0;physical=state.kinds!=2
            speed=state.velocities[fluid].norm(dim=-1).max().reshape(1)
            components=state.velocities[physical].amax(dim=0)
            values=torch.cat((speed,components)).detach().cpu().tolist()
            step=ctx.scratch.get('completed',offset)
            dt=(source_timestep_estimate(values[0],float(system.dtPrev),**clock_parameters)['rampLimited']
                if args.clock_policy=='adaptive' else old_dt(ctx,system))
            reference_dt=clocks[step]['dt'] if step<len(clocks) else None
            diagnostic=compare_recorded_timestep(float(reference_dt or dt),float(system.dtPrev),values[0],values[1:],**clock_parameters)
            diagnostic.update(clockPolicy=args.clock_policy,selectedDt=float(dt),referenceDtByStep=reference_dt)
            diagnostic.update(proposedStep=ctx.scratch.get('completed',offset)+1,t=float(system.t))
            with (out/'clock-diagnostics.jsonl').open('a') as f:f.write(json.dumps(diagnostic)+'\n')
            return dt
        def accepted(ctx,system,step):
            if old_accept:old_accept(ctx,system,step)
            if args.trace_energy:trace_energy('accepted',step,system.state)
            trace_particle('accepted',step,system.state,ctx.schemeConfig,t=float(system.t))
            expected_time=(clocks[step-1]['t'] if args.clock_policy=='replay'
                else ctx.scratch['lastAcceptedTime']+float(system.dtPrev))
            if float(system.t)!=expected_time:
                checkpoint(ctx,system,step)
                flag=dict(outcome='runtime failure',reason='accepted clock does not match the applied timestep',step=step,
                    actualTime=float(system.t),expectedTime=expected_time)
                (out/'first-flag.json').write_text(json.dumps(flag,indent=2)+'\n')
                raise RuntimeError('Accepted clock mismatch: '+json.dumps(flag))
            diag=ctx.schemeConfig._dyngpusphSolveDiagnostics
            row=dict(step=step,t=float(system.t),dt=float(system.dtPrev),nextDt=float(ctx.config.dt),clockPolicy=args.clock_policy,experiments=experiments,
                referenceTimeByStep=clocks[step-1]['t'] if step<=len(clocks) else None,iterations=diag['iterations'],
                epsilonV=diag['epsilonV'],epsilonP=diag['epsilonP'],exitReason=diag['exitReason'],
                coverageAttempts=diag['coverageAttempts'],candidateScale=diag['candidateScale'],
                graphCaptured=diag['graphCaptured'],graphReplays=diag['graphReplays'],
                history=diag['history'],motion=ctx.schemeConfig._dyngpusphMotionDiagnostics,
                wallSeconds=time.perf_counter()-started)
            ctx.scratch['lastAcceptedTime']=float(system.t)
            rows.append(row)
            with (out/'execution.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            if screen:
                state=system.state;fluid=state.kinds==0
                velocity=state.velocities[fluid];pressure=state.pressures[fluid]
                paired=screen.check(float(system.t),float(velocity.norm(dim=-1).max()),diag['iterations'],diag['exitReason'])
                record_first_observation(out,step,float(system.t),paired,
                    lambda:checkpoint(ctx,system,step))
                if args.peak_screen=='record' and 'paired peak speed' in paired['flags']:
                    with (out/'peak-observations.jsonl').open('a') as log:
                        log.write(json.dumps(dict(step=step,t=float(system.t),pairing=paired))+'\n')
                    paired['flags'].remove('paired peak speed')
                if args.iteration_screen=='record' and 'iteration increase' in paired['flags']:
                    with (out/'iteration-observations.jsonl').open('a') as log:
                        log.write(json.dumps(dict(step=step,t=float(system.t),pairing=paired))+'\n')
                    paired['flags'].remove('iteration increase')
                if paired['flags']:
                    if not (out/f'checkpoint-{step:06d}.pt').exists():
                        checkpoint(ctx,system,step)
                    x=state.positions[fluid].double();v=velocity.double();mass=state.masses[fluid].double()
                    penetration=torch.maximum(-x,x-x.new_tensor([1.61,1.4])).clamp_min(0).max(dim=-1).values
                    flag=dict(outcome='significant deviation',reason=', '.join(paired['flags']),step=step,t=float(system.t),
                        pairing=paired,interpretation='First preregistered screen flag; not a blow-up classification.',
                        minPressure=float(pressure.min()),maxPressure=float(pressure.max()),
                        kineticEnergy=float((.5*mass*v.square().sum(-1)).sum()),momentum=(mass[:,None]*v).sum(0).tolist(),
                        maximumPenetrationM=float(penetration.max()),penetratingParticles=int((penetration>0).sum()),
                        speedQuantiles=torch.quantile(v.norm(dim=-1),v.new_tensor([.5,.9,.99,.999])).tolist(),
                        epsilonV=diag['epsilonV'],epsilonP=diag['epsilonP'],exitReason=diag['exitReason'])
                    top=torch.topk(v.norm(dim=-1),min(16,len(v))).indices
                    fluid_ids=state.UIDs[fluid]
                    flag['fastestParticles']=[dict(uid=int(fluid_ids[i]),position=x[i].tolist(),
                        velocity=v[i].tolist(),speed=float(v[i].norm()),pressure=float(pressure[i]),
                        kineticEnergy=float(.5*mass[i]*v[i].square().sum())) for i in top.tolist()]
                    flag['experiments']=experiments
                    (out/'first-flag.json').write_text(json.dumps(flag,indent=2)+'\n')
                    print('FIRST QUALIFICATION FLAG',json.dumps(flag),flush=True)
                    ctx.spec.tLimit=float(system.t)
            reached_time=args.clock_policy=='adaptive' and float(system.t)>=target_time
            if step in {*args.checkpoint_steps,args.steps} or reached_time or (out/'stop-at-boundary').exists():checkpoint(ctx,system,step)
            if (out/'stop-at-boundary').exists() or args.steps is not None and step>=args.steps:ctx.spec.tLimit=float(system.t)
            if accepted_observer is not None:accepted_observer(ctx,system,step)
        return replace(case,configureScheme=configure,initialConditions=initialize,acceptedStep=accepted,timestep=timestep)
    def run(case,**kw):
        # The fixture builds exact geometry; its historical clock does not set
        # adaptive run length or bound the number of possible accepted steps.
        kw.update(nSteps=None,resumeStepOffset=offset,
            tLimit=target_time if args.clock_policy=='adaptive' else sum(c['dt'] for c in clocks[:args.steps]))
        def published():
            return run_published(runner.run,case,name=args.label or ('Matched explicit '+args.backend+' '+('FP32' if args.precision=='float32' else 'FP64')+' '+args.clock_policy+' '+('compact' if args.compact else 'control')),out=out,**kw)
        if not args.cpu_profile:return published()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                record_shapes=True,profile_memory=True) as profile:
            result=published()
        profile.export_chrome_trace(str(out/'cpu-profile-trace.json'))
        events=profile.key_averages()
        (out/'cpu-profile-table.txt').write_text(events.table(sort_by='self_cpu_time_total',row_limit=60))
        summary=[dict(name=e.key,count=e.count,selfCpuMs=e.self_cpu_time_total/1000,
            totalCpuMs=e.cpu_time_total/1000,selfCpuBytes=e.self_cpu_memory_usage,
            deviceBytes=getattr(e,'device_memory_usage',None)) for e in events]
        (out/'cpu-profile-summary.json').write_text(json.dumps(dict(events=summary,
            note='CPU activities only; host waits are included, CUDA kernel durations are not. Nested total times overlap. Initialization, warmup/capture, ordinary steps and output are instrumented; this is not an uninstrumented throughput benchmark.'),indent=2)+'\n')
        return result
    argv=['--reference',str(args.reference.resolve()),'--out',str(out),'--steps',str(fixture_steps),
        '--precision',args.precision,'--long-run','--solver-model','dyngpusph-static-2d',
        '--position-form','increment' if position_form=='incremental' else 'absolute','--wall-bounce-ramp','.5','--ghost-spacing','volume',
        '--epsilon-v','-5.5','--plot-interval','10']
    error=None
    try:
        compare_lobovsky.main(argv,case_transform=transform,run_callable=run)
    except BaseException as exc:
        error=repr(exc)
        raise
    finally:
        if out.exists():
            complete=bool(rows) and (args.steps is not None and rows[-1]['step']>=args.steps
                or args.clock_policy=='adaptive' and rows[-1]['t']>=target_time)
            outcome='completed qualification window' if complete else 'incomplete'
            flag=json.loads((out/'first-flag.json').read_text()) if (out/'first-flag.json').exists() else {}
            if flag:outcome=flag['outcome']
            elif error:outcome='runtime failure'
            (out/'execution-result.json').write_text(json.dumps(dict(steps=len(rows),startStep=offset,
                outcome=outcome,clockPolicy=args.clock_policy,clockParameters=clock_parameters,experiments=experiments,error=error,wallSeconds=time.perf_counter()-started,scope=__doc__),indent=2)+'\n')

    if error is None and (out/'first-flag.json').exists():raise SystemExit(2)

if __name__=='__main__':main()
