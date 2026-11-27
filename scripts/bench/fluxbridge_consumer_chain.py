"""Complete consumer survey: explicit readback/timing outside production.

Runs unchanged physical input workloads. Use separate processes and --source
for a frozen Boundaries source; --variant staged compares existing canonical
field/material consumers, never resurrects a retired backend. Outputs belong
outside either checkout. The direct variant additionally covers solver actions.
"""
import argparse
from pathlib import Path
import sys
p=argparse.ArgumentParser()
p.add_argument('--variant',choices=['direct','staged'],default='direct')
p.add_argument('--source',type=Path)
p.add_argument('--device',default='cpu')
p.add_argument('--kernel',choices=['w2','w4','w6'],default='w2')
p.add_argument('--precisions',default='float32,float64')
p.add_argument('--counts',default='768,3072')
p.add_argument('--layout',choices=['concentrated','distributed'],default='concentrated')
p.add_argument('--operators',default=None)
p.add_argument('--repeats',type=int,default=5)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--inputs',type=Path,required=True)
p.add_argument('--resources',action='store_true')
a=p.parse_args()
if a.source:
    import warpSPHBoundaries
    warpSPHBoundaries.__path__.insert(0,str(a.source/'warpSPHBoundaries'))
import gc
import hashlib
import json
from time import perf_counter
from types import SimpleNamespace
import numpy as np
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,Evaluator,Request,FieldEvaluator,PolynomialField,ResistanceMaterial,DeviceSearch,DeviceAdjacency,local_response
from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots
from warpSPHBoundaries.validation.execution import AllocationPeak,CudaPool,ResidentExecution
from chain_resources import resources
sys.path.insert(0,str(Path(__file__).parents[2]/'tests/fluxbridge'))

COMMON=['kernel_sum','kernel_sum_jet','interpolation','interpolation_gradient','interpolation_hessian','field_transpose','field_value_loads','resistance_loads','material_response_body']
SOLVER=['density','continuity','pressure_loads','viscosity_loads','renormalization','cover_axis','detector','shift_raw','tensile_shift','concentration_gradient','characteristic_velocity','sector_area_action','direction_extreme_action','delta_sph_rhs']
DERIVATIVES={'interpolation':[()], 'interpolation_gradient':[(0,),(1,)],'interpolation_hessian':[(0,0),(0,1),(1,1)],'field_transpose':[()]}

def file(precision,count):return a.inputs/f'{a.layout}-{precision}-{count}.npz'

def setup(precision,count):
    if a.variant=='direct':
        from chain_fixtures import fixture,distributed_fixture
        from warpSPH.modules.analyticBoundary.fluxbridgeActions import bindBoundaryActions
        d=fixture(precision,a.device,count,kernel=a.kernel) if a.layout=='concentrated' else distributed_fixture(precision,a.device,count,a.kernel)
        if not d.adj.build_reverse:
            n=DeviceAdjacency(d.ev.device_search,d.count,d.adj.pair_capacity,build_reverse=True)
            n.update(d.adj.positions,d.adj.supports);n.check();d.adj=n;d.b=bindBoundaryActions(d.ev.bind_device(n))
        d.search=d.ev.device_search;d.positions=d.adj.positions;d.supports=d.adj.supports
        data={name:getattr(d,name).numpy() for name in ('Fields','Ub','Velocity','Mass')}
        data.update(vertices=d.g.elements.numpy(),positions=d.positions.numpy(),supports=d.supports.numpy(),capacity=np.array([d.adj.pair_capacity]))
        live=d.adj.check();data.update(query=d.adj.query.numpy()[:live],element=d.adj.element.numpy()[:live],shift=d.adj.shift.numpy()[:live])
        a.inputs.mkdir(parents=True,exist_ok=True);path=file(precision,count)
        if path.exists():
            with np.load(path) as old:assert all(np.array_equal(old[k],v) for k,v in data.items()),path
        else:np.savez_compressed(path,**data)
        return d
    with np.load(file(precision,count)) as z:data={k:z[k] for k in z.files}
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    def array(x,dtype=real):return wp.array(x,dtype=dtype,device=a.device)
    d=SimpleNamespace(precision=precision,real=real,array=array,count=len(data['positions']),kernel=a.kernel)
    d.g=Geometry(array(data['vertices']),2);d.positions=array(data['positions'],vec);d.supports=array(data['supports'])
    if a.layout=='concentrated':lo=[-2.,-2.];hi=[5.,5.];width=.9;capacity=3072
    else:
        side=max(1,int(np.ceil(np.sqrt(count))));height=(count+side-1)//side
        lo=[-1.,-1.];hi=[2*side+1.,2*height+1.];width=.6;capacity=max(1,d.g.element_count*64)
    domain=SimpleNamespace(dim=2,min=array(lo),max=array(hi),periodic=array([False,False],bool))
    d.positions2=array(data['positions'][:,:2].copy())
    d.slots=makeHashMapSlots(d.count,domain,array([width]),device=a.device)
    d.grid=d.slots.update_device(d.positions2,d.supports)
    d.search=DeviceSearch(d.g,particle_grid=d.grid,cell_width=d.slots.hCell,support_bound=d.slots.radius,periodic=d.slots.periodicT,cell_capacity=capacity,device=a.device)
    d.adj=DeviceAdjacency(d.search,d.count,int(data['capacity'][0]),build_reverse=True);d.adj.update(d.positions,d.supports)
    live=d.adj.check()
    for name in ('query','element','shift'):assert np.array_equal(getattr(d.adj,name).numpy()[:live],data[name])
    for name in ('Fields','Ub','Velocity','Mass'):setattr(d,name,array(data[name]))
    d.status=wp.zeros(1,dtype=int,device=a.device)
    return d

def arrays(obj,seen=None):
    seen=set() if seen is None else seen
    if id(obj) in seen:return {}
    seen.add(id(obj))
    if isinstance(obj,wp.array):return {obj.ptr:obj.capacity} if obj.capacity else {}
    values=()
    if isinstance(obj,dict):values=obj.values()
    elif isinstance(obj,(list,tuple)):values=obj
    elif callable(obj) and getattr(obj,'__closure__',None):values=(c.cell_contents for c in obj.__closure__)
    elif isinstance(obj,SimpleNamespace) or type(obj).__module__.startswith(('warpSPHBoundaries.fluxbridge','warpSPH.modules.analyticBoundary')):values=vars(obj).values()
    out={}
    for value in values:
        for ptr,size in arrays(value,seen).items():out[ptr]=max(out.get(ptr,0),size)
    return out

def union_bytes(mapping):
    end=0;total=0
    for start,size in sorted(mapping.items()):
        stop=start+size
        if stop>end:total+=stop-max(start,end);end=stop
    return total

def prepare(d,op):
    options=dict(kernel=a.kernel,precision=d.precision,device=a.device,search=d.search)
    if op=='material_response_body' or (a.variant=='staged' and op=='resistance_loads'):
        D=d.array(np.tile([[[[2.,.1],[.1,1.5]]]],(d.g.element_count,1,1,1)))
        m=ResistanceMaterial(d.g,D,d.Ub.reshape((d.g.element_count,1,2)),resistance_degree=0,velocity_degree=0)
        owner=m.compile(**options);b=owner.prepare_device(d.positions,d.supports,pair_capacity=d.adj.pair_capacity)
        if op=='resistance_loads':
            return lambda:b.apply_device(d.Velocity,d.Mass),(b.force,b.reaction.reshape((d.g.element_count,2)),b.power),b.action_status,b
        integrals=b.prepare_integrals_device();dt=wp.full(1,.1,dtype=d.real,device=a.device)
        y=wp.empty_like(d.Velocity);B=wp.empty((d.count,2,2),dtype=d.real,device=a.device);status=wp.zeros(1,dtype=int,device=a.device)
        owners=wp.zeros(d.g.element_count,dtype=int,device=a.device);loads=b.prepare_body_loads(owners,1,torque=False)
        def call():
            b.apply_device(d.Velocity,d.Mass);integrals.launch()
            local_response(integrals.resistance,d.Velocity,integrals.forcing,dt,out=(y,B),status=status,precision=d.precision,device=a.device)
            loads.apply_device()
        return call,(b.force,b.reaction.reshape((d.g.element_count,2)),b.power,b.dissipation,y,B,loads.force),status,(b,integrals,dt,y,B,status,loads)
    if op in ('field_transpose','field_value_loads'):
        loads=wp.full((d.count,2),.3,dtype=d.real,device=a.device);out=wp.empty_like(d.Fields)
        if a.variant=='direct':
            b=Evaluator(d.g,[Request((0,0))],**options).bind_device(d.adj)
            load3=loads.reshape((d.count,1,2))
            value=wp.empty((d.count,1,2),dtype=d.real,device=a.device) if op=='field_value_loads' else None
            def call():
                if op=='field_value_loads':b.interpolate_device(d.Fields,out=value,status=d.status)
                b.transpose_device(load3,d.Mass,out,status=d.status)
            outputs=(value,out) if op=='field_value_loads' else (out,)
            return call,outputs,d.status,(b,loads,out,value)
        field=PolynomialField.constant(d.g,d.Fields);owner=FieldEvaluator(field,**options)
        b=owner.prepare_device(d.positions,d.supports,pair_capacity=d.adj.pair_capacity,transpose=True)
        b.launch()
        def call():
            if op=='field_value_loads':b.launch()
            b.transpose_device(loads,d.Mass,out.reshape((d.g.element_count,1,2)))
        if op=='field_transpose':
            def refresh_weights():b.integrate();b.translate()
            call._after_query_update=refresh_weights
        outputs=(b.values.reshape((d.count,1,2)),out) if op=='field_value_loads' else (out,)
        return call,outputs,b.status,(b,loads,out)
    if a.variant=='direct':
        from chain_fixtures import action
        call,out,_=action(d,op);return call,out,d.status,call
    if op in ('kernel_sum','kernel_sum_jet'):
        requests=[Request((0,0),j) for j in ([()] if op=='kernel_sum' else [(),(0,),(1,),(0,0),(0,1),(1,1)])]
        ev=Evaluator(d.g,requests,**options);b=ev.prepare_device(d.positions,d.supports,pair_capacity=d.adj.pair_capacity)
        return b.launch,(b.values,),b.status,b
    if op in DERIVATIVES:
        field=PolynomialField.constant(d.g,d.Fields);bs=[]
        for derivative in DERIVATIVES[op]:
            owner=FieldEvaluator(field,derivative=derivative,**options)
            bs.append(owner.prepare_device(d.positions,d.supports,pair_capacity=d.adj.pair_capacity))
        def call():
            for b in bs:b.launch()
        return call,tuple(b.values for b in bs),bs[0].status,bs
    raise NotImplementedError('no equivalent previous consumer: '+op)

def consumer_adjacencies(owner,call,fallback):
    result={};seen=set()
    def visit(value):
        if id(value) in seen:return
        seen.add(id(value))
        if isinstance(value,SimpleNamespace):return
        if isinstance(value,(tuple,list)):
            for item in value:visit(item)
        elif hasattr(value,'neighbors'):
            n=value.neighbors
            if hasattr(n,'update') and hasattr(n,'positions'):result[id(n)]=n
        elif hasattr(value,'batch'):visit(value.batch)
        elif callable(value) and getattr(value,'__closure__',None):
            for cell in value.__closure__:visit(cell.cell_contents)
    visit(owner);visit(call)
    return tuple(result.values()) or (fallback,)

def measure(call,dev):
    wall=[];device=[]
    begin=wp.Event(dev,enable_timing=True) if dev.is_cuda else None
    end=wp.Event(dev,enable_timing=True) if dev.is_cuda else None
    for _ in range(a.repeats):
        wp.synchronize_device(dev);t=perf_counter()
        if begin:wp.record_event(begin)
        call()
        if end:wp.record_event(end)
        wp.synchronize_device(dev);wall.append(perf_counter()-t)
        if begin:device.append(wp.get_event_elapsed_time(begin,end)*.001)
    return dict(wall_seconds=float(np.median(wall)),device_seconds=float(np.median(device)) if device else None,samples=wall,device_samples=device)

def main():
    dev=wp.get_device(a.device);rows=[]
    for precision in a.precisions.split(','):
        for count in map(int,a.counts.split(',')):
            t=perf_counter();d=setup(precision,count);wp.synchronize_device(dev);setup_seconds=perf_counter()-t
            live=d.adj.check();base=arrays(d)
            def producer():
                d.slots.update_device(d.positions2,d.supports)
                d.adj.update(d.positions,d.supports)
            producer();producer();wp.synchronize_device(dev)
            producer_cost=measure(producer,dev)
            with ResidentExecution(dev,allocations=True,precision=precision):producer()
            for op in (a.operators.split(',') if a.operators else COMMON+(SOLVER if a.variant=='direct' else [])):
                wp.synchronize_device(dev);t=perf_counter()
                try:call,outputs,status,owner=prepare(d,op)
                except (AttributeError,NotImplementedError) as error:
                    if a.variant!='staged':raise
                    row=dict(variant=a.variant,device=a.device,kernel=a.kernel,precision=precision,layout=a.layout,operator=op,queries=d.count,interactions=live,rejected=str(error),million_interactions_per_second=None)
                    rows.append(row);a.output.write_text(json.dumps(rows,indent=2)+'\n');print('REJECTED',precision,op,str(error),flush=True);continue
                wp.synchronize_device(dev);prepare_seconds=perf_counter()-t
                for _ in range(2):call()
                wp.synchronize_device(dev);numeric=measure(call,dev)
                neighbors=consumer_adjacencies(owner,call,d.adj)
                def whole():
                    d.slots.update_device(d.positions2,d.supports)
                    for n in neighbors:n.update(d.positions,d.supports)
                    refresh=getattr(call,'_after_query_update',None)
                    if refresh:refresh()
                    call()
                whole();wp.synchronize_device(dev);whole_cost=measure(whole,dev)
                with ResidentExecution(dev,allocations=True,precision=precision):whole()
                values=[x.numpy() for x in outputs]
                if a.variant=='staged' and op in DERIVATIVES and op!='field_transpose':values=[np.stack(values,axis=1)]
                code=int(status.numpy()[0]);finite=all(np.isfinite(v).all() for v in values)
                dest=a.output.parent/'outputs'/f'{a.variant}-{a.device.split(":")[0]}-{a.layout}-{a.kernel}-{precision}-{count}-{op}.npz'
                dest.parent.mkdir(exist_ok=True);np.savez_compressed(dest,*values)
                difference=None
                if a.variant=='staged':
                    ref=dest.with_name(dest.name.replace('staged-','direct-',1))
                    with np.load(ref) as z:
                        assert len(z.files)==len(values)
                        difference=[float(np.max(abs(v-z[f'arr_{j}'])/(1+abs(z[f'arr_{j}'])),initial=0)) for j,v in enumerate(values)]
                storage=arrays((call,owner,outputs));new={ptr:size for ptr,size in storage.items() if ptr not in base}
                pool=CudaPool(dev) if dev.is_cuda else None
                if pool:pool.reset_high()
                with AllocationPeak() as alloc:
                    with ResidentExecution(dev,allocations=True,precision=precision) as resident:call()
                    wp.synchronize_device(dev);peak=alloc.snapshot()
                launches=sum(v['launches'] for v in resident.launches.values())
                stages=[]
                if a.resources:
                    original=wp.launch;copy=wp.copy;clear=wp.array.zero_;observed=[];memory_operations={'copies':0,'clears':0}
                    def record(kernel,dim,*args,**kw):
                        begin=wp.Event(dev,enable_timing=True) if dev.is_cuda else None
                        end=wp.Event(dev,enable_timing=True) if dev.is_cuda else None
                        if begin:wp.record_event(begin)
                        start=perf_counter();result=original(kernel,dim,*args,**kw);wall=perf_counter()-start
                        if end:wp.record_event(end)
                        observed.append((kernel,kw.get('block_dim') or kernel.module.options['block_dim'],dim,begin,end,wall));return result
                    def record_copy(*args,**kw):memory_operations['copies']+=1;return copy(*args,**kw)
                    def record_clear(*args,**kw):memory_operations['clears']+=1;return clear(*args,**kw)
                    wp.launch=record;wp.copy=record_copy;wp.array.zero_=record_clear
                    try:call()
                    finally:wp.launch=original;wp.copy=copy;wp.array.zero_=clear
                    wp.synchronize_device(dev);seen=set()
                    stage_cost=[dict(kernel=k.get_mangled_name(),module=k.module.name,dimensions=dim,seconds=wp.get_event_elapsed_time(begin,end)*.001 if begin else wall) for k,block,dim,begin,end,wall in observed]
                    for k,block,*_ in observed:
                        key=(k.get_mangled_name(),block)
                        if key in seen:continue
                        seen.add(key);stages.append(dict(kernel=key[0],module=k.module.name,**(resources(k,str(dev),block) or {})))
                seconds=numeric['device_seconds'] or numeric['wall_seconds']
                row=dict(variant=a.variant,device=a.device,kernel=a.kernel,precision=precision,layout=a.layout,operator=op,queries=d.count,interactions=live,
                    million_interactions_per_second=live/seconds/1.e6,setup_seconds=setup_seconds,producer_cost=producer_cost,whole_cost=whole_cost,whole_adjacency_count=len(neighbors),action_preparation_seconds=prepare_seconds,**numeric,
                    status=code,finite=bool(finite),differences=difference,accuracy_budget=1e-5 if precision=='float32' else 1e-10,
                    additional_retained_bytes=union_bytes({**base,**storage})-union_bytes(base),final_output_bytes=sum(x.capacity for x in outputs),analytic_scratch_bytes=0 if a.variant=='direct' else None,
                    warmed_allocations=peak,cuda_pool=pool.snapshot() if pool else None,kernel_launch_count=launches,stages=stages,instrumented_stage_costs=stage_cost if a.resources else None,memory_operations=memory_operations if a.resources else None,
                    exercised_source=resident.receipt() if a.resources and count==int(a.counts.split(',')[0]) else None,
                    input_sha256=hashlib.sha256(file(precision,count).read_bytes()).hexdigest())
                rows.append(row);a.output.write_text(json.dumps(rows,indent=2)+'\n')
                print(precision,count,op,f"{row['million_interactions_per_second']:.4f} M/s",code,difference,flush=True)
                if code or not finite:raise RuntimeError((op,code,finite))
                del call,outputs,owner,values;gc.collect()
            del d;gc.collect()
if __name__=='__main__':main()
