"""Scheme-specific pressure/mirror element and body assembly."""
from functools import lru_cache
from types import SimpleNamespace
import warp as wp
from ._fluxbridge_triangle import kernels as consumer_kernels
from warpSPHBoundaries import terms as wall_terms

@lru_cache(None)
def kernels(precision,kernel,lanes,body=False,reverse=False,motion=False,operator='material',short_rows=False,normal_policy=None,partial_pressure=False,device=None):
    h=wall_terms.sums(precision,lanes,device=device,body=body,reverse=reverse,short_rows=short_rows)
    k=consumer_kernels(precision,kernel,normal_policy)
    real,vec,vec3=h.real,h.vec,h.vec3
    add,store,span,moment,row_active=h.add,h.store,h.span,h.moment,h.row_active
    group_sum=h.group_sum
    if operator=='pressure':
        pressure_terms=k.t.pressure_terms
        @wp.kernel(module='unique',enable_backward=False)
        def pressure(vertices:wp.array3d(dtype=real),positions:wp.array(dtype=vec3),supports:wp.array(dtype=real),
                     offsets:wp.array(dtype=int),elements:wp.array(dtype=int),shifts:wp.array(dtype=vec3),queries:wp.array(dtype=int),
                     live:wp.array(dtype=wp.int64),indices:wp.array(dtype=int),reverse_offsets:wp.array(dtype=int),
                     owners:wp.array(dtype=int),centers:wp.array2d(dtype=real),P:wp.array(dtype=real),signs:wp.array(dtype=real),
                     surface:wp.array(dtype=int),kinds:wp.array(dtype=int),density:wp.array(dtype=real),mass:wp.array(dtype=real),
                     hydrostatic:wp.array3d(dtype=real),gravity:wp.array2d(dtype=real),body_acceleration:wp.array2d(dtype=real),
                     rho0:real,packing:real,clamp:bool,normal_pressure:bool,workers:int,force:wp.array2d(dtype=real),element_reactions:wp.array2d(dtype=real),out:wp.array2d(dtype=real),status:wp.array(dtype=int)):
            tid=wp.tid();target=tid//(wp.static(lanes)*workers);lane=tid%wp.static(lanes)
            worker=(tid//wp.static(lanes))%workers
            if not row_active(target,reverse_offsets):return
            x=real(0.);ex=real(0.);y=real(0.);ey=real(0.);t=real(0.);et=real(0.)
            tx=real(0.);tex=real(0.);ty=real(0.);tey=real(0.);tt=real(0.);tet=real(0.)
            if status[0]==0:
                begin,end=span(target,positions,live,reverse_offsets)
                for slot in range(begin+worker*wp.static(lanes)+lane,end,workers*wp.static(lanes)):
                    if wp.static(lanes==1):
                        if (slot-begin)%256==0:
                            tx,tex=add(x,tx,tex);tx,tex=add(ex,tx,tex);ty,tey=add(y,ty,tey);ty,tey=add(ey,ty,tey);tt,tet=add(t,tt,tet);tt,tet=add(et,tt,tet)
                            x=real(0.);ex=real(0.);y=real(0.);ey=real(0.);t=real(0.);et=real(0.)
                    qi=slot;p=slot;b=target
                    if wp.static(not body):
                        if wp.static(reverse):p=indices[slot]
                        e=elements[p]
                        if e!=target:continue
                        qi=queries[p];b=owners[e]
                    if wp.static(motion):
                        if kinds[qi]!=0:continue
                    field=vec(real(0.));sign=real(1.)
                    if wp.static(motion):
                        field=rho0*vec(gravity[qi,0]-body_acceleration[b,0],gravity[qi,1]-body_acceleration[b,1])
                        if P[qi]<real(0.) and surface[qi]!=1:sign=real(-1.)
                    else:field=vec(hydrostatic[b,qi,0],hydrostatic[b,qi,1]);sign=signs[qi]
                    if wp.static(body):
                        found=bool(False);same_image=bool(True);only_body=bool(True);image=vec3(real(0.))
                        for index in range(offsets[qi],offsets[qi+1]):
                            if owners[elements[index]]!=b:only_body=False;continue
                            if not found:image=shifts[index];found=True
                            elif shifts[index][0]!=image[0] or shifts[index][1]!=image[1]:same_image=False
                        if not found:continue
                        reaction=vec(real(0.));factor=real(0.);projected=vec(real(0.))
                        reused=bool(False)
                        if wp.static(not motion):
                            if only_body:
                                # This requested final force already contains this
                                # body's complete pressure law. No pair values are saved.
                                reaction=-vec(force[qi,0],force[qi,1]);reused=True
                        if not reused or not same_image:
                            G,A,unused_G,unused_A,factor,projected=k.pressure_parameters(qi,b,-1,vertices,positions,supports,offsets,elements,shifts,
                                owners,centers,P,sign,density,mass,field,packing,clamp,normal_pressure,status)
                            if not reused:reaction=-mass[qi]*(-(factor*G+A)/density[qi])
                        x,ex=add(reaction[0],x,ex);y,ey=add(reaction[1],y,ey)
                        if found and same_image:
                            state=moment(positions[qi],image,vec(centers[b,0],centers[b,1]),reaction,t,et)
                            t=state[0];et=state[1]
                        elif found:
                            for index in range(offsets[qi],offsets[qi+1]):
                                e=elements[index]
                                if owners[e]!=b:continue
                                va,vb,vc,q=k.pair(vertices,positions,shifts,qi,e,index)
                                g,hydro=pressure_terms(va,vb,vc,q,supports[qi],projected)
                                r=(mass[qi]*packing/density[qi])*(factor*g+hydro)
                                state=moment(positions[qi],shifts[index],vec(centers[b,0],centers[b,1]),r,t,et)
                                t=state[0];et=state[1]
                    else:
                        acceleration=k.pressure_body(qi,b,p,vertices,positions,supports,offsets,elements,shifts,
                            owners,centers,P,sign,density,mass,field,packing,clamp,normal_pressure,status)
                        reaction=-mass[qi]*acceleration
                        x,ex=add(reaction[0],x,ex);y,ey=add(reaction[1],y,ey)
            if wp.static(lanes==1):
                tx,tex=add(x,tx,tex);x,ex=add(ex,tx,tex);ty,tey=add(y,ty,tey);y,ey=add(ey,ty,tey);tt,tet=add(t,tt,tet);t,et=add(et,tt,tet)
            if wp.static(body):
                # Body force is the sum of the requested final element forces.
                # Reuse that result; retain the query/image calculation only for
                # torque, whose lever varies within each element.
                x=real(0.);ex=real(0.);y=real(0.);ey=real(0.)
                if status[0]==0:
                    for e in range(worker*wp.static(lanes)+lane,owners.shape[0],workers*wp.static(lanes)):
                        if owners[e]==target:
                            x,ex=add(element_reactions[e,0],x,ex);y,ey=add(element_reactions[e,1],y,ey)
            if wp.static(partial_pressure):
                sx = group_sum(x, ex)
                sy = group_sum(y, ey)
                torque = group_sum(t, et)
                # The first fold rounds the group torque. Recover its residual
                # with the same compensated sum before combining groups.
                if lane == 0:
                    t, et = add(-torque, t, et)
                remainder = group_sum(t, et)
                if lane == 0:
                    out[worker, 0] = sx
                    out[worker, 1] = sy
                    out[worker, 2] = torque
                    out[worker, 3] = remainder
            elif wp.static(body and not motion):
                if workers==1:
                    sx=group_sum(x,ex);sy=group_sum(y,ey);st=group_sum(t,et)
                    if lane==0:out[target,0]=sx;out[target,1]=sy;out[target,2]=st
                else:store(target,lane,x,ex,y,ey,t,et,out)
            else:store(target,lane,x,ex,y,ey,t,et,out)

        if not partial_pressure:
            return SimpleNamespace(pressure=pressure)

        @wp.kernel(module='unique', enable_backward=False)
        def finish_pressure_groups(partials: wp.array2d(dtype=real), out: wp.array2d(dtype=real)):
            component = wp.tid()
            total = real(0.)
            correction = real(0.)
            for worker in range(partials.shape[0]):
                total, correction = add(partials[worker, component], total, correction)
                if component == 2:
                    total, correction = add(partials[worker, 3], total, correction)
            out[0, component] = total + correction

        return SimpleNamespace(pressure=pressure, finish_pressure_groups=finish_pressure_groups)

    if operator=='viscosity':
        @wp.kernel(module='unique',enable_backward=False)
        def viscosity(vertices:wp.array3d(dtype=real),positions:wp.array(dtype=vec3),supports:wp.array(dtype=real),
                      offsets:wp.array(dtype=int),elements:wp.array(dtype=int),shifts:wp.array(dtype=vec3),queries:wp.array(dtype=int),
                      live:wp.array(dtype=wp.int64),indices:wp.array(dtype=int),reverse_offsets:wp.array(dtype=int),
                      owners:wp.array(dtype=int),centers:wp.array2d(dtype=real),velocity:wp.array2d(dtype=real),
                      boundary_velocity:wp.array2d(dtype=real),density:wp.array(dtype=real),mass:wp.array(dtype=real),
                      mu:wp.array(dtype=real),normals:wp.array3d(dtype=real),free_slip:wp.array(dtype=bool),kinds:wp.array(dtype=int),
                      approach:bool,packing:real,workers:int,out:wp.array2d(dtype=real),status:wp.array(dtype=int)):
            tid=wp.tid();target=tid//(wp.static(lanes)*workers);lane=tid%wp.static(lanes)
            worker=(tid//wp.static(lanes))%workers
            if not row_active(target,reverse_offsets):return
            x=real(0.);ex=real(0.);y=real(0.);ey=real(0.);t=real(0.);et=real(0.)
            if status[0]==0:
                begin,end=span(target,positions,live,reverse_offsets)
                for slot in range(begin+worker*wp.static(lanes)+lane,end,workers*wp.static(lanes)):
                    lower=slot;upper=slot+1;qi=int(0)
                    if wp.static(body):
                        qi=slot;lower=offsets[qi];upper=offsets[qi+1]
                    for index in range(lower,upper):
                        p=index
                        if wp.static(not body and reverse):p=indices[index]
                        e=elements[p];b=owners[e]
                        if wp.static(body):
                            if b!=target:continue
                        else:
                            if e!=target:continue
                            qi=queries[p]
                        if wp.static(motion):
                            if kinds[qi]!=0:continue
                        acceleration=k.viscosity_element(qi,p,vertices,positions,supports,offsets,elements,shifts,owners,centers,
                            velocity,boundary_velocity,density,mass,mu,normals,free_slip,approach,packing,status)
                        reaction=-mass[qi]*acceleration
                        x,ex=add(reaction[0],x,ex);y,ey=add(reaction[1],y,ey)
                        if wp.static(body):
                            state=moment(positions[qi],shifts[p],vec(centers[b,0],centers[b,1]),reaction,t,et)
                            t=state[0];et=state[1]
            store(target,lane,x,ex,y,ey,t,et,out)

        return SimpleNamespace(viscosity=viscosity)

    return h


def schedule(batch,body=False,motion=False,body_count=0,operator='material',normal_policy=None):
    n=batch.neighbors;lanes=32 if batch.geometry.device.is_cuda else 1
    targets=0
    if body:targets=body_count
    else:targets=batch.e
    slots=batch.n if body else n.element.shape[0]
    workers=1
    if lanes==32:
        # More independent material-element workers fill the GPU on long rows.
        # The 1024-worker FP32 alternative exceeds the load-error budget.
        cap=1024 if batch.evaluator.precision=='float64' else (512 if operator=='material' and not body else 128)
        workers=min(cap,max(1,(slots+max(1,targets)*31)//(max(1,targets)*32)))
        if body and operator=='pressure' and not motion and body_count==1:workers=1
    api=kernels(batch.evaluator.precision,batch.kernel_name,lanes,body,bool(n.build_reverse) and not body,motion,operator,normal_policy=normal_policy,device=batch.geometry.device.alias)
    common=batch._common()+[n.query,n.live_count,n.reverse,n.reverse_offsets]
    return api,targets*lanes*workers,workers,common


def schedules(batch,body=False,motion=False,body_count=0,operator='material',normal_policy=None):
    """Disjoint short/long output owners using existing reverse CSR only."""
    api,count,workers,common=schedule(batch,body,motion,body_count,operator,normal_policy)
    if batch.geometry.device.is_cuda and batch.neighbors.build_reverse and not body:
        precision,kernel=batch.evaluator.precision,batch.kernel_name
        width=4 if operator=='material' else 1
        device=batch.geometry.device.alias
        return ((kernels(precision,kernel,width,False,True,motion,operator,True,normal_policy,device=device),batch.e*width,1,common),
                (kernels(precision,kernel,32,False,True,motion,operator,True,normal_policy,device=device),count,workers,common))
    return ((api,count,workers,common),)
