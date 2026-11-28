"""Discrete Morris no-slip closure and physical particle reaction.

The moving solver consumes canonical FluxBridge moments in one query window.
Standalone triangle benchmark actions still use their original integration
and conservative element partition.
"""
from functools import lru_cache
from types import SimpleNamespace
from typing import Any
import warp as wp


@wp.kernel(enable_backward=False)
def join_status(source: wp.array(dtype=int), status: wp.array(dtype=int)):
    wp.atomic_max(status, 0, source[0])


@lru_cache(None)
def kernels(precision,power,lanes=1,body=False,reverse=False,rotating=False,short_rows=False,solver_rows=False):
    from warpSPHCore.type_config import offset_t
    offset_type = offset_t if solver_rows else wp.int32
    real = getattr(wp,precision)
    vec = wp.vec2 if precision == 'float32' else wp.vec2d
    vec3 = wp.vec3 if precision == 'float32' else wp.vec3d
    if solver_rows:
        from warpSPHCore import KernelFunctions
        from warpSPHCore.kernels.eval_kernel import eval_C_d, eval_dkdq, eval_k
        kernel = {4:KernelFunctions.Wendland2,6:KernelFunctions.Wendland4,8:KernelFunctions.Wendland6}[power].value
    else:
        from ._fluxbridge_triangle import kernels as consumer_kernels
        from ._fluxbridge_loads import kernels as reduction_kernels
        from warpSPHBoundaries.fluxbridge._triangle_morris_local import functions as triangle_functions
        k=consumer_kernels(precision,power)
        integral=k.api.integral;pair=k.pair;coefficients=k.coefficients;normalization=k.normalization
        geometric_contractions=triangle_functions(precision,power).contractions
        reduction=reduction_kernels(precision,power,lanes,body,reverse)
        store,span,moment=reduction.store,reduction.span,reduction.moment

    @wp.func
    def add(value:real,total:real,error:real):
        updated=total+value
        if wp.abs(total)>=wp.abs(value):
            error+=(total-updated)+value
        else:
            error+=(value-updated)+total
        return updated,error

    @wp.func
    def property_at(values:wp.array(dtype=real),qi:int):
        if values.shape[0]==1:return values[0]
        return values[qi]

    @wp.func
    def contact_normal(normals: Any, i: int):
        if wp.static(solver_rows):
            return vec(normals[i][0], normals[i][1])
        else:
            return vec(normals[i,0], normals[i,1])

    @wp.kernel(module='unique',enable_backward=False)
    def guard(offsets:Any,neighbors:Any,counts:wp.array(dtype=int),kinds:wp.array(dtype=int),
              contact:wp.array(dtype=int),distance:wp.array(dtype=real),spacing:wp.array(dtype=real),
              normals:Any,calibration:wp.array(dtype=real),bodies:int,status:wp.array(dtype=int)):
        i=wp.tid();n=kinds.shape[0]
        if wp.static(solver_rows):
            if i<n:
                start=offsets[i]
                if (start<0 or counts[i]<0 or start+offset_type(counts[i])>offset_type(neighbors.shape[0])
                        or contact[i]<-1 or contact[i]>=bodies):
                    wp.atomic_max(status,0,5)
                normal=contact_normal(normals,i)
                if contact[i] >= 0 and kinds[i]==0 and wp.abs(wp.dot(normal,normal)-real(1.))>real(1.e-5):
                    wp.atomic_max(status,0,5)
        else:
            if i==0:
                if offsets[0]!=0 or offsets[n]<0 or offsets[n]>neighbors.shape[0]:wp.atomic_max(status,0,5)
            if i<n:
                if offsets[i]<0 or offsets[i+1]<offsets[i] or offsets[i+1]>neighbors.shape[0]:wp.atomic_max(status,0,5)
                if contact[i]<-1 or contact[i]>=bodies or property_at(spacing,i)<=real(0.) or property_at(calibration,i)<=real(0.):wp.atomic_max(status,0,5)
                if contact[i]>=0 and kinds[i]==0:
                    normal=contact_normal(normals,i)
                    if wp.abs(wp.dot(normal,normal)-real(1.))>real(1.e-5):wp.atomic_max(status,0,5)
            if i<neighbors.shape[0] and i<offsets[n]:
                if neighbors[i]<0 or neighbors[i]>=n:wp.atomic_max(status,0,5)

    @wp.func
    def closure(qi:int,vertices:wp.array3d(dtype=real),positions:wp.array(dtype=vec3),supports:wp.array(dtype=real),
                offsets:wp.array(dtype=int),elements:wp.array(dtype=int),shifts:wp.array(dtype=vec3),
                owners:wp.array(dtype=int),contact:wp.array(dtype=int),distance:wp.array(dtype=real),spacing:wp.array(dtype=real),normals:Any,
                velocity:wp.array2d(dtype=real),body_velocity:wp.array2d(dtype=real),centers:wp.array2d(dtype=real),angular_velocity:wp.array(dtype=real),density:wp.array(dtype=real),mass:wp.array(dtype=real),
                nu:wp.array(dtype=real),calibration:wp.array(dtype=real),fluid_acceleration:wp.array2d(dtype=real),kinds:wp.array(dtype=int),
                fluid_offsets:Any,fluid_neighbors:Any,fluid_counts:wp.array(dtype=int),image:vec3,qmin:wp.array(dtype=real),qmax:wp.array(dtype=real),periodic:wp.array(dtype=bool),
                rest_density:real,packing:real,terms:wp.array2d(dtype=real),row:int,status:wp.array(dtype=int)):
        result=vec(real(0.));weight=real(0.);wall_cover=real(0.)
        b=contact[qi]
        viscosity=property_at(nu,qi);cal=property_at(calibration,qi)
        if status[0]!=0 or kinds[qi]!=0 or b<0 or viscosity==real(0.) or mass[qi]==real(0.):return result,weight
        if wp.static(solver_rows):
            # The compact contact selects the same source image as the moments.
            # Its signed distance determines positive-measure support directly.
            if distance[qi] >= supports[qi]:
                return result,weight
            wall_cover=terms[row,0]
        else:
            for p in range(offsets[qi],offsets[qi+1]):
                va,vb,vc,q=pair(vertices,positions,shifts,qi,elements[p],p)
                overlap=wp.max(real(0.),integral(va,vb,vc,q,supports[qi],coefficients,normalization))
                wall_cover+=packing*overlap
                if owners[elements[p]]==b:
                    weight+=overlap
            if weight==real(0.):return result,weight
        normal=contact_normal(normals,qi);d=wp.max(distance[qi],real(.25)*property_at(spacing,qi));h=supports[qi]
        S0=real(0.);S1=real(0.);S2=real(0.);e0=real(0.);e1=real(0.);e2=real(0.)
        first=vec(real(0.));first_error=vec(real(0.))
        cover=wall_cover;cover_error=real(0.);self_seen=bool(False)
        start=fluid_offsets[qi]
        if wp.static(solver_rows):
            count=fluid_counts[qi]
        else:
            count=fluid_offsets[qi+1]-start
        for index in range(count):
            neighbor=fluid_neighbors[start+offset_type(index)]
            if wp.static(solver_rows) and (neighbor<0 or wp.int64(neighbor)>=wp.int64(kinds.shape[0])):
                wp.atomic_max(status,0,5)
                continue
            j=wp.int32(neighbor)
            if kinds[j]!=0:continue
            if j==qi:
                if self_seen:wp.atomic_max(status,0,5)
                self_seen=True
                continue
            delta=positions[j]-positions[qi]
            for axis in range(2):
                if periodic[axis]:
                    length=qmax[axis]-qmin[axis]
                    delta[axis]-=length*wp.round(delta[axis]/length)
            r2=delta[0]*delta[0]+delta[1]*delta[1];r=wp.sqrt(r2)/h
            if r>=real(1.):continue
            shape=real(0.)
            K=real(0.)
            if wp.static(solver_rows):
                norm=eval_C_d(2,wp.static(kernel))
                shape=norm*eval_k(r,2,wp.static(kernel))
                K=norm*eval_dkdq(r,2,wp.static(kernel))*r/(h*h*(r2+real(.0025)*h*h))
            else:
                z=real(1.)-r
                polynomial=coefficients[0]+r*(coefficients[1]+r*(coefficients[2]+r*coefficients[3]))
                zpower=real(1.)
                for exponent in range(wp.static(power-1)):
                    zpower*=z
                shape=normalization*zpower*z*polynomial
                derivative_ratio=(real(2.)*coefficients[2]-real(wp.static(power+1))*coefficients[1]
                    +r*(real(3.)*coefficients[3]-real(wp.static(power+2))*coefficients[2]-r*real(wp.static(power+3))*coefficients[3]))
                K=normalization*zpower*derivative_ratio*r*r/(h*h*(r2+real(.0025)*h*h))
            apparent=mass[j]/density[j]
            pair_weight=apparent*(density[qi]+density[j])/(real(2.)*density[qi])*K
            s=d+delta[0]*normal[0]+delta[1]*normal[1]
            S0,e0=add(pair_weight,S0,e0);S1,e1=add(pair_weight*s,S1,e1);S2,e2=add(pair_weight*s*s,S2,e2)
            if wp.static(rotating):
                for axis in range(2):
                    value,error=add(-pair_weight*delta[axis],first[axis],first_error[axis]);first[axis]=value;first_error[axis]=error
            cover,cover_error=add(apparent*shape/(h*h),cover,cover_error)
        self_shape=real(0.)
        if wp.static(solver_rows):
            self_shape=eval_C_d(2,wp.static(kernel))*eval_k(real(0.),2,wp.static(kernel))
        else:
            self_shape=normalization*coefficients[0]
        cover+=cover_error+mass[qi]/density[qi]*self_shape/(h*h)
        G=(S0+e0)-(S1+e1)/d
        H=real(.5)*(-cal-(S2+e2)+d*(S1+e1))
        blend=wp.clamp((cover-real(.92))/real(.05),real(0.),real(1.))
        first+=first_error
        if blend<real(1.):
            geometric=vec3(real(0.))
            if wp.static(solver_rows):
                geometric=vec3(terms[row,1],terms[row,2],terms[row,3])
            else:
                geometric_error=vec3(real(0.))
                for p in range(offsets[qi],offsets[qi+1]):
                    if owners[elements[p]]!=b:continue
                    va,vb,vc,q=pair(vertices,positions,shifts,qi,elements[p],p)
                    term=geometric_contractions(va,vb,vc,q,h,normal,normalization)
                    for axis in range(3):
                        value,error=add(term[axis],geometric[axis],geometric_error[axis])
                        geometric[axis]=value
                        geometric_error[axis]=error
                geometric+=geometric_error
            first_geometric=vec(geometric[0],geometric[1]);normal_first=wp.dot(normal,first_geometric)
            G=blend*G+(real(1.)-blend)*normal_first/d
            H=blend*H+(real(1.)-blend)*real(.5)*(geometric[2]+d*normal_first)
            if wp.static(rotating):first=blend*first+(real(1.)-blend)*first_geometric
        ratio=real(2.)*packing*rest_density/(density[qi]*cal);denominator=real(1.)+ratio*H
        if wp.abs(denominator)<=real(wp.static(64.*(2.**-23 if precision=='float32' else 2.**-52)))*(real(1.)+wp.abs(ratio*H)):
            wp.atomic_max(status,0,6);return result,weight
        relative=vec(velocity[qi,0]-body_velocity[b,0],velocity[qi,1]-body_velocity[b,1])
        beta=real(2.)*viscosity*packing*rest_density/density[qi]
        rotation=vec(real(0.))
        if wp.static(rotating):
            omega=angular_velocity[b];lever=vec(positions[qi][0]-centers[b,0],positions[qi][1]-centers[b,1])
            if wp.static(solver_rows):
                lever -= vec(image[0],image[1])
            else:
                for axis in range(2):
                    if periodic[axis]:
                        length=qmax[axis]-qmin[axis];lever[axis]-=length*wp.round(lever[axis]/length)
            relative-=omega*vec(-lever[1],lever[0])
            rotation=beta*omega*vec(-first[1],first[0])
        fluid=vec(fluid_acceleration[qi,0],fluid_acceleration[qi,1])
        if viscosity>real(0.):result=-(beta*G*relative+ratio*H*fluid+rotation)/denominator
        return result,weight

    @wp.kernel(module='unique',enable_backward=False)
    def point(vertices:wp.array3d(dtype=real),positions:wp.array(dtype=vec3),supports:wp.array(dtype=real),
              offsets:wp.array(dtype=int),elements:wp.array(dtype=int),shifts:wp.array(dtype=vec3),
              owners:wp.array(dtype=int),contact:wp.array(dtype=int),distance:wp.array(dtype=real),spacing:wp.array(dtype=real),normals:Any,
              velocity:wp.array2d(dtype=real),body_velocity:wp.array2d(dtype=real),centers:wp.array2d(dtype=real),angular_velocity:wp.array(dtype=real),density:wp.array(dtype=real),mass:wp.array(dtype=real),
              nu:wp.array(dtype=real),calibration:wp.array(dtype=real),fluid_acceleration:wp.array2d(dtype=real),kinds:wp.array(dtype=int),
              fluid_offsets:Any,fluid_neighbors:Any,fluid_counts:wp.array(dtype=int),contact_shift:wp.array(dtype=vec3),
              qmin:wp.array(dtype=real),qmax:wp.array(dtype=real),periodic:wp.array(dtype=bool),
              rest_density:real,packing:real,normalized_packing:wp.array(dtype=real),
              terms:wp.array2d(dtype=real),query_first:int,selected_body:int,
              force:wp.array2d(dtype=real),body_load:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        row=wp.tid()
        qi=query_first+row
        if wp.static(solver_rows):
            if selected_body != contact[qi]:
                return
        if normalized_packing.shape[0] != 0:
            packing = normalized_packing[0]
        image=vec3(real(0.))
        if wp.static(solver_rows):
            image=contact_shift[qi]
        a,_=closure(qi,vertices,positions,supports,offsets,elements,shifts,owners,contact,distance,spacing,normals,velocity,body_velocity,centers,angular_velocity,
            density,mass,nu,calibration,fluid_acceleration,kinds,fluid_offsets,fluid_neighbors,fluid_counts,image,qmin,qmax,periodic,rest_density,packing,
            terms,row,status)
        if wp.static(solver_rows):
            force[qi,0]=a[0];force[qi,1]=a[1]
            b = contact[qi]
            if status[0] == 0 and (a[0] != real(0.) or a[1] != real(0.)):
                reaction = -mass[qi]*a
                x = positions[qi] - image
                rx, ry = x[0]-centers[b,0], x[1]-centers[b,1]
                wp.atomic_add(body_load,b,0,reaction[0])
                wp.atomic_add(body_load,b,1,reaction[1])
                wp.atomic_add(body_load,b,2,rx*reaction[1]-ry*reaction[0])
        else:
            force[qi,0]=mass[qi]*a[0];force[qi,1]=mass[qi]*a[1]

    @wp.kernel(enable_backward=False)
    def finite(array:wp.array(dtype=real),status:wp.array(dtype=int),positive:bool,nonnegative:bool):
        value=array[wp.tid()]
        if not wp.isfinite(value) or (positive and value<=real(0.)) or (nonnegative and value<real(0.)):
            wp.atomic_max(status,0,5)

    @wp.kernel(enable_backward=False)
    def gate(array:wp.array(dtype=real),status:wp.array(dtype=int)):
        if status[0]!=0:
            array[wp.tid()]=real(wp.nan)

    if not solver_rows:
        @wp.kernel(module='unique',enable_backward=False)
        def loads(vertices:wp.array3d(dtype=real),positions:wp.array(dtype=vec3),supports:wp.array(dtype=real),
                  offsets:wp.array(dtype=int),elements:wp.array(dtype=int),shifts:wp.array(dtype=vec3),
                  owners:wp.array(dtype=int),contact:wp.array(dtype=int),centers:wp.array2d(dtype=real),force:wp.array2d(dtype=real),
                  queries:wp.array(dtype=int),live:wp.array(dtype=wp.int64),indices:wp.array(dtype=int),reverse_offsets:wp.array(dtype=int),
                  workers:int,out:wp.array2d(dtype=real),status:wp.array(dtype=int)):
            tid=wp.tid();target=tid//(wp.static(lanes)*workers);lane=tid%wp.static(lanes);worker=(tid//wp.static(lanes))%workers
            if wp.static(short_rows and reverse and not body):
                degree=reverse_offsets[target+1]-reverse_offsets[target]
                if wp.static(lanes==1):
                    if degree>32:return
                elif degree<=32:return
            x=real(0.);ex=real(0.);y=real(0.);ey=real(0.);t=real(0.);et=real(0.)
            if status[0]==0:
                begin,end=span(target,positions,live,reverse_offsets)
                for slot in range(begin+worker*wp.static(lanes)+lane,end,workers*wp.static(lanes)):
                    qi=slot;selected=int(-1)
                    if wp.static(not body):
                        selected=slot
                        if wp.static(reverse):selected=indices[slot]
                        if elements[selected]!=target:continue
                        qi=queries[selected]
                    b=contact[qi]
                    if b<0:continue
                    if wp.static(body):
                        if b!=target:continue
                    elif owners[target]!=b:continue
                    # This is the requested final particle force, not saved analytic
                    # state. Only current overlap weights are recomputed for loads.
                    reaction=-vec(force[qi,0],force[qi,1])
                    if reaction[0]==real(0.) and reaction[1]==real(0.):continue
                    if wp.static(body):
                        # Equal image shifts give an identical lever for every
                        # partition term, so normalization cancels exactly. Inspect
                        # live CSR metadata; do not assume a wall has compact extent.
                        same_image=bool(True);found=bool(False);image=vec3(real(0.))
                        for p in range(offsets[qi],offsets[qi+1]):
                            if owners[elements[p]]!=b:continue
                            if not found:image=shifts[p];found=True
                            elif shifts[p][0]!=image[0] or shifts[p][1]!=image[1]:same_image=False;break
                        if found and same_image:
                            x,ex=add(reaction[0],x,ex);y,ey=add(reaction[1],y,ey)
                            state=moment(positions[qi],image,vec(centers[b,0],centers[b,1]),reaction,t,et)
                            t=state[0];et=state[1]
                            continue
                    weight=real(0.);selected_weight=real(0.);torque=real(0.);torque_error=real(0.)
                    for p in range(offsets[qi],offsets[qi+1]):
                        e=elements[p]
                        if owners[e]!=b:continue
                        va,vb,vc,q=pair(vertices,positions,shifts,qi,e,p)
                        w=wp.max(real(0.),integral(va,vb,vc,q,supports[qi],coefficients,normalization))
                        weight+=w
                        if wp.static(body):
                            # Each periodic image uses its source-tile lever. Do not
                            # minimum-image a domain-spanning wall's torque.
                            state=moment(positions[qi],shifts[p],vec(centers[b,0],centers[b,1]),w*reaction,torque,torque_error)
                            torque=state[0];torque_error=state[1]
                        elif p==selected:selected_weight=w
                    if weight==real(0.):continue
                    if wp.static(body):
                        t,et=add((torque+torque_error)/weight,t,et)
                    else:reaction*=selected_weight/weight
                    x,ex=add(reaction[0],x,ex);y,ey=add(reaction[1],y,ey)
            store(target,lane,x,ex,y,ey,t,et,out)

    return SimpleNamespace(**locals())


def apply(batch,velocity,body_velocity,density,mass,kinematic_viscosity,calibration,fluid_acceleration,kinds,
          fluid_offsets,fluid_neighbors,contact_body,distance,spacing,normals,owners,centers,*,force,reactions,body_loads,status,rest_density,packing=1.,angular_velocity=None):
    from ._fluxbridge_loads import schedule
    n,e,b=batch.n,batch.e,centers.shape[0]
    for value in (kinematic_viscosity,calibration,spacing):
        if not isinstance(value,wp.array) or value.shape not in ((1,),(n,)):
            raise ValueError('viscosity, calibration and spacing require one resident scalar or one value per query')
    batch._array(fluid_offsets,(n+1,),'fluid offsets',int)
    batch._array(fluid_neighbors,(fluid_neighbors.size,),'fluid neighbors',int)
    batch._array(normals,(n,2),'contact normals',None)
    batch._array(reactions,(e,2),'element loads',None)
    batch._array(contact_body,(n,),'nearest contact body',int)
    batch._array(owners,(e,),'element body IDs',int)
    batch._array(body_loads,(b,3),'body loads',None)
    rotating=angular_velocity is not None
    if rotating:batch._array(angular_velocity,(b,),'angular velocity')
    inputs=(velocity,body_velocity,density,mass,kinematic_viscosity,calibration,fluid_acceleration,kinds,fluid_offsets,fluid_neighbors,distance,spacing,normals,centers,contact_body,owners)
    specs=((velocity,(n,2),'velocity',None),(body_velocity,(b,2),'body velocity',None),(density,(n,),'density',None),(mass,(n,),'mass',None),
           (kinematic_viscosity,kinematic_viscosity.shape,'kinematic viscosity',None),(calibration,calibration.shape,'Morris calibration',None),(fluid_acceleration,(n,2),'fluid viscous acceleration',None),
           (kinds,(n,),'particle kinds',int),(distance,(n,),'contact distance',None),(spacing,spacing.shape,'particle spacing',None),
           (centers,(b,2),'body centers',None),(force,(n,2),'physical output',None))
    for a,shape,name,dtype in specs:batch._array(a,shape,name,dtype)
    packing=batch._packing(packing);rest_density=batch._packing(rest_density)
    outputs=(force,reactions,body_loads)
    if rotating:inputs+= (angular_velocity,)
    else:angular_velocity=density
    batch._begin(inputs,outputs,status,positive=(density,calibration,spacing),nonnegative=(mass,kinematic_viscosity))
    dev=batch.geometry.device
    k=kernels(batch.evaluator.precision,batch.support_power,rotating=rotating)
    wp.launch(k.guard,max(1,n,fluid_neighbors.size),inputs=[
        fluid_offsets,fluid_neighbors,None,kinds,contact_body,distance,spacing,normals,calibration,b,status],device=dev)
    if e:wp.launch(batch.k.body_guard,e,inputs=[owners,b,status],device=dev)
    search=batch.neighbors.search
    common=batch._common()+[owners,contact_body,distance,spacing,normals,velocity,body_velocity,centers,angular_velocity,density,mass,kinematic_viscosity,calibration,fluid_acceleration,kinds,
                            fluid_offsets,fluid_neighbors,None,None,search.qmin,search.qmax,search.periodic,rest_density,packing]
    if n:wp.launch(k.point,n,inputs=common+[None,None,0,-1,force,body_loads,status],device=dev,block_dim=batch._block_dim)
    reverse=bool(batch.neighbors.build_reverse)
    short_rows=dev.is_cuda and reverse
    load_common=batch._common()+[owners,contact_body,centers,force,
        batch.neighbors.query,batch.neighbors.live_count,batch.neighbors.reverse,batch.neighbors.reverse_offsets]
    if short_rows and e:
        # Each short CSR row belongs to one thread and writes its final element
        # load directly. Long rows retain the bounded compensated warp scheme.
        short=kernels(batch.evaluator.precision,batch.support_power,1,False,True,rotating,True)
        wp.launch(short.loads,e,inputs=load_common+[1,reactions,status],device=dev,block_dim=batch._block_dim)
    for body,out in ((False,reactions),(True,body_loads)):
        _,count,workers,_=schedule(batch,body,False,b)
        load=kernels(batch.evaluator.precision,batch.support_power,32 if dev.is_cuda else 1,body,reverse and not body,rotating,short_rows and not body)
        if count:wp.launch(load.loads,count,inputs=load_common+[workers,out,status],device=dev,block_dim=batch._block_dim)
    batch._finish(outputs,status)
    return outputs

def apply_rigid(wall,state,fluid_acceleration,adjacency):
    """Apply the fluid closure and reaction using the shared geometric terms."""
    from .fluxbridgeDevice import wall_kernel_name

    power = {'w2':4,'w4':6,'w6':8}[wall_kernel_name(wall.config.kernel)]
    k = kernels(wall.precision,power,rotating=True,solver_rows=True)
    device, n = wall.device, wall.n
    status, term_status = wall._rigid_status, wall._rigid_morris_moment_status
    contact_status = wall._rigid_contact_status
    wp.copy(status,contact_status)
    force, reaction = wall.outputs['viscosity'], wall._rigid_viscosity
    reaction.zero_()
    force.zero_()
    if not n:
        return force
    velocity,density,mass,kinds,supports,fluid = (wp.from_torch(t) for t in (
        state.velocities,state.densities,state.masses,state.kinds,state.supports,fluid_acceleration))
    offsets,neighbors,counts = (wp.from_torch(t) for t in (
        adjacency.edgeOffsets,adjacency.paddedJ,adjacency.numNeighbors))
    body_ids,distance,normal = wall._rigid_contact,wall.distance,wall.normal
    spacing,calibration,nu = wall._rigid_spacing,wall._rigid_calibration,wall._rigid_nu
    for array in (velocity,wall._rigid_velocity,density,mass,nu,calibration,fluid,spacing,distance,wall._rigid_centers,wall._rigid_spin):
        flat = array.reshape((array.size,))
        wp.launch(k.finite,array.size,[
            flat,status,any(array is v for v in (density,calibration,spacing)),
            any(array is v for v in (mass,nu))],device=device)
    wp.launch(k.guard,n,[offsets,neighbors,counts,kinds,body_ids,distance,spacing,
                         normal,calibration,len(wall.rigid_bodies),status],device=device)
    lo,hi,periodic = wall._rigid_domain
    tile = wall._rigid_term_window
    flat = tile.reshape((tile.size,))
    for body in range(len(wall.rigid_bodies)):
        for first in range(0,n,tile.shape[0]):
            count = min(tile.shape[0],n-first)
            terms = flat[:4*count].reshape((count,4))
            wall.batch.rigid_morris_moments_device(terms,body=body,body_ids=body_ids,
                normals=normal,source_translation=wall._rigid_image,packing=wall._rigid_packing,
                contact_status=contact_status,status=term_status,query_first=first,include_selected_occupancy=False)
            wp.launch(join_status,1,[term_status,status],device=device)
            wp.launch(k.point,count,[None,wall.q,supports,None,None,None,None,body_ids,distance,spacing,normal,
                velocity,wall._rigid_velocity,wall._rigid_centers,wall._rigid_spin,density,mass,nu,calibration,fluid,kinds,
                offsets,neighbors,counts,wall._rigid_image,lo,hi,periodic,k.real(wall.scheme.fluid.restDensity),
                k.real(wall.wm),wall._rigid_packing,terms,first,body,force,reaction,status],device=device)
    for array in (force,reaction):
        output = array.reshape((array.size,))
        wp.launch(k.finite,array.size,[output,status,False,False],device=device)
    for array in (force,reaction):
        wp.launch(k.gate,array.size,[array.reshape((array.size,)),status],device=device)
    return force
