"""Constant-field consumer actions on the shared triangle geometry/adjacency.

Every action reads the original vertices and live physical inputs and writes
only its requested final outputs. There is no integration plan, saved moment
bundle, physical preparation, or numeric scratch allocation.
"""
from functools import lru_cache
import math
from types import SimpleNamespace

import warp as wp

from warpSPHBoundaries.fluxbridge._triangle_direct_jets import functions
from warpSPHBoundaries.fluxbridge.device_buffers import reject_output_overlap
from warpSPHBoundaries.fluxbridge.device_buffers import require_array


@lru_cache(None)
def kernels(precision, power, normal_policy=None):
    api = functions(precision, power)
    real, vec = api.real, api.vec
    vec3 = wp.vec3 if precision == 'float32' else wp.vec3d
    radial, norm = {
        4: ((1., 4., 0., 0.), 2.2281692032865346),
        6: ((1., 6., 35./3., 0.), 2.864788975654116),
        8: ((1., 8., 25., 32.), 3.5468815889050967),
    }[power]
    coefficients = api.polynomial(*radial)
    normalization = real(norm)
    from warpSPHBoundaries.fluxbridge._triangle_sector import functions as geometry_functions
    geometry_api=geometry_functions(precision)

    @wp.func
    def pair(vertices: wp.array3d(dtype=real), positions: wp.array(dtype=vec3),
             shifts: wp.array(dtype=vec3), qi: int, e: int, p: int):
        a = vec(vertices[e, 0, 0], vertices[e, 0, 1])
        b = vec(vertices[e, 1, 0], vertices[e, 1, 1])
        c = vec(vertices[e, 2, 0], vertices[e, 2, 1])
        q = vec(positions[qi][0]-shifts[p][0], positions[qi][1]-shifts[p][1])
        return a, b, c, q

    @wp.kernel(module='unique', enable_backward=False)
    def guard(positions: wp.array(dtype=vec3), supports: wp.array(dtype=real),
              offsets: wp.array(dtype=int), elements: wp.array(dtype=int), queries: wp.array(dtype=int),
              shifts: wp.array(dtype=vec3), live: wp.array(dtype=wp.int64), count: int,
              geometry_status: wp.array(dtype=int), search_status: wp.array(dtype=int),
              generation: wp.array(dtype=wp.int64), saved_generation: wp.array(dtype=wp.int64),
              search_generation: wp.array(dtype=wp.int64), saved_search: wp.array(dtype=wp.int64),
              status: wp.array(dtype=int)):
        i = wp.tid()
        if i == 0:
            wp.atomic_max(status, 0, geometry_status[0])
            wp.atomic_max(status, 0, search_status[0])
            if generation[0] != saved_generation[0] or search_generation[0] != saved_search[0]:
                wp.atomic_max(status, 0, 7)
            if live[0] < wp.int64(0) or live[0] > wp.int64(elements.shape[0]):
                wp.atomic_max(status, 0, 2)
            if offsets[0] != 0 or wp.int64(offsets[positions.shape[0]]) != live[0]:
                wp.atomic_max(status, 0, 2)
        if i < positions.shape[0]:
            valid = wp.isfinite(positions[i][0]) and wp.isfinite(positions[i][1]) and positions[i][2] == real(0.)
            valid = valid and wp.isfinite(supports[i]) and supports[i] > real(0.)
            valid = valid and offsets[i] >= 0 and offsets[i+1] >= offsets[i] and wp.int64(offsets[i+1]) <= live[0]
            if not valid: wp.atomic_max(status, 0, 5)
        if wp.int64(i) < live[0] and i < elements.shape[0]:
            valid = elements[i] >= 0 and elements[i] < count
            qi=queries[i]
            valid=valid and qi>=0 and qi<positions.shape[0]
            if qi>=0 and qi<positions.shape[0]:valid=valid and offsets[qi]<=i and i<offsets[qi+1]
            valid = valid and wp.isfinite(shifts[i][0]) and wp.isfinite(shifts[i][1]) and shifts[i][2] == real(0.)
            if not valid: wp.atomic_max(status, 0, 5)

    @wp.kernel(module='unique', enable_backward=False)
    def finite(values: wp.array(dtype=real), status: wp.array(dtype=int), positive: bool, nonnegative: bool):
        value = values[wp.tid()]
        if not wp.isfinite(value) or (positive and value <= real(0.)) or (nonnegative and value < real(0.)):
            wp.atomic_max(status, 0, 5)

    @wp.kernel(module='unique', enable_backward=False)
    def gate(values: wp.array(dtype=real), status: wp.array(dtype=int)):
        if status[0] != 0: values[wp.tid()] = real(wp.nan)

    @wp.kernel(module='unique', enable_backward=False)
    def body_guard(owners: wp.array(dtype=int), bodies: int, status: wp.array(dtype=int)):
        e = wp.tid()
        if owners[e] < 0 or owners[e] >= bodies: wp.atomic_max(status, 0, 5)

    @wp.kernel(module='unique',enable_backward=False)
    def sector_area(vertices:wp.array3d(dtype=real),positions:wp.array(dtype=vec3),supports:wp.array(dtype=real),
                    offsets:wp.array(dtype=int),elements:wp.array(dtype=int),shifts:wp.array(dtype=vec3),
                    axes:wp.array2d(dtype=real),half_angle:real,out:wp.array(dtype=real),status:wp.array(dtype=int)):
        qi=wp.tid();area=real(0.)
        if status[0]==0:
            direction=vec(axes[qi,0],axes[qi,1])
            for p in range(offsets[qi],offsets[qi+1]):
                a,b,c,q=pair(vertices,positions,shifts,qi,elements[p],p)
                area+=geometry_api.sector_area(a,b,c,q,supports[qi],direction,half_angle)
        out[qi]=area

    @wp.kernel(module='unique',enable_backward=False)
    def direction_extreme(vertices:wp.array3d(dtype=real),positions:wp.array(dtype=vec3),supports:wp.array(dtype=real),
                          offsets:wp.array(dtype=int),elements:wp.array(dtype=int),shifts:wp.array(dtype=vec3),
                          owners:wp.array(dtype=int),directions:wp.array3d(dtype=real),out:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        body,qi=wp.tid();extreme=real(0.)
        if status[0]==0:
            direction=vec(directions[body,qi,0],directions[body,qi,1])
            for p in range(offsets[qi],offsets[qi+1]):
                e=elements[p]
                if owners[e]==body:
                    a,b,c,q=pair(vertices,positions,shifts,qi,e,p)
                    extreme=wp.max(extreme,geometry_api.direction_extreme(a,b,c,q,supports[qi],direction))
        out[body,qi]=extreme

    @wp.kernel(module='unique',enable_backward=False)
    def renormalize(vertices:wp.array3d(dtype=real),positions:wp.array(dtype=vec3),supports:wp.array(dtype=real),
                    offsets:wp.array(dtype=int),elements:wp.array(dtype=int),shifts:wp.array(dtype=vec3),
                    fluid:wp.array3d(dtype=real),packing:real,inverse:wp.array3d(dtype=real),minimum:wp.array(dtype=real),
                    status:wp.array(dtype=int)):
        qi=wp.tid();a=fluid[qi,0,0];b=fluid[qi,1,0];d=fluid[qi,1,1]
        if status[0]==0:
            for p in range(offsets[qi],offsets[qi+1]):
                va,vb,vc,q=pair(vertices,positions,shifts,qi,elements[p],p)
                moment=api.covariance(va,vb,vc,q,supports[qi],coefficients,normalization)
                a+=packing*moment[0,0];b+=packing*moment[0,1];d+=packing*moment[1,1]
        mid=real(.5)*(a+d);difference=real(.5)*(a-d);disc=wp.sqrt(difference*difference+b*b)
        l1=mid+disc;l2=mid-disc
        minimum[qi]=wp.min(wp.abs(l1),wp.abs(l2))
        u=vec(b,l1-a);alternative=vec(l1-d,b)
        if wp.dot(alternative,alternative)>wp.dot(u,u):u=alternative
        length=wp.length(u)
        if length>real(0.):u/=length
        else:u=vec(real(1.),real(0.))
        w=vec(-u[1],u[0]);c1=real(0.);c2=real(0.)
        cut=real(wp.static(2.*(2.**-23 if precision=='float32' else 2.**-52)))*wp.max(wp.abs(l1),wp.abs(l2))
        if wp.abs(l1)>cut:c1=real(1.)/l1
        if wp.abs(l2)>cut:c2=real(1.)/l2
        for i in range(2):
            for j in range(2):inverse[qi,i,j]=c1*u[i]*u[j]+c2*w[i]*w[j]

    @wp.kernel(module='unique',enable_backward=False)
    def detector(vertices:wp.array3d(dtype=real),positions:wp.array(dtype=vec3),supports:wp.array(dtype=real),
                 offsets:wp.array(dtype=int),elements:wp.array(dtype=int),shifts:wp.array(dtype=vec3),
                 fluid_cover:wp.array2d(dtype=real),fluid_wedge_count:wp.array(dtype=real),fluid_count:wp.array(dtype=real),
                 number_density:real,half_angle:real,out:wp.array(dtype=int),status:wp.array(dtype=int)):
        qi=wp.tid();cover=vec(fluid_cover[qi,0],fluid_cover[qi,1]);wedge=fluid_wedge_count[qi];full=fluid_count[qi]
        if status[0]==0:
            for p in range(offsets[qi],offsets[qi+1]):
                a,b,c,q=pair(vertices,positions,shifts,qi,elements[p],p)
                cover-=number_density*real(1.04719755119659774615)*supports[qi]*supports[qi]*supports[qi]*api.cone_gradient(a,b,c,q,supports[qi])
            length=wp.length(cover);axis=vec(real(1.),real(0.))
            if not wp.isfinite(length):wp.atomic_max(status,0,6)
            if length>real(0.):axis=cover/length
            for p in range(offsets[qi],offsets[qi+1]):
                a,b,c,q=pair(vertices,positions,shifts,qi,elements[p],p)
                if length>real(1.e-12):wedge+=number_density*geometry_api.sector_area(a,b,c,q,supports[qi],axis,half_angle)
                full+=number_density*geometry_api.sector_area(a,b,c,q,supports[qi],vec(real(1.),real(0.)),real(3.14159265358979323846))
            count=full
            if length>real(1.e-12):count=wedge
            if not wp.isfinite(count):wp.atomic_max(status,0,6)
            out[qi]=int(count<real(.5))

    @wp.kernel(module='unique',enable_backward=False)
    def gate_mask(out:wp.array(dtype=int),status:wp.array(dtype=int)):
        if status[0]!=0:out[wp.tid()]=0

    @wp.kernel(module='unique',enable_backward=False)
    def cover_axis(vertices:wp.array3d(dtype=real),positions:wp.array(dtype=vec3),supports:wp.array(dtype=real),
                   offsets:wp.array(dtype=int),elements:wp.array(dtype=int),shifts:wp.array(dtype=vec3),
                   fluid_cover:wp.array2d(dtype=real),number_density:real,out:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        qi=wp.tid();cover=vec(fluid_cover[qi,0],fluid_cover[qi,1])
        if status[0]==0:
            for p in range(offsets[qi],offsets[qi+1]):
                a,b,c,q=pair(vertices,positions,shifts,qi,elements[p],p)
                cover-=number_density*real(1.04719755119659774615)*supports[qi]*supports[qi]*supports[qi]*api.cone_gradient(a,b,c,q,supports[qi])
        length=wp.length(cover);axis=vec(real(0.))
        if length>real(0.):axis=cover/length
        if not wp.isfinite(length):wp.atomic_max(status,0,6)
        out[qi,0]=axis[0];out[qi,1]=axis[1]

    @wp.kernel(module='unique',enable_backward=False)
    def characteristic_velocity(vertices:wp.array3d(dtype=real),positions:wp.array(dtype=vec3),supports:wp.array(dtype=real),
                                offsets:wp.array(dtype=int),elements:wp.array(dtype=int),shifts:wp.array(dtype=vec3),
                                owners:wp.array(dtype=int),velocity:wp.array2d(dtype=real),body_velocity:wp.array2d(dtype=real),
                                pinned:wp.array(dtype=bool),no_slip:wp.array(dtype=bool),out:wp.array(dtype=real),status:wp.array(dtype=int)):
        qi=wp.tid();maximum=real(0.)
        if status[0]==0:
            v=vec(velocity[qi,0],velocity[qi,1])
            for anchor in range(offsets[qi],offsets[qi+1]):
                body=owners[elements[anchor]];first=bool(True)
                for previous in range(offsets[qi],anchor):
                    if owners[elements[previous]]==body:first=False
                if not first:continue
                G=vec(real(0.))
                for p in range(offsets[qi],offsets[qi+1]):
                    e=elements[p]
                    if owners[e]==body:
                        a,b,c,q=pair(vertices,positions,shifts,qi,e,p)
                        G+=api.gradient(a,b,c,q,supports[qi],coefficients,normalization)
                normal=vec(real(0.));length=wp.length(G)
                if length>real(0.):normal=G/length
                ub=vec(body_velocity[body,0],body_velocity[body,1]);w=v-ub;wn=wp.dot(w,normal)*normal;wt=w-wn
                relative=ub+wt-wn-v
                if no_slip[body]:relative=ub-wt-v
                if pinned[body]:relative=-v
                extreme=real(0.)
                for p in range(offsets[qi],offsets[qi+1]):
                    e=elements[p]
                    if owners[e]==body:
                        a,b,c,q=pair(vertices,positions,shifts,qi,e,p)
                        extreme=wp.max(extreme,geometry_api.direction_extreme(a,b,c,q,supports[qi],relative))
                maximum=wp.max(maximum,wp.length(relative)*extreme)
        out[qi]=maximum

    @wp.func
    def continuity_at(qi:int, vertices: wp.array3d(dtype=real), positions: wp.array(dtype=vec3), supports: wp.array(dtype=real),
                   offsets: wp.array(dtype=int), elements: wp.array(dtype=int), shifts: wp.array(dtype=vec3),
                   velocity: wp.array2d(dtype=real), boundary_velocity: wp.array2d(dtype=real), density: wp.array(dtype=real),
                   packing: real, status: wp.array(dtype=int)):
        value = real(0.)
        if status[0] == 0:
            for p in range(offsets[qi], offsets[qi+1]):
                e = elements[p]
                a, b, c, q = pair(vertices, positions, shifts, qi, e, p)
                g = api.gradient(a, b, c, q, supports[qi], coefficients, normalization)
                slip = vec(velocity[qi, 0]-boundary_velocity[e, 0], velocity[qi, 1]-boundary_velocity[e, 1])
                value += real(2.)*density[qi]*packing*wp.dot(slip, g)
        return value

    @wp.kernel(module='unique', enable_backward=False)
    def continuity(vertices: wp.array3d(dtype=real), positions: wp.array(dtype=vec3), supports: wp.array(dtype=real),
                   offsets: wp.array(dtype=int), elements: wp.array(dtype=int), shifts: wp.array(dtype=vec3),
                   velocity: wp.array2d(dtype=real), boundary_velocity: wp.array2d(dtype=real), density: wp.array(dtype=real),
                   packing: real, out: wp.array(dtype=real), status: wp.array(dtype=int)):
        qi = wp.tid()
        value = continuity_at(qi, vertices, positions, supports, offsets, elements, shifts, velocity, boundary_velocity, density, packing, status)
        out[qi] = value

    @wp.kernel(module='unique',enable_backward=False)
    def density(vertices:wp.array3d(dtype=real),positions:wp.array(dtype=vec3),supports:wp.array(dtype=real),
                offsets:wp.array(dtype=int),elements:wp.array(dtype=int),shifts:wp.array(dtype=vec3),
                fluid:wp.array(dtype=real),rest_density:real,packing:real,out:wp.array(dtype=real),status:wp.array(dtype=int)):
        qi=wp.tid();value=real(0.)
        if status[0]==0:
            value=fluid[qi]
            for p in range(offsets[qi],offsets[qi+1]):
                a,b,c,q=pair(vertices,positions,shifts,qi,elements[p],p)
                value+=rest_density*packing*api.integral(a,b,c,q,supports[qi],coefficients,normalization)
        out[qi]=value

    @wp.kernel(module='unique',enable_backward=False)
    def concentration_gradient(vertices:wp.array3d(dtype=real),positions:wp.array(dtype=vec3),supports:wp.array(dtype=real),
                               offsets:wp.array(dtype=int),elements:wp.array(dtype=int),shifts:wp.array(dtype=vec3),
                               density:wp.array(dtype=real),rest_density:real,packing:real,volume_weighted:bool,
                               shift:bool,out:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        qi=wp.tid();value=vec(real(0.))
        if status[0]==0:
            for p in range(offsets[qi],offsets[qi+1]):
                a,b,c,q=pair(vertices,positions,shifts,qi,elements[p],p)
                value+=api.gradient(a,b,c,q,supports[qi],coefficients,normalization)
            value*=packing
            if volume_weighted or shift:value*=rest_density/density[qi]
            if shift and not volume_weighted:value*=real(.25)
        out[qi,0]=value[0];out[qi,1]=value[1]

    @wp.func
    def pressure_parameters(qi:int, body:int, target:int, vertices: wp.array3d(dtype=real), positions: wp.array(dtype=vec3), supports: wp.array(dtype=real),
                 offsets: wp.array(dtype=int), elements: wp.array(dtype=int), shifts: wp.array(dtype=vec3),
                 owners: wp.array(dtype=int), centers: wp.array2d(dtype=real),
                 pressure: wp.array(dtype=real), sign: real, density: wp.array(dtype=real), mass: wp.array(dtype=real),
                 field: vec, packing: real, clamp: bool, normal_pressure: bool,
                 status: wp.array(dtype=int)):
        if wp.static(normal_policy is not None):normal_pressure=wp.static(normal_policy)
        G=vec(real(0.));A=vec(real(0.));local_G=vec(real(0.));local_A=vec(real(0.))
        if not normal_pressure:
            # G and the hydrostatic action use the same W endpoint values.
            # Keep only these live contractions and the selected reaction.
            for p in range(offsets[qi],offsets[qi+1]):
                if owners[elements[p]]!=body:continue
                a,b,c,q=pair(vertices,positions,shifts,qi,elements[p],p)
                g,hydro=api.pressure_terms(a,b,c,q,supports[qi],field,coefficients,normalization)
                g*=packing;hydro*=packing;G+=g;A+=hydro
                if p==target:local_G=g;local_A=hydro
        else:
            for p in range(offsets[qi],offsets[qi+1]):
                if owners[elements[p]]!=body:continue
                a,b,c,q=pair(vertices,positions,shifts,qi,elements[p],p)
                g=packing*api.gradient(a,b,c,q,supports[qi],coefficients,normalization)
                G+=g
                if p==target:local_G=g
            gg=wp.dot(G,G)
            if gg>real(0.):field=(wp.dot(field,G)/gg)*G
            else:field=vec(real(0.))
            for p in range(offsets[qi],offsets[qi+1]):
                if owners[elements[p]]!=body:continue
                a,b,c,q=pair(vertices,positions,shifts,qi,elements[p],p)
                hydro=packing*api.first_gradient(a,b,c,q,supports[qi],field,coefficients,normalization)
                A+=hydro
                if p==target:local_A=hydro
        pp=wp.max(pressure[qi],real(0.));removed=real(0.)
        if clamp:
            eps=real(1.e-5)*packing/supports[qi]
            ratio=wp.dot(A,G)/wp.max(wp.dot(G,G),eps*eps)
            if ratio<real(0.):removed=wp.min(ratio+pp,real(0.))
        factor=pp+sign*pressure[qi]-removed
        return G,A,local_G,local_A,factor,field

    @wp.func
    def pressure_body(qi:int, body:int, target:int, vertices: wp.array3d(dtype=real), positions: wp.array(dtype=vec3), supports: wp.array(dtype=real),
                 offsets: wp.array(dtype=int), elements: wp.array(dtype=int), shifts: wp.array(dtype=vec3),
                 owners: wp.array(dtype=int), centers: wp.array2d(dtype=real),
                 pressure: wp.array(dtype=real), sign: real, density: wp.array(dtype=real), mass: wp.array(dtype=real),
                 field: vec, packing: real, clamp: bool, normal_pressure: bool,
                 status: wp.array(dtype=int)):
        G,A,local_G,local_A,factor,projected=pressure_parameters(qi,body,target,vertices,positions,supports,offsets,elements,shifts,
            owners,centers,pressure,sign,density,mass,field,packing,clamp,normal_pressure,status)
        if target<0:return -(factor*G+A)/density[qi]
        return -(factor*local_G+local_A)/density[qi]

    @wp.func
    def pressure_at(qi:int, vertices: wp.array3d(dtype=real), positions: wp.array(dtype=vec3), supports: wp.array(dtype=real),
                 offsets: wp.array(dtype=int), elements: wp.array(dtype=int), shifts: wp.array(dtype=vec3),
                 owners: wp.array(dtype=int), centers: wp.array2d(dtype=real),
                 pressure: wp.array(dtype=real), sign: real, density: wp.array(dtype=real), mass: wp.array(dtype=real),
                 hydrostatic: wp.array3d(dtype=real), packing: real, clamp: bool, normal_pressure: bool,
                 status: wp.array(dtype=int)):
        acceleration_q = vec(real(0.))
        if status[0] == 0:
            for anchor in range(offsets[qi],offsets[qi+1]):
                body=owners[elements[anchor]];first=bool(True)
                for previous in range(offsets[qi],anchor):
                    if owners[elements[previous]]==body:first=False
                if not first:continue
                field = vec(hydrostatic[body, qi, 0], hydrostatic[body, qi, 1])
                acceleration_q += pressure_body(qi,body,-1,vertices,positions,supports,offsets,elements,shifts,
                    owners,centers,pressure,sign,density,mass,field,packing,clamp,normal_pressure,status)
        return acceleration_q

    @wp.func
    def pressure_motion_at(qi:int, vertices: wp.array3d(dtype=real), positions: wp.array(dtype=vec3), supports: wp.array(dtype=real),
                 offsets: wp.array(dtype=int), elements: wp.array(dtype=int), shifts: wp.array(dtype=vec3),
                 owners: wp.array(dtype=int), centers: wp.array2d(dtype=real),
                 pressure: wp.array(dtype=real), sign: real, density: wp.array(dtype=real), mass: wp.array(dtype=real),
                 gravity:wp.array2d(dtype=real),body_acceleration:wp.array2d(dtype=real),rest_density:real, packing: real, clamp: bool, normal_pressure: bool,
                 status: wp.array(dtype=int)):
        acceleration_q = vec(real(0.))
        if status[0] == 0:
            for anchor in range(offsets[qi],offsets[qi+1]):
                body=owners[elements[anchor]];first=bool(True)
                for previous in range(offsets[qi],anchor):
                    if owners[elements[previous]]==body:first=False
                if not first:continue
                field = rest_density*vec(gravity[qi,0]-body_acceleration[body,0],gravity[qi,1]-body_acceleration[body,1])
                acceleration_q += pressure_body(qi,body,-1,vertices,positions,supports,offsets,elements,shifts,
                    owners,centers,pressure,sign,density,mass,field,packing,clamp,normal_pressure,status)
        return acceleration_q

    @wp.kernel(module='unique', enable_backward=False)
    def pressure(vertices: wp.array3d(dtype=real), positions: wp.array(dtype=vec3), supports: wp.array(dtype=real),
                 offsets: wp.array(dtype=int), elements: wp.array(dtype=int), shifts: wp.array(dtype=vec3),
                 owners: wp.array(dtype=int), centers: wp.array2d(dtype=real),
                 pressure: wp.array(dtype=real), signs: wp.array(dtype=real), density: wp.array(dtype=real), mass: wp.array(dtype=real),
                 hydrostatic: wp.array3d(dtype=real), packing: real, clamp: bool, normal_pressure: bool,
                 force: wp.array2d(dtype=real),
                 status: wp.array(dtype=int)):
        qi = wp.tid()
        value = pressure_at(qi, vertices, positions, supports, offsets, elements, shifts, owners, centers, pressure, signs[qi], density, mass, hydrostatic, packing, clamp, normal_pressure, status)
        force[qi, 0] = mass[qi]*value[0]; force[qi, 1] = mass[qi]*value[1]

    @wp.func
    def viscosity_element(qi:int, p:int, vertices: wp.array3d(dtype=real), positions: wp.array(dtype=vec3), supports: wp.array(dtype=real),
                  offsets: wp.array(dtype=int), elements: wp.array(dtype=int), shifts: wp.array(dtype=vec3),
                  owners: wp.array(dtype=int), centers: wp.array2d(dtype=real),
                  velocity: wp.array2d(dtype=real), boundary_velocity: wp.array2d(dtype=real), density: wp.array(dtype=real),
                  mass: wp.array(dtype=real), dynamic_viscosity: wp.array(dtype=real),
                  normals: wp.array3d(dtype=real), free_slip: wp.array(dtype=bool), approach_only: bool, packing: real,
                  status: wp.array(dtype=int)):
        e = elements[p]; body = owners[e]
        a, b, c, q = pair(vertices, positions, shifts, qi, e, p)
        lap = api.laplacian(a, b, c, q, supports[qi], coefficients, normalization)
        relative = vec(velocity[qi, 0]-boundary_velocity[e, 0], velocity[qi, 1]-boundary_velocity[e, 1])
        if free_slip[body]:
            normal = vec(normals[body, qi, 0], normals[body, qi, 1])
            if lap != real(0.) and wp.abs(wp.dot(normal,normal)-real(1.)) > real(1.e-5): wp.atomic_max(status,0,5)
            speed = wp.dot(relative, normal)
            if approach_only: speed = wp.min(speed, real(0.))
            relative = speed*normal
        acceleration = -(real(2.)*dynamic_viscosity[qi]*packing/density[qi]*lap)*relative
        return acceleration

    @wp.func
    def viscosity_at(qi:int, vertices: wp.array3d(dtype=real), positions: wp.array(dtype=vec3), supports: wp.array(dtype=real),
                  offsets: wp.array(dtype=int), elements: wp.array(dtype=int), shifts: wp.array(dtype=vec3),
                  owners: wp.array(dtype=int), centers: wp.array2d(dtype=real),
                  velocity: wp.array2d(dtype=real), boundary_velocity: wp.array2d(dtype=real), density: wp.array(dtype=real),
                  mass: wp.array(dtype=real), dynamic_viscosity: wp.array(dtype=real),
                  normals: wp.array3d(dtype=real), free_slip: wp.array(dtype=bool), approach_only: bool, packing: real,
                  status: wp.array(dtype=int)):
        total=vec(real(0.))
        if status[0]==0:
            for p in range(offsets[qi],offsets[qi+1]):
                total+=viscosity_element(qi,p,vertices,positions,supports,offsets,elements,shifts,owners,centers,
                    velocity,boundary_velocity,density,mass,dynamic_viscosity,normals,free_slip,approach_only,packing,status)
        return total

    @wp.kernel(module='unique', enable_backward=False)
    def viscosity(vertices: wp.array3d(dtype=real), positions: wp.array(dtype=vec3), supports: wp.array(dtype=real),
                  offsets: wp.array(dtype=int), elements: wp.array(dtype=int), shifts: wp.array(dtype=vec3),
                  owners: wp.array(dtype=int), centers: wp.array2d(dtype=real),
                  velocity: wp.array2d(dtype=real), boundary_velocity: wp.array2d(dtype=real), density: wp.array(dtype=real),
                  mass: wp.array(dtype=real), dynamic_viscosity: wp.array(dtype=real),
                  normals: wp.array3d(dtype=real), free_slip: wp.array(dtype=bool), approach_only: bool, packing: real,
                  force: wp.array2d(dtype=real),
                  status: wp.array(dtype=int)):
        qi = wp.tid()
        value = viscosity_at(qi, vertices, positions, supports, offsets, elements, shifts, owners, centers, velocity, boundary_velocity, density, mass, dynamic_viscosity, normals, free_slip, approach_only, packing, status)
        force[qi, 0] = mass[qi]*value[0]; force[qi, 1] = mass[qi]*value[1]

    @wp.kernel(module='unique',enable_backward=False)
    def delta_sph_rhs(vertices:wp.array3d(dtype=real),positions:wp.array(dtype=vec3),supports:wp.array(dtype=real),
                      offsets:wp.array(dtype=int),elements:wp.array(dtype=int),shifts:wp.array(dtype=vec3),
                      owners:wp.array(dtype=int),centers:wp.array2d(dtype=real),
                      pressure:wp.array(dtype=real),surface:wp.array(dtype=int),kinds:wp.array(dtype=int),
                      density:wp.array(dtype=real),mass:wp.array(dtype=real),gravity:wp.array2d(dtype=real),body_acceleration:wp.array2d(dtype=real),rest_density:real,
                      velocity:wp.array2d(dtype=real),boundary_velocity:wp.array2d(dtype=real),dynamic_viscosity:wp.array(dtype=real),
                      normals:wp.array3d(dtype=real),free_slip:wp.array(dtype=bool),approach_only:bool,normal_pressure:bool,packing:real,
                      fluid_acceleration:wp.array2d(dtype=real),fluid_density_rate:wp.array(dtype=real),
                      acceleration:wp.array2d(dtype=real),density_rate:wp.array(dtype=real),
                      status:wp.array(dtype=int)):
        qi=wp.tid();a=vec(real(0.));rate=real(0.)
        if status[0]==0:
            a=vec(fluid_acceleration[qi,0],fluid_acceleration[qi,1]);rate=fluid_density_rate[qi]
            if kinds[qi]==0:
                sign=real(-1.)
                if pressure[qi]>=real(0.) or surface[qi]==1:sign=real(1.)
                a+=pressure_motion_at(qi,vertices,positions,supports,offsets,elements,shifts,owners,centers,
                    pressure,sign,density,mass,gravity,body_acceleration,rest_density,packing,True,normal_pressure,status)
                a+=viscosity_at(qi,vertices,positions,supports,offsets,elements,shifts,owners,centers,
                    velocity,boundary_velocity,density,mass,dynamic_viscosity,normals,free_slip,approach_only,packing,
                    status)
                rate+=continuity_at(qi,vertices,positions,supports,offsets,elements,shifts,velocity,boundary_velocity,density,packing,status)
        acceleration[qi,0]=a[0];acceleration[qi,1]=a[1];density_rate[qi]=rate

    return SimpleNamespace(**locals())


class BoundaryActions:
    """Borrow current shared adjacency; all action outputs belong to the caller."""
    def __init__(self, batch):
        evaluator,neighbors=batch.evaluator,batch.neighbors
        if (not evaluator.triangles or evaluator.boundary_edges
                or evaluator.kernel not in ('w2','w4','w6')):
            raise NotImplementedError('Local triangle consumer actions currently require C2/C4/C6 triangle areas')
        self.raw_batch=batch
        from warpSPHBoundaries.fluxbridge._triangle_local import kernels as local_kernels
        self.result_finite=local_kernels(evaluator.precision,{'w2':4,'w4':6,'w6':8}[evaluator.kernel]).result_finite
        self.support_power={'w2':4,'w4':6,'w6':8}[evaluator.kernel]
        self.evaluator = evaluator
        self.geometry = evaluator.geometry
        self.neighbors = neighbors
        self.k = kernels(evaluator.precision, self.support_power)
        self.n = neighbors.positions.shape[0]
        self.e = self.geometry.element_count
        # Static execution metadata only; no device storage or autotuning.
        self._block_dim=(128 if evaluator.precision=='float32' else 64) if self.geometry.device.is_cuda else 256
        search = getattr(neighbors, 'search', None)
        if search is not evaluator.device_search or not neighbors._built:
            raise ValueError('current shared device adjacency from the evaluator search required')
        if search.framed:
            raise NotImplementedError('direct consumer physical inputs currently require the geometry frame; world framed assembly is not implemented')

    def _array(self, a, shape, name, dtype=None):
        require_array(a, shape, self.k.real if dtype is None else dtype, self.geometry.device, name)

    def _begin(self, inputs, outputs, status, positive=(), nonnegative=()):
        g, n, k = self.geometry, self.neighbors, self.k
        n.search.validate_bindings()
        self._array(g.elements,(self.e,3,2),'vertices')
        self._array(n.positions,(self.n,),'queries',k.vec3);self._array(n.supports,(self.n,),'supports')
        self._array(n.offsets,(self.n+1,),'query offsets',int)
        capacity=n.element.shape[0]
        self._array(n.element,(capacity,),'element indices',int);self._array(n.query,(capacity,),'query indices',int)
        self._array(n.shift,(capacity,),'image shifts',k.vec3)
        self._array(n.reverse,(capacity if n.build_reverse else 0,),'reverse indices',int)
        self._array(n.reverse_offsets,(self.e+1 if n.build_reverse else 0,),'reverse offsets',int)
        self._array(status, (1,), 'status', int)
        for out in (*outputs, status):
            reject_output_overlap(out, (g, n, n.search), tuple(inputs)+tuple(v for v in (*outputs, status) if v is not out))
        wp.copy(status, n.status)
        wp.launch(k.guard, max(1, self.n, n.element.shape[0]), inputs=[n.positions, n.supports, n.offsets, n.element,n.query,
            n.shift, n.live_count, self.e, g.status, n.search.status, g.generation, n.geometry_generation,
            n.search.generation, n.search_generation, status], device=g.device)
        for value in inputs:
            if value.dtype == k.real and value.size:
                wp.launch(k.finite, value.size, inputs=[value.reshape((value.size,)), status,
                    any(value is v for v in positive), any(value is v for v in nonnegative)], device=g.device)
        for out in outputs: out.zero_()

    def _finish(self, outputs, status):
        for out in outputs:
            if out.size:
                wp.launch(self.result_finite, out.size, inputs=[out.reshape((out.size,)), status], device=self.geometry.device)
        for out in outputs:
            if out.size:
                wp.launch(self.k.gate, out.size, inputs=[out.reshape((out.size,)), status], device=self.geometry.device)

    def _common(self):
        g, n = self.geometry, self.neighbors
        return [g.elements, n.positions, n.supports, n.offsets, n.element, n.shift]

    def _pressure_loads(self, owners, centers, pressure, density, mass, reactions, body_loads, status, packing,
                        clamp, normal_pressure, *, signs=None, hydrostatic=None, gravity=None,
                        body_acceleration=None, rest_density=None, surface=None, kinds=None, motion=False, force=None, pending_rate=None):
        from ._fluxbridge_loads import schedules, kernels as load_kernels
        rho0=self.k.real(1.) if rest_density is None else rest_density
        for body,out in ((False,reactions),(True,body_loads)):
            for api,count,workers,common in schedules(self,body,motion,centers.shape[0],'pressure',normal_policy=normal_pressure):
                partials = None
                if (body and motion and pending_rate is not None and self.geometry.device.is_cuda
                        and self.evaluator.precision == 'float32' and centers.shape[0] == 1
                        and workers > 1 and pending_rate.size >= 4 * workers):
                    # The later RHS particle kernel overwrites every entry of this output.
                    partials = pending_rate[:4 * workers].reshape((workers, 4))
                    api = load_kernels(self.evaluator.precision, self.support_power, 32, body=True,
                                       motion=True, operator='pressure', normal_policy=normal_pressure,
                                       partial_pressure=True)
                if count:wp.launch(api.pressure,count,inputs=common+[owners,centers,pressure,signs,surface,kinds,density,mass,
                    hydrostatic,gravity,body_acceleration,rho0,packing,clamp,normal_pressure,workers,force,reactions,out if partials is None else partials,status],device=self.geometry.device,block_dim=self._block_dim)
                if partials is not None:
                    wp.launch(api.finish_pressure_groups, 3, inputs=[partials, out], device=self.geometry.device)

    def _viscous_loads(self, owners, centers, velocity, boundary_velocity, density, mass, viscosity, normals, free_slip,
                       reactions, body_loads, status, packing, approach, *, kinds=None, motion=False):
        from ._fluxbridge_loads import schedules
        for body,out in ((False,reactions),(True,body_loads)):
            for api,count,workers,common in schedules(self,body,motion,centers.shape[0],'viscosity'):
                if count:wp.launch(api.viscosity,count,inputs=common+[owners,centers,velocity,boundary_velocity,density,mass,
                    viscosity,normals,free_slip,kinds,approach,packing,workers,out,status],device=self.geometry.device,block_dim=self._block_dim)

    def continuity(self, velocity, boundary_velocity, density, *, out, status, packing=1.):
        """Wall density rate 2 rho ∫(v-ub)·grad W; constants per element."""
        for a, shape, name in ((velocity,(self.n,2),'velocity'),(boundary_velocity,(self.e,2),'boundary velocity'),
                               (density,(self.n,),'density'),(out,(self.n,),'density rate')): self._array(a,shape,name)
        packing = self._packing(packing)
        self._begin((velocity,boundary_velocity,density),(out,),status,positive=(density,))
        if self.n: wp.launch(self.k.continuity,self.n,inputs=self._common()+[velocity,boundary_velocity,density,packing,out,status],device=self.geometry.device,block_dim=self._block_dim)
        self._finish((out,),status)
        return out

    def density(self, fluid_density, *, rest_density, out, status, packing=1.):
        """Final summation density including the constant wall continuum."""
        self._array(fluid_density,(self.n,),'fluid density');self._array(out,(self.n,),'summation density')
        rest_density=self._packing(rest_density);packing=self._packing(packing)
        self._begin((fluid_density,),(out,),status,nonnegative=(fluid_density,))
        if self.n:wp.launch(self.k.density,self.n,inputs=self._common()+[fluid_density,rest_density,packing,out,status],device=self.geometry.device,block_dim=self._block_dim)
        self._finish((out,),status)
        return out

    def concentration_gradient(self, density, *, rest_density, out, status, packing=1., summation_density=False):
        """Wall contribution used by implicit particle shifting."""
        return self._concentration(density,rest_density,out,status,packing,summation_density,False)

    def shift_raw(self, density, *, rest_density, out, status, packing=1., volume_weighted=False, tensile_coefficient=0., mass=None):
        """Sun/Michel wall shift, including its W^4 grad W correction.

        Nonzero tensile correction reads original particle mass to evaluate the
        solver's reference kernel at sqrt(m/rho0)/kernelScale on device. The
        h^-8 factors cancel analytically, before selected-precision evaluation.
        """
        if tensile_coefficient==0.:
            return self._concentration(density,rest_density,out,status,packing,volume_weighted,True)
        from ._fluxbridge_tensile import shift_kernel
        self._array(density,(self.n,),'density');self._array(mass,(self.n,),'particle mass')
        self._array(out,(self.n,2),'wall shifting contribution')
        if type(volume_weighted) is not bool:raise ValueError('weighting policy must be boolean metadata')
        rest_density=self._packing(rest_density);packing=self._packing(packing)
        coefficient=self._packing(tensile_coefficient)
        self._begin((density,mass),(out,),status,positive=(density,mass))
        if self.n:wp.launch(shift_kernel(self.evaluator.precision,self.support_power),self.n,
            inputs=self._common()+[density,mass,rest_density,packing,volume_weighted,coefficient,out,status],device=self.geometry.device,block_dim=self._block_dim)
        self._finish((out,),status)
        return out

    def _concentration(self,density,rest_density,out,status,packing,volume_weighted,shift):
        self._array(density,(self.n,),'density');self._array(out,(self.n,2),'wall shifting contribution')
        if type(volume_weighted) is not bool:raise ValueError('weighting policy must be boolean metadata')
        rest_density=self._packing(rest_density);packing=self._packing(packing)
        self._begin((density,),(out,),status,positive=(density,))
        if self.n:wp.launch(self.k.concentration_gradient,self.n,inputs=self._common()+[density,rest_density,packing,volume_weighted,shift,out,status],device=self.geometry.device,block_dim=self._block_dim)
        self._finish((out,),status)
        return out

    def sector_area(self, axes, half_angle, *, out, status):
        """Exact triangle/disk/wedge area for the free-surface detector."""
        self._array(axes,(self.n,2),'sector axes');self._array(out,(self.n,),'sector area')
        if not isinstance(half_angle,(int,float)) or not math.isfinite(half_angle) or not 0.<=half_angle<=math.pi:
            raise ValueError('sector half angle must be finite in [0,pi]')
        self._begin((axes,),(out,),status)
        if self.n:wp.launch(self.k.sector_area,self.n,inputs=self._common()+[axes,self.k.real(half_angle),out,status],device=self.geometry.device,block_dim=self._block_dim)
        self._finish((out,),status)
        return out

    def direction_extreme(self, owners, directions, *, out, status):
        """Exact per-body directional support factor for Michel shifting."""
        bodies=directions.shape[0]
        self._array(owners,(self.e,),'element body IDs',int)
        self._array(directions,(bodies,self.n,2),'directions');self._array(out,(bodies,self.n),'directional support')
        self._begin((owners,directions),(out,),status)
        if self.e:wp.launch(self.k.body_guard,self.e,inputs=[owners,bodies,status],device=self.geometry.device)
        if self.n and bodies:wp.launch(self.k.direction_extreme,(bodies,self.n),inputs=self._common()+[owners,directions,out,status],device=self.geometry.device,block_dim=self._block_dim)
        self._finish((out,),status)
        return out

    def renormalize(self, fluid_matrix, *, inverse, minimum, status, packing=1.):
        """Consume wall consistency locally into the detector's inverse/eigenvalue."""
        self._array(fluid_matrix,(self.n,2,2),'fluid consistency matrix')
        self._array(inverse,(self.n,2,2),'renormalization inverse');self._array(minimum,(self.n,),'minimum absolute eigenvalue')
        packing=self._packing(packing)
        self._begin((fluid_matrix,),(inverse,minimum),status)
        if self.n:wp.launch(self.k.renormalize,self.n,inputs=self._common()+[fluid_matrix,packing,inverse,minimum,status],device=self.geometry.device,block_dim=self._block_dim)
        self._finish((inverse,minimum),status)
        return inverse,minimum

    def detect_surface(self, fluid_cover, fluid_wedge_count, fluid_count, *, number_density, half_angle, out, status):
        """Barecasco wall correction and final raw mask, without a cover pack.

        fluid_wedge_count must use the corrected cover axis. Call cover_axis
        first when the fluid neighbor counter needs that axis; alternatively
        supply counts from an independent same-axis fluid traversal.
        """
        for a,shape,name,dtype in ((fluid_cover,(self.n,2),'fluid cover',None),(fluid_wedge_count,(self.n,),'fluid wedge counts',None),
            (fluid_count,(self.n,),'fluid neighbor counts',None),(out,(self.n,),'raw surface mask',int)):self._array(a,shape,name,dtype)
        number_density=self._packing(number_density)
        if not isinstance(half_angle,(float,int)) or not math.isfinite(half_angle) or not 0.<=half_angle<=math.pi:raise ValueError('sector half angle must be in [0,pi]')
        self._begin((fluid_cover,fluid_wedge_count,fluid_count),(out,),status,nonnegative=(fluid_wedge_count,fluid_count))
        if self.n:
            wp.launch(self.k.detector,self.n,inputs=self._common()+[fluid_cover,fluid_wedge_count,fluid_count,number_density,self.k.real(half_angle),out,status],device=self.geometry.device,block_dim=self._block_dim)
            wp.launch(self.k.gate_mask,self.n,inputs=[out,status],device=self.geometry.device)
        return out

    def cover_axis(self, fluid_cover, *, number_density, out, status):
        """Corrected cover axis consumed by the fluid neighbor cone counter."""
        self._array(fluid_cover,(self.n,2),'fluid cover');self._array(out,(self.n,2),'cover axis')
        number_density=self._packing(number_density)
        self._begin((fluid_cover,),(out,),status)
        if self.n:wp.launch(self.k.cover_axis,self.n,inputs=self._common()+[fluid_cover,number_density,out,status],device=self.geometry.device,block_dim=self._block_dim)
        self._finish((out,),status)
        return out

    def characteristic_velocity(self, owners, velocity, body_velocity, pinned, no_slip, *, out, status):
        """Michel's final wall characteristic speed from live constant velocities."""
        bodies=body_velocity.shape[0]
        for a,shape,name,dtype in ((owners,(self.e,),'element body IDs',int),(velocity,(self.n,2),'velocity',None),
            (body_velocity,(bodies,2),'body velocity',None),(pinned,(bodies,),'pinned policy',bool),
            (no_slip,(bodies,),'no-slip policy',bool),(out,(self.n,),'characteristic speed',None)):self._array(a,shape,name,dtype)
        self._begin((owners,velocity,body_velocity,pinned,no_slip),(out,),status)
        if self.e:wp.launch(self.k.body_guard,self.e,inputs=[owners,bodies,status],device=self.geometry.device)
        if self.n:wp.launch(self.k.characteristic_velocity,self.n,inputs=self._common()+[owners,velocity,body_velocity,pinned,no_slip,out,status],device=self.geometry.device,block_dim=self._block_dim)
        self._finish((out,),status)
        return out

    def _load_arrays(self, owners, centers, density, mass, force, reactions, body_loads):
        bodies = centers.shape[0]
        for a,shape,name,dtype in ((owners,(self.e,),'element body IDs',int),(centers,(bodies,2),'body centers',None),
            (density,(self.n,),'density',None),(mass,(self.n,),'particle mass',None),(force,(self.n,2),'particle forces',None),
            (reactions,(self.e,2),'element reactions',None),(body_loads,(bodies,3),'body loads',None)): self._array(a,shape,name,dtype)
        return bodies

    def pressure(self, pressure, switch, density, mass, hydrostatic, owners, centers, *, force, reactions, body_loads,
                 status, packing=1., clamp=True, normal_pressure=False):
        """delta-SPH pressure forces and matching element/body reactions.

        hydrostatic[b,q,:] is the live physical pressure gradient rho0*(g-a_wall).
        switch[q] is the solver's Antuono sign. Body torque uses particle levers,
        matching the existing solver's momentum/load convention.
        """
        bodies = self._load_arrays(owners,centers,density,mass,force,reactions,body_loads)
        for a,shape,name in ((pressure,(self.n,),'pressure'),(switch,(self.n,),'pressure switch'),
                             (hydrostatic,(bodies,self.n,2),'hydrostatic pressure gradient')): self._array(a,shape,name)
        if type(clamp) is not bool or type(normal_pressure) is not bool: raise ValueError('pressure policies must be boolean metadata')
        packing=self._packing(packing)
        outputs=(force,reactions,body_loads)
        self._begin((pressure,switch,density,mass,hydrostatic,owners,centers),outputs,status,positive=(density,),nonnegative=(mass,))
        if self.e: wp.launch(self.k.body_guard,self.e,inputs=[owners,bodies,status],device=self.geometry.device)
        if self.n: wp.launch(kernels(self.evaluator.precision,self.support_power,normal_pressure).pressure,self.n,inputs=self._common()+[owners,centers,pressure,switch,density,mass,
            hydrostatic,packing,clamp,normal_pressure,force,status],device=self.geometry.device,block_dim=self._block_dim)
        self._pressure_loads(owners,centers,pressure,density,mass,reactions,body_loads,status,packing,clamp,normal_pressure,
                             signs=switch,hydrostatic=hydrostatic,force=force)
        self._finish(outputs,status)
        return force,reactions,body_loads

    def morris_no_slip(self, velocity, body_velocity, density, mass, kinematic_viscosity, calibration,
                       fluid_acceleration, kinds, fluid_offsets, fluid_neighbors, contact_body, distance,
                       spacing, normals, owners, centers, *, force, reactions, body_loads, status,
                       rest_density, packing=1., angular_velocity=None):
        """Live triangle-mesh Morris/no-slip closure and conservative loads.

        Fluid CSR contains the original fluid neighbors, not prepared moments.
        Contact fields and calibration are the caller's live solver inputs.
        Below .97 coverage, the original blend integrates the actual triangle
        solid in the query's supplied contact frame. Optional resident [B]
        angular_velocity supplies rigid body rotation about centers, with the
        shared nearest-centre periodic convention. Element loads partition the body closure
        by exact kernel overlap; they are not a resolved surface traction.
        """
        from ._fluxbridge_morris import apply
        return apply(self, velocity, body_velocity, density, mass, kinematic_viscosity, calibration,
                     fluid_acceleration, kinds, fluid_offsets, fluid_neighbors, contact_body, distance,
                     spacing, normals, owners, centers, force=force, reactions=reactions,
                     body_loads=body_loads, status=status, rest_density=rest_density, packing=packing,
                     angular_velocity=angular_velocity)

    def mirror_viscosity(self, velocity, boundary_velocity, density, mass, dynamic_viscosity, owners, centers,
                         normals, free_slip, *, force, reactions, body_loads, status, packing=1., approach_only=False):
        """Exact Laplacian mirror viscosity, with caller's live contact normals.

        This is the solver's mirror law. Use morris_no_slip for the separate
        triangle-mesh no-slip closure.
        """
        bodies=self._load_arrays(owners,centers,density,mass,force,reactions,body_loads)
        for a,shape,name,dtype in ((velocity,(self.n,2),'velocity',None),(boundary_velocity,(self.e,2),'boundary velocity',None),
            (dynamic_viscosity,(self.n,),'dynamic viscosity',None),(normals,(bodies,self.n,2),'contact normals',None),
            (free_slip,(bodies,),'free-slip policies',bool)): self._array(a,shape,name,dtype)
        if type(approach_only) is not bool: raise ValueError('approach_only must be boolean metadata')
        packing=self._packing(packing)
        outputs=(force,reactions,body_loads)
        self._begin((velocity,boundary_velocity,density,mass,dynamic_viscosity,owners,centers,normals,free_slip),outputs,status,
                    positive=(density,),nonnegative=(mass,dynamic_viscosity))
        if self.e: wp.launch(self.k.body_guard,self.e,inputs=[owners,bodies,status],device=self.geometry.device)
        if self.n: wp.launch(self.k.viscosity,self.n,inputs=self._common()+[owners,centers,velocity,boundary_velocity,density,mass,
            dynamic_viscosity,normals,free_slip,approach_only,packing,force,status],device=self.geometry.device,block_dim=self._block_dim)
        self._viscous_loads(owners,centers,velocity,boundary_velocity,density,mass,dynamic_viscosity,normals,free_slip,
                            reactions,body_loads,status,packing,approach_only)
        self._finish(outputs,status)
        return force,reactions,body_loads

    def delta_sph_rhs(self, pressure, surface, kinds, density, mass, gravity, body_acceleration, velocity, boundary_velocity,
                      dynamic_viscosity, owners, centers, normals, free_slip, fluid_acceleration, fluid_density_rate, *,
                      acceleration, density_rate, pressure_reactions, pressure_loads, viscous_reactions, viscous_loads,
                      status, rest_density=1., packing=1., approach_only=False, normal_pressure=False):
        """Complete constant-wall pressure/continuity/mirror RHS and loads.

        Fluid pair contributions (including fluid-only delta density diffusion)
        enter as live inputs. The wall contribution is evaluated and consumed
        inside this action, with no intermediate force/derivative/moment arrays.
        Only final RHS and physical element/body loads are written. Nonfluid
        rows retain their supplied RHS and exert no wall loads.
        """
        bodies=centers.shape[0]
        for a,shape,name,dtype in ((pressure,(self.n,),'pressure',None),(surface,(self.n,),'surface indicators',int),
            (kinds,(self.n,),'particle kinds',int),(density,(self.n,),'density',None),(mass,(self.n,),'mass',None),
            (gravity,(self.n,2),'gravity acceleration',None),(body_acceleration,(bodies,2),'body acceleration',None),(velocity,(self.n,2),'velocity',None),
            (boundary_velocity,(self.e,2),'boundary velocity',None),(dynamic_viscosity,(self.n,),'dynamic viscosity',None),
            (owners,(self.e,),'element body IDs',int),(centers,(bodies,2),'body centers',None),
            (normals,(bodies,self.n,2),'contact normals',None),(free_slip,(bodies,),'free-slip policy',bool),
            (fluid_acceleration,(self.n,2),'fluid acceleration',None),(fluid_density_rate,(self.n,),'fluid density rate',None),
            (acceleration,(self.n,2),'final acceleration',None),(density_rate,(self.n,),'final density rate',None),
            (pressure_reactions,(self.e,2),'pressure element loads',None),(pressure_loads,(bodies,3),'pressure body loads',None),
            (viscous_reactions,(self.e,2),'viscous element loads',None),(viscous_loads,(bodies,3),'viscous body loads',None)):
            self._array(a,shape,name,dtype)
        if type(approach_only) is not bool or type(normal_pressure) is not bool:raise ValueError('physical policies must be boolean metadata')
        rest_density=self._packing(rest_density);packing=self._packing(packing)
        outputs=(acceleration,density_rate,pressure_reactions,pressure_loads,viscous_reactions,viscous_loads)
        inputs=(pressure,surface,kinds,density,mass,gravity,body_acceleration,velocity,boundary_velocity,dynamic_viscosity,owners,centers,normals,
                free_slip,fluid_acceleration,fluid_density_rate)
        self._begin(inputs,outputs,status,positive=(density,),nonnegative=(mass,dynamic_viscosity))
        if self.e:wp.launch(self.k.body_guard,self.e,inputs=[owners,bodies,status],device=self.geometry.device)
        self._pressure_loads(owners,centers,pressure,density,mass,pressure_reactions,pressure_loads,status,packing,True,normal_pressure,
            gravity=gravity,body_acceleration=body_acceleration,rest_density=rest_density,surface=surface,kinds=kinds,motion=True,pending_rate=density_rate)
        if self.n:wp.launch(kernels(self.evaluator.precision,self.support_power,normal_pressure).delta_sph_rhs,self.n,inputs=self._common()+[owners,centers,pressure,surface,kinds,density,mass,
            gravity,body_acceleration,rest_density,velocity,boundary_velocity,dynamic_viscosity,normals,free_slip,approach_only,normal_pressure,packing,
            fluid_acceleration,fluid_density_rate,acceleration,density_rate,status],device=self.geometry.device,block_dim=self._block_dim)
        self._viscous_loads(owners,centers,velocity,boundary_velocity,density,mass,dynamic_viscosity,normals,free_slip,
            viscous_reactions,viscous_loads,status,packing,approach_only,kinds=kinds,motion=True)
        self._finish(outputs,status)
        return outputs

    def _packing(self,value):
        if not isinstance(value,(float,int)) or not math.isfinite(value) or value<=0.:
            raise ValueError('wall packing must be positive finite configuration')
        return self.k.real(value)
