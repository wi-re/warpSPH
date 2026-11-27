"""SPH closures consuming the canonical FluxBridge device batch.

Geometry,
search and analytic integration are owned by warpSPHBoundaries.fluxbridge.
All physical arrays stay on the selected device and in the selected precision.
"""
from contextlib import nullcontext
from dataclasses import replace
from functools import lru_cache
from types import SimpleNamespace
import math
from typing import Any
import torch
import warp as wp


@lru_cache(None)
def _kernels(precision, normalize_lattice=False, viscosity_offset=14, laplacian_offset=9, morris=False, free_slip=True, ac_step=False, ac_shift=False, power_offset=0, positive=None, unilateral=False, edge_relax=False, ac_moment_viscosity=False, surface_offset=9, coverage_offset=0, positive_coupling=None, live_delta_gravity=False, rigid_motion=False):
    from warpSPHCore.type_config import index_t,offset_t
    real = getattr(wp, precision)
    vec = wp.vec3 if precision == 'float32' else wp.vec3d

    # Exact integer shell multiplicities, used as compiler metadata only.
    lattice_shells = tuple((r,sum(i*i+j*j==r for i in range(-3,4) for j in range(-3,4)))
                           for r in range(16) if any(i*i+j*j==r for i in range(-3,4) for j in range(-3,4)))

    @wp.func
    def lattice_factor():
        total = real(1.0)
        if wp.static(normalize_lattice):
            total = real(0.0)
            # The actual C2 n_h=4 discrete lattice sum, not a numerical
            # integration rule or fitted analytic-wall profile.
            for k in range(wp.static(len(lattice_shells))):
                q = wp.sqrt(real(wp.static(lattice_shells[k][0])))/real(4.0)
                u = real(1.0)-q
                total += real(wp.static(lattice_shells[k][1]))*(real(7.0)/real(math.pi)/real(16.0))*u*u*u*u*(real(1.0)+real(4.0)*q)
        return real(1.0)/total

    @wp.func
    def morris_lattice_calibration():
        # Existing n_h=4 square-lattice long-wave calibration. All physical
        # products, including mass normalization, use the selected device type.
        value=real(0)
        for ix in range(-3,4):
            for iy in range(-3,4):
                q2=real(ix*ix+iy*iy)/real(16)
                if q2>real(0) and q2<real(1):
                    u=real(1)-wp.sqrt(q2)
                    value+=real(140)/real(math.pi)/real(256)*q2*u*u*u/(q2+real(.0025))*real(iy*iy)
        return value*lattice_factor()

    @wp.kernel(module='unique', enable_backward=False)
    def rigid_morris_calibration(out: wp.array(dtype=real)):
        out[0] = morris_lattice_calibration()

    @wp.kernel(enable_backward=False)
    def normalize_mass(m: wp.array(dtype=real)):
        i = wp.tid()
        m[i] *= lattice_factor()

    @wp.func
    def c2_halfplane(d: real):
        value = real(.5)
        if d > real(0.0):
            length = wp.sqrt((real(1.0)-d)*(real(1.0)+d))
            d2 = d*d
            jm1 = wp.log((length+real(1.0))/d)
            j1 = (length+d2*jm1)/real(2.0)
            j2 = (length+real(2.0)*d2*length)/real(3.0)
            j3 = (length+real(3.0)*d2*j1)/real(4.0)
            j4 = (length+real(4.0)*d2*j2)/real(5.0)
            j5 = (length+real(5.0)*d2*j3)/real(6.0)
            line = real(.5)*length-real(2.5)*j2+real(4.0)*j3-real(2.5)*j4+(real(4.0)/real(7.0))*j5
            value = (wp.acos(d)-real(14.0)*d*line)/real(math.pi)
        return value

    @wp.kernel(enable_backward=False)
    def calibrate_rectangle(x: wp.array2d(dtype=real), h: wp.array(dtype=real),
                            lo: wp.array(dtype=real), hi: wp.array(dtype=real),
                            out_lo: wp.array(dtype=real), out_hi: wp.array(dtype=real)):
        axis = wp.tid()
        minimum,maximum = real(wp.inf),-real(wp.inf)
        for i in range(x.shape[0]):
            minimum = wp.min(minimum,x[i,axis])
            maximum = wp.max(maximum,x[i,axis])
        # Missing discrete half-lattice density, with its physical cell volume.
        # This is the same rest-row condition as the previous wall setup.
        target = real(0.0)
        for ix in range(-3,4):
            for iy in range(-3,0):
                q = wp.sqrt(real(ix*ix+iy*iy))/real(4.0)
                u = wp.max(real(1.0)-q,real(0.0))
                target += (real(7.0)/real(math.pi)/real(16.0))*u*u*u*u*(real(1.0)+real(4.0)*q)
        lower,upper = real(.05),real(.375)
        for k in range(wp.static(24 if precision=='float32' else 53)):
            mid = (lower+upper)/real(2.0)
            if c2_halfplane(mid)>target: lower=mid
            else: upper=mid
        distance = h[0]*(lower+upper)/real(2.0)
        dx = h[0]/real(4.0)
        out_lo[axis] = lo[axis]
        out_hi[axis] = hi[axis]
        if minimum-lo[axis]<real(1.5)*dx: out_lo[axis]=minimum-distance
        if hi[axis]-maximum<real(1.5)*dx: out_hi[axis]=maximum+distance

    @wp.kernel(enable_backward=False)
    def calibrated_channel_edges(source: wp.array3d(dtype=real), lower: wp.array(dtype=real),
                                 upper: wp.array(dtype=real), out: wp.array3d(dtype=real)):
        edge, endpoint = wp.tid()
        out[edge, endpoint, 0] = source[edge, endpoint, 0]
        out[edge, endpoint, 1] = wp.where((edge+endpoint)%4 < 2, lower[1], upper[1])

    @wp.kernel(enable_backward=False)
    def rectangle(lo: wp.array(dtype=real), hi: wp.array(dtype=real), offset: real,
                  edges: wp.array3d(dtype=real)):
        e = wp.tid()
        for end in range(2):
            v = (e + end) % 4
            x, y = lo[0] - offset, lo[1] - offset
            if v == 1 or v == 2: x = hi[0] + offset
            if v >= 2: y = hi[1] + offset
            edges[e,end,0] = x
            edges[e,end,1] = y

    @wp.kernel(enable_backward=False)
    def pack(x: wp.array2d(dtype=real), out: wp.array(dtype=vec)):
        i = wp.tid()
        out[i] = vec(x[i,0], x[i,1], real(0.0))

    @wp.kernel(enable_backward=False)
    def near(values: wp.array2d(dtype=real), h: wp.array(dtype=real), mu: real, out: wp.array(dtype=bool)):
        i = wp.tid()
        mu = mu*lattice_factor()
        if wp.static(ac_step): out[i] = mu*values[i,wp.static(surface_offset+2)]>real(1.e-9)*h[i]*h[i]
        else: out[i] = mu*values[i,0]>real(1.e-9)

    @wp.kernel(enable_backward=False)
    def continuity(v: wp.array2d(dtype=real), rho: wp.array(dtype=real), values: wp.array2d(dtype=real),
                   mu: real, out: wp.array(dtype=real)):
        i = wp.tid()
        mu = mu*lattice_factor()
        out[i] = real(2)*rho[i]*mu*(v[i,0]*values[i,1]+v[i,1]*values[i,2])

    @wp.func
    def ac_clipped_pressure(i:int,x:wp.array2d(dtype=real),p:wp.array(dtype=real),h:wp.array(dtype=real),
                            plan:Any,values:wp.array2d(dtype=real),edges:wp.array3d(dtype=real),
                            rho0:real,direction:vec,magnitude:real):
        gradient=rho0*magnitude*direction
        continued=vec(p[i]*values[i,0]+gradient[0]*values[i,2]+gradient[1]*values[i,4],
                      p[i]*values[i,1]+gradient[0]*values[i,3]+gradient[1]*values[i,5],real(0))
        coupling=vec(values[i,0],values[i,1],real(0))
        if p[i]<=h[i]*wp.length(gradient):
            clipped=positive_coupling(vec(x[i,0],x[i,1],real(0)),h[i],edges,plan,p[i],gradient)
            continued=vec(clipped[0],clipped[1],real(0))
            coupling=vec(clipped[2],clipped[3],real(0))
        if p[i]>real(0):coupling+=vec(values[i,0],values[i,1],real(0))
        return continued,coupling

    @wp.kernel(enable_backward=False)
    def pressure_rate(v:wp.array2d(dtype=real),rho:wp.array(dtype=real),
                      div:wp.array(dtype=real),k1:wp.array(dtype=real),k2:wp.array(dtype=real),
                      diffusion:wp.array(dtype=real),taper:wp.array(dtype=real),use_taper:bool,
                      values:wp.array2d(dtype=real),x:wp.array2d(dtype=real),p:wp.array(dtype=real),h:wp.array(dtype=real),
                      plan:Any,edges:wp.array3d(dtype=real),mu:real,rho0:real,direction:vec,magnitude:real,
                      out:wp.array(dtype=real)):
        i=wp.tid()
        rate=real(2)*mu*lattice_factor()*(v[i,0]*values[i,0]+v[i,1]*values[i,1])
        if wp.static(unilateral):
            continued,coupling=ac_clipped_pressure(i,x,p,h,plan,values,edges,rho0,direction,magnitude)
            rate=mu*lattice_factor()*(v[i,0]*coupling[0]+v[i,1]*coupling[1])
        wall_rate=rho[i]*rate
        weight=real(1)
        if use_taper:weight=taper[i]
        out[i]=k1[i]*(wall_rate-rho[i]*div[i])+k2[i]*diffusion[i]*weight

    @wp.func
    def nearest_normal(i: int, x: wp.array2d(dtype=real), edges: wp.array3d(dtype=real)):
        # The accepted fixed-rectangle reflection law: nearest directed feature,
        # lowest edge index on ties. Kept local, shared by MG, shift and remap.
        best=real(1.e30)
        nx,ny=real(0),real(0)
        for e in range(4):
            dx=edges[e,1,0]-edges[e,0,0]
            dy=edges[e,1,1]-edges[e,0,1]
            ll=dx*dx+dy*dy
            t=wp.clamp(((x[i,0]-edges[e,0,0])*dx+(x[i,1]-edges[e,0,1])*dy)/ll,real(0),real(1))
            rx=x[i,0]-edges[e,0,0]-t*dx
            ry=x[i,1]-edges[e,0,1]-t*dy
            dist=rx*rx+ry*ry
            if dist<best:
                best=dist
                nx,ny=-dy/wp.sqrt(ll),dx/wp.sqrt(ll)
        return vec(nx,ny,real(0))

    @wp.func
    def ghost_relative(i: int, x: wp.array2d(dtype=real), v: wp.array2d(dtype=real),
                       edges: wp.array3d(dtype=real)):
        relative=vec(-real(2)*v[i,0],-real(2)*v[i,1],real(0))
        if wp.static(free_slip):
            normal=nearest_normal(i,x,edges)
            relative=-real(2)*(v[i,0]*normal[0]+v[i,1]*normal[1])*normal
        return relative

    @wp.func
    def cap_max(relative: vec, normal: vec, distance: real, h: real):
        # Supremum of |relative.e| over the half-plane cap n.e <= -d/h.
        # The union of four exterior half-planes is the rectangle's solid.
        result=real(0)
        speed=wp.length(relative)
        if speed>real(0) and distance<h:
            if distance<=real(0):
                result=speed
            else:
                a=distance/h
                c=wp.min(wp.abs(wp.dot(relative,normal))/speed,real(1))
                result=speed
                if c<a:
                    # Tangential component computed directly, avoiding 1-c*c.
                    t=wp.abs(relative[0]*normal[1]-relative[1]*normal[0])/speed
                    result=speed*(a*c+wp.sqrt(wp.max(real(0),(real(1)-a)*(real(1)+a)))*t)
        return result

    @wp.func
    def ac_force_coupled(i: int, x: wp.array2d(dtype=real), v: wp.array2d(dtype=real),
                 p: wp.array(dtype=real), rho: wp.array(dtype=real), nu: wp.array(dtype=real), h: wp.array(dtype=real), plan: Any,
                 values: wp.array2d(dtype=real), edges: wp.array3d(dtype=real),
                 masks: Any, pressure_term: wp.int32, relaxation: real,
                 mu: real, rho0: real, direction: vec, magnitude: real):
        if wp.static(positive is not None):
            # Empty solid support has no force or viscosity. Avoid constructing
            # clipped half-planes for interior fluid rows; M's positive trace
            # also keeps opposing-wall/corner support active when G cancels.
            active=values[i,2]!=real(0) or values[i,5]!=real(0)
            if not active:
                empty=vec(real(0))
                if not wp.isfinite(p[i]):empty=vec(real(wp.nan))
                return empty,empty
        coupling=vec(real(2)*values[i,0],real(2)*values[i,1],real(0))
        weight=mu*lattice_factor()
        gx,gy=direction[0]*magnitude,direction[1]*magnitude
        # Signed hydrostatic continuation p(y)=p_i+rho0*g.(y-x_i).
        ax=rho0*(gx*values[i,2]+gy*values[i,4])
        ay=rho0*(gx*values[i,3]+gy*values[i,5])
        # Actual surface-aware pair weights, with rho_wall=rho0 and
        # p_wall=p_i+rho0*g.z. No additional integral is required.
        b,c=real(2),real(1)
        if pressure_term==0: b=real(0)  # p_wall-p_i
        elif pressure_term==2:
            mask=wp.int32(0)
            if masks.shape[0]==x.shape[0]:mask=wp.int32(masks[i])
            if p[i]<real(0) and mask!=1:b=real(0)
        elif pressure_term==3:b,c=real(1),real(0)  # p_i
        elif pressure_term==4:b=real(1)  # p_wall
        elif pressure_term==5:
            b=rho0/(rho[i]*rho[i])+real(1)/rho0
            c=real(1)/rho0
        px=-(b*p[i]*values[i,0]+c*ax)*weight/rho[i]
        py=-(b*p[i]*values[i,1]+c*ay)*weight/rho[i]
        if wp.static(positive is not None):
            gradient=vec(rho0*gx,rho0*gy,real(0))
            if wp.static(unilateral):
                continued,coupling=ac_clipped_pressure(i,x,p,h,plan,values,edges,rho0,direction,magnitude)
                pp=wp.max(p[i],real(0))
                px=-(pp*values[i,0]+continued[0])*weight/rho[i]
                py=-(pp*values[i,1]+continued[1])*weight/rho[i]
            elif wp.static(edge_relax):
                if relaxation!=real(1) and c!=real(0):
                    raw=vec(p[i]*values[i,0]+ax,p[i]*values[i,1]+ay,real(0))
                    kept=raw
                    if p[i]<h[i]*wp.length(gradient):
                        kept=positive(vec(x[i,0],x[i,1],real(0)),h[i],edges,plan,p[i],gradient)
                    continued=relaxation*raw+(real(1)-relaxation)*kept
                    px=-((b-c)*p[i]*values[i,0]+c*continued[0])*weight/rho[i]
                    py=-((b-c)*p[i]*values[i,1]+c*continued[1])*weight/rho[i]
        ax,ay=real(0),real(0)
        if wp.static(not ac_moment_viscosity):
            vx,vy=real(v[i,0]),real(v[i,1])
            if wp.static(free_slip):
                normal=nearest_normal(i,x,edges)
                vn=vx*normal[0]+vy*normal[1]
                vx,vy=vn*normal[0],vn*normal[1]
            if wp.static(morris):
                coefficient=real(4)*nu[i]*weight*values[i,wp.static(viscosity_offset)]
                ax,ay=coefficient*vx,coefficient*vy
            else:
                coefficient=real(16)*nu[i]*rho0*weight/rho[i]
                ax=coefficient*(values[i,6]*vx+values[i,7]*vy)
                ay=coefficient*(values[i,7]*vx+values[i,8]*vy)
        return vec(px+ax,py+ay,real(0)),coupling

    @wp.func
    def ac_force(i: int, x: wp.array2d(dtype=real), v: wp.array2d(dtype=real),
                 p: wp.array(dtype=real), rho: wp.array(dtype=real), nu: wp.array(dtype=real), h: wp.array(dtype=real), plan: Any,
                 values: wp.array2d(dtype=real), edges: wp.array3d(dtype=real),
                 masks: Any, pressure_term: wp.int32, relaxation: real,
                 mu: real, rho0: real, direction: vec, magnitude: real):
        force,coupling=ac_force_coupled(i,x,v,p,rho,nu,h,plan,values,edges,masks,pressure_term,relaxation,mu,rho0,direction,magnitude)
        return force

    @wp.kernel(enable_backward=False)
    def pressure(p: wp.array(dtype=real), sign: wp.array(dtype=real), rho: wp.array(dtype=real),
                 h: wp.array(dtype=real), values: wp.array2d(dtype=real), mu: real, rho0: real,
                 gravity: vec, direction: wp.array(dtype=real), magnitude: real,
                 clamp: bool, mean_pressure: wp.array(dtype=real), out: wp.array2d(dtype=real)):
        i = wp.tid()
        if wp.static(live_delta_gravity):
            if magnitude != real(0):
                gravity = gravity + magnitude*vec(direction[0], direction[1], real(0))
        mu = mu*lattice_factor()
        gx, gy = mu*values[i,1], mu*values[i,2]
        ax = mu*rho0*(gravity[0]*values[i,3]+gravity[1]*values[i,5])
        ay = mu*rho0*(gravity[0]*values[i,4]+gravity[1]*values[i,6])
        if mean_pressure.shape[0]:
            # Historical pressure-consistent reaction is a separate gauge.
            # Use its unclamped hydrostatic field and no Antuono switch.
            scale = real(2)*(p[i]-mean_pressure[0])
        else:
            pp = wp.max(p[i],real(0.0))
            if clamp:
                eps = real(1.e-5)*mu/h[i]
                q = (ax*gx+ay*gy)/wp.max(gx*gx+gy*gy,eps*eps)
                if q < real(0.0):
                    removed = wp.min(q+pp,real(0.0))
                    ax = ax-removed*gx
                    ay = ay-removed*gy
            scale = pp+sign[i]*p[i]
        out[i,0] = -(scale*gx+ax)/rho[i]
        out[i,1] = -(scale*gy+ay)/rho[i]

    @wp.kernel(enable_backward=False)
    def viscosity(v: wp.array2d(dtype=real), rho: wp.array(dtype=real), h: wp.array(dtype=real),
                  values: wp.array2d(dtype=real), normal: wp.array(dtype=vec), mu: real, rho0: real, alpha: real, sound: real, nu: real, xi: real,
                  artificial: bool, approach: bool, out: wp.array2d(dtype=real)):
        i = wp.tid()
        mu = mu*lattice_factor()
        vn = v[i,0]*normal[i][0]+v[i,1]*normal[i][1]
        if approach and wp.static(free_slip): vn = wp.min(vn,real(0.0))
        coefficient = rho0*nu
        if artificial: coefficient = rho0*alpha*sound/xi/real(8.0)*h[i]
        scale = -real(2.0)*coefficient*mu*(values[i,laplacian_offset]+values[i,laplacian_offset+1])/rho[i]*vn
        out[i,0] = scale*normal[i][0]
        out[i,1] = scale*normal[i][1]
        if wp.static(not free_slip):
            scale = -real(2.0)*coefficient*mu*(values[i,laplacian_offset]+values[i,laplacian_offset+1])/rho[i]
            out[i,0] = scale*v[i,0]
            out[i,1] = scale*v[i,1]

    @wp.kernel(enable_backward=False)
    def density(values: wp.array2d(dtype=real), mass_density: real, packing: real, out: wp.array(dtype=real)):
        i = wp.tid()
        scale = mass_density*packing*lattice_factor()
        out[i] = scale*values[i,0]

    @wp.kernel(enable_backward=False)
    def gradient(values: wp.array2d(dtype=real), scale: real, out: wp.array2d(dtype=real)):
        i = wp.tid()
        scale = scale*lattice_factor()
        out[i,0] = scale*values[i,1]
        out[i,1] = scale*values[i,2]

    @wp.kernel(enable_backward=False)
    def alpha_viscosity(v: wp.array2d(dtype=real), rho: wp.array(dtype=real), h: wp.array(dtype=real),
                        values: wp.array2d(dtype=real), normal: wp.array(dtype=vec),
                        mu: real, rho0: real, alpha: real, sound: real, nu: real, xi: real,
                        artificial: bool, approach: bool,
                        out: wp.array2d(dtype=real)):
        i = wp.tid()
        mu = mu*lattice_factor()
        vn = v[i,0]*normal[i][0]+v[i,1]*normal[i][1]
        if approach and wp.static(free_slip): vn = wp.min(vn,real(0.0))
        # Reflected free-slip velocity: v_i-v_wall(y)=2*(v_i.n)*n.
        # With y=x_wall-x_i, both x_ij and grad_i W change sign,
        # giving +factor * int(W'/r)*yhat*yhat * relative/rho.
        factor = rho0*real(8.0)*nu
        if artificial: factor = rho0*alpha*sound/xi*h[i]
        coefficient = real(2.0)*mu*factor/rho[i]
        vx,vy = vn*normal[i][0],vn*normal[i][1]
        if wp.static(not free_slip): vx,vy=real(v[i,0]),real(v[i,1])
        out[i,0] = coefficient*(values[i,viscosity_offset]*vx+values[i,viscosity_offset+1]*vy)
        out[i,1] = coefficient*(values[i,viscosity_offset+1]*vx+values[i,viscosity_offset+2]*vy)

    @wp.kernel(enable_backward=False)
    def morris_viscosity(v: wp.array2d(dtype=real), values: wp.array2d(dtype=real),
                        normal: wp.array(dtype=vec), mu: real, nu: real,
                        out: wp.array2d(dtype=real)):
        i=wp.tid()
        vx,vy=real(v[i,0]),real(v[i,1])
        if wp.static(free_slip):
            vn=vx*normal[i][0]+vy*normal[i][1]
            vx,vy=vn*normal[i][0],vn*normal[i][1]
        # rho_wall=rho_i: the Morris density ratio is exactly two.
        coefficient=real(4)*nu*mu*lattice_factor()*values[i,viscosity_offset]
        out[i,0]=coefficient*vx
        out[i,1]=coefficient*vy

    @wp.func
    def no_slip_balance(vx:real,vy:real,fx:real,fy:real,nx:real,ny:real,d:real,rhoi:real,
                        nu:real,calibration:real,beta:real,dn:real,
                        t0x:real,t0y:real,t0z:real,t1x:real,t1y:real,t1z:real,t2x:real,t2y:real,t2z:real):
        ax,ay=real(0),real(0)
        if nu>real(0) and (t0x!=real(0) or t0y!=real(0) or t0z!=real(0)):
            hx,hy,hz=real(.5)*(t2x-d*t1x),real(.5)*(t2y-d*t1y),real(.5)*(t2z-d*t1z)
            bx,by,bz=t1x-d*t0x,t1y-d*t0y,t1z-d*t0z
            wx,wy=bx*vx+by*vy,by*vx+bz*vy
            cal=calibration
            if wp.static(morris):
                if cal<real(0):cal=morris_lattice_calibration()
            nup=nu*cal
            mx=nup*(real(1)+(dn-real(1))*nx*nx)+beta*hx
            my=nup*(dn-real(1))*nx*ny+beta*hy
            mz=nup*(real(1)+(dn-real(1))*ny*ny)+beta*hz
            determinant=mx*mz-my*my
            cutoff=real(wp.static(1.e-6 if precision=='float32' else 1.e-12))*(wp.abs(mx*mz)+my*my)
            if d<=real(0) or rhoi<=real(0) or cal<=real(0) or wp.abs(determinant)<=cutoff:
                ax,ay=real(wp.nan),real(wp.nan)
            else:
                rx,ry=d*fx-beta*wx,d*fy-beta*wy
                lx,ly=(mz*rx-my*ry)/determinant,(mx*ry-my*rx)/determinant
                ax=-beta*(wx+hx*lx+hy*ly)/d
                ay=-beta*(wy+hy*lx+hz*ly)/d
        return ax,ay

    @wp.func
    def no_slip_wall(i:int,v:wp.array2d(dtype=real),rho:wp.array(dtype=real),fx:real,fy:real,
                     values:wp.array2d(dtype=real),normal:wp.array(dtype=vec),distance:wp.array(dtype=real),
                     support:wp.array(dtype=real),mu:real,rho0:real,nu:real,calibration:real):
        o=wp.static(viscosity_offset)
        nx,ny=normal[i][0],normal[i][1]
        # Preserve the existing no-slip closure coordinate guard: dx/4, n_h=4.
        # This changes no particle, contact or integration-domain geometry.
        d=wp.max(distance[i],support[i]/real(16))
        t0x,t0y,t0z=real(0),real(0),real(0)
        t1x,t1y,t1z=real(0),real(0),real(0)
        t2x,t2y,t2z=real(0),real(0),real(0)
        beta=real(8)*nu*mu*lattice_factor()*rho0/rho[i]
        dn=real(3)
        if wp.static(morris):
            m0,mx,my=real(values[i,o]),real(values[i,o+1]),real(values[i,o+2])
            mxx,mxy,myy=values[i,o+3],values[i,o+4],values[i,o+5]
            t0x,t0z=m0,m0
            t1x=d*m0+nx*mx+ny*my;t1z=t1x
            t2x=d*d*m0+real(2)*d*(nx*mx+ny*my)+nx*nx*mxx+real(2)*nx*ny*mxy+ny*ny*myy;t2z=t2x
            beta=real(2)*nu*mu*lattice_factor();dn=real(1)
        else:
            t0x,t0y,t0z=real(values[i,o]),real(values[i,o+1]),real(values[i,o+2])
            gx=nx*values[i,o+3]+ny*values[i,o+4]
            gy=nx*values[i,o+4]+ny*values[i,o+5]
            gz=nx*values[i,o+5]+ny*values[i,o+6]
            t1x,t1y,t1z=d*t0x+gx,d*t0y+gy,d*t0z+gz
            t2x=d*d*t0x+real(2)*d*gx+nx*nx*values[i,o+7]+real(2)*nx*ny*values[i,o+8]+ny*ny*values[i,o+9]
            t2y=d*d*t0y+real(2)*d*gy+nx*nx*values[i,o+8]+real(2)*nx*ny*values[i,o+9]+ny*ny*values[i,o+10]
            t2z=d*d*t0z+real(2)*d*gz+nx*nx*values[i,o+9]+real(2)*nx*ny*values[i,o+10]+ny*ny*values[i,o+11]
        ax,ay=no_slip_balance(v[i,0],v[i,1],fx,fy,nx,ny,d,rho[i],nu,calibration,beta,dn,
                              t0x,t0y,t0z,t1x,t1y,t1z,t2x,t2y,t2z)
        return vec(ax,ay,real(0))

    @wp.kernel(enable_backward=False)
    def noslip_viscosity(v: wp.array2d(dtype=real), rho: wp.array(dtype=real),
                        fluid: wp.array2d(dtype=real), values: wp.array2d(dtype=real),
                        normal: wp.array(dtype=vec), distance: wp.array(dtype=real), support: wp.array(dtype=real),
                        mu: real, rho0: real, nu: real, calibration: real,
                        out: wp.array2d(dtype=real)):
        i=wp.tid()
        result=no_slip_wall(i,v,rho,fluid[i,0],fluid[i,1],values,normal,distance,support,mu,rho0,nu,calibration)
        out[i,0]=result[0];out[i,1]=result[1]

    from warpSPHCore.type_config import index_t,offset_t

    from warpSPHCore.math.wp_distance import project_mod

    @wp.func
    def no_slip_complement_wall(i:int,x:wp.array2d(dtype=real),v:wp.array2d(dtype=real),rho:wp.array(dtype=real),
                       mass:wp.array(dtype=real),h:wp.array(dtype=real),fx:real,fy:real,
                       values:wp.array2d(dtype=real),normal:wp.array(dtype=vec),distance:wp.array(dtype=real),
                       neighbors:wp.array(dtype=index_t),offsets:wp.array(dtype=offset_t),counts:wp.array(dtype=wp.int32),
                       mu:real,nu:real,calibration:real,period:vec):
        o=wp.static(viscosity_offset)
        if distance[i]>=h[i]:
            return vec(real(0))
        nx,ny=normal[i][0],normal[i][1];d=wp.max(distance[i],h[i]/real(16))
        S0,S1,S2,coverage=real(0),real(0),real(0),real(0)
        for k in range(counts[i]):
            j=neighbors[offsets[i]+k]
            yx,yy=x[j,0]-x[i,0],x[j,1]-x[i,1]
            if period[0]>real(0):
                yx=project_mod(yx,-real(.5)*period[0],real(.5)*period[0])
            if period[1]>real(0):
                yy=project_mod(yy,-real(.5)*period[1],real(.5)*period[1])
            q2=(yx*yx+yy*yy)/(h[i]*h[i])
            if q2<real(1):
                q=wp.sqrt(q2);u=real(1)-q
                weight=-real(140)/real(math.pi)*q2*u*u*u/(q2+real(.0025))/(h[i]*h[i]*h[i]*h[i])
                apparent=mass[j]/rho[j]
                weight*=apparent*(rho[i]+rho[j])/(real(2)*rho[i])
                st=d+nx*yx+ny*yy
                S0+=weight;S1+=weight*st;S2+=weight*st*st
                coverage+=apparent*real(7)/real(math.pi)/(h[i]*h[i])*u*u*u*u*(real(1)+real(4)*q)
        packing=mu*lattice_factor()
        coverage+=packing*values[i,wp.static(coverage_offset)]
        blend=wp.clamp((coverage-real(.92))/real(.05),real(0),real(1))
        cal=calibration
        if cal<real(0):cal=morris_lattice_calibration()
        # A solid-side continuation has positive missing-wall damping and a
        # positive local balance. Coverage alone does not establish either:
        # distorted free-surface neighborhoods can invert these moments.
        # Reject that discrete correction; keep the analytic geometric model.
        complement_G=S0-S1/d
        complement_M=-S2+d*S1
        if complement_G<=real(0) or complement_M<=real(0):blend=real(0)
        # Geometric moments carry packing; discrete moments already carry the
        # actual neighbor volumes. Blend the physical weights, once each.
        m0=values[i,o];m1=nx*values[i,o+1]+ny*values[i,o+2]
        m2=nx*nx*values[i,o+3]+real(2)*nx*ny*values[i,o+4]+ny*ny*values[i,o+5]
        t0=-blend*S0+(real(1)-blend)*packing*m0
        t1=-blend*S1+(real(1)-blend)*packing*(d*m0+m1)
        t2=blend*(-cal-S2)+(real(1)-blend)*packing*(d*d*m0+real(2)*d*m1+m2)
        ax,ay=no_slip_balance(v[i,0],v[i,1],fx,fy,nx,ny,d,rho[i],nu,cal,real(2)*nu,real(1),
                              t0,real(0),t0,t1,real(0),t1,t2,real(0),t2)
        return vec(ax,ay,real(0))

    @wp.kernel(enable_backward=False)
    def noslip_complement_viscosity(x:wp.array2d(dtype=real),v:wp.array2d(dtype=real),rho:wp.array(dtype=real),
                       mass:wp.array(dtype=real),h:wp.array(dtype=real),fluid:wp.array2d(dtype=real),
                       values:wp.array2d(dtype=real),normal:wp.array(dtype=vec),distance:wp.array(dtype=real),
                       neighbors:wp.array(dtype=index_t),offsets:wp.array(dtype=offset_t),counts:wp.array(dtype=wp.int32),
                       lower:wp.array(dtype=real),upper:wp.array(dtype=real),periodic:wp.array(dtype=bool),
                       mu:real,nu:real,calibration:real,out:wp.array2d(dtype=real)):
        i=wp.tid()
        period=vec(real(0))
        for axis in range(2):
            if periodic[axis]:
                period[axis]=upper[axis]-lower[axis]
        result=no_slip_complement_wall(i,x,v,rho,mass,h,fluid[i,0],fluid[i,1],values,normal,distance,
            neighbors,offsets,counts,mu,nu,calibration,period)
        out[i,0]=result[0];out[i,1]=result[1]

    @wp.kernel(module="unique",enable_backward=False)
    def ac_momentum(x: wp.array2d(dtype=real), v: wp.array2d(dtype=real),
                    p: wp.array(dtype=real), rho: wp.array(dtype=real), nu: wp.array(dtype=real), h: wp.array(dtype=real), plan: Any,
                    fluid_pressure: wp.array2d(dtype=real), fluid_viscosity: wp.array2d(dtype=real),
                    body_force: wp.array2d(dtype=real), values: wp.array2d(dtype=real),
                    edges: wp.array3d(dtype=real), masks: Any, pressure_term: wp.int32, relaxation: wp.array(dtype=real),
                    mu: real, rho0: real, direction: vec, magnitude: real,normal:wp.array(dtype=vec),distance:wp.array(dtype=real),
                    neighbors:wp.array(dtype=index_t),offsets:wp.array(dtype=offset_t),counts:wp.array(dtype=wp.int32),
                    mass:wp.array(dtype=real),calibration:real,complement:bool,out: wp.array2d(dtype=real)):
        i=wp.tid()
        factor=real(1)
        if wp.static(edge_relax):factor=relaxation[i]
        wall=ac_force(i,x,v,p,rho,nu,h,plan,values,edges,masks,pressure_term,factor,mu,rho0,direction,magnitude)
        if wp.static(ac_moment_viscosity):
            visc=vec(real(0))
            if complement:
                visc=no_slip_complement_wall(i,x,v,rho,mass,h,fluid_viscosity[i,0],fluid_viscosity[i,1],
                    values,normal,distance,neighbors,offsets,counts,mu,nu[i],calibration,vec(real(0)))
            else:
                visc=no_slip_wall(i,v,rho,fluid_viscosity[i,0],fluid_viscosity[i,1],values,normal,distance,h,mu,rho0,nu[i],calibration)
            wall+=visc
        out[i,0]=fluid_pressure[i,0]+fluid_viscosity[i,0]+body_force[i,0]+wall[0]
        out[i,1]=fluid_pressure[i,1]+fluid_viscosity[i,1]+body_force[i,1]+wall[1]

    @wp.kernel(enable_backward=False)
    def contacts(x: wp.array2d(dtype=real), kinds: wp.array(dtype=wp.int32),
                 d: wp.array(dtype=real), n: wp.array(dtype=vec), feature: wp.array(dtype=int),
                 failure: wp.array(dtype=int), out: wp.array2d(dtype=real)):
        i = wp.tid()
        out[i,0] = x[i,0]-d[i]*n[i][0]
        out[i,1] = x[i,1]-d[i]*n[i][1]
        if feature[i]<0:
            out[i,0] = x[i,0]
            out[i,1] = x[i,1]
            if kinds[i]==0: wp.atomic_max(failure,0,1)

    @wp.kernel(enable_backward=False)
    def pressure_gravity(x: wp.array2d(dtype=real), kinds: wp.array(dtype=wp.int32),
                         contact: wp.array2d(dtype=real), gravity: wp.array2d(dtype=real),
                         values: wp.array2d(dtype=real), mass: real, body: vec, out: wp.array2d(dtype=real)):
        i = wp.tid()
        scale = mass*lattice_factor()
        gx, gy = body[0], body[1]
        if gravity.shape[0]:
            gx += gravity[i,0]
            gy += gravity[i,1]
        offset = (x[i,0]-contact[i,0])*gx+(x[i,1]-contact[i,1])*gy
        ax = -scale*(gx*values[i,3]+gy*values[i,5]+offset*values[i,1])
        ay = -scale*(gx*values[i,4]+gy*values[i,6]+offset*values[i,2])
        if kinds[i]!=0: ax,ay=real(0.0),real(0.0)
        out[i,0] = ax
        out[i,1] = ay

    @wp.kernel(enable_backward=False)
    def shift(m: wp.array(dtype=real), rho: wp.array(dtype=real), h: wp.array(dtype=real),
              values: wp.array2d(dtype=real), mu: real, rho0: real, R: real, prefactor: real,
              out: wp.array2d(dtype=real)):
        i = wp.tid()
        mu = mu*lattice_factor()
        q = wp.sqrt(m[i]/rho0)/real(1.897367)/h[i]
        u = wp.max(real(1.0)-q,real(0.0))
        w0 = real(7.0)/real(math.pi)/(h[i]*h[i])*u*u*u*u*(real(1.0)+real(4.0)*q)
        tensile = R/(w0*w0*w0*w0)/real(5.0)
        scale = mu*prefactor*rho0/rho[i]
        if wp.static(ac_shift):
            out[i,0] = scale*(values[i,0]+tensile*values[i,wp.static(power_offset)])
            out[i,1] = scale*(values[i,1]+tensile*values[i,wp.static(power_offset+1)])
        else:
            out[i,0] = scale*(values[i,1]+tensile*values[i,11])
            out[i,1] = scale*(values[i,2]+tensile*values[i,12])

    @wp.kernel(enable_backward=False)
    def characteristic(x: wp.array2d(dtype=real), v: wp.array2d(dtype=real), h: wp.array(dtype=real),
                       edges: wp.array3d(dtype=real), mu: real, status: wp.array(dtype=int),
                       out: wp.array(dtype=real)):
        i=wp.tid();result=real(0)
        relative=ghost_relative(i,x,v,edges)
        for e in range(4):
            dx=edges[e,1,0]-edges[e,0,0];dy=edges[e,1,1]-edges[e,0,1]
            normal=vec(-dy,dx,real(0))/wp.sqrt(dx*dx+dy*dy)
            distance=(x[i,0]-edges[e,0,0])*normal[0]+(x[i,1]-edges[e,0,1])*normal[1]
            result=wp.max(result,cap_max(relative,normal,distance,h[i]))
        if mu<=real(0):result=real(0)
        if status[0]!=0:result=real(wp.nan)
        out[i]=result

    @wp.kernel(enable_backward=False)
    def plate_characteristic(v: wp.array2d(dtype=real), h: wp.array(dtype=real),
                             distance: wp.array(dtype=real), normal: wp.array(dtype=vec),
                             half_width: real, mu: real, generation: wp.array(dtype=wp.int64),
                             status: wp.array(dtype=int), out: wp.array(dtype=real)):
        i = wp.tid()
        # Polygon construction publishes generation 1; any update invalidates the fixed plates.
        if status[0] != 0 or generation[0] != wp.int64(1) or h[i] > half_width:
            out[i] = real(wp.nan)
        elif mu > real(0):
            v_i = vec(v[i,0], v[i,1], real(0))
            n = normal[i]
            v_normal = wp.dot(v_i, n) * n
            # Fixed channel mirrors the tangential velocity under no-slip.
            relative = -real(2) * v_i + v_normal
            if wp.static(free_slip):
                relative = -real(2) * v_normal
            out[i] = wp.max(out[i], cap_max(relative, n, distance[i], h[i]))

    @wp.kernel(enable_backward=False)
    def remap(x: wp.array2d(dtype=real), v: wp.array2d(dtype=real), rho: wp.array(dtype=real),
              delta: wp.array2d(dtype=real), values: wp.array2d(dtype=real), edges: wp.array3d(dtype=real),
              mu: real, rho0: real, gravity: vec, magnitude: real, do_p: bool, do_v: bool,
              p_out: wp.array(dtype=real), v_out: wp.array2d(dtype=real)):
        i=wp.tid();weight=mu*lattice_factor()*rho0/rho[i]
        if do_p:
            gx=rho0*gravity[0]*magnitude;gy=rho0*gravity[1]*magnitude
            dp=(gx*values[i,2]+gy*values[i,4])*delta[i,0]+(gx*values[i,3]+gy*values[i,5])*delta[i,1]
            p_out[i]+=weight*dp
        if do_v:
            relative=ghost_relative(i,x,v,edges)
            gain=weight*(values[i,0]*delta[i,0]+values[i,1]*delta[i,1])
            v_out[i,0]+=relative[0]*gain;v_out[i,1]+=relative[1]*gain

    @wp.kernel(enable_backward=False)
    def ac_contact_velocity(x: wp.array2d(dtype=real), v: wp.array2d(dtype=real),
                            h: wp.array(dtype=real), edges: wp.array3d(dtype=real),
                            status: wp.array(dtype=int), mu: real, dx: real,
                            distance: real, ramp: real, bounce: bool,
                            out: wp.array2d(dtype=real)):
        i=wp.tid();cx,cy=real(0),real(0)
        # Independent rectangle face constraints. Use the original velocity
        # for every face, never an averaged corner normal or sequential flip.
        for e in range(4):
            ex=edges[e,1,0]-edges[e,0,0];ey=edges[e,1,1]-edges[e,0,1]
            length=wp.sqrt(ex*ex+ey*ey);nx,ny=-ey/length,ex/length
            d=(x[i,0]-edges[e,0,0])*nx+(x[i,1]-edges[e,0,1])*ny
            vn=v[i,0]*nx+v[i,1]*ny
            factor=real(0)
            if bounce:
                if wp.abs(d)<distance*dx:
                    factor=real(2)
                    if ramp>real(0):
                        t=wp.clamp((wp.abs(d)-(real(1)-ramp)*distance*dx)/(ramp*distance*dx),real(0),real(1))
                        factor*=real(1)-t*t*t*(real(10)-real(15)*t+real(6)*t*t)
            elif d<real(.25)*dx and d<h[i]:
                factor=real(3)-real(4)*wp.clamp(real(.5)+d/dx,real(.25),real(1))
            if vn<real(0) and mu>real(0):
                cx-=factor*vn*nx;cy-=factor*vn*ny
        if bounce:cx+=v[i,0];cy+=v[i,1]
        if status[0]!=0:cx,cy=real(wp.nan),real(wp.nan)
        out[i,0]=cx;out[i,1]=cy

    @wp.kernel(enable_backward=False)
    def impulse(v: wp.array2d(dtype=real), d: wp.array(dtype=real), normal: wp.array(dtype=vec),
                feature: wp.array(dtype=int), values: wp.array2d(dtype=real), mu: real, dx: real,
                positions: wp.array(dtype=vec), owner: wp.array(dtype=int), image: wp.array(dtype=vec),
                center: wp.array2d(dtype=real), linear: wp.array2d(dtype=real), spin: wp.array(dtype=real),
                out: wp.array2d(dtype=real)):
        i = wp.tid()
        scale = real(0.)
        if feature[i] >= 0 and mu*values[i,0] > real(1.e-9) and d[i] < real(.25)*dx:
            vx, vy = real(v[i,0]), real(v[i,1])
            if wp.static(rigid_motion):
                b = owner[i]
                lever = positions[i] - image[i]
                vx -= linear[b,0] - spin[b]*(lever[1]-center[b,1])
                vy -= linear[b,1] + spin[b]*(lever[0]-center[b,0])
            vn = vx*normal[i][0] + vy*normal[i][1]
            f = real(3.) - real(4.)*wp.clamp(real(.5)+d[i]/dx,real(.25),real(1.))
            scale = -f*wp.min(real(0.),vn)
        out[i,0] = scale*normal[i][0]
        out[i,1] = scale*normal[i][1]

    @wp.kernel(enable_backward=False)
    def cover(fluid: wp.array2d(dtype=real), h: wp.array(dtype=real), values: wp.array2d(dtype=real),
              near: wp.array(dtype=bool), mu: real, dx: real, axis2: wp.array2d(dtype=real),
              axis3: wp.array(dtype=vec), use_cone: wp.array(dtype=bool)):
        i = wp.tid()
        x, y = real(fluid[i,0]), real(fluid[i,1])
        nw=mu/(dx*dx)
        if near[i]:
            scale = nw*(real(math.pi)/real(3))*h[i]*h[i]*h[i]
            x = x-scale*values[i,wp.static(surface_offset if ac_step else 7)]
            y = y-scale*values[i,wp.static(surface_offset+1 if ac_step else 8)]
        norm = wp.sqrt(x*x+y*y)
        use_cone[i] = norm>real(1.e-12)
        ax, ay = real(0.0), real(0.0)
        if norm>real(0.0):
            ax, ay = x/norm, y/norm
        axis2[i,0] = ax
        axis2[i,1] = ay
        # The zero-cover branch uses the full disk count. Its unused partial
        # sector still gets a valid direction, avoiding an undefined-axis guard.
        if norm==real(0.0): ax = real(1.0)
        axis3[i] = vec(ax,ay,real(0.0))

    @wp.kernel(enable_backward=False)
    def detect(count: wp.array(dtype=real), all_count: wp.array(dtype=int), area: wp.array(dtype=real),
               values: wp.array2d(dtype=real), near: wp.array(dtype=bool), use_cone: wp.array(dtype=bool),
               mu: real, dx: real, raw: wp.array(dtype=bool), mask: wp.array(dtype=real)):
        i = wp.tid()
        nw=mu/(dx*dx)
        total = real(all_count[i]-1)
        wedge = real(count[i])
        if near[i]:
            total = total+nw*values[i,wp.static(surface_offset+2 if ac_step else 13)]
            wedge = wedge+nw*area[i]
        if use_cone[i]: total = wedge
        raw[i] = total<real(.5)
        mask[i] = real(0.0)
        if raw[i]: mask[i] = real(1.0)

    @wp.kernel(enable_backward=False)
    def pinv(fluid: wp.array3d(dtype=real), values: wp.array2d(dtype=real), mu: real,
             lam: wp.array(dtype=real), L: wp.array3d(dtype=real)):
        i = wp.tid()
        a = fluid[i,0,0]+mu*values[i,wp.static(2 if ac_step else 3)]
        b = fluid[i,1,0]+mu*values[i,wp.static(4 if ac_step else 5)]
        d = fluid[i,1,1]+mu*values[i,wp.static(5 if ac_step else 6)]
        mid = real(.5)*(a+d)
        delta = real(.5)*(a-d)
        disc = wp.sqrt(delta*delta+b*b)
        l1, l2 = mid+disc, mid-disc
        lam[i] = wp.min(wp.abs(l1),wp.abs(l2))
        ux, uy = b, l1-a
        vx, vy = l1-d, b
        if ux*ux+uy*uy < vx*vx+vy*vy: ux,uy = vx,vy
        norm = wp.sqrt(ux*ux+uy*uy)
        if norm>real(0.0): ux,uy = ux/norm,uy/norm
        else: ux,uy = real(1.0),real(0.0)
        eps = real(1.1920928955078125e-7)
        if wp.static(precision=='float64'): eps = real(2.220446049250313e-16)
        cut = real(2.0)*eps*wp.max(wp.abs(l1),wp.abs(l2))
        c1, c2 = real(0.0),real(0.0)
        if wp.abs(l1)>cut: c1 = real(1.0)/l1
        if wp.abs(l2)>cut: c2 = real(1.0)/l2
        L[i,0,0] = c1*ux*ux+c2*uy*uy
        L[i,0,1] = (c1-c2)*ux*uy
        L[i,1,0] = (c1-c2)*ux*uy
        L[i,1,1] = c1*uy*uy+c2*ux*ux

    @wp.kernel(enable_backward=False)
    def normals(gradient: wp.array2d(dtype=real), out: wp.array2d(dtype=real)):
        i = wp.tid()
        x,y = gradient[i,0],gradient[i,1]
        norm = wp.max(wp.sqrt(x*x+y*y),real(1.e-12))
        out[i,0] = -x/norm
        out[i,1] = -y/norm

    return SimpleNamespace(normalize_mass=normalize_mass, calibrate_rectangle=calibrate_rectangle, calibrated_channel_edges=calibrated_channel_edges, c2_halfplane=c2_halfplane, rectangle=rectangle, pack=pack, real=real, vec=vec,
        characteristic=characteristic, plate_characteristic=plate_characteristic, remap=remap, ac_contact_velocity=ac_contact_velocity, cap_max=cap_max, ghost_relative=ghost_relative, contacts=contacts, pressure_gravity=pressure_gravity, rigid_morris_calibration=rigid_morris_calibration, density=density, gradient=gradient, alpha_viscosity=alpha_viscosity, morris_viscosity=morris_viscosity, no_slip_wall=no_slip_wall, no_slip_complement_wall=no_slip_complement_wall, noslip_viscosity=noslip_viscosity, noslip_complement_viscosity=noslip_complement_viscosity, cover=cover, detect=detect, pinv=pinv, normals=normals, near=near, continuity=continuity, pressure_rate=pressure_rate, ac_force=ac_force, ac_force_coupled=ac_force_coupled, lattice_factor=lattice_factor, ac_momentum=ac_momentum, pressure=pressure, viscosity=viscosity, shift=shift, impulse=impulse)


def _stream(state):
    return wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(state.positions.device))) if state.positions.is_cuda else nullcontext()


def _ac_viscosity_key(scheme):
    # Validate Python configuration before comparing cache keys: tensor equality
    # would otherwise request a host truth value (and possibly synchronize CUDA).
    from ...enumTypes import ViscosityTerm
    if not isinstance(scheme.viscousTerm,ViscosityTerm):
        raise ValueError('viscousTerm must be a fixed ViscosityTerm')
    if not isinstance(getattr(scheme,'wallViscosityClosure','alphaMirror'),str) or not isinstance(getattr(scheme,'fluxbridgeWallBC','freeSlip'),str):
        raise ValueError('Viscosity wall choices must be fixed strings')
    calibrations=(getattr(scheme,'morrisCalibration',None),getattr(scheme,'alphaCalibration',None))
    if any(c is not None and (not isinstance(c,(int,float)) or not math.isfinite(c) or c<=0) for c in calibrations):
        raise ValueError('Viscosity calibration must be a positive fixed scalar')
    complement=getattr(scheme,'complementMoments',None)
    if complement is not None and not isinstance(complement,bool):
        raise ValueError('complementMoments must be a fixed bool')
    return (scheme.viscousTerm,getattr(scheme,'wallViscosityClosure','alphaMirror'),complement,
            *calibrations,getattr(scheme,'fluxbridgeWallBC','freeSlip'))


class FluxBridgeWall:
    """One reusable canonical batch and the live physical wall quantities.

    Fixed C2 walls consume typed area or directed-edge geometry for delta-SPH.
    Authored spanning polygon cuts use a fixed, axis-aligned periodic search.
    """
    def __init__(self, state, config, scheme, *, acsph_momentum=False, acsph_smoothing=False):
        from warpSPHBoundaries.fluxbridge import Geometry, Evaluator, DeviceSearch, Request
        from warpSPHCore.radiusSearch.compactHash.slots import makeHashMapSlots
        from warpSPHCore import KernelFunctions
        if config.kernel != KernelFunctions.Wendland2:
            raise NotImplementedError('The current FluxBridge solver consumer supports C2 only')
        from ...configurations.moduleConfigurations.gravity import GravityType
        # Fixed case controls are Python configuration, never device values
        # extracted to build kernel arguments. Live tensor controls need a typed
        # input contract before extending this consumer.
        self.acsph_pressure = hasattr(scheme,'acParams')
        self.ac_pressure_term = scheme.pressureForceTerm.value if self.acsph_pressure else 1
        self.unilateral = self.acsph_pressure and scheme.acParams.cavitationProjection=='wall'
        self.edge_relax=('off','zero','lambda').index(scheme.acParams.wallPressureEdgeRelax) if self.acsph_pressure else 0
        if self.edge_relax and scheme.acParams.cavitationProjection!='off':
            raise ValueError('wallPressureEdgeRelax is mutually exclusive with cavitationProjection')
        if self.unilateral and self.ac_pressure_term!=1:
            raise ValueError("cavitationProjection='wall' requires nonConservative pressure")
        self.acsph_step = self.acsph_pressure and bool(getattr(scheme,'_fluxbridgeACStep',False))
        self.acsph_surface = self.acsph_step and scheme.surfaceDetectionConfig.active
        self.acsph_smoothing = self.acsph_pressure and (acsph_smoothing or self.acsph_step)
        self.acsph_momentum = self.acsph_pressure and (acsph_momentum or self.acsph_smoothing or self.unilateral or self.edge_relax)
        self.acsph_shifting = self.acsph_step and scheme.shiftProperties.active
        if self.acsph_pressure:
            from warpSPHCore import KernelFunctions
            if config.kernel != KernelFunctions.Wendland2 or config.domain.dim != 2:
                raise NotImplementedError('ACSPH pressure evolution currently requires 2D C2 walls')
        g = scheme.gravityConfig
        if g.type != GravityType.Directional:
            raise NotImplementedError('FluxBridge wall pressure requires directional gravity')
        self.live_delta_gravity = isinstance(g.direction, torch.Tensor)
        if self.live_delta_gravity and (self.acsph_pressure or getattr(scheme, 'fluxbridgeProjection', False)):
            raise NotImplementedError('Live gravity is supported by the delta-SPH wall pressure law')
        domain_geometry = scheme.fluxbridgeDomain
        bodies = getattr(scheme, 'rigidBodies', ())
        analytic_bodies = tuple(body for body in bodies
                                if getattr(body, 'representation', None) is not None)
        self.rigid_bodies = analytic_bodies
        if analytic_bodies and (len(analytic_bodies) != len(bodies)
                                or not any(body.representation is domain_geometry for body in bodies)):
            raise ValueError('Rigid triangle walls require typed analytic bodies and a FluxBridge geometry from that set')
        periodic_origin = getattr(scheme, 'fluxbridgePeriodicOrigin', None)
        self.periodic_wall = periodic_origin is not None and not self.rigid_bodies
        plates = getattr(scheme, '_fluxbridgeMichelPlates', None)
        self._michel_half_width = (plates[1] if plates is not None and plates[0] is domain_geometry
                                   and self.periodic_wall and not self.acsph_pressure else None)
        obstacle = getattr(scheme, '_fluxbridgeMichelObstacle', None)
        self._michel_obstacle = (obstacle[1:] if obstacle is not None and obstacle[0] is domain_geometry
                                 and self.periodic_wall and not self.acsph_pressure else None)
        body_force = getattr(scheme, 'bodyForce', None)
        self.wall_body_force = (0., 0.)
        if body_force is not None:
            if not (self.periodic_wall or self.rigid_bodies):
                raise NotImplementedError('First FluxBridge consumer has no imposed body-force closure')
            if (not isinstance(body_force, (tuple, list)) or len(body_force) != 2 or
                    not all(isinstance(x, (int, float)) and math.isfinite(x) for x in body_force)):
                raise TypeError('FluxBridge body force requires two fixed finite numeric components')
            at_wall = getattr(scheme, 'bodyForceAtWall', True)
            if not isinstance(at_wall, bool):
                raise TypeError('bodyForceAtWall requires a fixed bool')
            if at_wall:
                self.wall_body_force = tuple(body_force)
        controls = (getattr(scheme, 'analyticWallMass', 1.), scheme.fluid.restDensity, g.magnitude)
        if not self.live_delta_gravity:
            controls += tuple(g.direction)
        if not self.acsph_pressure:
            controls += (scheme.fluid.fixedSoundSpeed, scheme.diffusionParams.inviscidAlpha,
                         getattr(scheme.diffusionParams, 'viscidNu', 0.))
        if any(isinstance(value, torch.Tensor) for value in controls):
            raise NotImplementedError('First FluxBridge consumer requires fixed numeric configuration controls')
        self.dtype = state.positions.dtype
        if self.dtype not in (torch.float32, torch.float64):
            raise TypeError('FluxBridge walls require FP32 or FP64 state')
        self.torch_device = state.positions.device
        if self.live_delta_gravity:
            self._live_gravity_direction(g.direction)
        self.precision = 'float32' if self.dtype == torch.float32 else 'float64'
        self.projection = (bool(getattr(scheme,'fluxbridgeProjection',False)) or self.acsph_pressure) and not self.acsph_surface
        if self.acsph_pressure:
            self.ac_viscosity_key=_ac_viscosity_key(scheme)
            from ...enumTypes import ViscosityTerm
            if scheme.viscousTerm not in (ViscosityTerm.monaghanGingold,ViscosityTerm.morris1997):
                raise NotImplementedError('Canonical ACSPH requires MG or Morris physical viscosity')
            self.morris=scheme.viscousTerm==ViscosityTerm.morris1997
            self.closure=getattr(scheme,'wallViscosityClosure','alphaMirror')
            self.moment_viscosity=self.closure=='noslipMoment'
            if self.closure not in ('mirror','alphaMirror','noslipMoment'):raise ValueError('Unsupported FluxBridge viscosity closure')
            if self.moment_viscosity and getattr(scheme,'fluxbridgeWallBC','freeSlip')!='noSlip':
                raise ValueError('noslipMoment requires a noSlip wall')
            self.complement_moments=self.moment_viscosity and bool(getattr(scheme,'complementMoments',self.morris))
            if self.complement_moments and not self.morris:raise ValueError('The discrete-complement model requires Morris viscosity')
            self.calibration=getattr(scheme,'morrisCalibration',None) if self.morris else getattr(scheme,'alphaCalibration',None)
            automatic=self.calibration is None and self.morris
            if self.calibration is None:self.calibration=1.
            if not isinstance(self.calibration,(int,float)) or self.calibration<=0:raise ValueError('Viscosity calibration must be a positive fixed scalar')
            if automatic:self.calibration=-1.
        else:
            from ...enumTypes import ViscosityTerm
            self.morris = not scheme.diffusionParams.inviscid and getattr(scheme.diffusionParams,'viscousTerm',ViscosityTerm.monaghanGingold)==ViscosityTerm.morris1997
            self.closure = getattr(scheme,'wallViscosityClosure','alphaMirror' if self.projection else 'mirror')
            self.moment_viscosity = self.closure=='noslipMoment'
            self.free_slip = getattr(scheme,'fluxbridgeWallBC','freeSlip')=='freeSlip'
            if self.moment_viscosity and (scheme.diffusionParams.inviscid or self.free_slip):
                raise ValueError('noslipMoment requires physical viscosity and a noSlip wall')
            if self.closure not in ('mirror','alphaMirror','noslipMoment'):
                raise ValueError('Unsupported FluxBridge viscosity closure')
            self.calibration = getattr(scheme,'morrisCalibration',None) if self.morris else getattr(scheme,'alphaCalibration',None)
            automatic_calibration=self.calibration is None and self.morris
            if self.calibration is None:self.calibration=1.
            if not isinstance(self.calibration,(int,float)) or self.calibration<=0:
                raise ValueError('Viscosity calibration must be a positive fixed scalar')
            if automatic_calibration:self.calibration=-1.
            self.complement_moments=self.moment_viscosity and getattr(scheme,'complementMoments',self.morris)
            if self.complement_moments and not self.morris:
                raise ValueError('The discrete-complement model is defined for Morris viscosity')
        if self.acsph_momentum:
            if getattr(scheme,'fluxbridgeWallBC','freeSlip') not in ('freeSlip','noSlip'):
                raise ValueError('ACSPH momentum requires freeSlip or noSlip')
        self.free_slip = getattr(scheme,'fluxbridgeWallBC','freeSlip')=='freeSlip'
        self.ac_surface_offset=6+(6 if self.moment_viscosity else 1) if self.morris else 6+(12 if self.moment_viscosity else 3)
        self.ac_power_offset=(self.ac_surface_offset+(3 if self.acsph_surface else 0)) if self.acsph_pressure else (12 if self.acsph_surface else 9)
        self.ac_coverage_offset=self.ac_power_offset+(2 if self.acsph_shifting else 0) if self.acsph_pressure and self.complement_moments else 0
        self._ac_kernel_options=dict(ac_moment_viscosity=self.acsph_pressure and self.moment_viscosity,
            surface_offset=self.ac_surface_offset,coverage_offset=self.ac_coverage_offset)
        self._kernel_options=(self.precision, bool(getattr(scheme, 'fluxbridgeLatticeNormalization', False)),
                          6 if self.acsph_pressure else 7 if self.projection else 14, 7 if self.projection else 9,self.morris,self.free_slip,self.acsph_surface,self.acsph_shifting,self.ac_power_offset)
        self.k = _kernels(*self._kernel_options, **self._ac_kernel_options, live_delta_gravity=self.live_delta_gravity,
                          rigid_motion=bool(self.rigid_bodies))
        self.device = wp.get_device(str(state.positions.device))
        self.n = state.positions.shape[0]
        self.wm = float(getattr(scheme, 'analyticWallMass', 1.0))
        self.support = state.supports  # live selected-type array; no scalar readback
        # Retain fixed controls, not the scheme that owns this consumer.
        # This keeps array lifetimes acyclic through interpreter teardown.
        self.scheme = SimpleNamespace(fluid=scheme.fluid, diffusionParams=getattr(scheme,'diffusionParams',None),
                                      gravityConfig=scheme.gravityConfig)
        self.config = SimpleNamespace(kernel=config.kernel)
        self.alpha_viscosity = not self.morris and (self.moment_viscosity if self.acsph_pressure else self.closure in ('alphaMirror','noslipMoment'))
        self.q = wp.empty(self.n, dtype=self.k.vec, device=self.device)
        self._domain_input = domain_geometry
        if isinstance(domain_geometry, Geometry):
            spanning_projection = (self.projection and self.periodic_wall and domain_geometry.boundary_edges
                                   and domain_geometry.periodic_seams is not None and not self.acsph_pressure)
            valid_closures = (('mirror', 'noslipMoment') if spanning_projection else
                              ('mirror', 'alphaMirror') if self.periodic_wall else ('mirror',))
            if self.rigid_bodies:
                from warpSPHIntegrators.schemes import get_scheme
                from warpSPHIntegrators.schemes.definitions.explicit import ExplicitDefinition
                if (self.acsph_pressure or self.projection or self.closure != 'noslipMoment'
                        or not self.complement_moments or scheme.shiftProperties.active):
                    raise NotImplementedError('Rigid triangle coupling uses delta-SPH with Morris no-slip complement and shifting disabled')
                if not isinstance(get_scheme(config.integrationScheme).definition, ExplicitDefinition):
                    raise NotImplementedError('Rigid triangle poses and loads advance with the explicit Runge–Kutta stages')
                valid_closures = ('noslipMoment',)
            if self.acsph_pressure or (self.projection and not spanning_projection) or self.closure not in valid_closures:
                raise NotImplementedError('A fixed typed wall currently requires a delta mirror closure')
            authored_triangle = getattr(domain_geometry, 'boundary_sides', None) is not None
            if authored_triangle and domain_geometry.periodic_seams is not None:
                raise NotImplementedError('A fixed triangle wall requires the nonperiodic delta mirror law')
            if not (getattr(domain_geometry, 'is_discs', False) or getattr(domain_geometry, 'boundary_edges', False)
                    or authored_triangle):
                raise NotImplementedError('A fixed delta wall requires a disc, directed polygon or triangle mesh with authored exterior sides')
            if getattr(domain_geometry, 'is_discs', False) and domain_geometry.element_count != 1:
                raise NotImplementedError('The delta mirror consumer requires a single fixed obstacle')
            if domain_geometry.device != self.device or domain_geometry.precision != self.precision:
                raise TypeError('FluxBridge geometry and particles must share dtype and device')
            if not self.rigid_bodies:
                self.geometry = domain_geometry
            else:
                if not authored_triangle:
                    raise NotImplementedError('Rigid Morris coupling requires triangle mesh exterior sides')
                self._prepare_rigid_mesh(state, config, Geometry)
            pair_capacity = scheme.fluxbridgePairCapacity
        else:
            if self.rigid_bodies:
                raise NotImplementedError('Rigid Morris coupling requires typed triangle geometry')
            lo, hi = domain_geometry
            if lo.dtype != self.dtype or hi.dtype != self.dtype or lo.device != state.positions.device or hi.device != state.positions.device:
                raise TypeError('FluxBridge domain and state must have identical dtype/device')
            self.edges = wp.empty((4,2,2), dtype=self.k.real, device=self.device)
            wp.launch(self.k.rectangle, 4, [wp.from_torch(lo), wp.from_torch(hi), self.k.real(scheme.fluxbridgeOffset), self.edges], device=self.device)
            self.geometry = Geometry.polygon(self.edges, solid='outside')
            pair_capacity = 4*self.n
        radius = wp.empty(1, dtype=self.k.real, device=self.device)
        wp.copy(radius, wp.from_torch(state.supports), count=1)
        domain = SimpleNamespace(dim=2, min=wp.from_torch(config.domain.min), max=wp.from_torch(config.domain.max), periodic=wp.from_torch(config.domain.periodic))
        self.slots = makeHashMapSlots(self.n, domain, radius, device=self.device)
        self.config_domain=config.domain
        self.grid = self.slots.update_device(wp.from_torch(state.positions), wp.from_torch(state.supports))
        search_options = {}
        if self.rigid_bodies:
            search_options = dict(periodic=domain.periodic, domain_max=domain.max,
                                  image_capacity=9*self.geometry.element_count)
        self._compact_periodic = False
        if self.periodic_wall:
            from warpSPHBoundaries.fluxbridge._static_array import static_array
            if not isinstance(domain_geometry, Geometry):
                raise NotImplementedError('A fixed periodic wall requires typed geometry')
            polygon = getattr(domain_geometry, 'boundary_edges', False)
            spanning = polygon and domain_geometry.periodic_seams is not None
            compact = getattr(domain_geometry, 'is_discs', False) or (polygon and domain_geometry.solid == 'inside')
            if not (spanning or compact):
                raise NotImplementedError('A fixed periodic wall requires authored cuts or a compact solid interior')
            self._compact_periodic = compact and not spanning
            if self._compact_periodic:
                if self.projection or self.acsph_pressure:
                    raise NotImplementedError('Compact periodic obstacles require a delta wall')
                self._static_linear = static_array((0, 0), dtype=self.k.real, device=self.device)
                self._static_angular = static_array((0,), dtype=self.k.real, device=self.device)
                self._rigid_contact_status = wp.empty(1, dtype=wp.int32, device=self.device)
            rotation = static_array((1, 0, 0, 1), dtype=self.k.real, device=self.device).reshape((2, 2))
            images = max(16, 9*self.geometry.element_count) if self._compact_periodic else 16
            search_options = dict(frame=(wp.from_torch(periodic_origin), rotation),
                                  periodic=domain.periodic, domain_max=domain.max, image_capacity=images)
            self._query_status = wp.empty(1, dtype=wp.int32, device=self.device)
        self.search = DeviceSearch(self.geometry, particle_grid=self.grid, cell_width=self.slots.hCell,
            support_bound=self.slots.radius, cell_capacity=scheme.fluxbridgeCellCapacity, device=self.device,
            **search_options)
        z = (0,0)
        req = ((Request(z),) + tuple(Request(z,(j,)) for j in range(2)) +
            tuple(Request(a,(j,)) for a in ((1,0),(0,1)) for j in range(2)))
        if self.acsph_pressure:
            req = tuple(Request(z,(j,)) for j in range(2))
            if self.acsph_momentum:
                req += tuple(Request(a,(j,)) for a in ((1,0),(0,1)) for j in range(2))
                if not self.morris and not self.moment_viscosity:
                    req += tuple(Request(a,profile='viscosity_alpha') for a in ((2,0),(1,1),(0,2)))
        elif self.projection:
            if not self.alpha_viscosity and not self.morris: req += tuple(Request(z,(j,j)) for j in range(2))
        else:
            req += (tuple(Request(z,(j,),profile='cone') for j in range(2)) +
                tuple(Request(z,(j,j)) for j in range(2)) +
                tuple(Request(z,(j,),profile='kernel_power5') for j in range(2)) +
                (Request(z,profile='support'),))
        if self.alpha_viscosity and (not self.acsph_pressure or self.acsph_momentum):
            from warpSPHBoundaries.fluxbridge import monomials
            alphas=tuple(a for a in monomials(2,4) if sum(a)>=2) if self.moment_viscosity else ((2,0),(1,1),(0,2))
            req += tuple(Request(a,profile='viscosity_alpha') for a in alphas)
        if self.morris and not self.rigid_bodies and (not self.acsph_pressure or self.acsph_momentum):
            from warpSPHBoundaries.fluxbridge import monomials
            req += tuple(Request(a,profile='viscosity_morris') for a in (monomials(2,2) if self.moment_viscosity else (z,)))
        if self.acsph_pressure:
            if self.acsph_surface:
                req += tuple(Request(z,(j,),profile='cone') for j in range(2))+(Request(z,profile='support'),)
            if self.acsph_shifting:
                req += tuple(Request(z,(j,),profile='kernel_power5') for j in range(2))
            if self.acsph_momentum and self.complement_moments:req += (Request(z),)
        self.evaluator = Evaluator(self.geometry, req, kernel='w2', precision=self.precision, device=self.device, search=self.search)
        self.positive_gradient=None
        self.positive_coupling=None
        self.pressure_curvature=None
        if self.unilateral or self.edge_relax:
            if not self.acsph_momentum:raise ValueError('Unilateral pressure requires the shared force moments')
            from warpSPHBoundaries.fluxbridge._positive_affine import functions
            api=self.evaluator.api
            self.positive_gradient=functions(self.precision,api.direct_edge,api.direct_values,api.Plan).positive_gradient
            self.positive_coupling=functions(self.precision,api.direct_edge,api.direct_values,api.Plan).positive_pressure
            self.pressure_curvature=functions(self.precision,api.direct_edge,api.direct_values,api.Plan).pressure_curvature
            self.k=_kernels(*self._kernel_options,**self._ac_kernel_options,positive=self.positive_gradient,unilateral=self.unilateral,edge_relax=bool(self.edge_relax),positive_coupling=self.positive_coupling)
        self._pack_queries(state.positions)
        self.batch = self.evaluator.prepare_device(self.q, wp.from_torch(state.supports), pair_capacity=pair_capacity)
        if not self.acsph_pressure:
            self.distance = wp.empty(self.n, dtype=self.k.real, device=self.device)
            self.normal = wp.empty(self.n, dtype=self.k.vec, device=self.device)
            self.feature = wp.empty(self.n, dtype=wp.int32, device=self.device)
        if not self.projection:
            self.axes = wp.empty(self.n, dtype=self.k.vec, device=self.device)
            self.halves = wp.full(self.n, scheme.surfaceDetectionConfig.barecascoThreshold/2, dtype=self.k.real, device=self.device)
            self.area = wp.empty(self.n, dtype=self.k.real, device=self.device)
        # The solver consumes Torch tensors. Allocate its requested physical
        # outputs once in Torch and expose exact-type zero-copy Warp views.
        # This avoids NumPy's CPU adapter and Python DLPack deleter lifetimes.
        shapes = {'pressure_rate':(self.n,)} if self.acsph_pressure else {'viscosity':(self.n,2),'density':(self.n,),'gradient':(self.n,2)}
        if self.acsph_momentum: shapes['ac_momentum']=(self.n,2)
        if self.acsph_smoothing: shapes['pressure_smoothing']=(self.n,)
        if not self.projection:
            names=('cover','normals') if self.acsph_step else ('pressure','shift','impulse','cover','normals')
            shapes.update({name:(self.n,2) for name in names})
            shapes.update({'lambda':(self.n,), 'renorm':(self.n,2,2), 'mask':(self.n,)})
            if not self.acsph_step: shapes['continuity']=(self.n,)
        self.contact_pressure = not self.acsph_pressure and getattr(getattr(scheme,'iisph',None),'boundaryPressure','self')=='contactShepard'
        if not self.acsph_pressure and (self.projection or self.contact_pressure):
            shapes['pressure_gravity']=(self.n,2)
        if self.contact_pressure:
            shapes['contacts']=(self.n,2)
            self.coverage_failure_view = torch.empty(1,dtype=torch.int32,device=self.torch_device)
            self.coverage_failure = wp.from_torch(self.coverage_failure_view,requires_grad=False)
        self.output_views = {name:torch.empty(shape,dtype=self.dtype,device=self.torch_device) for name,shape in shapes.items()}
        self.outputs = {name:wp.from_torch(value,requires_grad=False) for name,value in self.output_views.items()}
        if not self.projection:
            self.use_cone = wp.empty(self.n,dtype=bool,device=self.device)
            self.raw_surface_view = torch.empty(self.n,dtype=torch.bool,device=self.torch_device)
            self.raw_surface = wp.from_torch(self.raw_surface_view,requires_grad=False)
            self.near_wp = wp.empty(self.n,dtype=bool,device=self.device)
        self._key = None
        self.update(state)
        if self.rigid_bodies:
            from ._fluxbridge_triangle import BoundaryActions
            from .fluxbridgeActions import bindRigidBodyLoads
            self._rigid_actions = BoundaryActions(self.batch)
            self._rigid_status = wp.empty(1, dtype=wp.int32, device=self.device)
            self._rigid_spacing = self._rigid_scalar_array((config.dx,))
            self._rigid_nu = self._rigid_scalar_array((scheme.diffusionParams.viscidNu,))
            if self.calibration < 0:
                if config.n_h != 4:
                    raise ValueError('Automatic rigid Morris calibration requires n_h=4')
                self._rigid_calibration = wp.empty(1, dtype=self.k.real, device=self.device)
                wp.launch(self.k.rigid_morris_calibration, 1, [self._rigid_calibration], device=self.device)
            else:
                self._rigid_calibration = self._rigid_scalar_array((self.calibration,))
            count = len(self.rigid_bodies)
            self._rigid_load_tensor = torch.empty((2,count,3),dtype=self.dtype,device=self.torch_device)
            pressure, viscosity = bindRigidBodyLoads(self.rigid_bodies, self._rigid_load_tensor)
            self._rigid_dynamic = torch.tensor(tuple(b.dynamic for b in self.rigid_bodies),device=self.torch_device)
            self._rigid_pressure = wp.from_torch(pressure)
            self._rigid_viscosity = wp.from_torch(viscosity)

    def _rigid_scalar_array(self, values):
        from warpSPHBoundaries.fluxbridge._static_array import static_array
        return static_array(values, dtype=self.k.real, device=self.device)

    def _prepare_rigid_mesh(self, state, config, Geometry):
        from ._rigid_triangle import kernels
        from warpSPHBoundaries.fluxbridge._static_array import static_array
        meshes = tuple(body.representation for body in self.rigid_bodies)
        for mesh in meshes:
            if (not isinstance(mesh, Geometry) or getattr(mesh, 'boundary_sides', None) is None
                    or mesh.periodic_seams is not None
                    or mesh.device != self.device or mesh.precision != self.precision):
                raise ValueError('Rigid body meshes require typed triangle geometry with authored exterior sides')
        self._rigid_k = kernels(self.precision)
        n = len(meshes)
        self._rigid_centers = wp.empty((n,2),dtype=self.k.real,device=self.device)
        self._rigid_velocity = wp.empty_like(self._rigid_centers)
        self._rigid_spin = wp.empty(n,dtype=self.k.real,device=self.device)
        self._rigid_angle = wp.empty_like(self._rigid_spin)
        self._rigid_contact = wp.empty(self.n,dtype=wp.int32,device=self.device)
        self._rigid_image = wp.empty(self.n,dtype=self.k.vec,device=self.device)
        self._rigid_domain = tuple(wp.from_torch(a) for a in (config.domain.min,config.domain.max,config.domain.periodic))
        count = sum(mesh.element_count for mesh in meshes)
        self._rigid_local = wp.empty((count,3,2),dtype=self.k.real,device=self.device)
        self._rigid_vertices = wp.empty_like(self._rigid_local)
        self._rigid_owners = wp.empty(count,dtype=wp.int32,device=self.device)
        sides = wp.empty(sum(mesh.boundary_sides.shape[0] for mesh in meshes),dtype=wp.int32,device=self.device)
        first = 0
        offsets = [0]
        for b, mesh in enumerate(meshes):
            end = first + mesh.element_count
            self._rigid_owners[first:end].fill_(b)
            wp.copy(self._rigid_local[first:end],mesh.elements)
            side_end = offsets[-1] + mesh.boundary_sides.shape[0]
            wp.launch(self._rigid_k.side_indices,mesh.boundary_sides.shape[0],
                      [mesh.boundary_sides,first,sides[offsets[-1]:side_end]],device=self.device)
            first = end
            offsets.append(side_end)
        self._rigid_sides = static_array(tuple(offsets),dtype=wp.int32,device=self.device)
        self._rigid_motion = None
        self._write_rigid_pose(state.rigidMotion)
        self.geometry = Geometry(self._rigid_vertices, 2, boundary_sides=sides)

    def _write_rigid_pose(self, motion):
        from .fluxbridgeActions import _view
        if motion is None or motion.shape != (len(self.rigid_bodies),6) or motion.dtype != self.dtype:
            raise ValueError('Rigid triangle coupling requires the current typed integrator pose')
        wp.launch(self._rigid_k.controls,len(self.rigid_bodies),[_view(motion),*self._rigid_domain,
            self._rigid_centers,self._rigid_velocity,self._rigid_angle,self._rigid_spin],device=self.device)
        wp.launch(self._rigid_k.pose,self._rigid_vertices.shape[:2],
                  [self._rigid_local,self._rigid_owners,self._rigid_centers,self._rigid_angle,self._rigid_vertices],
                  device=self.device)
        self._rigid_motion = motion
        self._rigid_motion_version = motion._version

    def rigid_rates(self, state):
        from ..gravity.directional import directionalAcceleration
        acceleration = self._rigid_load_tensor.sum(0)
        mass = torch.stack(tuple(b.mass for b in self.rigid_bodies))
        inertia = torch.stack(tuple(b.inertia for b in self.rigid_bodies))
        translation = acceleration[:,:2] / mass[:,None]
        g = self.scheme.gravityConfig
        if g.active:
            translation = translation + directionalAcceleration(translation,g)
        dynamic = self._rigid_dynamic
        return torch.cat((state.rigidMotion[:,3:],
                          torch.where(dynamic[:,None],translation,0.),
                          torch.where(dynamic,acceleration[:,2]/inertia,0.)[:,None]),dim=1)

    def prepare_rigid_rhs(self, state):
        with _stream(state):
            g = self.scheme.gravityConfig
            x,y = self.wall_body_force
            direction = None
            magnitude = 0.
            if g.active:
                if self.live_delta_gravity:
                    direction = self._live_gravity_direction(g.direction)
                    magnitude = g.magnitude
                else:
                    x += g.direction[0]*g.magnitude
                    y += g.direction[1]*g.magnitude
            gravity = self._rigid_k.vec(x,y)
            self._rigid_pressure.zero_()
            wp.launch(self._rigid_k.rhs,self.n,[*self._rigid_actions._common(),self._rigid_owners,
                self._rigid_centers,self._rigid_velocity,self._rigid_spin,
                *(wp.from_torch(a) for a in (state.pressures,state.densities,state.masses,state.velocities,
                  state.kinds,state.surfaceIndicators)),
                gravity,direction,self.k.real(magnitude),
                self.k.real(self.scheme.fluid.restDensity),self.k.real(self.wm),
                self.outputs['pressure'],self.outputs['continuity'],self._rigid_pressure,self.batch.status],device=self.device)

    def _pack_queries(self, positions):
        world = wp.from_torch(positions)
        if self.periodic_wall:
            self.search.local_queries_device(world, out=self.q, status=self._query_status)
        else:
            wp.launch(self.k.pack, self.n, [world, self.q], device=self.device)

    def update(self, state):
        if (state.positions.shape != (self.n,2) or state.supports.shape != (self.n,)
                or state.positions.dtype != self.dtype or state.supports.dtype != self.dtype
                or state.positions.device != self.torch_device or state.supports.device != self.torch_device):
            raise ValueError('FluxBridge particle layout/dtype changed; construct a new consumer')
        key = (id(state.positions), state.positions._version, id(state.supports), state.supports._version)
        moved = False
        if self.rigid_bodies:
            pose = state.rigidMotion
            moved = pose is not self._rigid_motion or pose._version != self._rigid_motion_version
            if moved:
                self._write_rigid_pose(pose)
                self.geometry.update_device(self._rigid_vertices)
        if key != self._key:
            self.slots.update_device(wp.from_torch(state.positions), wp.from_torch(state.supports))
            self._pack_queries(state.positions)
        if moved:
            self.search.rebuild_device()
        if moved or key != self._key:
            self.batch.update_device(self.q, wp.from_torch(state.supports))
            self.batch.launch()
            if self.rigid_bodies:
                n = self.batch.neighbors
                wp.launch(self._rigid_k.contacts,self.n,[self.q,n.supports,n.offsets,n.element,n.shift,self._rigid_owners,
                    self.evaluator.facets,self.geometry.boundary_sides,self.geometry.guard_pivots,self._rigid_sides,
                    self.distance,self.normal,self.feature,self._rigid_contact,self._rigid_image,self.batch.status],device=self.device)
            elif self._compact_periodic:
                self.batch.rigid_contact_device(self.distance, self.normal, self.feature,
                    linear_velocity=self._static_linear, angular_velocity=self._static_angular, body_id=0,
                    status=self._rigid_contact_status, world_positions=wp.from_torch(state.positions))
            elif not self.acsph_pressure:
                self.batch.contact_device(self.distance, self.normal, self.feature)
            if not self.projection:
                wp.launch(self.k.near,self.n,[self.batch.values,wp.from_torch(state.supports),self.k.real(self.wm),self.near_wp],device=self.device)
            self._key = key
            self._inputs = (state.positions, state.supports)  # keep cache identities alive
        self.support = state.supports
        return self

    def _launch(self, name, inputs):
        with _stream(SimpleNamespace(positions=self._inputs[0])):
            output='ac_momentum' if name=='shift' and self.acsph_shifting else 'viscosity' if name in ('noslip_viscosity','noslip_complement_viscosity') else name
            wp.launch(getattr(self.k,name), self.n, inputs+[self.outputs[output]], device=self.device)
        return self.output_views[output]

    def prepare_contact_geometry(self):
        """Explicitly retain requested ACSPH contact results, with no moment pack.

        Preparation only allocates the caller-visible results. contact_geometry(state)
        computes them on demand and reuses them until positions/supports change.
        """
        if not self.acsph_pressure:
            raise ValueError('ACSPH contact preparation requires an ACSPH consumer')
        if not hasattr(self,'contact_views'):
            self.contact_views={
                'distance':torch.empty(self.n,dtype=self.dtype,device=self.torch_device),
                'normal':torch.empty((self.n,3),dtype=self.dtype,device=self.torch_device),
                'feature':torch.empty(self.n,dtype=torch.int32,device=self.torch_device),
                'solid_support':torch.empty(self.n,dtype=torch.bool,device=self.torch_device)}
            self.distance=wp.from_torch(self.contact_views['distance'],requires_grad=False)
            self.normal=wp.from_torch(self.contact_views['normal'],dtype=self.k.vec,requires_grad=False)
            self.feature=wp.from_torch(self.contact_views['feature'],requires_grad=False)
            self.solid_support=wp.from_torch(self.contact_views['solid_support'],requires_grad=False)
            self._contact_key=None
        return self

    def contact_geometry(self, state):
        """Requested nearest geometry and positive-measure solid support.

        Distance is positive in fluid; a boundary has zero penetration. Normals
        point into fluid and the first directed edge wins exact nearest ties.
        These results do not impose bounce, cavitation or isolation policies.
        """
        if not hasattr(self,'contact_views'):
            raise ValueError('Prepare ACSPH contacts explicitly before requesting them')
        with _stream(state):
            self.update(state)
            if self._contact_key!=self._key:
                self.batch.contact_device(self.distance,self.normal,self.feature,
                                          solid_support=self.solid_support)
                self._contact_key=self._key
        return self.contact_views

    def pressure_rate(self, state, divergence, k1, k2, diffusion, taper=None):
        """ACSPH Eq. (23), with analytic fixed-wall velocity divergence."""
        if not self.acsph_pressure:
            raise ValueError('Pressure evolution requires the ACSPH gradient request layout')
        vectors=((state.positions,(self.n,2)),(state.velocities,(self.n,2)))
        scalars=((state.pressures,(self.n,)),(state.supports,(self.n,)),(state.densities,(self.n,)),(divergence,(self.n,)),(k1,(self.n,)),
                 (k2,(self.n,)),(diffusion,(self.n,)))
        if taper is not None: scalars += ((taper,(self.n,)),)
        for array,shape in vectors+scalars:
            if (not isinstance(array,torch.Tensor) or array.shape!=shape or array.dtype!=self.dtype
                    or array.device!=self.torch_device or not array.is_contiguous()):
                raise ValueError('ACSPH rate inputs require matching contiguous dtype/device/layout')
        return self._launch('pressure_rate',[wp.from_torch(state.velocities),wp.from_torch(state.densities),
            wp.from_torch(divergence),wp.from_torch(k1),wp.from_torch(k2),wp.from_torch(diffusion),
            wp.from_torch(diffusion if taper is None else taper),taper is not None,
            self.batch.values,wp.from_torch(state.positions),wp.from_torch(state.pressures),wp.from_torch(state.supports),
            self.evaluator.plan,self.edges,self.k.real(self.wm),self.k.real(self.scheme.fluid.restDensity),
            self.k.vec(self.scheme.gravityConfig.direction[0],self.scheme.gravityConfig.direction[1],0.),
            self.k.real(self.scheme.gravityConfig.magnitude if self.scheme.gravityConfig.active else 0.)])

    def momentum(self, state, nu, fluid_pressure, fluid_viscosity, body_force, *, edge_factor=None, adjacency=None):
        """Configured ACSPH pressure and matching physical fluid/wall viscosity."""
        if not self.acsph_momentum:
            raise ValueError('ACSPH momentum must be requested during preparation')
        self._validate_ac_inputs(((state.positions,(self.n,2)),(state.velocities,(self.n,2)),
            (state.pressures,(self.n,)),(state.densities,(self.n,)),(nu,(self.n,)),
            (fluid_pressure,(self.n,2)),(fluid_viscosity,(self.n,2)),(body_force,(self.n,2))))
        if self.edge_relax:
            if edge_factor is None:raise ValueError('Edge-relaxed standalone momentum requires its physical contact-trace factor')
            self._validate_ac_inputs(((edge_factor,(self.n,)),))
        normal,distance,neighbors,offsets,counts=None,None,None,None,None
        if self.moment_viscosity:
            self.contact_geometry(state)
            normal,distance=self.normal,self.distance
            if self.complement_moments:
                from warpSPHCore import AdjacencyList
                if not isinstance(adjacency,AdjacencyList) or adjacency.numRows!=self.n or adjacency.numCols!=self.n:
                    raise ValueError('Morris complement requires the existing square fluid CSR')
                neighbors,offsets,counts=(wp.from_torch(a) for a in (adjacency.paddedJ,adjacency.edgeOffsets,adjacency.numNeighbors))
        g=self.scheme.gravityConfig
        direction=self.k.vec(g.direction[0],g.direction[1],0.)
        return self._launch('ac_momentum',[wp.from_torch(a) for a in
            (state.positions,state.velocities,state.pressures,state.densities,nu,state.supports)]+[self.evaluator.plan]+[
             wp.from_torch(a) for a in (fluid_pressure,fluid_viscosity,body_force)]+[self.batch.values,self.edges,
            wp.from_torch(self.pressure_mask(state)),wp.int32(self.ac_pressure_term),wp.from_torch(state.pressures if edge_factor is None else edge_factor),
            self.k.real(self.wm),self.k.real(self.scheme.fluid.restDensity),direction,
            self.k.real(g.magnitude if g.active else 0.),normal,distance,neighbors,offsets,counts,
            wp.from_torch(state.masses),self.k.real(self.calibration),self.complement_moments])

    def pressure_mask(self,state):
        """Use the actual surface/sign field; absent masks mean interior rows."""
        masks=getattr(state,'surfaceIndicators',None)
        if masks is None:
            from warpSPHCore import getCachedDummyTensor
            return getCachedDummyTensor((1,),dtype=torch.int32,device=self.torch_device)
        if (masks.shape!=(self.n,) or masks.dtype not in (torch.int32,torch.bool) or masks.device!=self.torch_device
                or not masks.is_contiguous()):
            raise ValueError('ACSPH pressure mask requires contiguous bool/int32 query rows on the same device')
        return masks

    def _validate_ac_inputs(self, inputs):
        for array,shape in inputs:
            if (not isinstance(array,torch.Tensor) or array.shape!=shape or array.dtype!=self.dtype
                    or array.device!=self.torch_device or not array.is_contiguous()):
                raise ValueError('ACSPH inputs require matching contiguous dtype/device/layout')
            if array.requires_grad:
                raise NotImplementedError('Canonical ACSPH is primal only')

    def continuity(self, rho, velocity):
        if self.rigid_bodies:
            return self.output_views['continuity']
        return self._launch('continuity',[wp.from_torch(velocity),wp.from_torch(rho),self.batch.values,self.k.real(self.wm)])

    def _live_gravity_direction(self, direction):
        if (not isinstance(direction, torch.Tensor) or direction.shape != (2,)
                or direction.dtype != self.dtype or direction.device != self.torch_device
                or not direction.is_contiguous() or direction.requires_grad):
            raise ValueError('Live wall gravity requires a contiguous primal 2-vector on the state dtype/device')
        return wp.from_torch(direction, requires_grad=False)

    def pressure(self, pressure, switch, rho, clamp=True, perBody=False, *, mean_pressure=None):
        if self.rigid_bodies:
            return self.output_views['pressure']
        g = self.scheme.gravityConfig
        fx, fy = self.wall_body_force
        direction, magnitude = None, 0.
        if self.live_delta_gravity:
            direction = self._live_gravity_direction(g.direction)
            magnitude = g.magnitude if g.active else 0.
        elif g.active:
            fx += g.direction[0]*g.magnitude
            fy += g.direction[1]*g.magnitude
        gravity = self.k.vec(fx, fy, 0.)
        out = self._launch('pressure',[wp.from_torch(pressure),wp.from_torch(switch),wp.from_torch(rho),
            wp.from_torch(self.support),self.batch.values,self.k.real(self.wm),
            self.k.real(self.scheme.fluid.restDensity),gravity,direction,self.k.real(magnitude),clamp,mean_pressure])
        return out[None] if perBody else out

    def contacts(self, state):
        if not self.contact_pressure: raise ValueError('Contact pressure was not requested during construction')
        with _stream(state):
            self.coverage_failure.zero_()
            wp.launch(self.k.contacts,self.n,[wp.from_torch(state.positions),wp.from_torch(state.kinds),
                self.distance,self.normal,self.feature,self.coverage_failure,self.outputs['contacts']],device=self.device)
        return self.output_views['contacts'],self.coverage_failure_view[0]

    def pressure_gravity(self, state, contactPoints, gravity, massFactor, contactGravity=True):
        body = self.wall_body_force if self.periodic_wall and self.projection else (0., 0.)
        if contactPoints is None or not contactGravity:
            gravity = None
        if body == (0., 0.) and gravity is None:
            with _stream(state):
                self.outputs['pressure_gravity'].zero_()
            return self.output_views['pressure_gravity']
        positions = wp.from_torch(state.positions)
        return self._launch('pressure_gravity',[positions,wp.from_torch(state.kinds),
            positions if contactPoints is None else wp.from_torch(contactPoints),
            None if gravity is None else wp.from_torch(gravity),self.batch.values,
            self.k.real(massFactor),self.k.vec(*body,0.)])

    def density(self, massDensity):
        if isinstance(massDensity,torch.Tensor): raise NotImplementedError('Tensor massDensity requires an explicit typed input contract')
        return self._launch('density',[self.batch.values,self.k.real(massDensity),self.k.real(self.wm)])

    def gradient(self, massFactor):
        if isinstance(massFactor,torch.Tensor): raise NotImplementedError('Tensor massFactor requires an explicit typed input contract')
        return self._launch('gradient',[self.batch.values,self.k.real(massFactor)])

    def viscosity(self, state, approachOnly, *, perBody=False, returnParts=False):
        from .wallTerms import XI
        dp = self.scheme.diffusionParams
        from ...enumTypes import ViscosityTerm
        current_morris=not dp.inviscid and getattr(dp,'viscousTerm',ViscosityTerm.monaghanGingold)==ViscosityTerm.morris1997
        if current_morris!=self.morris:raise ValueError('Viscosity law changed; construct a new consumer')
        if self.moment_viscosity: raise ValueError('noslipMoment requires the current fluid-only acceleration')
        if self.morris:
            with _stream(state):
                wp.launch(self.k.morris_viscosity,self.n,[wp.from_torch(state.velocities),self.batch.values,self.normal,self.k.real(self.wm),self.k.real(dp.viscidNu),self.outputs['viscosity']],device=self.device)
            out=self.output_views['viscosity']
            if returnParts:return out,out[None]
            return out[None] if perBody else out
        controls = (self.scheme.fluid.restDensity,dp.inviscidAlpha,self.scheme.fluid.fixedSoundSpeed,
                    getattr(dp,'viscidNu',0.),XI[self.config.kernel])
        if any(isinstance(value,torch.Tensor) for value in controls):
            raise NotImplementedError('Tensor viscosity controls need an explicit typed input contract')
        name = 'alpha_viscosity' if self.alpha_viscosity else 'viscosity'
        # Both kernels write the same caller-owned physical acceleration.
        with _stream(state):
            wp.launch(getattr(self.k,name),self.n,[wp.from_torch(state.velocities),wp.from_torch(state.densities),
                wp.from_torch(self.support),self.batch.values,self.normal,self.k.real(self.wm),*[self.k.real(value) for value in controls],
                self.scheme.diffusionParams.inviscid,approachOnly,self.outputs['viscosity']],device=self.device)
        out = self.output_views['viscosity']
        if returnParts: return out,out[None]
        return out[None] if perBody else out

    def no_slip_viscosity(self,state,fluid_acceleration,adjacency=None):
        if not self.moment_viscosity:raise ValueError('noslipMoment was not prepared')
        if (fluid_acceleration.shape!=(self.n,2) or fluid_acceleration.dtype!=self.dtype or fluid_acceleration.device!=self.torch_device):
            raise TypeError('Fluid acceleration must match state shape, precision and device')
        if self.complement_moments:
            from warpSPHCore import AdjacencyList
            if not isinstance(adjacency,AdjacencyList) or adjacency.numRows!=self.n or adjacency.numCols!=self.n:
                raise TypeError('Morris complement closure requires the existing square fluid CSR adjacency')
            if self.rigid_bodies:
                from ._fluxbridge_morris import apply
                with _stream(state):
                    apply(self._rigid_actions, wp.from_torch(state.velocities), self._rigid_velocity,
                          wp.from_torch(state.densities), wp.from_torch(state.masses), self._rigid_nu,
                          self._rigid_calibration, wp.from_torch(fluid_acceleration), wp.from_torch(state.kinds),
                          wp.from_torch(adjacency.edgeOffsets), wp.from_torch(adjacency.paddedJ),
                          self._rigid_contact, self.distance, self._rigid_spacing, self.normal, self._rigid_owners,
                          self._rigid_centers, force=self.outputs['viscosity'], reactions=None, body_loads=self._rigid_viscosity,
                          status=self._rigid_status, rest_density=self.scheme.fluid.restDensity,
                          packing=self.wm, angular_velocity=self._rigid_spin, fluid_counts=wp.from_torch(adjacency.numNeighbors),
                          contact_shift=self._rigid_image)
                return self.output_views['viscosity']
            return self._launch('noslip_complement_viscosity',[wp.from_torch(state.positions),wp.from_torch(state.velocities),
                wp.from_torch(state.densities),wp.from_torch(state.masses),wp.from_torch(self.support),wp.from_torch(fluid_acceleration),
                self.batch.values,self.normal,self.distance,wp.from_torch(adjacency.paddedJ),wp.from_torch(adjacency.edgeOffsets),wp.from_torch(adjacency.numNeighbors),
                self.search.qmin,self.search.qmax,self.search.periodic,self.k.real(self.wm),self.k.real(self.scheme.diffusionParams.viscidNu),self.k.real(self.calibration)])
        return self._launch('noslip_viscosity',[wp.from_torch(state.velocities),wp.from_torch(state.densities),
            wp.from_torch(fluid_acceleration),self.batch.values,self.normal,self.distance,wp.from_torch(self.support),self.k.real(self.wm),
            self.k.real(self.scheme.fluid.restDensity),self.k.real(self.scheme.diffusionParams.viscidNu),self.k.real(self.calibration)])

    def shift(self, state, R, volumeWeighted=False):
        if isinstance(R,torch.Tensor):raise TypeError('Wall tensile coefficient requires fixed numeric configuration')
        if self.acsph_pressure and not self.acsph_shifting:
            raise NotImplementedError('ACSPH shifting requires its explicit powered-gradient request')
        if self.projection and not self.acsph_shifting: raise NotImplementedError('IISPH/DFSPH consumer does not request delta+ shifting terms')
        return self._launch('shift',[wp.from_torch(state.masses),wp.from_torch(state.densities),
            wp.from_torch(self.support),self.batch.values,self.k.real(self.wm),self.k.real(self.scheme.fluid.restDensity),
            self.k.real(R),self.k.real(1. if volumeWeighted else .25)])

    def particle_adjacency(self,state,prior):
        """Refresh Core's typed particle CSR for the external shift/remap.

        It shares the current wall hash, keeps the first supplied pair capacity,
        and owns an independent list so frozen solver adjacency is untouched.
        """
        from warpSPHCore.radiusSearch.compactHash.search import radiusSearchOnCompactHashMap
        with _stream(state):
            self.update(state)
            domain_key=tuple((id(a),a._version) for a in (self.config_domain.min,self.config_domain.max,self.config_domain.periodic))
            key=(self._key,domain_key)
            if getattr(self,'_shift_adjacency_key',None)==key:return self.shift_adjacency
            seed=getattr(self,'shift_adjacency',prior)
            result=radiusSearchOnCompactHashMap(self.grid,state.positions,state.positions,state.supports,state.supports,
                self.config_domain.periodic,self.config_domain,mode=self.slots.mode,reuse=seed,storeI=False)
            self.shift_adjacency=result
            self._shift_adjacency_key=key
            # Keep the identities used by the independent CSR cache alive even
            # while pseudo-time geometry updates replace the moment inputs.
            self._shift_adjacency_inputs=(state.positions,state.supports,self.config_domain.min,self.config_domain.max,self.config_domain.periodic)
        return result

    @property
    def michel_plates(self):
        return self._michel_half_width is not None

    @property
    def michel_fixed_wall(self):
        return self.michel_plates or self._michel_obstacle is not None

    def characteristic(self,state,*,fluid=None):
        """Merge the fixed wall into fluid U_char, or return the AC wall speed."""
        if fluid is not None:
            if not self.michel_fixed_wall:
                raise ValueError('Michel characteristics require the authored fixed parallel plates or compact obstacle')
            self._validate_ac_inputs(((state.velocities,(self.n,2)),(state.supports,(self.n,)),(fluid,(self.n,))))
            with _stream(state):
                self.update(state)
                if self._michel_obstacle is not None:
                    from ._obstacle_characteristic import obstacle_characteristic
                    shape_name, max_h = self._michel_obstacle
                    kernel = obstacle_characteristic(self.precision, shape_name, self.free_slip)
                    geom = self.geometry
                    shape = [geom.centers, geom.radii] if shape_name == 'disk' else [geom.facets]
                    wp.launch(kernel, self.n, [self.q, wp.from_torch(state.velocities),
                        wp.from_torch(state.supports), self.batch.values, self.near_wp, self.k.real(max_h), *shape,
                        geom.generation, self.batch.status, wp.from_torch(fluid)], device=self.device)
                    return fluid
                wp.launch(self.k.plate_characteristic,self.n,[wp.from_torch(state.velocities),
                    wp.from_torch(state.supports),self.distance,self.normal,self.k.real(self._michel_half_width),
                    self.k.real(self.wm),self.geometry.generation,self.batch.status,wp.from_torch(fluid)],device=self.device)
            return fluid
        if not self.acsph_shifting: raise ValueError('Prepare the ACSPH shifting bundle')
        self._validate_ac_inputs(((state.velocities,(self.n,2)),(state.supports,(self.n,))))
        with _stream(state):
            self.update(state)
            wp.launch(self.k.characteristic,self.n,[wp.from_torch(state.positions),wp.from_torch(state.velocities),
                wp.from_torch(state.supports),self.edges,self.k.real(self.wm),self.batch.status,self.outputs['pressure_rate']],device=self.device)
        return self.output_views['pressure_rate']

    def remap(self,state,delta,pressure,velocity,*,do_p=True,do_v=True):
        """Add the wall Taylor correction into the caller's physical outputs.

        All inputs are the unshifted accepted state. No gradient tensor or
        contact result is retained. A fixed wall has the accepted nearest-
        feature reflection, and signed affine hydrostatic pressure.
        """
        if not self.acsph_momentum:raise ValueError('Remap requires first gradient moments')
        self._validate_ac_inputs(((state.velocities,(self.n,2)),(state.densities,(self.n,)),(delta,(self.n,2)),(pressure,(self.n,)),(velocity,(self.n,2))))
        g=self.scheme.gravityConfig
        with _stream(state):
            self.update(state)
            wp.launch(self.k.remap,self.n,[wp.from_torch(state.positions),wp.from_torch(state.velocities),
                wp.from_torch(state.densities),wp.from_torch(delta),self.batch.values,self.edges,
                self.k.real(self.wm),self.k.real(self.scheme.fluid.restDensity),self.k.vec(*g.direction,0.),
                self.k.real(g.magnitude if g.active else 0.),do_p,do_v,
                wp.from_torch(pressure),wp.from_torch(velocity)],device=self.device)
        return pressure,velocity

    def bounce(self,positions,velocities,dx,distance,ramp):
        """Requested live stage velocity; no per-face or analytic workspace."""
        self._validate_ac_inputs(((positions,(self.n,2)),(velocities,(self.n,2))))
        out=torch.empty_like(velocities)
        with _stream(SimpleNamespace(positions=positions)):
            wp.launch(self.k.ac_contact_velocity,self.n,[wp.from_torch(positions),wp.from_torch(velocities),
                wp.from_torch(self.support),self.edges,self.geometry.status,self.k.real(self.wm),
                self.k.real(dx),self.k.real(distance),self.k.real(ramp),True,wp.from_torch(out)],device=self.device)
        return out

    def impulse(self, state, dx):
        if self.acsph_pressure:
            if not self.acsph_momentum:raise ValueError('ACSPH no-penetration requires the physical acceleration output')
            self._validate_ac_inputs(((state.velocities,(self.n,2)),))
            with _stream(state):
                self.update(state)
                wp.launch(self.k.ac_contact_velocity,self.n,[wp.from_torch(state.positions),wp.from_torch(state.velocities),
                    wp.from_torch(state.supports),self.edges,self.batch.neighbors.status,self.k.real(self.wm),
                    self.k.real(dx),self.k.real(.25),self.k.real(0),False,self.outputs['ac_momentum']],device=self.device)
            return self.output_views['ac_momentum']
        controls = (self.q, None, None, None, None, None)
        if self.rigid_bodies:
            controls = (self.q, self._rigid_contact, self._rigid_image, self._rigid_centers,
                        self._rigid_velocity, self._rigid_spin)
        return self._launch('impulse',[wp.from_torch(state.velocities),self.distance,self.normal,self.feature,
            self.batch.values,self.k.real(self.wm),self.k.real(dx),*controls])



def resolveFluxBridgeWall(state, config, scheme, *, acsph_momentum=False, acsph_smoothing=False, acsph_contacts=False):
    with _stream(state):
        wall = getattr(scheme, '_fluxbridgeWall', None)
        want_contacts=acsph_contacts or (wall is not None and hasattr(wall,'contact_views'))
        if wall is not None and wall._domain_input is not scheme.fluxbridgeDomain:
            wall = None
        if wall is None or (wall.acsph_pressure and wall.ac_viscosity_key!=_ac_viscosity_key(scheme)) or (wall.acsph_pressure and (wall.unilateral!=(scheme.acParams.cavitationProjection=='wall') or wall.edge_relax!=('off','zero','lambda').index(scheme.acParams.wallPressureEdgeRelax))) or (acsph_momentum and not wall.acsph_momentum) or (acsph_smoothing and not wall.acsph_smoothing) or (getattr(scheme,'_fluxbridgeACStep',False) and not wall.acsph_step) or (getattr(scheme,'_fluxbridgeACStep',False) and scheme.shiftProperties.active and not wall.acsph_shifting):
            wall = FluxBridgeWall(state, config, scheme,acsph_momentum=acsph_momentum,acsph_smoothing=acsph_smoothing)
            scheme._fluxbridgeWall = wall
        else: wall.update(state)
        if wall.acsph_pressure: wall.ac_pressure_term=scheme.pressureForceTerm.value
        if want_contacts or (wall.acsph_momentum and wall.moment_viscosity): wall.prepare_contact_geometry()
    return wall


def detectFluxBridgeSurface(state, config, scheme, surfaceConfig, adjacency, returnNormals, wall):
    """The existing Barecasco decisions with selected-type canonical wall sums."""
    from warpSPHCore import (GradientScheme, OperationDirection, OperationProperties, RenormalizationState,
        SupportScheme, WarpOperation, warpOperation)
    from ..surfaceDetection.dilation import dilateSurface
    from ..surfaceDetection.lambdaGrad import computeLambdaGrad
    from ..surfaceDetection.wp_barecascoCover import computeBarecascoCoverWarp
    from ..surfaceDetection.wp_barecascoCone import computeBarecascoConeCountWarp
    from ..util import countNeighbors
    from warpSPHCore.type_config import scalar_t
    op = OperationProperties(kernel=config.kernel, supportMode=SupportScheme.SuperSymmetric,
        operationMode=OperationDirection.AllToAll, gradientMode=GradientScheme.Naive)
    mu,dx = wall.k.real(wall.wm),wall.k.real(config.dx)
    C = computeBarecascoCoverWarp(state, op, config.domain, adjacency=adjacency)
    with _stream(state):
        wp.launch(wall.k.cover,wall.n,[wp.from_torch(C),wall.batch.h,wall.batch.values,wall.near_wp,mu,dx,
            wall.outputs['cover'],wall.axes,wall.use_cone],device=wall.device)
        wall.batch.sector_area_device(wall.axes,wall.halves,wall.area)
    count = computeBarecascoConeCountWarp(state,op,config.domain,coverAxes=wall.output_views['cover'],
        halfAngle=scalar_t(surfaceConfig.barecascoThreshold/2),adjacency=adjacency)
    allcount = countNeighbors(state,config,scheme,adjacency)
    with _stream(state):
        wp.launch(wall.k.detect,wall.n,[wp.from_torch(count),wp.from_torch(allcount),wall.area,wall.batch.values,
            wall.near_wp,wall.use_cone,mu,dx,wall.raw_surface,wall.outputs['mask']],device=wall.device)
    fs = wall.output_views['mask']
    for _ in range(surfaceConfig.expansionIterations):
        fs = dilateSurface(state,fs,config,scheme,surfaceConfig,adjacency,overrideIterations=1)
    Mf = warpOperation(state,replace(op,operation=WarpOperation.Covariance),config.domain,
        adjacency=adjacency,covarianceReturnNumNeighbors=True)[0]
    with _stream(state):
        wp.launch(wall.k.pinv,wall.n,[wp.from_torch(Mf),wall.batch.values,wall.k.real(wall.wm),
            wall.outputs['lambda'],wall.outputs['renorm']],device=wall.device)
    lam = wall.output_views['lambda']
    renorm = RenormalizationState(renormalizationMatrices=wall.output_views['renorm'])
    if not returnNormals: return wall.raw_surface_view,fs,renorm,lam
    gradient = computeLambdaGrad(state,config,scheme,surfaceConfig,adjacency,lambdas=lam,renormalizationState=renorm)
    with _stream(state):
        wp.launch(wall.k.normals,wall.n,[wp.from_torch(gradient),wall.outputs['normals']],device=wall.device)
    return wall.raw_surface_view,fs,wall.output_views['normals'],renorm,lam


def calibrateFluxBridgeLattice(ctx, system, interior):
    """C2 n_h=4 rest-row geometry, analytically calibrated on the device.

    Two setup workers reduce actual particle bounds in local scalars;
    no calibration profile, iterative integral, or workspace is allocated.
    Particle masses keep their physical cell values. The shared projection
    initializer applies the same device lattice normalization to fluid/solid.
    """
    state = system.state
    precision = 'float32' if state.positions.dtype == torch.float32 else 'float64'
    k = _kernels(precision)
    lo,hi = torch.empty_like(interior.min),torch.empty_like(interior.max)
    with _stream(state):
        wp.launch(k.calibrate_rectangle,2,[wp.from_torch(state.positions),wp.from_torch(state.supports),wp.from_torch(interior.min),wp.from_torch(interior.max),wp.from_torch(lo),wp.from_torch(hi)],device=str(state.positions.device))
    ctx.schemeConfig.fluxbridgeDomain = (lo,hi)
    ctx.schemeConfig.fluxbridgeOffset = 0.0
    ctx.scratch['initialWallCalibration'] = dict(method='device analytic C2 rest-row condition',iterations=24 if precision=='float32' else 53)

def calibrateFluxBridgePeriodicPlates(ctx, system, width):
    """Apply the existing C2 rest-row calibration to the transverse plate coordinates."""
    state = system.state
    geometry = ctx.schemeConfig.fluxbridgeDomain
    precision = 'float32' if state.positions.dtype == torch.float32 else 'float64'
    kernels = _kernels(precision)
    lo = torch.tensor([0., 0.], dtype=state.positions.dtype, device=state.positions.device)
    hi = torch.tensor([ctx.spec.L, width], dtype=lo.dtype, device=lo.device)
    calibrated_lo, calibrated_hi = torch.empty_like(lo), torch.empty_like(hi)
    with _stream(state):
        edges = wp.empty_like(geometry.elements)
        wp.launch(kernels.calibrate_rectangle, 2, [wp.from_torch(state.positions),wp.from_torch(state.supports),
            wp.from_torch(lo),wp.from_torch(hi),wp.from_torch(calibrated_lo),wp.from_torch(calibrated_hi)],device=geometry.device)
        wp.launch(kernels.calibrated_channel_edges, (4, 2), [geometry.elements,
            wp.from_torch(calibrated_lo),wp.from_torch(calibrated_hi),edges],device=geometry.device)
        geometry.update_device(edges)
    ctx.scratch['initialWallCalibration'] = dict(method='device analytic C2 periodic rest-row condition',
                                                  iterations=24 if precision=='float32' else 53)
