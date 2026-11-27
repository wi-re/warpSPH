"""Sun/Michel term weighting; analytic tensile integrals belong to FluxBridge."""
from functools import lru_cache
import warp as wp
from warpSPHBoundaries.fluxbridge._triangle_tensile import functions

@lru_cache(None)
def shift_kernel(precision,power):
    from ._fluxbridge_triangle import kernels
    k=kernels(precision,power);api=functions(precision,power)
    real,vec,vec3=k.real,k.vec,k.vec3;coefficients=k.coefficients;normalization=k.normalization
    gradient=k.api.gradient
    scale={4:1.897367,6:2.171239,8:2.41523}[power]

    @wp.kernel(module='unique',enable_backward=False)
    def shift(vertices:wp.array3d(dtype=real),positions:wp.array(dtype=vec3),supports:wp.array(dtype=real),
              offsets:wp.array(dtype=int),elements:wp.array(dtype=int),shifts:wp.array(dtype=vec3),
              density:wp.array(dtype=real),mass:wp.array(dtype=real),rest_density:real,packing:real,
              volume_weighted:bool,coefficient:real,out:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        qi=wp.tid();value=vec(real(0.));ex=real(0.);ey=real(0.)
        if status[0]==0:
            r0=wp.sqrt(mass[qi]/rest_density)/(real(wp.static(scale))*supports[qi])
            if r0>=real(1.) or mass[qi]<=real(0.):wp.atomic_max(status,0,5)
            else:
                z=real(1.)-r0;reference=real(1.)
                for j in range(wp.static(power)):reference*=z
                reference*=coefficients[0]+r0*(coefficients[1]+r0*(coefficients[2]+r0*coefficients[3]))
                reference*=reference;reference*=reference
                if reference<=real(0.) or not wp.isfinite(reference):wp.atomic_max(status,0,5)
                else:
                    for p in range(offsets[qi],offsets[qi+1]):
                        a,b,c,q=k.pair(vertices,positions,shifts,qi,elements[p],p)
                        g=gradient(a,b,c,q,supports[qi],coefficients,normalization)
                        tensile=api.normalized_gradient(a,b,c,q,supports[qi],coefficients,normalization)
                        term=g+(coefficient/reference)*tensile
                        updated=value+term
                        ex+=wp.where(wp.abs(value[0])>=wp.abs(term[0]),(value[0]-updated[0])+term[0],(term[0]-updated[0])+value[0])
                        ey+=wp.where(wp.abs(value[1])>=wp.abs(term[1]),(value[1]-updated[1])+term[1],(term[1]-updated[1])+value[1])
                        value=updated
                    value=vec(value[0]+ex,value[1]+ey)*(packing*rest_density/density[qi])
                    if not volume_weighted:value*=real(.25)
        out[qi,0]=value[0];out[qi,1]=value[1]
    return shift
