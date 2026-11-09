"""Explicit ACSPH arithmetic policy retained for historical comparisons."""
import warp as wp
from warpSPHCore import computeDistanceVec,domainData
from warpSPHCore.type_config import scalar_t
from warp.types import vector
vec2=vector(length=2,dtype=scalar_t)

@wp.func
def stable_component(x:scalar_t,y:scalar_t,periodic:wp.bool,lower:scalar_t,upper:scalar_t):
    delta=x-y
    if periodic:
        span=upper-lower;half=span/scalar_t(2.0)
        if delta>=half or delta < -half:
            delta-=wp.floor((delta+half)/span)*span
    return delta

@wp.func
def pair_displacement(x:vec2,y:vec2,domain:domainData,stable:wp.bool):
    if not stable:return computeDistanceVec(x,y,domain)
    result=vec2(scalar_t(0.0))
    for axis in range(2):
        result[axis]=stable_component(x[axis],y[axis],domain.periodicity[axis],domain.domainMin[axis],domain.domainMax[axis])
    return result
