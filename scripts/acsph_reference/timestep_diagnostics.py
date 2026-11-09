"""Compare recorded clocks and re-export the shared numerical timestep formula.

Both estimates use one supplied state. The external source samples a PRE-remap
buffer, so estimates on an accepted POST-remap state are not exact source replay.
"""
import math


# Reuse the qualified numerical formula. This alias preserves the diagnostic
# interface; component reduction remains confined to the comparison below.
from warpSPH.modules.timestep.artificialCompressible import matchedTimestepEstimate as source_timestep_estimate


def compare_recorded_timestep(replayed_dt, previous_dt, maximum_speed, component_maxima, **parameters):
    """Compare speed definitions without classifying discrepancies as failures."""
    if not math.isfinite(replayed_dt) or replayed_dt <= 0:
        raise ValueError('Invalid recorded timestep')
    if not all(math.isfinite(x) for x in component_maxima):
        raise ValueError('Nonfinite velocity component')
    # Source thrust::reduce starts from zero and applies signed component maxima.
    source_speed = math.sqrt(sum(max(0.0, x) ** 2 for x in component_maxima))
    true = source_timestep_estimate(maximum_speed, previous_dt, **parameters)
    source = source_timestep_estimate(source_speed, previous_dt, **parameters)
    return dict(sample='accepted-post-remap', replayedDt=replayed_dt, previousDt=previous_dt,
        maximumFluidSpeed=maximum_speed, sourceLikeSpeedOnSameState=source_speed,
        trueMaxEstimate=true, sourceLikeEstimate=source,
        relativeExcessOverTrueEstimate=replayed_dt / true['rampLimited'] - 1,
        interpretation='Diagnostic comparison, not a stability verdict; source replay also requires its pre-remap buffer.')
