"""Known hydrostatic pressure acceleration contributed by sampled solids."""

from warpSPHCore import OperationProperties
from .wp_sampledGravity import computeIISPHSampledGravityWarp


def computeIISPHBoundaryPressureAcceleration(state, config, adjacency, restVolumes,
                                            contactPoints, gravity):
    """Apply the gravity extension using caller-supplied wall contacts."""
    return computeIISPHSampledGravityWarp(state, OperationProperties(kernel=config.kernel),
        config.domain, adjacency=adjacency, restVolumes=restVolumes,
        contactPoints=contactPoints, gravity=gravity)
