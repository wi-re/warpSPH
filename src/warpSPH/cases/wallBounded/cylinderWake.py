"""Periodic freestream wake past a stationary sampled disc."""

from dataclasses import replace

from ...runner import caseMain, registerCase
from .movingObstacle import movingObstacleCase


cylinderWakeCase = registerCase(replace(
    movingObstacleCase,
    name='cylinderWake',
    description='Periodic delta-SPH wake past a stationary sampled no-slip disc.',
    supportedSchemes=('deltaSPH',),
    # The established wake box is 30D by 15D, with the disc at 10D from
    # the inlet. Keep the disc diameter and spacing of the Step 13 study.
    defaults=dict(movingObstacleCase.defaults, caseName='cylinderWake', L=15., nx=960,
                  integrationScheme='rungeKutta2', tLimit=15.),
    params=dict(movingObstacleCase.params, flowDrive='freestream', Ly=7.5,
                obstacleShape='circle', obstacleSize=0.25, obstacleOffset=[-2.5, 0.],
                obstacleOmega=0., markerSize=2),
))


if __name__ == '__main__':
    caseMain(cylinderWakeCase)
