#!/usr/bin/env python
"""A Sod shock hits a stationary cylinder in a closed channel.

    python examples/compressibleWalls/sodCylinder.py
    python examples/compressibleWalls/sodCylinder.py --wallRepresentation reflected
    python examples/compressibleWalls/sodCylinder.py --obstacleShape polygon --wallRepresentation reflected
"""

import sys

from warpSPHBootstrap import bootstrap

bootstrap(precision='float32')

from warpSPH.cases.compressibleWalls.sodCylinder import sodCylinderCase  # noqa: E402
from warpSPH.runner import caseMain  # noqa: E402

PRESET = ['--plot', '--video', '--progress']

if __name__ == '__main__':
    caseMain(sodCylinderCase, PRESET + sys.argv[1:])
