#!/usr/bin/env python
"""Compress ideal gas axially in a unit-area cylinder with CRKSPH.

    python examples/compressibleWalls/08-cylinderCompression.py
    python examples/compressibleWalls/08-cylinderCompression.py --wallRepresentation reflected
"""

import sys

from warpSPHBootstrap import bootstrap

bootstrap(precision='float32')

from warpSPH.cases.compressibleWalls.cylinderCompression import cylinderCompressionCase  # noqa: E402
from warpSPH.runner import caseMain  # noqa: E402

PRESET = ['--plot', '--video', '--plotBackend', 'vispy', '--progress']

if __name__ == '__main__':
    caseMain(cylinderCompressionCase, PRESET + sys.argv[1:])
