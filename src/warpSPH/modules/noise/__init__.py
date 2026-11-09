"""Particle-position and initial-velocity randomization utilities used by case setup.

Covers Perlin/Simplex-noise-driven divergence-free velocity fields and
delta-shift-based positional jittering for de-correlating initial lattices.
"""

from warpSPH._lazy_namespace import install as _install_native_namespace

if not _install_native_namespace(globals(), __name__):

    from .sampleDivergenceFree import sampleDivergenceFreeNoise
    from .shuffleParticles import shuffleParticles

    __all__ = [
        "sampleDivergenceFreeNoise",
        "shuffleParticles",
    ]