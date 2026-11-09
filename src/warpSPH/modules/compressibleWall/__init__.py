"""Solid-wall support for the compressible schemes (COMPRESSIBLE_WALLS_PLAN.md).

Wall rows are `kinds == 1`. Each evaluation they take rho, u from a
Shepard-normalised gather over the fluid rows, replaced by the star state of
the mirrored Riemann problem for the fluid's approach speed; the EOS then
gives their pressure. They move only with the velocity the case gave them.

Use from a scheme's right-hand side:

    wall = beginCompressibleWall(state, config)      # None without wall rows
    ... support solve, neighbour list ...
    state.supports = clampSupportsToVolume(state, config, adjacency, wall)     # supportClamp.py
    ... density ...
    if wall is not None:
        wall.apply(state, config, schemeConfig, adjacency)
        ... redo the density (the wall masses changed) ...
        wall.apply(state, config, schemeConfig, adjacency)
    ... forces, update ...
    wall.finishUpdate(update)
"""

from warpSPH._lazy_namespace import install as _install_native_namespace

if not _install_native_namespace(globals(), __name__):

    from .wall import CompressibleWall, beginCompressibleWall, wallRiemannState
    from .supportClamp import clampSupportsToVolume

    __all__ = ['CompressibleWall', 'beginCompressibleWall', 'wallRiemannState', 'clampSupportsToVolume']
