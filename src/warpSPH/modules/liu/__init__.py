"""Liu & Liu moving-least-squares (MLS) interpolation, used to extrapolate
field values (and their gradients) to query points that lack a full
neighborhood, e.g. across a boundary.
"""

from warpSPH._lazy_namespace import install as _install_native_namespace

if not _install_native_namespace(globals(), __name__):

    from .interp import interpolateLiuLiu, liuExtend, liuMirror, determinantThresholdFor

    __all__ = ['interpolateLiuLiu', 'liuExtend', 'liuMirror', 'determinantThresholdFor']