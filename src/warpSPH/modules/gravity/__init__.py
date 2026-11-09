"""Body-force gravity terms (directional, point-source, and radial
potential-field), selected and dispatched by `wrapper.computeGravity` based
on `schemeConfig.gravityConfig`.
"""

from warpSPH._lazy_namespace import install as _install_native_namespace

if not _install_native_namespace(globals(), __name__):

    from .wrapper import computeGravity
    from .bodyForce import computeBodyForce, bodyForceVector

    __all__ = ['computeGravity', 'computeBodyForce', 'bodyForceVector']