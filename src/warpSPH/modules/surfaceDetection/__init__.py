"""Free-surface detection: color-field, color-field-gradient, Barecasco, and
Maronne schemes, plus shared normal computation, mask dilation, and the
scheme-dispatching wrapper used by the incompressible solvers.
"""

from warpSPH._lazy_namespace import install as _install_native_namespace

if not _install_native_namespace(globals(), __name__):

    from .colorFieldDetection import detectFreeSurfaceColorField
    from .colorFieldGradientDetection import detectFreeSurfaceColorFieldGradient
    from .colorFieldCompute import computeColorField

    from .dilation import dilateSurface
    from .lambdaGrad import computeLambdaGrad, computeNormalsLambdaGrad

    from .maronneNormals import computeNormalsMaronne

    from .barecascoDetection import detectFreeSurfaceBarecasco
    from .maronneDetection import detectFreeSurfaceMaronne

    from .wrapper import detectFreeSurface
    from .isolated import detectIsolated, detectNoFluidNeighbours
    from .wp_nearestSurfaceNormal import computeNearestSurfaceNormalWarp
    from .wp_barecascoCover import computeBarecascoCoverWarp
    from .wp_barecascoCone import computeBarecascoConeCountWarp

    __all__ = [
        'detectFreeSurfaceColorField',
        'detectFreeSurfaceColorFieldGradient',
        'computeColorField',
        'dilateSurface',
        'detectIsolated',
        'detectNoFluidNeighbours',
        'computeLambdaGrad',
        'computeNormalsLambdaGrad',
        'computeNormalsMaronne',
        'detectFreeSurfaceBarecasco',
        'detectFreeSurfaceMaronne',
        'detectFreeSurface',
        'computeNearestSurfaceNormalWarp',
        'computeBarecascoCoverWarp',
        'computeBarecascoConeCountWarp',
    ]