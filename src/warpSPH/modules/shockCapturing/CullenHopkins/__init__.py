"""Hopkins' modified form of the Cullen & Dehnen (2010) viscosity switch (as used in CRKSPH / ATHENA).

The frontend (terms / update / step hook) is `switch.py`; this package re-exports the switch's names so
`from warpSPH.modules.shockCapturing.CullenHopkins import ...` is the one import path.
"""

from warpSPH._lazy_namespace import install as _install_native_namespace

if not _install_native_namespace(globals(), __name__):

    from .switch import *
    from .switch import computeHopkinsTerms, computeHopkinsUpdate

    from .switch import __all__
