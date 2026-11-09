"""Scalar configuration records for the selected runtime.

The native record is a host value object, never a kernel type. Like Warp's
struct constructor it starts at zero; each scheme factory assigns its defaults.
Warp execution retains the original Warp scalar types and struct decorator.
"""
from warpSPHCore._backend import BACKEND

if BACKEND == 'warp':
    import warp as _warp
    from warpSPHCore import scalar_t
    int32_t, bool_t = _warp.int32, _warp.bool
    scalar_record = _warp.struct
else:
    import numpy as np
    import torch
    from warpSPHCore.type_config import get_torch_precision

    scalar_t = {torch.float16: np.float16, torch.float32: np.float32,
                torch.float64: np.float64}[get_torch_precision()]
    int32_t, bool_t = np.int32, bool

    def scalar_record(cls):
        """Build a typed, zero-initialized host record from scalar annotations."""
        annotations = cls.__annotations__.copy()
        allowed = (scalar_t, int32_t, bool_t)
        if any(kind not in allowed for kind in annotations.values()):
            raise TypeError('native configuration records accept scalar fields only')
        # Discard dataclasses.field metadata, as the Warp struct constructor does.
        for name in annotations:
            delattr(cls, name)
        def initialize(self):
            for name, kind in annotations.items():
                object.__setattr__(self, name, kind(0))
        # Host assignments remain exact Python values, as on a Warp struct.
        # Precision conversion belongs to the operator's parameter packing.
        cls.__init__ = initialize
        return cls
