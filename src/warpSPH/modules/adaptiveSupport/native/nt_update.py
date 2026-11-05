"""Pointwise Owen lookup, relaxation and clamp; iteration policy stays in Python."""
from warpSPHCore.native._checks import check_execution
from ....native._build import build


def update(psi, supports, knots, values, target, minimum, maximum):
    check_execution(psi, supports, knots, values, minimum, maximum)
    fields = [psi.contiguous(), supports.contiguous(), knots.contiguous(),
              values.contiguous(), minimum.reshape(1), maximum.reshape(1)]
    return build().owen_support_update(fields, float(target))
