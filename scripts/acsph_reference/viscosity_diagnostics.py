"""Audit effective viscosity in the external dynGPUSPH 2D input format.

kernel.cuh:viscous_term3 uses max(nu, alpha*h*c0/8). Matching only the
input's raw nu can silently compare different equations. No solver is changed.
"""
from pathlib import Path
import argparse
import json
import math


def effective_viscosity(controls, dx):
    """Return the active DOF2 coefficient, before the K=8 pair sum."""
    c0, nu, alpha, ratio = (float(controls[i]) for i in (2, 3, 4, 10))
    dx = float(dx)
    if not all(math.isfinite(x) for x in (c0, nu, alpha, ratio, dx)):
        raise ValueError('Viscosity audit requires finite inputs')
    if min(c0, nu, alpha) < 0 or min(ratio, dx) <= 0:
        raise ValueError('Viscosity/sound speed/alpha must be nonnegative; length must be positive')
    h = ratio*dx
    artificial = alpha*h*c0/8
    return dict(dimension=2, physicalNu=nu, alpha=alpha, soundSpeed=c0,
                h=h, artificialNu=artificial, effectiveNu=max(nu, artificial))


def audit_viscosity(path, dx, *, warp_nu=None):
    """Read actual native inputs and optionally check a declared Warp coefficient.

    Relative tolerance permits FP32 representation of the same coefficient;
    it does not permit independently selected physical/artificial viscosity.
    """
    controls = [float(line.split('#', 1)[0].strip())
                for line in Path(path).read_text().splitlines()
                if line.split('#', 1)[0].strip()]
    if len(controls) < 11:
        raise ValueError('Incomplete dynGPUSPH input_values.dat')
    result = effective_viscosity(controls, dx)
    if warp_nu is not None:
        warp_nu = float(warp_nu)
        if not math.isfinite(warp_nu) or warp_nu < 0:
            raise ValueError('Warp effective viscosity must be finite and nonnegative')
        result.update(warpEffectiveNu=warp_nu,
                      matches=math.isclose(result['effectiveNu'], warp_nu,
                                           rel_tol=1e-7, abs_tol=0.))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('native_input', type=Path)
    parser.add_argument('--dx', type=float, required=True)
    parser.add_argument('--warp-nu', type=float)
    parser.add_argument('--require-match', action='store_true')
    args = parser.parse_args()
    if args.require_match and args.warp_nu is None:
        parser.error('--require-match needs --warp-nu')
    result = audit_viscosity(args.native_input, args.dx, warp_nu=args.warp_nu)
    print(json.dumps(result, indent=2))
    if args.require_match and not result['matches']:
        raise SystemExit('Effective viscosity differs; declare the model difference or correct the inputs')


if __name__ == '__main__':
    main()
