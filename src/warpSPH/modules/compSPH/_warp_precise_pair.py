"""Local differential for conditioned FP32 Wendland inverse-radius forces.

The force retains its original FP32 primal. Only regular pairs in the 1983
Monaghan--Gingold and DeltaSPH viscosity laws use this double differential;
the caller keeps original cutoff, self-pair, non-finite and switch behavior.
The gradient primitive deliberately retains FP32's declared epsilon Hessian,
which differs from differentiating the gradient normalization literally.
"""
from typing import Any

import warp as wp

Vec1d = wp.types.vector(1, wp.float64)
Vec1f = wp.types.vector(1, wp.float32)


@wp.func
def wide(x: Any):
    if wp.static(len(x) == 1):
        return Vec1d(x)
    elif wp.static(len(x) == 2):
        return wp.vec2d(x)
    else:
        return wp.vec3d(x)


# Return the stored primal verbatim, with the local differential's pullback.
@wp.func
def keep_scalar(value: wp.float32, shadow: wp.float64):
    return value


@wp.func_grad(keep_scalar)
def adj_keep_scalar(value: wp.float32, shadow: wp.float64, bar: wp.float32):
    wp.adjoint[shadow] += wp.float64(bar)


@wp.func
def _radial(x: Any, q: wp.float64):
    t = wp.max(wp.float64(1) - q, wp.float64(0))
    C = wp.float64(1.25)
    first = wp.float64(-12) * q * t * t
    second = wp.float64(-12) * (wp.float64(3) * q * q - wp.float64(4) * q + wp.float64(1))
    if wp.static(len(x) > 1):
        C = wp.float64(2.228169203286535)
        if wp.static(len(x) == 3):
            C = wp.float64(3.3422538049298023)
        first = wp.float64(-20) * q * t * t * t
        second = wp.float64(20) * (wp.float64(4) * q - wp.float64(1)) * t * t
    return C, first, second


@wp.func
def _gradient_value(x: Any, h: wp.float64):
    r = wp.length(x)
    C, first, second = _radial(x, r / h)
    return x / r * (C * first / wp.pow(h, wp.float64(wp.static(len(x) + 1))))


@wp.func
def _gradient_pullback(x: Any, h: wp.float64, bar: Any):
    r = wp.length(x)
    q = r / h
    C, first, second = _radial(x, q)
    eps = wp.float64(1.e-7)
    k1 = C * first / wp.pow(h, wp.float64(wp.static(len(x) + 1)))
    k2 = C * second / wp.pow(h, wp.float64(wp.static(len(x) + 2)))
    bx = type(x)(wp.float64(0))
    bh = wp.float64(0)
    if q <= wp.float64(1):
        for a in range(wp.static(len(x))):
            bh += (-x[a] / r * C * (q * second + wp.float64(wp.static(len(x) + 1)) * first)
                   / wp.pow(h, wp.float64(wp.static(len(x) + 2))) * bar[a])
            for b in range(wp.static(len(x))):
                A = x[a] * x[b] / (r * r + eps * eps * h * h)
                if q < eps and a == b:
                    A = wp.float64(1)
                B = -x[a] * x[b] / (r * r * r + eps * eps * eps * h * h * h)
                if a == b:
                    B += wp.float64(1) / (r + eps * eps * h)
                bx[b] += (A * k2 + B * k1) * bar[a]
    return bx, bh


# Warp custom gradients need concrete vector types, as in Core's gradient.py.

@wp.func
def keep_vector(value: Vec1f, shadow: Vec1d):
    return value


@wp.func_grad(keep_vector)
def adj_keep_vector_1(value: Vec1f, shadow: Vec1d, bar: Vec1f):
    wp.adjoint[shadow] += Vec1d(bar)


@wp.func
def gradient_1(x: Vec1d, h: wp.float64):
    return _gradient_value(x, h)


@wp.func_grad(gradient_1)
def adj_gradient_1(x: Vec1d, h: wp.float64, bar: Vec1d):
    bx, bh = _gradient_pullback(x, h, bar)
    wp.adjoint[x] += bx
    wp.adjoint[h] += bh


@wp.func
def keep_vector(value: wp.vec2f, shadow: wp.vec2d):
    return value


@wp.func_grad(keep_vector)
def adj_keep_vector_2(value: wp.vec2f, shadow: wp.vec2d, bar: wp.vec2f):
    wp.adjoint[shadow] += wp.vec2d(bar)


@wp.func
def gradient_2(x: wp.vec2d, h: wp.float64):
    return _gradient_value(x, h)


@wp.func_grad(gradient_2)
def adj_gradient_2(x: wp.vec2d, h: wp.float64, bar: wp.vec2d):
    bx, bh = _gradient_pullback(x, h, bar)
    wp.adjoint[x] += bx
    wp.adjoint[h] += bh


@wp.func
def keep_vector(value: wp.vec3f, shadow: wp.vec3d):
    return value


@wp.func_grad(keep_vector)
def adj_keep_vector_3(value: wp.vec3f, shadow: wp.vec3d, bar: wp.vec3f):
    wp.adjoint[shadow] += wp.vec3d(bar)


@wp.func
def gradient_3(x: wp.vec3d, h: wp.float64):
    return _gradient_value(x, h)


@wp.func_grad(gradient_3)
def adj_gradient_3(x: wp.vec3d, h: wp.float64, bar: wp.vec3d):
    bx, bh = _gradient_pullback(x, h, bar)
    wp.adjoint[x] += bx
    wp.adjoint[h] += bh


@wp.func
def gradient(x: Any, h: wp.float64):
    if wp.static(len(x) == 1):
        return gradient_1(x, h)
    elif wp.static(len(x) == 2):
        return gradient_2(x, h)
    else:
        return gradient_3(x, h)


@wp.func
def corrected_gradient(dx: Any, h: wp.float64, norm: wp.float64,
                       useCRK: wp.bool, A: wp.float32, B: Any, GA: Any, GB: Any,
                       useL: wp.bool, L: Any):
    r = wp.length(dx)
    q = r / h
    g = gradient(dx, h) * norm
    if useCRK:
        C, first, second = _radial(dx, q)
        power = wp.float64(3)
        if wp.static(len(dx) > 1):
            power = wp.float64(4)
        W = (norm * C * wp.pow(wp.max(wp.float64(1) - q, wp.float64(0)), power)
             * (wp.float64(1) + power * q) / wp.pow(h, wp.float64(wp.static(len(dx)))))
        poly = wp.float64(1) + wp.dot(wide(B), dx)
        Aw = wp.float64(A) * W
        product = type(dx)(wp.float64(0))
        for c in range(wp.static(len(dx))):
            for e in range(wp.static(len(dx))):
                product[c] += wp.float64(GB[c, e]) * dx[e]
        g = Aw * wide(B) + (wp.float64(A) * poly) * g + (poly * W) * wide(GA) + Aw * product
    if useL:
        corrected = type(dx)(wp.float64(0))
        for c in range(wp.static(len(dx))):
            for e in range(wp.static(len(dx))):
                corrected[c] += wp.float64(L[c, e]) * g[e]
        g = corrected
    return g


@wp.func
def shadow_pair(dx: Any, hi: wp.float32, hj: wp.float32, rhoi: wp.float32, rhoj: wp.float32,
                mj: wp.float32, volume: wp.float64, Pi: wp.float32, Pj: wp.float32,
                oi: wp.float32, oj: wp.float32, vi: Any, vj: Any, ci: wp.float32, cj: wp.float32,
                ai: wp.float32, aj: wp.float32, params: Any, norm: wp.float32, xi: wp.float32,
                useCRK: wp.bool, A: wp.float32, B: Any, GA: Any, GB: Any,
                useL: wp.bool, L: Any, heating: wp.bool, switched_off: wp.bool):
    r = wp.length(dx)
    h = wp.float64(.5) * (wp.float64(hi) + wp.float64(hj))
    rho = wp.float64(.5) * (wp.float64(rhoi) + wp.float64(rhoj))
    vel = wide(vj) - wide(vi)
    ux = -wp.dot(vel, dx)
    w = ux / (r + wp.float64(1.e-14) * h)
    factor = h / wp.float64(xi) / (r + wp.float64(1.e-14) * h)
    alpha = wp.float64(.5) * (wp.float64(ai) + wp.float64(aj))
    linear = alpha * wp.float64(params.C_l)
    quadratic = wp.float64(params.C_q)
    if params.betaMode != 1:
        quadratic *= alpha
        if params.scaleBeta:
            quadratic *= linear
    signal = linear * wp.float64(.5) * (wp.float64(ci) + wp.float64(cj))
    if params.viscosityTerm == 11:
        signal -= quadratic * w * factor
    signal *= factor
    pii = wp.float64(rhoj) / rho * signal
    pij = pii
    if params.viscosityTerm == 11:
        pii = wp.float64(rhoj) / wp.float64(rhoi) * signal
        pij = signal
    pii *= rho / wp.float64(rhoi)
    pij *= rho / wp.float64(rhoj)
    if switched_off:
        pii = wp.float64(0)
        pij = wp.float64(0)
    gi = corrected_gradient(dx, wp.float64(hi), wp.float64(norm), useCRK, A, B, GA, GB, useL, L)
    gj = corrected_gradient(dx, wp.float64(hj), wp.float64(norm), useCRK, A, B, GA, GB, useL, L)
    gm = wp.float64(.5) * (gi + gj)
    pt = wp.float64(Pi) / (wp.float64(rhoi) * wp.float64(rhoi)) / wp.float64(oi)
    ptj = wp.float64(Pj) / (wp.float64(rhoj) * wp.float64(rhoj)) / wp.float64(oj)
    mu = wp.dot(vel, dx) / (r + wp.float64(1.e-14) * wp.float64(hi))
    ap = -(pt * gm + ptj * gm) * wp.float64(mj)
    av = -wp.float64(.5) * (pii * gm + pij * gm) * volume * mu
    thermal = wp.float64(0)
    if heating:
        dot = wp.dot(vel, gi)
        thermal = -volume * pt * wp.float64(rhoj) * dot - wp.float64(.5) * volume * pii * mu * dot
    return ap, av, thermal


@wp.func
def regular_scale(r: wp.float32, h: wp.float32, hj: wp.float32,
                  ri: wp.float32, rj: wp.float32, dim: wp.int32):
    eps = wp.float32(1.e-7)
    margin = wp.float32(8) * wp.float32(1.1920928955078125e-7)
    origin = eps * (wp.float32(1) + margin)
    qi = r / h
    qj = r / hj
    si = ri * ri
    sj = rj * rj
    hi_power = wp.pow(h, wp.float32(dim + 2))
    hj_power = wp.pow(hj, wp.float32(dim + 2))
    # Leave uncertain cutoffs and exceptional FP32 intermediate ranges on
    # their existing literal replay. The margin is eight FP32 machine epsilons.
    return (h > wp.float32(0) and hj > wp.float32(0) and ri > wp.float32(0) and rj > wp.float32(0)
            and r > origin and qi > origin and qj > origin
            and wp.abs(qi - wp.float32(1)) > margin * (wp.float32(1) + wp.abs(qi))
            and wp.abs(qj - wp.float32(1)) > margin * (wp.float32(1) + wp.abs(qj))
            and wp.isfinite(si) and wp.isfinite(sj) and wp.isfinite(hi_power) and wp.isfinite(hj_power)
            and si >= wp.float32(1.1754943508222875e-38) and sj >= wp.float32(1.1754943508222875e-38)
            and hi_power >= wp.float32(1.1754943508222875e-38) and hj_power >= wp.float32(1.1754943508222875e-38))
