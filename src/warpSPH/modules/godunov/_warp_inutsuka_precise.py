"""Branch-certified local Inutsuka differential; stored primals stay unchanged."""
from typing import Any
import warp as wp
from ..compSPH._warp_precise_pair import wide, keep_scalar, keep_vector


@wp.func
def _limited(kind: int, difference: Any, delta: Any):
    value = delta
    code = int(0)
    if kind != 0 and kind != 3:
        value = type(delta)(0)
        if difference * delta > type(delta)(0):
            code = 1
            if kind == 1:
                value = type(delta)(2) * difference * delta / (difference + delta)
            elif kind == 2:
                a = type(delta)(2) * wp.abs(difference)
                b = type(delta)(.5) * wp.abs(difference + delta)
                c = type(delta)(2) * wp.abs(delta)
                mag = wp.min(wp.min(a, b), c)
                code += 2 * int(a < b) + 4 * int(wp.min(a, b) < c) + 8 * int(delta > type(delta)(0))
                value = wp.where(delta > type(delta)(0), mag, -mag)
    return value, code


@wp.func
def _states(kind: int, qi: Any, qj: Any, di: Any, dj: Any, interface: Any):
    a, ca = _limited(kind, qi - qj, di)
    b, cb = _limited(kind, qi - qj, dj)
    sign = kind == 3 and a * b < type(qi)(0)
    if sign:
        a = type(qi)(0)
        b = type(qi)(0)
    return qi - (type(qi)(.5) - interface) * a, qj + (type(qi)(.5) + interface) * b, ca + 16 * cb + 256 * int(sign)


@wp.func
def _star(solver: int, rl: Any, ul: Any, pl: Any, rr: Any, ur: Any, pr: Any, gamma: Any):
    code = int(rl > type(rl)(1e-30)) + 2 * int(rr > type(rl)(1e-30)) + 4 * int(pl > type(rl)(1e-30)) + 8 * int(pr > type(rl)(1e-30))
    rl = wp.max(rl, type(rl)(1e-30))
    rr = wp.max(rr, type(rl)(1e-30))
    pl = wp.max(pl, type(rl)(1e-30))
    pr = wp.max(pr, type(rl)(1e-30))
    al = wp.sqrt(gamma * pl / rl)
    ar = wp.sqrt(gamma * pr / rr)
    pv = type(rl)(.5) * (pl + pr) - type(rl)(.125) * (ur - ul) * (rl + rr) * (al + ar)
    selected = solver
    if solver == 4:
        code += 16 * int(pl < pr) + 32 * int(pl > pr)
        if wp.max(pl, pr) / wp.min(pl, pr) <= type(rl)(2) and pv >= wp.min(pl, pr) and pv <= wp.max(pl, pr):
            selected = 1
        elif pv < wp.min(pl, pr):
            selected = 2
        else:
            selected = 3
    code += 64 * selected
    ps = type(rl)(0)
    us = type(rl)(0)
    if selected == 0 or selected == 1:
        zl = rl * al
        zr = rr * ar
        if selected == 1:
            zl = type(rl)(.25) * (rl + rr) * (al + ar)
            zr = zl
        ps = (zr * pl + zl * pr + zl * zr * (ul - ur)) / (zl + zr)
        us = (zl * ul + zr * ur + pl - pr) / (zl + zr)
    elif selected == 2:
        z = (gamma - type(rl)(1)) / (type(rl)(2) * gamma)
        ratio = wp.pow(pl / pr, z)
        num = al + ar - type(rl)(.5) * (gamma - type(rl)(1)) * (ur - ul)
        den = al / wp.pow(pl, z) + ar / wp.pow(pr, z)
        code += 512 * int(num > type(rl)(1e-30))
        ps = wp.pow(wp.max(num, type(rl)(1e-30)) / den, type(rl)(1) / z)
        us = (ratio * ul / al + ur / ar + type(rl)(2) * (ratio - type(rl)(1)) / (gamma - type(rl)(1))) / (ratio / al + type(rl)(1) / ar)
    elif selected == 3:
        p0 = wp.max(pv, type(rl)(0))
        gp = gamma + type(rl)(1)
        gm = gamma - type(rl)(1)
        gl2 = type(rl)(2) / (gp * rl) / (p0 + gm / gp * pl)
        gr2 = type(rl)(2) / (gp * rr) / (p0 + gm / gp * pr)
        code += 512 * int(pv > type(rl)(0)) + 1024 * int(gl2 < type(rl)(1e30)) + 2048 * int(gr2 < type(rl)(1e30))
        gl = wp.sqrt(wp.min(gl2, type(rl)(1e30)))
        gr = wp.sqrt(wp.min(gr2, type(rl)(1e30)))
        ps = (gl * pl + gr * pr - (ur - ul)) / (gl + gr)
        us = type(rl)(.5) * (ul + ur) + type(rl)(.5) * ((ps - pr) * gr - (ps - pl) * gl)
    else:
        pe = wp.max(pv, type(rl)(0))
        k = (gamma + type(rl)(1)) / (type(rl)(2) * gamma)
        ql = type(rl)(1)
        qr = type(rl)(1)
        code += 512 * int(pv > type(rl)(0)) + 1024 * int(pe > pl) + 2048 * int(pe > pr)
        if pe > pl:
            ql = wp.sqrt(type(rl)(1) + k * (pe / pl - type(rl)(1)))
        if pe > pr:
            qr = wp.sqrt(type(rl)(1) + k * (pe / pr - type(rl)(1)))
        sl = ul - al * ql
        sr = ur + ar * qr
        dl = sl - ul
        dr = sr - ur
        if (pl == type(rl)(1e-30) or sl == ul) and al * ql > type(rl)(0):
            code += 8192
            dl = -al * ql
        if (pr == type(rl)(1e-30) or sr == ur) and ar * qr > type(rl)(0):
            code += 16384
            dr = ar * qr
        if pl == type(rl)(1e-30) or sl == ul or pr == type(rl)(1e-30) or sr == ur:
            relative = (pr - pl + rr * dr * (ul - ur)) / (rl * dl - rr * dr)
            us = ul + relative
            ps = pl + rl * dl * relative
        else:
            us = (pr - pl + rl * ul * dl - rr * ur * dr) / (rl * dl - rr * dr)
            ps = pl + rl * dl * (us - ul)
    code += 4096 * int(ps > type(rl)(0))
    return wp.max(ps, type(rl)(0)), us, code


@wp.func
def _volume(vi: Any, vj: Any, di: Any, dj: Any, r: Any, h: Any, cubic: bool):
    ratio = type(vi)(.5) * (h / r)
    difference = vi - vj
    a3 = type(vi)(0)
    a2 = type(vi)(0)
    a1 = difference * ratio
    a0 = type(vi)(.5) * vi + type(vi)(.5) * vj
    selected = cubic and ((di >= type(vi)(0) and dj >= type(vi)(0)) or (di <= type(vi)(0) and dj <= type(vi)(0)))
    if selected:
        ss = di * r + dj * r
        sd = di * r - dj * r
        a3 = (-type(vi)(2) * difference + ss) * ratio * ratio * ratio
        a2 = type(vi)(.5) * sd * ratio * ratio
        a1 = (type(vi)(1.5) * difference - type(vi)(.25) * ss) * ratio + type(vi)(3) * a3
        a0 = a0 - type(vi)(.125) * sd + a2
    value = type(vi)(6) * a3 * a3 + type(vi)(2) * a2 * a2 + a1 * a1 + a0 * a0
    mixed = a0 * a1 + type(vi)(2) * a1 * a2 + type(vi)(6) * a2 * a3
    return value, h * (mixed / value), int(selected)


@wp.func
def _pair(x: Any, hi: Any, rhoi: Any, rhoj: Any, hgi: Any, hgj: Any, mass: Any, pi: Any, pj: Any,
          vi: Any, vj: Any, gi: Any, gj: Any, ji: Any, jj: Any, si: Any, sj: Any, ai: Any,
          halfdt: Any, gamma: Any, params: Any, order: int, cubic: bool):
    r2 = wp.dot(x, x)
    r = wp.sqrt(r2)
    n = x / (r + type(hi)(1e-14) * hi)
    wi = type(hi)(0)
    wj = type(hi)(0)
    code = int(r2 < type(hi)(18) * hgi * hgi) + 2 * int(r2 < type(hi)(18) * hgj * hgj)
    if r2 < type(hi)(18) * hgi * hgi:
        H = type(hi)(1.4142135623730951) * hgi
        wi = wp.pow(type(hi)(3.141592653589793) * H * H, -type(hi)(.5) * type(hi)(wp.static(len(x)))) * wp.exp(-r2 / (H * H))
    if r2 < type(hi)(18) * hgj * hgj:
        H = type(hi)(1.4142135623730951) * hgj
        wj = wp.pow(type(hi)(3.141592653589793) * H * H, -type(hi)(.5) * type(hi)(wp.static(len(x)))) * wp.exp(-r2 / (H * H))
    a = type(hi)(1) / rhoi
    b = type(hi)(1) / rhoj
    di = -wp.dot(n, gi) * a * a
    dj = -wp.dot(n, gj) * b * b
    va, ta, ca = _volume(a, b, di, dj, r, hgi, cubic)
    vb, tb, cb = _volume(a, b, di, dj, r, hgj, cubic)
    star = type(hi)(.5) * (ta + tb)
    code += 4 * ca + 8 * cb
    if params.interfaceClamp:
        code += 16 * int(star < type(hi)(.5) * r) + 32 * int(wp.min(star, type(hi)(.5) * r) > -type(hi)(.5) * r)
        star = wp.max(wp.min(star, type(hi)(.5) * r), -type(hi)(.5) * r)
    uj = wp.dot(vj - vi, n)
    ur = type(hi)(0)
    ul = uj
    rr = rhoi
    rl = rhoj
    pr = pi
    pl = pj
    cr = int(0)
    cv = int(0)
    cp = int(0)
    if order >= 2:
        du_i = type(hi)(0)
        du_j = type(hi)(0)
        dr_i = type(hi)(0)
        dr_j = type(hi)(0)
        dp_i = type(hi)(0)
        dp_j = type(hi)(0)
        for d in range(wp.static(len(x))):
            jxi = type(hi)(0)
            jxj = type(hi)(0)
            for k in range(wp.static(len(x))):
                jxi += type(hi)(ji[d, k]) * x[k]
                jxj += type(hi)(jj[d, k]) * x[k]
            du_i += n[d] * jxi
            du_j += n[d] * jxj
            dr_i += type(hi)(si[0, d]) * x[d]
            dr_j += type(hi)(sj[0, d]) * x[d]
            dp_i += type(hi)(si[1, d]) * x[d]
            dp_j += type(hi)(sj[1, d]) * x[d]
        ur, ul, cv = _states(params.stateLimiter, type(hi)(0), uj, du_i, du_j, star / r)
        rr, rl, cr = _states(params.stateLimiter, rhoi, rhoj, dr_i, dr_j, star / r)
        pr, pl, cp = _states(params.stateLimiter, pi, pj, dp_i, dp_j, star / r)
        if params.shockSwitchC > 0.0:
            ci = wp.sqrt(gamma * pi / rhoi)
            cj = wp.sqrt(gamma * pj / rhoj)
            code += 64 * int(ci < cj)
            if type(hi)(params.shockSwitchC) * uj > wp.min(ci, cj):
                code += 128
                ur = type(hi)(0)
                ul = uj
                rr = rhoi
                rl = rhoj
                pr = pi
                pl = pj
    ps, us, cs = _star(params.riemannSolver, rl, ul, pl, rr, ur, pr, gamma)
    ka = (mass * wi) * (va / hgi)
    kb = (mass * wj) * (vb / hgj)
    force = ps * (ka * (x / hgi) + kb * (x / hgj))
    energy = type(hi)(0)
    if params.timeCentredEnergy and halfdt > type(hi)(0):
        energy = wp.dot(halfdt * ai, n)
    work = ps * (us - energy) * (ka * (r / hgi) + kb * (r / hgj))
    return force, work, wp.vec4i(cr + 512 * cv, cp, cs, code)
