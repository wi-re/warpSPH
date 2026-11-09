"""Independent linear-volume/PVRS products at identical rounded inputs.

The oracle uses Gaussian second moments and the simplified equal-impedance
acoustic solution, rather than either implementation's reverse trace.
"""
from dataclasses import replace
import math
import pytest
import torch
import warpSPHCore as sph
from test_nativeInutsukaAD import case, bars
from _liu_contract import close


def equation(values, ctx, order=1, limiter=1, clamp=True, single=None, cubic=False, solver=1, shock=.5):
    v = values
    nquery, dim = v[0].shape
    rounded=lambda z:float(torch.tensor(z,dtype=sph.get_torch_precision()))
    gamma,dt=map(rounded,(1.4,.01))
    acceleration, work = [], []
    for i in range(nquery):
        force = torch.zeros_like(v[0][i])
        energy = v[6][i] * 0
        for j in range(len(v[1])):
            if i == j or (single is not None and (i, j) != single):
                continue
            dx = v[0][i] - v[1][j]
            length = v[9] - v[8]
            winding = torch.floor((dx / length).detach() + .5)
            dx = torch.where(ctx.domain.periodic, dx - winding * length, dx)
            r = dx.norm()
            normal = dx / (r + 1e-14 * v[2][i])
            hi, hj = v[10][i], v[11][j]
            vi, vj = 1 / v[6][i], 1 / v[7][j]
            mean, slope = (vi + vj) / 2, (vi - vj) / r
            def moment(h):
                di=-(normal*v[34][i]).sum()*vi.square()
                dj=-(normal*v[35][j]).sum()*vj.square()
                if cubic and bool((di*dj>=0).detach()):
                    a=(-2*(vi-vj)+(di+dj)*r)/r**3
                    b=(di-dj)/(2*r)
                    c=(1.5*(vi-vj)-.25*(di+dj)*r)/r
                    d=.5*(vi+vj)-.125*(di-dj)*r
                    volume=d*d+h*h/4*(2*b*d+c*c)+3*h**4/16*(2*a*c+b*b)+15*h**6/64*a*a
                    interface=(15*h**6/32*a*b+3*h**4/8*(a*d+b*c)+h*h/2*c*d)/volume
                else:
                    volume = mean.square() + slope.square() * h.square() / 4
                    interface = h.square() * mean * slope / (2 * volume)
                kernel = v[5][j] * (2 * math.pi * h.square()) ** (-dim / 2) * torch.exp(-r.square() / (2 * h.square())) * volume / h
                return kernel, interface
            ki, si = moment(hi)
            kj, sj = moment(hj)
            interface = (si + sj) / (2 * r)
            if clamp:
                interface = interface.clamp(-.5, .5)
            ui = v[6][i] * 0
            uj = ((v[26][j] - v[25][i]) * normal).sum()
            rr, rl, pr, pl = v[6][i], v[7][j], v[27][i], v[28][j]
            ur, ul = ui, uj
            def states(qi, qj, di, dj):
                def limited(delta):
                    diff = qi - qj
                    if limiter in (0,3):
                        return delta
                    if not bool((diff * delta > 0).detach()):
                        return delta * 0
                    if limiter == 1:
                        return 2 * diff * delta / (diff + delta)
                    mag = torch.minimum(torch.minimum(2 * diff.abs(), (diff + delta).abs() / 2), 2 * delta.abs())
                    return mag if bool((delta > 0).detach()) else -mag
                a, b = limited(di), limited(dj)
                if limiter == 3 and bool((a * b < 0).detach()):
                    a, b = a * 0, b * 0
                return qi - (.5 - interface) * a, qj + (.5 + interface) * b
            if order == 2:
                ur, ul = states(ui, uj, (normal * (v[29][i] @ dx)).sum(), (normal * (v[30][j] @ dx)).sum())
                rr, rl = states(rr, rl, (v[31][i, 0] * dx).sum(), (v[32][j, 0] * dx).sum())
                pr, pl = states(pr, pl, (v[31][i, 1] * dx).sum(), (v[32][j, 1] * dx).sum())
                if bool((shock * uj > torch.minimum((gamma * v[27][i] / v[6][i]).sqrt(), (gamma * v[28][j] / v[7][j]).sqrt())).detach()):
                    ur, ul, rr, rl, pr, pl = ui, uj, v[6][i], v[7][j], v[27][i], v[28][j]
            if solver==0:
                zl,zr=(gamma*pl*rl).sqrt(),(gamma*pr*rr).sqrt()
                pressure=((zr*pl+zl*pr+zl*zr*(ul-ur))/(zl+zr)).clamp_min(0)
                speed=(zl*ul+zr*ur+pl-pr)/(zl+zr)
            else:
                impedance = (rl + rr) * ((gamma * pl / rl).sqrt() + (gamma * pr / rr).sqrt()) / 4
                pressure = ((pl + pr) / 2 + impedance * (ul - ur) / 2).clamp_min(0)
                speed = (ul + ur) / 2 + (pl - pr) / (2 * impedance)
            force = force + pressure * (ki * dx / hi + kj * dx / hj)
            energy = energy + pressure * (speed - dt * (v[33][i] * normal).sum()) * (ki * r / hi + kj * r / hj)
        acceleration.append(force)
        work.append(energy)
    return torch.stack(acceleration), torch.stack(work)


@pytest.mark.parametrize('backend', ['native', 'warp'])
@pytest.mark.parametrize('order', [1, 2])
def test_conditioned_linear_pvrs_independent_products(backend, order):
    ctx, _, v, run = case(2, solver=1, limiter=1, order=order, cubic=False)
    exact = tuple(x.detach().double().requires_grad_() for x in v)
    for weighted in (False, True):
        out = run(v, backend=backend)
        reference = equation(exact, ctx, order)
        seed = tuple(torch.linspace(-.2, .8, x.numel(), device=x.device, dtype=x.dtype).reshape_as(x) if weighted else torch.ones_like(x) for x in out)
        gradients = bars(out, v, seed)
        expected = bars(reference, exact, tuple(x.double() for x in seed))
        for a, b in zip(gradients, expected):
            close(a, b.to(a))
        if backend == 'native':
            directions = tuple(x.detach().cos() * .0001 for x in v)
            with torch.autograd.forward_ad.dual_level():
                tangent = tuple(torch.autograd.forward_ad.unpack_dual(x).tangent for x in run(tuple(torch.autograd.forward_ad.make_dual(x, t) for x, t in zip(v, directions))))
            close(sum((a * b).sum() for a, b in zip(tangent, seed)), sum((a * b).sum() for a, b in zip(expected, directions)).to(v[0]))


@pytest.mark.parametrize('backend', ['native', 'warp'])
def test_pair_output_cancellation_against_independent_equation(backend):
    ctx, _, v, run = case(2, solver=1, order=1, cubic=False)
    exact = tuple(x.detach().double().requires_grad_() for x in v)
    i, j = 3, 5
    a = ctx.adjacency
    single = replace(a, numNeighbors=torch.zeros_like(a.numNeighbors), edgeOffsets=torch.zeros_like(a.edgeOffsets), paddedJ=a.paddedJ.new_tensor([j]), numEdges=1)
    single.numNeighbors[i] = 1
    ref = equation(exact, ctx, single=(i, j))
    # A covector orthogonal to this position column creates a cancellation
    # identity. Its coefficients come only from the independent equation.
    partials = [torch.autograd.grad(y, exact[1], retain_graph=True)[0][j, 1] for y in (ref[0][i, 0], ref[0][i, 1], ref[1][i])]
    ratio = (-(partials[0] + partials[2]) / partials[1]).detach()
    out = run(v, backend=backend, adjacency=single)
    seed = [torch.zeros_like(x) for x in out]
    seed[0][i, 0] = 1
    seed[0][i, 1] = ratio.to(v[0])
    seed[1][i] = 1
    native = bars(out, v, tuple(seed))[1][j, 1]
    expected = bars(ref, exact, tuple(x.double() for x in seed))[1][j, 1]
    close(native, expected.to(native))


def test_native_hllc_pressure_floor_public_products_are_finite():
    from test_nativeGodunovAD import case as godunov_case
    ctx, params, v, run = godunov_case(1, solver=5, limiter=1)
    params.shockSwitchC = 0
    params.riemannReconstruction = False
    with torch.no_grad():
        v[5][1:3].fill_(-.01)
    output = run(v)
    seed = tuple(torch.linspace(-.2, .8, x.numel(), device=x.device, dtype=x.dtype).reshape_as(x) for x in output)
    gradients = bars(output, v, seed)
    directions = tuple(x.detach().cos() * .0001 for x in v)
    with torch.autograd.forward_ad.dual_level():
        tangent = tuple(torch.autograd.forward_ad.unpack_dual(x).tangent for x in run(tuple(torch.autograd.forward_ad.make_dual(x, t) for x, t in zip(v, directions))))
    assert all(torch.isfinite(x).all() for x in (*output, *gradients, *tangent))
    close(sum((x * s).sum() for x, s in zip(tangent, seed)), sum((x * t).sum() for x, t in zip(gradients, directions)))


@pytest.mark.parametrize('backend', ['native', 'warp'])
def test_godunov_delayed_vjp_keeps_forward_parameter_choices(backend):
    from test_nativeGodunovAD import case as godunov_case
    _, params, v, run = godunov_case(2)
    params.timeCentredEnergy = False
    output = run(v, backend=backend)
    params.timeCentredEnergy = True
    params.riemannSolver = 3
    seed = tuple(torch.ones_like(x) for x in output)
    delayed = bars(output, v, seed)
    params.timeCentredEnergy = False
    params.riemannSolver = 0
    control = run(v, backend=backend)
    expected = bars(control, v, seed)
    for actual, reference in zip(delayed, expected):
        close(actual, reference)


@pytest.mark.parametrize('backend',['native','warp'])
def test_rarefaction_query_width_against_independent_cubic_acoustic(backend):
    ctx,p,v,run=case(1,solver=0,limiter=1)
    with torch.no_grad():
        v[25].copy_(v[0]*20)
        v[26].copy_(v[1]*20)
    p.shockSwitchC=0
    exact=tuple(x.detach().double().requires_grad_() for x in v)
    for weighted in (False,True):
        out=run(v,backend=backend)
        ref=equation(exact,ctx,order=2,limiter=1,cubic=True,solver=0,shock=0)
        seed=tuple(x.detach().sin()*.1+.2 if weighted else torch.ones_like(x) for x in out)
        actual=bars(out,v,seed)[10]
        expected=bars(ref,exact,tuple(x.double() for x in seed))[10]
        close(actual,expected.to(actual))
