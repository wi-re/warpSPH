"""Off-centre pressure and mirror viscosity on a free, uniform square of unit side."""
from contextlib import nullcontext
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp

from warpSPH.modules.analyticBoundary.fluxbridgeActions import applyBoundaryRHS, bindBoundaryActions, bindRigidBodyLoads
from warpSPH.rigidBody.stages import advanceBodies
from warpSPHBoundaries.fluxbridge import DeviceSearch, Evaluator, Geometry
from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture


DEVICE = os.environ.get('FLUXBRIDGE_TEST_DEVICE', 'cpu')
SPACING = 1 / 16
SUPPORT = 3 * SPACING
PRESSURE = .75
VISCOSITY = 1 / 32
VELOCITY = np.array([-.5, .25])
CENTER = np.array([2.5, 1.5])
BODY_MASS = 1.5
INERTIA = BODY_MASS / 6  # Uniform square of unit side, per unit depth.


def square_load_reference(positions, kernel, order):
    """Integrate only the four exterior faces, independently of the triangle mesh."""
    polynomial, power, normalization = {
        'w2': ([1, 4], 4, 7 / np.pi),
        'w4': ([1, 6, 35 / 3], 6, 9 / np.pi),
        'w6': ([1, 8, 25, 32], 8, 78 / (7 * np.pi)),
    }[kernel]
    poly = np.polynomial.Polynomial(polynomial)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    gradient = np.zeros((len(positions), 2))
    laplacian = np.zeros(len(positions))
    for i, q in enumerate(positions.astype(float) - CENTER):
        for axis in (0, 1):
            for sign in (-1, 1):
                distance = sign / 2 - q[axis]
                if abs(distance) >= SUPPORT:
                    continue
                half_chord = np.sqrt(SUPPORT**2 - distance**2)
                lo = max(-.5 - q[1-axis], -half_chord)
                hi = min(.5 - q[1-axis], half_chord)
                if lo >= hi:
                    continue
                tangent = (lo + hi + (hi - lo) * nodes) / 2
                radius = np.hypot(tangent, distance) / SUPPORT
                shape = (1-radius)**power * poly(radius)
                slope = (1-radius)**(power-1) * ((1-radius)*poly.deriv()(radius) - power*poly(radius))
                measure = (hi - lo) / 2 * normalization / SUPPORT**2
                # Integral of grad_query W = -integral W n, and of Laplacian W = integral grad_z W . n.
                gradient[i, axis] -= sign * measure * (weights @ shape)
                laplacian[i] += sign * measure * distance / SUPPORT**2 * (weights @ (slope/radius))
    mass = SPACING**2  # Unit fluid density.
    reactions = (2 * mass * PRESSURE * gradient,
                 2 * mass * VISCOSITY * laplacian[:, None] * VELOCITY)
    lever = positions.astype(float) - CENTER
    return np.array([(*f.sum(axis=0), np.sum(lever[:, 0]*f[:, 1] - lever[:, 1]*f[:, 0]))
                     for f in reactions])


@pytest.mark.parametrize('kernel', ['w2', 'w4', 'w6'])
@pytest.mark.parametrize('precision,budget', [('float32', 1e-5), ('float64', 1e-10)])
def test_square_off_centre_wall_loads(kernel, precision, budget, record_property):
    # Exterior particle patch on the upper right face, extending past its top corner.
    q = np.array([CENTER + [0.5+(i+.5)*SPACING, j*SPACING]
                  for i in range(3) for j in range(1, 10)], dtype=precision)
    corners = (CENTER + np.array([[-.5,-.5], [.5,-.5], [.5,.5], [-.5,.5]])).astype(precision)
    vertices = corners[[[0,1,2], [0,2,3]]]
    h = np.full(len(q), SUPPORT, dtype=precision)
    scalar = getattr(wp, precision)
    vec = wp.vec3 if precision == 'float32' else wp.vec3d
    geometry = Geometry(wp.array(vertices, dtype=scalar, device=DEVICE), 2)
    grid = ParticleHashFixture(q, h, precision=precision, device=DEVICE)
    search = DeviceSearch(geometry, particle_grid=grid, cell_width=grid.width, support_bound=grid.bound,
                          cell_capacity=2048, device=DEVICE)
    evaluator = Evaluator(geometry, [], kernel=kernel, precision=precision, device=DEVICE, search=search)
    batch = evaluator.prepare_device(wp.array(np.pad(q, ((0,0),(0,1))), dtype=vec, device=DEVICE),
                                     wp.array(h, dtype=scalar, device=DEVICE), pair_capacity=2*len(q))
    wp.synchronize_device(DEVICE)  # Finish fixture setup before handing arrays to the solver stream.

    dtype = getattr(torch, precision)
    def tensor(data):
        return torch.as_tensor(data, dtype=dtype, device=DEVICE)

    n = len(q)
    zero = torch.zeros((n, 2), dtype=dtype, device=DEVICE)
    zeros = torch.zeros(n, dtype=dtype, device=DEVICE)
    integers = torch.zeros(n, dtype=torch.int32, device=DEVICE)
    state = SimpleNamespace(positions=tensor(q), pressures=zeros+PRESSURE, densities=zeros+1,
                            masses=zeros+SPACING**2, velocities=zero+tensor(VELOCITY),
                            kinds=integers, surfaceIndicators=integers)
    body = SimpleNamespace(centerOfMass=tensor(CENTER), orientation=tensor(0), angularVelocity=tensor(0),
                           linearVelocity=zero[0].clone(), inertia=tensor(INERTIA), mass=tensor(BODY_MASS),
                           dynamic=True, representation=geometry)
    storage = torch.empty((2,1,3), dtype=dtype, device=DEVICE)
    pressure, viscous = bindRigidBodyLoads([body], storage)
    centers = body.centerOfMass[None]
    owners = integers[:2]
    mu = zeros + VISCOSITY
    slip = torch.zeros(1, dtype=torch.bool, device=DEVICE)
    acceleration = torch.empty_like(zero)
    status = integers[:1].clone()
    applyBoundaryRHS(batch, state, zero, zero[:1], zero[:2], mu, owners,
                     centers, zero[None], slip,
                     zero, zeros, acceleration=acceleration, density_rate=torch.empty_like(zeros),
                     pressure_element_loads=torch.empty_like(zero[:2]), pressure_body_loads=pressure,
                     viscous_element_loads=torch.empty_like(zero[:2]), viscous_body_loads=viscous,
                     status=status, rest_density=1.)
    assert status.item() == 0
    dt = 1/64
    advanceBodies(SimpleNamespace(state=state, adjacency=None), dt, None,
                  SimpleNamespace(rigidBodies=[body], gravityConfig=SimpleNamespace(active=False)))

    expected = square_load_reference(q, kernel, 160)
    np.testing.assert_allclose(expected, square_load_reference(q, kernel, 96), atol=1e-13, rtol=1e-13)
    measured = storage[:, 0].cpu().numpy().astype(float)
    errors = abs(measured-expected)/(1+abs(expected))
    assert np.max(errors) <= budget
    ref_alpha = expected[:, 2].sum()/INERTIA
    alpha = body.angularVelocity.item()/dt
    assert abs(alpha-ref_alpha)/(1+abs(ref_alpha)) <= budget
    np.testing.assert_allclose(body.linearVelocity.cpu().numpy()/dt, expected[:, :2].sum(0)/BODY_MASS,
                               atol=budget, rtol=budget)
    np.testing.assert_allclose(body.orientation.item()/dt**2, ref_alpha, atol=budget, rtol=budget)
    force = -SPACING**2 * acceleration.cpu().numpy().astype(float)
    lever = q.astype(float) - CENTER
    combined = np.sum(lever[:, 0]*force[:, 1] - lever[:, 1]*force[:, 0])
    combined_error = abs(measured[:, 2].sum()-combined)/(1+abs(combined))
    assert combined_error <= budget
    # The standalone operators have their own reductions. Check both directly on the same inputs.
    actions = bindBoundaryActions(batch)
    def wp_inputs(*args):
        return tuple(wp.from_torch(arg) for arg in args)
    standalone = torch.empty_like(storage)
    force_out = torch.empty_like(zero)
    element_out = torch.empty_like(zero[:2])
    stream = (wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(DEVICE)))
              if zero.is_cuda else nullcontext())
    pressure_sign = torch.ones_like(state.pressures)
    with stream:
        outputs = dict(force=wp.from_torch(force_out), reactions=wp.from_torch(element_out),
                       status=wp.from_torch(status))
        actions.pressure(*wp_inputs(state.pressures, pressure_sign, state.densities, state.masses,
                                   zero[None], owners, centers), body_loads=wp.from_torch(standalone[0]), **outputs)
        assert status.item() == 0
        actions.mirror_viscosity(*wp_inputs(state.velocities, zero[:2], state.densities, state.masses,
                                           mu, owners, centers, zero[None], slip),
                                 body_loads=wp.from_torch(standalone[1]), **outputs)
        assert status.item() == 0
    standalone_errors = abs(standalone[:, 0].cpu().numpy().astype(float)-expected)/(1+abs(expected))
    assert np.max(standalone_errors) <= budget
    for name, value in [('standalone_pressure_torque_error', standalone_errors[0,2]),
                        ('standalone_viscous_torque_error', standalone_errors[1,2]),
                        ('standalone_worst_load_error',np.max(standalone_errors)),
                        ('ref_pressure_torque', expected[0,2]), ('ref_viscous_torque', expected[1,2]),
                        ('ref_angular_acceleration', ref_alpha), ('pressure_torque_error',errors[0,2]),
                        ('viscous_torque_error',errors[1,2]), ('worst_load_error',np.max(errors)),
                        ('angular_acceleration_error',abs(alpha-ref_alpha)/(1+abs(ref_alpha))),
                        ('combined_acceleration_error',combined_error)]:
        record_property(name, float(value))
