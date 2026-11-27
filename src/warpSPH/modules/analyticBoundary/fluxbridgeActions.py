"""Apply direct FluxBridge wall equations to a delta-SPH fluid RHS.

This explicit entry point borrows a current canonical Evaluator batch and the
solver's original typed state. It creates no Scene provider, aggregate cache,
prepared field, moment bundle, temporary device array, or native dispatch.
The caller supplies final RHS and element/body load buffers. The caller selects this action explicitly and supplies the fluid RHS.
"""
from contextlib import nullcontext
from functools import lru_cache

import torch
import warp as wp


def _view(value):
    if isinstance(value, wp.array):
        return value
    if not isinstance(value, torch.Tensor) or not value.is_contiguous():
        raise ValueError('contiguous typed Torch tensors or Warp arrays required')
    if value.dtype not in (torch.float32, torch.float64, torch.int32, torch.bool):
        raise ValueError('ordinary FP32/FP64 and exact int32/bool metadata required')
    if value.requires_grad or torch.autograd.forward_ad.unpack_dual(value).tangent is not None:
        raise NotImplementedError('direct FluxBridge actions are primal only')
    return wp.from_torch(value, requires_grad=False)


@lru_cache(None)
def _query_guard(precision):
    real = getattr(wp, precision)
    vec = wp.vec3 if precision == 'float32' else wp.vec3d

    @wp.kernel(module='unique', enable_backward=False)
    def guard(current: wp.array2d(dtype=real), saved: wp.array(dtype=vec), status: wp.array(dtype=int)):
        qi = wp.tid()
        if current[qi, 0] != saved[qi][0] or current[qi, 1] != saved[qi][1]:
            wp.atomic_max(status, 0, 7)

    @wp.kernel(module='unique', enable_backward=False)
    def gate(out: wp.array(dtype=real), status: wp.array(dtype=int)):
        if status[0] != 0:
            out[wp.tid()] = real(wp.nan)
    return guard, gate


def bindRigidBodyLoads(bodies, storage):
    """Bind explicit triangle RHS outputs once, in element-owner body order.

    Each row contains world Fx, Fy and torque about that body's current
    centre of mass. Pass the two returned planes to applyBoundaryRHS and
    refresh its centres as the bodies move. advanceBodies consumes the views.
    """
    if not isinstance(storage, torch.Tensor) or storage.shape != (2, len(bodies), 3):
        raise ValueError('rigid load storage must be a [2, bodies, 3] Torch tensor')
    if not storage.is_contiguous() or storage.dtype not in (torch.float32, torch.float64):
        raise ValueError('rigid load storage must be contiguous FP32 or FP64')
    if storage.requires_grad or torch.autograd.forward_ad.unpack_dual(storage).tangent is not None:
        raise NotImplementedError('direct FluxBridge actions are primal only')
    for body in bodies:
        center = body.centerOfMass
        if center.shape != (2,) or center.dtype != storage.dtype or center.device != storage.device:
            raise ValueError('each planar body centre and load must share precision and device')
    for index, body in enumerate(bodies):
        body.load = storage[:, index, :]
    return storage.unbind(0)


def applyBoundaryRHS(batch, state, gravity, body_acceleration, boundary_velocity,
                     dynamic_viscosity, element_bodies, centers, contact_normals,
                     free_slip, fluid_acceleration, fluid_density_rate, *,
                     acceleration, density_rate, pressure_element_loads,
                     pressure_body_loads, viscous_element_loads, viscous_body_loads,
                     status, rest_density, packing=1., approach_only=False,
                     normal_pressure=False):
    """Write the physical RHS and both pressure/viscous boundary loads.

    Inputs retain their dtype, device and address. ``batch`` must borrow the
    current shared adjacency for ``state.positions``. Rebuild/update that
    adjacency with the existing particle grid before a changed-position call.
    Stale positions gate every output on device. Torch CUDA inputs execute on
    their current Torch stream; explicit Warp callers own stream ordering.

    For free rigid bodies, bindRigidBodyLoads connects the caller-owned
    physical pressure and viscosity outputs to the existing rigid stage.
    Each torque is about the supplied world centre of mass. The moment of
    the rounded total particle acceleration is a separate diagnostic.

    Mirror viscosity, hydrostatic/normal pressure and constant element velocity
    are supported. Density diffusion remains part of the supplied fluid RHS.
    Tensile shifting, Morris/no-slip moment viscosity, rotating-body velocity
    fields and the old automatic Scene/provider route are not implemented here.
    """
    actions=bindBoundaryActions(batch)
    source = state.positions
    positions = _view(source)
    from warpSPHBoundaries.fluxbridge.device_buffers import require_array
    require_array(positions, (actions.n, 2), actions.k.real, actions.geometry.device, 'current solver positions')
    outputs = tuple(map(_view, (acceleration, density_rate, pressure_element_loads,
        pressure_body_loads, viscous_element_loads, viscous_body_loads)))
    from warpSPHBoundaries.fluxbridge.device_buffers import reject_output_overlap
    for out in outputs:
        reject_output_overlap(out, (), (positions,))
    code = _view(status)
    inputs = tuple(map(_view, (state.pressures, state.surfaceIndicators, state.kinds,
        state.densities, state.masses, gravity, body_acceleration, state.velocities,
        boundary_velocity, dynamic_viscosity, element_bodies, centers,
        contact_normals, free_slip, fluid_acceleration, fluid_density_rate)))
    stream = nullcontext()
    if isinstance(source, torch.Tensor) and source.is_cuda:
        torch_stream = torch.cuda.current_stream(source.device)
        current = wp.get_stream(actions.geometry.device)
        if int(current.cuda_stream or 0) != int(torch_stream.cuda_stream):
            if current.is_capturing:
                raise ValueError('capture the direct solver action on the current nondefault Torch stream')
            stream = wp.ScopedStream(wp.stream_from_torch(torch_stream))
    with stream:
        actions.delta_sph_rhs(*inputs, acceleration=outputs[0], density_rate=outputs[1],
            pressure_reactions=outputs[2], pressure_loads=outputs[3],
            viscous_reactions=outputs[4], viscous_loads=outputs[5], status=code,
            rest_density=rest_density, packing=packing, approach_only=approach_only,
            normal_pressure=normal_pressure)
        guard, gate = _query_guard(batch.evaluator.precision)
        if actions.n:
            wp.launch(guard, actions.n, inputs=[positions, actions.neighbors.positions, code], device=actions.geometry.device)
        for out in outputs:
            if out.size:
                wp.launch(gate, out.size, inputs=[out.reshape((out.size,)), code], device=actions.geometry.device)
    return acceleration, density_rate, pressure_element_loads, pressure_body_loads, viscous_element_loads, viscous_body_loads


def bindBoundaryActions(batch):
    """Bind solver assembly to current canonical triangle adjacency, no buffers.

    The caller owns geometry/search updates and final outputs. This does not
    select another geometry/backend or enable a legacy provider.
    """
    from warpSPHBoundaries.fluxbridge.evaluate import Batch
    if not isinstance(batch,Batch):raise TypeError('a canonical prepared Warp batch is required')
    from ._fluxbridge_triangle import BoundaryActions
    return BoundaryActions(batch)
