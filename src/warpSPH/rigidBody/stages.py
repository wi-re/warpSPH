"""Rigid-body state, stage derivatives and accepted updates."""
import torch
from .integrate import integrateRigidBody
from .update import updateBodyParticlesWCSPH
from ..modules.gravity import computeGravity
from ..modules.gravity.directional import directionalAcceleration
from ..configurations.moduleConfigurations.gravity import GravityType
from ..utils.syncFree import deviceConstant


def initializeCoupledBodies(state, scheme, integrator=None):
    """Snapshot the planar body pose and velocity for the integrator."""
    bodies = getattr(scheme, 'rigidBodies', ())
    if not hasattr(scheme, 'fluxbridgeDomain') or not any(body.representation is not None for body in bodies):
        state.rigidPose = state.rigidVelocity = None
        return
    from warpSPHIntegrators.schemes import get_scheme
    from warpSPHIntegrators.schemes.definitions.explicit import ExplicitDefinition
    from warpSPHIntegrators.schemes.enums import IntegrationSchemeType

    if integrator is not None:
        method = get_scheme(integrator)
        if (not isinstance(method.definition, ExplicitDefinition)
                and method.identifier not in (IntegrationSchemeType.symplecticEuler,
                                              IntegrationSchemeType.semiImplicitEuler)):
            raise NotImplementedError('Coupled RHS requires Runge–Kutta or a supported Euler integrator')
    poses, velocities = [], []
    for body in bodies:
        if body.representation is None:
            raise ValueError('Analytic coupling requires analytic representations for all bodies')
        fields = (body.centerOfMass, body.orientation, body.linearVelocity,
                  body.angularVelocity, body.mass, body.inertia)
        for value, shape in zip(fields, ((2,), (), (2,), (), (), ())):
            if (not isinstance(value, torch.Tensor) or value.shape != shape
                    or value.dtype != state.positions.dtype or value.device != state.positions.device):
                raise ValueError('Rigid state and inertia must match the fluid dtype and device')
            if value.requires_grad or torch.autograd.forward_ad.unpack_dual(value).tangent is not None:
                raise NotImplementedError('Analytic body integration uses primal body state')
        poses.append(torch.cat((body.centerOfMass, body.orientation.reshape(1))))
        velocities.append(torch.cat((body.linearVelocity, body.angularVelocity.reshape(1))))
    state.rigidPose = torch.stack(poses)
    state.rigidVelocity = torch.stack(velocities)


def inverseBodyMass(bodies):
    """Inverse planar mass/inertia with prescribed motion held fixed."""
    mass = torch.stack(tuple(body.mass for body in bodies))
    inertia = torch.stack(tuple(body.inertia for body in bodies))
    dynamic = deviceConstant(tuple(body.dynamic for body in bodies), torch.bool, mass.device)
    return torch.where(dynamic[:, None], torch.stack((mass, mass, inertia), dim=1).reciprocal(), 0.)


def coupledBodyAcceleration(scheme, load, *, gravity=True):
    inverse = inverseBodyMass(scheme.rigidBodies)
    acceleration = inverse*load
    if gravity and scheme.gravityConfig.active:
        g = directionalAcceleration(acceleration[:, :2], scheme.gravityConfig)
        acceleration[:, :2] += torch.where(inverse[:, :1] != 0, g, 0.)
    return acceleration


def recordCoupledBodyStage(update, state, loads, scheme):
    """Attach body derivatives and a snapshot of the applied stage loads."""
    update.rigidPoseRate = state.rigidVelocity
    update.rigidAcceleration = coupledBodyAcceleration(scheme, loads.sum(0))
    update.rigidLoads = loads.clone()


def updateCoupledBodyPosition(system, update, spec):
    if system.state.rigidPose is not None:
        from warpSPHIntegrators.state.fields import update_position
        update_position(system, update, spec, 'rigid_pose', 'rigid_pose_rate',
                        'rigid_velocity', 'rigid_acceleration')


def updateCoupledBodyVelocity(system, update, spec):
    if system.state.rigidVelocity is not None:
        from warpSPHIntegrators.state.fields import update_component
        update_component(system, update, spec, 'rigid_velocity', 'rigid_acceleration')


def acceptCoupledBodies(state, bodies, updates, weights):
    """Publish the accepted pose, velocity and time-weighted physical loads."""
    loads = torch.zeros_like(updates[0].rigidLoads)
    for weight, stage in zip(weights, updates):
        if weight:
            loads.add_(stage.rigidLoads, alpha=float(weight))
    for index, body in enumerate(bodies):
        pose, velocity = state.rigidPose[index], state.rigidVelocity[index]
        body.centerOfMass, body.orientation = pose[:2], pose[2]
        body.linearVelocity, body.angularVelocity = velocity[:2], velocity[2]
        body.load = loads[:, index, :]


def advanceBodies(self, dt, config, schemeConfig):
    for rigidBody in schemeConfig.rigidBodies:
        dudt, dwdt = 0, 0
        if getattr(rigidBody, 'dynamic', False):
            # a free analytic body: the fluid's load (booked by the scheme's right-hand side) and gravity drive it (acceleration of the centre of mass and of the rotation)
            if rigidBody.load is None:
                raise RuntimeError('a dynamic rigid body needs the loads of the scheme\'s right-hand side (analytic boundaries only)')
            load = rigidBody.load.sum(0).to(rigidBody.centerOfMass.dtype)
            dudt = load[:2] / rigidBody.mass
            if schemeConfig.gravityConfig.active is not False:
                if schemeConfig.gravityConfig.type == GravityType.Directional:
                    g = directionalAcceleration(self.state.velocities, schemeConfig.gravityConfig)
                else:
                    g = computeGravity(self.state, config, schemeConfig, self.adjacency)
                    g = g.reshape(-1, g.shape[-1])[0] if g.dim() > 1 else g
                dudt = dudt + g.to(rigidBody.centerOfMass.dtype)
            dwdt = load[2] / rigidBody.inertia
        rigidBody = integrateRigidBody(rigidBody, dudt, dwdt, dt)
        if getattr(rigidBody, 'representation', None) is None:                 # an analytic body has no particles to move (and the update reads host values, which a graph capture forbids)
            self.state = updateBodyParticlesWCSPH(self.state, rigidBody)



def advanceUnforcedBodies(system, dt, schemeConfig):
    """Legacy projection coupling: advance poses with zero external force.

    This deliberately does not consume recorded fluid loads. Replacing it
    with `advanceBodies` would enable a different rigid/fluid coupling model.
    """
    for body in schemeConfig.rigidBodies:
        body = integrateRigidBody(body, 0, 0, dt)
        system.state = updateBodyParticlesWCSPH(system.state, body)
