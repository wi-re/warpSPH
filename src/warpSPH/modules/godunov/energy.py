"""Particle total-energy rate for the Godunov hydro and forcing updates."""

import torch


def totalEnergyRate(state, acceleration, heating, boundaryConditions):
    velocity = state.velocities
    if velocity.requires_grad and torch.is_grad_enabled() and any(
        'dvdt' in (bc.updateFunctions or ()) for bc in boundaryConditions
    ):
        # The velocity pullback saves acceleration. A prescribed dvdt callback
        # can overwrite that tensor in place through the update.
        acceleration = acceleration.clone()
    return state.masses * torch.einsum('ij,ij->i', velocity, acceleration) + state.masses * heating
