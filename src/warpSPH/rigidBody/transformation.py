"""Builds a rigid body's world-space transform -- rotation about the origin
then translation to `centerOfMass` -- as a 3x3 homogeneous matrix, so
`update.updateBodyParticlesWCSPH` can move the body's rest-pose particle/ghost
positions with one matrix multiply. Hardcoded to 2D (a single z-axis rotation
angle), matching the rest of the mDBC rigid-body path.
"""

import torch

from ..configurations.rigidBody import RigidBody

__all__ = ['getTransformationMatrix']


def getTransformationMatrix(rigidBody : RigidBody):
    device = rigidBody.centerOfMass.device
    dtype = rigidBody.centerOfMass.dtype
    I = torch.eye(3, device = device, dtype = dtype)
    # Construct from live scalars: torch.tensor(list_of_tensors) silently
    # copies values and severs pose derivatives (and synchronizes CUDA).
    cosine = torch.cos(rigidBody.orientation).to(device=device, dtype=dtype).reshape(())
    sine = torch.sin(rigidBody.orientation).to(device=device, dtype=dtype).reshape(())
    zero = rigidBody.centerOfMass.new_zeros(())
    one = rigidBody.centerOfMass.new_ones(())
    R = torch.stack((torch.stack((cosine, -sine, zero)),
                     torch.stack((sine, cosine, zero)),
                     torch.stack((zero, zero, one))))
    T = torch.stack((torch.stack((one, zero, rigidBody.centerOfMass[0].reshape(()))),
                     torch.stack((zero, one, rigidBody.centerOfMass[1].reshape(()))),
                     torch.stack((zero, zero, one))))
    return T @ R @ I
