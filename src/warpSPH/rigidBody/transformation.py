"""World transform of a planar body pose `(x, y, theta)`: rotation about the
origin, then translation to the centre of mass, as a 3x3 homogeneous matrix.
"""

import torch
from warpSPHCore._backend import BACKEND

__all__ = ['getTransformationMatrix']

if BACKEND == 'warp':
    import warp as wp
    from warpSPHCore.wp_type_config import scalar_t

    _vec2 = wp.types.vector(length=2, dtype=scalar_t)

    @wp.func
    def rigidVelocityAtOffset(velocities: wp.array2d(dtype=scalar_t), body: int,
                              offset: _vec2) -> _vec2:
        omega = velocities[body, 2]
        return _vec2(velocities[body, 0] - omega * offset[1],
                     velocities[body, 1] + omega * offset[0])


def getTransformationMatrix(pose):
    """Homogeneous transform of a 1D translation or a planar pose."""
    if pose.shape == (1,):
        return torch.stack((torch.stack((pose.new_ones(()), pose[0])),
                            torch.stack((pose.new_zeros(()), pose.new_ones(())))))
    # Construct from live scalars: torch.tensor(list_of_tensors) silently
    # copies values and severs pose derivatives (and synchronizes CUDA).
    cosine, sine = torch.cos(pose[2]), torch.sin(pose[2])
    zero, one = pose.new_zeros(()), pose.new_ones(())
    return torch.stack((torch.stack((cosine, -sine, pose[0])),
                        torch.stack((sine, cosine, pose[1])),
                        torch.stack((zero, zero, one))))
