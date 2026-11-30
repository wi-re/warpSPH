"""World transform of a planar body pose `(x, y, theta)`: rotation about the
origin, then translation to the centre of mass, as a 3x3 homogeneous matrix.
"""

import torch

__all__ = ['getTransformationMatrix']


def getTransformationMatrix(pose):
    """The `(3, 3)` transform of one `(3,)` row of a state's `bodyPoses`."""
    # Construct from live scalars: torch.tensor(list_of_tensors) silently
    # copies values and severs pose derivatives (and synchronizes CUDA).
    cosine, sine = torch.cos(pose[2]), torch.sin(pose[2])
    zero, one = pose.new_zeros(()), pose.new_ones(())
    return torch.stack((torch.stack((cosine, -sine, pose[0])),
                        torch.stack((sine, cosine, pose[1])),
                        torch.stack((zero, zero, one))))
