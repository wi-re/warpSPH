"""Velocity error spectra on the original periodic vortex particle labels.

The Fourier basis is uniform in the initial lattice coordinates. It does not
measure physical wavelengths or the Eulerian spectrum on the deformed cloud.
Each (equal-mass) particle label has the same weight. Squared RMS amplitudes
are squared velocity errors, independent of the volume-weighted profile gate.
"""
import torch


class LabelVelocitySpectrum:
    def __init__(self, nx, device):
        self.nx = nx
        mode = torch.arange(nx, device=device)
        squared = torch.minimum(mode, nx - mode).square()
        # The high shells start at radial |k| = nx/4 in box cycles, the
        # wavelength of four original lattice spacings in label coordinates.
        self.high = 16 * (squared[:, None] + squared[None, :]) >= nx * nx

    def metrics(self, error, uids):
        """Return device scalars to include in the existing packed read."""
        nx = self.nx
        if error.shape != (nx * nx, 3) or uids.shape != (nx * nx,):
            raise ValueError('Expected one three-component error per initial square-lattice label')
        # The sampler assigns sequential UIDs with x varying fastest. Scatter
        # using those labels, independent of the current array order or positions.
        labeled = torch.empty_like(error).index_copy_(0, uids.to(torch.int64), error)
        grid = labeled.T.contiguous().reshape(3, nx, nx)
        coefficients = torch.fft.fftn(grid, dim=(-2, -1), norm='forward')
        power = coefficients.abs().square().sum(dim=0)
        smooth = (power * ~self.high).sum()
        high = (power * self.high).sum()
        total = smooth + high
        physical = error.square().sum(dim=1).mean()

        # An odd number of labels has no exact Nyquist bin.
        if nx % 2 == 0:
            half = nx // 2
            axisX, axisY, checkerboard = power[0, half], power[half, 0], power[half, half]
        else:
            axisX = axisY = checkerboard = total.new_zeros(())
        return dict(labelVelocityErrorRMS=total.sqrt(),
                    labelSmoothErrorRMS=smooth.sqrt(), labelHighErrorRMS=high.sqrt(),
                    labelHighErrorFraction=high / total.clamp_min(torch.finfo(total.dtype).tiny),
                    labelNyquistXErrorRMS=axisX.sqrt(), labelNyquistYErrorRMS=axisY.sqrt(),
                    labelCheckerboardErrorRMS=checkerboard.sqrt(),
                    labelParsevalResidual=(total - physical).abs())
