"""Paper I placement and smoothing-width diagnostics."""
from warpSPH.sample.pm04 import (FIGURE_PARTICLES, SWITCH_PARTICLES, _RHO_L, _brioWuPM04,
                                 _positions, _smoothedDensity, _switchOnPM04)


def _midpointPositions(dx, width, rhoRight):
    # Explicit midpoint for dx/d(label) = m/rho(x). NDSPMHD uses this
    # update in setup_shock1DND_mhd2.f90, revision 2795d578, lines 152–169.
    # Retain the Paper I width and stop at the same right domain face.
    mass = _RHO_L * dx
    x = [-0.5 + dx / 2, -0.5 + 1.5 * dx]
    while True:
        midpoint = x[-1] + 0.5 * mass / _smoothedDensity(x[-1], width, rhoRight)
        next_x = x[-1] + mass / _smoothedDensity(midpoint, width, rhoRight)
        if next_x > 0.5:
            return x
        x.append(next_x)


def brioWuPM04Midpoint(n=FIGURE_PARTICLES, *, device='cpu'):
    """Return ``(system, config)`` with uniform plateau gaps on both sides.

    This diagnostic changes only particle placement. At n=804 its maximum
    relative centered-mass residual from Eq. (67) is about 2.89 percent.
    Results with this initializer do not qualify as the Paper I baseline.
    """
    return _brioWuPM04(n, device, _midpointPositions)


def switchOnPM04Midpoint(n=SWITCH_PARTICLES, *, device='cpu'):
    """Return the switch-on shock with the same diagnostic midpoint placement."""
    return _switchOnPM04(n, device, _midpointPositions)


def brioWuPM04Wide(n=FIGURE_PARTICLES, *, device='cpu'):
    """Use a full low-density separation for d while retaining Eq. (67)."""
    return _brioWuPM04(n, device, _positions, widthScale=2.)


def switchOnPM04Wide(n=SWITCH_PARTICLES, *, device='cpu'):
    """Use the later author-code transition width with centered placement."""
    return _switchOnPM04(n, device, _positions, widthScale=2.)
