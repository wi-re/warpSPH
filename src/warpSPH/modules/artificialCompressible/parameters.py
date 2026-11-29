"""Per-step parameters and the convergence metric of the ACSPH dual-time loop
(De Courcy et al. 2024, Eqs. 24 and 46-48)."""

from warpSPH.wallConfiguration import hasFluxBridgeWall

import torch
from warpSPHCore import sphKernel_xi


def acParameters(currentState, config, schemeConfig, dt: float):
    """`(dtau, beta, k1, k2, nu)` for this step, Eq. (24).

        beta = CFL_tau h / dtau,   k1 = beta^2,   k2 = k2Factor h beta

    `beta` is the pseudo-time wave speed. Finite volumes prescribe it and let
    `dtau` vary locally; the paper inverts that -- `dtau = dt / dtOverDtau` is
    spatially constant (so particle displacements stay smooth) and `beta` is
    derived, per particle, from each particle's own `h`.

    The legacy conversion here is `h = supports / xi`, the core's packing
    length. For Wendland C2 the paper/reference instead use half the compact
    support radius. The Lobovsky comparison audits that mismatch and maps
    beta/k2 in an explicit probe variant; defaults are not changed here.
    See `docs/acsph/LOBOVSKY_COMPARISON_2026-10-27.md`.

    `nu` comes from `acParams.nu` unless `referenceSoundSpeedForViscosity` is
    set, in which case it is the paper's `nu = alpha_nu h c0 / K` -- see the
    config's docstring on why ACSPH still needs a reference `c0` for this and
    for nothing else.
    """
    acParams = schemeConfig.acParams
    # Warp's float64 scalar wrapper does not participate in Torch arithmetic.
    # This is a host-side kernel constant, not a device tensor.
    xi = float(sphKernel_xi(config.kernel.value, config.dim))
    h = currentState.supports / xi

    dtau = dt / acParams.dtOverDtau
    beta = acParams.cflTau * h / dtau
    k1 = beta * beta
    k2 = acParams.k2Factor * h * beta

    K = 2 * (config.dim + 2)
    if acParams.referenceSoundSpeedForViscosity is not None:
        nu = acParams.alphaNu * h * acParams.referenceSoundSpeedForViscosity / K
    else:
        nu = torch.full_like(h, float(acParams.nu))
    return dtau, beta, k1, k2, nu


def convergenceMetric(tildeV: torch.Tensor, velocities: torch.Tensor,
                      fluid: torch.Tensor, schemeConfig) -> float:
    """`eps_v = log10( |tilde v|_2 / (N U_eps) )`, Eqs. (47)-(48), with

        U_eps = max( min(|v|_max, U_char), eps_s )

    Note the `1/N`, **not** `1/sqrt(N)`: this is not an RMS. A fixed `eps_v`
    target permits an RMS residual of `10**eps_v * U_eps * sqrt(N)`, so it
    becomes looser per particle as N increases. For a fixed RMS residual the
    metric drops by `0.5 log10 N` -- about 0.6 of a decade across the paper's
    own `L/dx = 200 -> 800` sweep. Reproduced verbatim because it is what their
    numbers mean; recorded here because it is a real property of the metric,
    not of the scheme (`ACSPH_PLAN.md` Sec. 1.6).
    """
    n = int(fluid.sum())
    if n == 0:
        return float('-inf')
    acParams = schemeConfig.acParams
    vMax = float(velocities[fluid].norm(dim=-1).max()) if n else 0.0
    uChar = vMax if acParams.uChar is None else min(vMax, float(acParams.uChar))
    uEps = max(uChar, float(acParams.epsilonS))
    norm = float(tildeV[fluid].pow(2).sum().sqrt())
    if norm <= 0.0:
        return float('-inf')
    return float(torch.log10(torch.tensor(norm / (n * uEps))))


def convergenceMetricDevice(tildeV: torch.Tensor, velocities: torch.Tensor,
                            fluidIndex: torch.Tensor, n: int, schemeConfig) -> torch.Tensor:
    """`convergenceMetric` as a 0-d device tensor -- no host sync, so the
    dual-time loop reads it only at its check schedule's checkpoints.

    `fluidIndex` / `n` are the fluid rows and their count, computed once per
    step. Bitwise the same number: the host version does its arithmetic in
    Python doubles on float32-exact values and rounds the ratio to float32
    before the `log10`; this does exactly that on the device."""
    if n == 0:
        return torch.full((), float('-inf'), device=tildeV.device, dtype=tildeV.dtype)
    acParams = schemeConfig.acParams
    if hasFluxBridgeWall(schemeConfig):
        vMax=velocities.index_select(0,fluidIndex).norm(dim=-1).max()
        uChar=vMax if acParams.uChar is None else torch.clamp(vMax,max=float(acParams.uChar))
        uEps=torch.clamp(uChar,min=float(acParams.epsilonS))
        norm=tildeV.index_select(0,fluidIndex).square().sum().sqrt()
        return torch.log10(norm/(n*uEps))
    vMax = velocities.index_select(0, fluidIndex).norm(dim=-1).max().double()
    uChar = vMax if acParams.uChar is None else torch.clamp(vMax, max=float(acParams.uChar))
    uEps = torch.clamp(uChar, min=float(acParams.epsilonS))
    norm = tildeV.index_select(0, fluidIndex).pow(2).sum().sqrt().double()
    ratio = (norm / (n * uEps)).to(tildeV.dtype)
    # the host takes log10 on the CPU; the correctly rounded value (log10 in
    # float64 of the float32 ratio, rounded once) is what that returns --
    # CUDA's single-precision log10f can be one ulp off
    eps = torch.log10(ratio.double()).to(tildeV.dtype)
    return torch.where(norm <= 0.0, torch.full_like(eps, float('-inf')), eps)
