"""Fresh reconstruction and flux evaluation for a meshless temporal stage."""
import torch
from warpSPHCore.profiling import record_function
from warpSPHCore.type_config import scalar_t, get_torch_precision
from warpSPHCore._backend import BACKEND
if BACKEND == 'native':
    scalar_t = float
from ...utils.syncFree import deviceConstant


def deviceTimestep(dt, device):
    if isinstance(dt, torch.Tensor):
        if dt.numel() != 1:
            raise ValueError('meshless timestep must be scalar')
        return dt.to(device=device, dtype=get_torch_precision()).reshape(1)
    return deviceConstant([dt], dtype=get_torch_precision(), device=device)


def computeRates(geometry, rho: torch.Tensor, vel: torch.Tensor, pres: torch.Tensor, gamma: float, dt: float = 0.0,
          mode: str = "MFM", order: int = 2, beta_min: float = 1.0, beta_max: float = 2.0,
          cond_crit: float = 100.0, psi1: float = 0.5, psi2: float = 0.25, timeCentredFrame: bool = True,
          retry: bool = True, massFluxLimit: float = 0.1, faceGuard: int = 0, materials=None,
          *, wallContinuation=None, bodyVelocity=None):
    """``dQ/dt`` of shape ``(N, 2 + dim)`` for ``Q = (m, m v, m e_tot)``, as ``scheme.mfmRates``."""
    from ...native import backend as frontend_backend
    native = frontend_backend() == 'native'
    from warpSPHCore.radiusSearch.chunked import ChunkedAdjacency
    if (not native or geometry.execution_backend != 'native' or geometry._closure_mode != 'none'
            or isinstance(geometry.adjacency, ChunkedAdjacency)):
        geometry._checkForwardOnly(rho, vel, pres, dt if isinstance(dt, torch.Tensor) else None,
                                   gamma if isinstance(gamma, torch.Tensor) else None)
    mode = mode.upper()
    if mode not in ("MFM", "MFV"):
        raise ValueError("mode must be 'MFM' or 'MFV'")
    launcher = geometry._fast
    if native:
        from warpSPHCore.mfm.native.nt_mfm import PreparedLauncher, _LIMITER_SPEC as native_limiter, _MATERIAL_FLUX_SPEC as native_flux
        from warpSPHCore.autograd import SPHContext
        if not isinstance(launcher, PreparedLauncher):
            launcher = PreparedLauncher(SPHContext(geometry.particles,geometry.props,geometry.domain,geometry.adjacency))
    N, dim = vel.shape
    gammas = gamma.to(rho).contiguous() if isinstance(gamma, torch.Tensor) else torch.full_like(rho, gamma)
    if gammas.shape != rho.shape:
        raise ValueError('meshless gamma field must match the particle density shape')
    if materials is None:
        materials = torch.zeros(N, dtype=torch.int32, device=vel.device)
    rho, vel, pres = rho.contiguous(), vel.contiguous(), pres.contiguous()
    with record_function('[warpSPH] - [meshless rates - 01] reconstruction'):
        if order >= 2:
            gRho, gVel, gP = geometry.gradients(rho, vel, pres)
            if wallContinuation is not None:
                from .walls import completeMeshlessGradients
                completeMeshlessGradients(geometry, wallContinuation, rho, vel, pres, bodyVelocity,
                                          gRho, gVel, gP)
            if native:
                from warpSPHCore.mfm.limiters import conditionBeta
                beta = conditionBeta(geometry.cond, beta_min, beta_max, cond_crit)
                aRho,aVel,aP=launcher.launch(native_limiter,rho=rho,vel=vel,pres=pres,gRho=gRho,gVel=gVel,gP=gP,beta=beta,rowStart=0)
            else:
                from ..reconstruction.meshless import _LIMITER_SPEC
                aRho, aVel, aP = geometry._fast.launch(_LIMITER_SPEC, rho=rho, vel=vel, pres=pres, gRho=gRho, gVel=gVel,
                                                   gP=gP, cond=geometry.cond, betaMin=scalar_t(beta_min),
                                                   betaMax=scalar_t(beta_max), condCrit=scalar_t(cond_crit), rowStart=0)
        else:
            gRho = torch.zeros(N, dim, dtype=rho.dtype, device=rho.device)
            gVel = torch.zeros(N, dim, dim, dtype=rho.dtype, device=rho.device)
            gP = torch.zeros_like(gRho)
            aRho, aP = torch.ones_like(rho), torch.ones_like(rho)
            aVel = torch.ones_like(vel)
    with record_function('[warpSPH] - [meshless rates - 02] Riemann flux'):
        if not native:
            from .flux import fluxSpec
        declaration=native_flux if native else fluxSpec(geometry._fast.useAdjacency)
        dm, dp, de = launcher.launch(
            declaration, rho=rho, vel=vel, pres=pres, gRho=gRho, gVel=gVel, gP=gP, aRho=aRho, aVel=aVel, aP=aP,
            vol=geometry.volume, Einv=geometry.Einv, lam=geometry.lam, condBad=geometry.condBad, gamma=gammas, materials=materials, dt=deviceTimestep(dt, rho.device),
            mode=int(0 if mode.upper() == "MFM" else 1), order=int(order), psi1=scalar_t(psi1), psi2=scalar_t(psi2),
            power=scalar_t(geometry.closure_power), timeCentred=int(timeCentredFrame), centred=int(geometry.centred),
            areaCap=int(geometry.areaCap), retry=int(retry), massLimit=scalar_t(massFluxLimit),
            faceGuard=int(faceGuard), closureCap=scalar_t(geometry.closure_cap), rowStart=0)
    return torch.cat([dm[:, None], dp, de[:, None]], dim=-1)

