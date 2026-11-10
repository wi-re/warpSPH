"""Opt-in unconstrained IISPH residual solve with first-order implicit AD.

This is a separate supported residual solve, not a derivative of the production
clamped Jacobi algorithm. Fluid-only, fixed CSR topology and fixed Dirichlet
pressure coordinates are supported. Geometry, rest density, timestep, predicted
velocity, density defect and supplied wall closures remain continuous inputs.
No automatic nullspace/gauge inference or timestep differentiation is performed.
"""
from dataclasses import dataclass, replace
from types import SimpleNamespace
import torch
from warpSPHCore.linalg import AdjointOptions, gmres, implicitSolve
from warpSPHCore.native._topology import tensor_token
from .wp_gradientSum import computeIISPHGradientSum
from .wp_densityRate import computeIISPHDensityRate
from .wp_pressureAcceleration import computeIISPHPressureOperator, computeIISPHPressureAcceleration


@dataclass
class ImplicitIISPHResult:
    normalizedPressure: torch.Tensor
    acceleration: torch.Tensor
    report: object


def solveIISPHImplicit(state, config, adjacency, velocity, dt, restDensity, *,
                       freeIndices, prescribedPressure, wallGradient=None,
                       boundaryAcceleration=None, initial=None, options=None, linearSolver="gmres"):
    """Solve free rows of C F(q) = source / dt² with explicit fixed pressure data.

    ``prescribedPressure`` is a full normalized-pressure vector, zero on free
    coordinates. Fixed rows are Dirichlet data, not an assumed constant-pressure
    gauge. A closed periodic pressure problem needs a separately validated
    nullspace formulation; silently pinning its purported constant mode is not
    supported. Caller-provided wall closures are differentiated as inputs, not
    recomputed or certified here. Negative pressures are allowed by this linear
    residual. Production positivity/clamping/retries retain their existing API.

    ``linearSolver='gmres'`` preserves the eager iterative default. ``'dense'``
    explicitly assembles and factors the free pressure matrix, intended for tiny
    systems/diagnostics (quadratic storage). Its LU factors are reused for the
    tangent solve and an actual transposed adjoint solve. Every solve is still
    checked against the original continuous residual/actions. The physical
    residual recomputes all continuous geometry/source dependencies for AD;
    only primal fixed-parameter matrix actions share prepared fields.
    """
    from ...native import backend
    if backend() != 'native':
        raise NotImplementedError('IISPH implicit residual currently requires native operators')
    if bool((state.kinds != 0).any()) or not hasattr(adjacency, 'paddedJ'):
        raise NotImplementedError('IISPH implicit residual requires fluid-only fixed CSR topology')
    if linearSolver not in ('gmres', 'dense'):
        raise ValueError("linearSolver must be 'gmres' or 'dense'")
    n=len(state.positions)
    if freeIndices.ndim != 1 or freeIndices.dtype not in (torch.int32, torch.int64) or freeIndices.device != state.positions.device:
        raise ValueError('Free coordinates must be a flat integer tensor on the state device')
    free=freeIndices.detach().to(dtype=torch.int64).clone()
    if free.ndim!=1 or free.numel()==0 or free.numel()>=n or free.unique().numel()!=free.numel() or bool(((free<0)|(free>=n)).any()):
        raise ValueError('Supply unique nonempty free coordinates and at least one fixed Dirichlet pressure')
    if prescribedPressure.shape!=(n,) or bool((prescribedPressure.detach()[free]!=0).any()):
        raise ValueError('Prescribed normalized pressure must be a full vector, zero on free coordinates')
    options=options or AdjointOptions()
    wallGradient=torch.zeros_like(velocity) if wallGradient is None else wallGradient
    boundaryAcceleration=torch.zeros_like(velocity) if boundaryAcceleration is None else boundaryAcceleration
    dt=torch.as_tensor(dt,dtype=velocity.dtype,device=velocity.device)
    restDensity=torch.as_tensor(restDensity,dtype=velocity.dtype,device=velocity.device)
    if dt.numel()!=1 or not bool(dt.detach()>0) or restDensity.numel()!=1 or not bool(restDensity.detach()>0):
        raise ValueError('Positive scalar timestep and rest density are required')
    dt=dt.reshape(());restDensity=restDensity.reshape(())
    parameters=(state.positions,state.supports,config.domain.min,config.domain.max,state.masses,
                state.densities,velocity,dt,restDensity,wallGradient,boundaryAcceleration,prescribedPressure)
    def fields(parameters):
        x,h,lo,hi,mass,rho,vel,step,rho0,wall,wallAcceleration,prescribed=parameters
        particles=replace(state,positions=x,supports=h,masses=mass,densities=rho)
        local=SimpleNamespace(kernel=config.kernel,domain=replace(config.domain,min=lo,max=hi))
        volumes=mass/rho0;ratio=rho/rho0
        gradient=computeIISPHGradientSum(particles,local,adjacency,volumes,wall)
        return particles,local,volumes,ratio,gradient
    def pressure(y,prescribed):return torch.index_copy(prescribed,0,free,y)
    def prepare(parameters):
        particles,local,volumes,ratio,gradient=fields(parameters)
        _,_,_,_,_,_,vel,step,_,wall,wallAcceleration,prescribed=parameters
        source=(1-ratio)/step.square()-computeIISPHDensityRate(particles,local,adjacency,vel,volumes,wall)/step-computeIISPHDensityRate(particles,local,adjacency,wallAcceleration,volumes,wall)
        return particles,local,volumes,ratio,gradient,source,wall,prescribed
    def action(q,prepared):
        particles,local,volumes,ratio,gradient,_,wall,_=prepared
        return computeIISPHPressureOperator(particles,local,adjacency,q,volumes,ratio,gradient,wall).index_select(0,free)
    def evaluate(y,prepared):
        return action(pressure(y,prepared[-1]),prepared)-prepared[5].index_select(0,free)
    def residual(y,*parameters):
        # Never reuse detached primal fields here: coefficient, RHS, geometry,
        # history and prescribed-pressure pullbacks all pass through prepare.
        return evaluate(y,prepare(parameters))
    factors=[]
    def primal(start,*parameters):
        # A Krylov solve changes only y. Rebuilding gradient/source/volumes for
        # every matrix action adds kernels without changing their values.
        prepared=prepare(parameters)
        zero=torch.zeros_like(start);base=evaluate(zero,prepared)
        if linearSolver == 'gmres':
            return gmres(lambda v:evaluate(v,prepared)-base,-base,x0=start,
                         atol=max(options.rootAtol,options.rootRtol*options.residualScale),rtol=0,maxiter=options.maxiter,restart=options.restart,
                         checkEvery=1,stagnationTol=0,accumulationDtype=torch.float64,history=False)
        # Assemble the linear pressure action directly, avoiding subtraction of
        # the source from every basis column. Fixed pressure data stays in RHS.
        basis=torch.eye(free.numel(),device=start.device,dtype=start.dtype)
        fixedZero=torch.zeros_like(prepared[-1])
        matrix=torch.stack([action(pressure(e,fixedZero),prepared) for e in basis.unbind()],dim=1)
        lu,pivots,info=torch.linalg.lu_factor_ex(matrix,check_errors=False)
        if bool(info != 0):
            raise RuntimeError('Dense IISPH free pressure matrix is singular')
        factors.extend((lu,pivots))
        return torch.linalg.lu_solve(lu,pivots,(-base)[:,None])[:,0]
    def factorSolve(_operator,rhs,*,transpose=False):
        # _linear independently verifies the supplied operator, including its
        # transpose. The primal factorization alone is not a certificate.
        return torch.linalg.lu_solve(factors[0],factors[1],rhs[:,None],adjoint=transpose)[:,0]
    def topology():
        return (tuple(tensor_token(getattr(adjacency,key)) for key in ('paddedJ','numNeighbors','edgeOffsets')),
                tensor_token(state.kinds),tensor_token(config.domain.periodic),config.kernel)
    controls=(free,state.kinds,config.domain.periodic)
    start=torch.zeros_like(prescribedPressure.index_select(0,free)) if initial is None else initial
    y,report=implicitSolve(residual,start,parameters,primal,options=options,controls=controls,controlToken=topology,
                           adjointSolve=(lambda operator,rhs:factorSolve(operator,rhs,transpose=True)) if linearSolver=='dense' else None,
                           tangentSolve=factorSolve if linearSolver=='dense' else None)
    q=pressure(y,prescribedPressure)
    particles,local,volumes,ratio,gradient=fields(parameters)
    acceleration=computeIISPHPressureAcceleration(particles,local,adjacency,q,volumes,ratio,gradient,wallGradient)
    return ImplicitIISPHResult(q,acceleration,report)
