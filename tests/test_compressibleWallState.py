"""Gas-side states for the 1D wall flux. No element solve is exercised here."""
import math

import pytest
import torch

from warpSPH.cases.compressibleWalls.piston import pistonCase
from warpSPH.cases.compressibleWalls.shockReflection import reflectionStates, shockReflectionCase
from warpSPH.modules.compressibleWall import wallRiemannState
from warpSPH.runner import CaseSpec, prepareContext


def test_reflected_wall_state(runtime):
    """Compare the wall solve with the two-shock Rankine–Hugoniot solution."""
    case = shockReflectionCase
    spec = CaseSpec(scheme='CRKSPH', params=case.params, **case.defaults)
    ctx = prepareContext(case, spec.merged(device=str(runtime.device), supportMode='KernelMeanSymmetric'))
    exact = reflectionStates(ctx)
    rho, p, approach = torch.tensor(
        [exact['rho2'], exact['p2'], exact['u2']], device=runtime.device, dtype=runtime.dtype)
    rho_star, p_star = wallRiemannState(rho, p, approach, ctx.param('gamma'))
    # Both jumps are resolved. Returning the incoming state must fail.
    assert exact['p3'] > exact['p2'] and exact['rho3'] > exact['rho2']
    tol = 16 * torch.finfo(runtime.dtype).eps
    assert p_star.item() == pytest.approx(exact['p3'], rel=tol)
    assert rho_star.item() == pytest.approx(exact['rho3'], rel=tol)


def test_withdrawing_piston_state(runtime):
    """A left piston receding at the registered speed magnitude launches a fan."""
    gas = pistonCase.params
    gamma = gas['gamma']
    speed = -abs(gas['pistonSpeed'])
    rho, p, approach = torch.tensor(
        [gas['rho0'], gas['p0'], speed], device=runtime.device, dtype=runtime.dtype)
    rho_star, p_star = wallRiemannState(rho, p, approach, gamma)
    rho_face, p_face = rho_star.item(), p_star.item()
    assert 0 < rho_face < gas['rho0'] and 0 < p_face < gas['p0']
    # Across a right-going simple wave both p/rho^gamma and u-2c/(gamma-1)
    # are constant. The gas touches the piston and takes its normal velocity.
    tol = 32 * torch.finfo(runtime.dtype).eps
    assert p_face / rho_face**gamma == pytest.approx(gas['p0'] / gas['rho0']**gamma, rel=tol)
    c_face = math.sqrt(gamma * p_face / rho_face)
    c0 = math.sqrt(gamma * gas['p0'] / gas['rho0'])
    assert 2 * (c_face - c0) / (gamma - 1) == pytest.approx(speed, rel=tol)


def test_initial_bow_shock_normal_pressure(runtime):
    """Uniform incoming gas on the cylinder. This checks only the local pressure law."""
    from warpSPH.cases.compressibleWalls.bowShock import bowShockCase

    gas = bowShockCase.params
    gamma = gas['gamma']
    speed = gas['mach'] * math.sqrt(gamma * gas['p0'] / gas['rho0'])
    cosine = torch.tensor([1, 0.5, 0, -0.5, -1], device=runtime.device, dtype=runtime.dtype)
    rho = torch.full_like(cosine, gas['rho0'])
    pressure = torch.full_like(cosine, gas['p0'])
    _, star = wallRiemannState(rho, pressure, speed * cosine, gamma)
    # Maple 110 evaluates the advancing shock and receding isentropic fan.
    # The smallest base is 0.4 before its seventh power, which amplifies
    # roundoff. Check each pressure on its own scale, including the tail.
    expected = [17.2083293184290803, 5.71526104988547917, 1.0, 0.0823543, 0.0016384]
    assert star.tolist() == pytest.approx(expected, rel=32 * torch.finfo(runtime.dtype).eps, abs=0)
