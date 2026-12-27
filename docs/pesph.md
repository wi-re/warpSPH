# Pressure-based SPH

Select `scheme='PESPH'` and `variant='PressureEnergy'` (E) or
`variant='PressureEntropy'` (A) in the solver configuration. Both variants share
pressure sums, grad-h and conservative force operators, and reuse the existing
support, EOS, dissipation, reconstruction, integrator and I/O components.

```python
from warpSPH.runner import RunConfiguration

energy = RunConfiguration('sod', solver={
    'scheme': 'PESPH', 'variant': 'PressureEnergy',
})
adiabatic = RunConfiguration('linearWave', solver={
    'scheme': 'PESPH', 'variant': 'PressureEntropy', 'dissipation': False,
})
# Call .prepare() to inspect a configuration, or .run() to simulate it.
```

E advances particle total energy and derives internal energy at every stage.
A advances entropy and keeps it fixed in adiabatic flow. Accepted states refresh
their thermodynamic closure; checkpoints retain the authoritative variables and
switch history. Mass density for output and thermodynamic density are distinct.

## Supported contract

Use one positive ideal gas with a shared gamma, eager execution, and periodic or
the existing open benchmark domains. Number-density adaptive supports enforce
`n h^d = constant`, with grad-h enabled and convergence checked. Fixed supports
require `adaptiveSupportScheme='NoScheme'` and grad-h disabled. Underconverged
support solves fail explicitly. Mixed materials, background pressure, sampled
solid walls and CUDA graph execution are rejected. Pressure-energy PESPH has an
experimental reflected element-wall option.

Adiabatic A passes the tested discrete force/potential, Hamiltonian and stock
Verlet/PEFRL order checks. Automatic JVP classification currently encounters the
Torch/Warp storage boundary. Composition-aware lifecycle and conservative/
dissipative RHS declarations remain future timestepper work. Fixed-step evidence
does not qualify state-dependent adaptive stepping as symplectic.

## Reflected analytic walls

The pressure-energy variant accepts `wallRepresentation='reflected'` on
registered B7 wall cases. Setup requires a nonperiodic domain, gas rows, an
unchunked Warp list, and free-slip element bodies that are stationary or
translate at constant velocity. The admitted charts are two single-face 1D
intervals and the planar rectangle, convex obstacle and disc charts shared with CRKSPH.

For a query at $x_i$ with support radius $h_i$, write $W_{ij}=W(x_i-x_j,h_i)$.
Each admitted image $b$ maps donor $j$ to $x^b_j$ with volume Jacobian $J^b_j$.
A container face or corner has $J^b_j=1$. A convex obstacle uses the
[normalized edge share](crk-analytic-wall-model.md#polygon-obstacles).
A disc uses the Jacobian of the
existing radial reflection. The reflected gather uses

$$
K_{ij}=W_{ij}+\sum_b J^b_j W(x_i-x^b_j,h_i),\qquad
n_i=\sum_j K_{ij},\quad y_i=\sum_j w_j K_{ij},\quad
\rho_i^{\mathrm{mass}}=\sum_j m_j K_{ij}.
$$

The image positions and Jacobians are fixed while differentiating with respect
to $h_i$. Thus $\partial_{h_i}n_i$ and $\partial_{h_i}y_i$ use the same sums
with $\partial_{h_i}W$. During the number-density solve the gas and element
searches cover every trial radius. The final gather uses the updated lists and
repeats the closure at the accepted gas and body poses. The fixed-support
option uses the same reflected sums.

The existing pressure-volume closure uses
$w_i=(\gamma-1)m_i(E_i/m_i-|v_i|^2/2)$, $P_i=y_i$, and
$V_i=w_i/y_i$. The density in the wall Riemann problem is $m_i/V_i$.
The number constraint is $n_i h_i^d=\left(N_{\rm target}/V_d\right)$,
where $V_d$ is the volume of the $d$-dimensional unit ball. With
$\lambda_i=h_i/(d n_i)$, its Newton factor is
$\Omega_i=1+\lambda_i\,\partial_{h_i}n_i$. The gas-pair pressure law
uses the existing coefficient
$b_i=\lambda_i\,\partial_{h_i}y_i/\Omega_i$ for adaptive support.

The pressure pair force and conjugate thermal work use real gas pairs. In 1D,
the shared traction projection distributes the Riemann face pressure using the
unit-pressure response of the same PESPH pair force at the live weights and
$b_i$. In 2D, a wall element contributes
$F_{ib}=-2V_iP^*_{ib}G_{ib}$, with $G_{ib}$ the integrated kernel gradient
pointing into the solid and $P^*_{ib}$ the normal Riemann pressure. The factor
of two comes from the reflected half-kernel measure. For body velocity $U_b$ and force $F_{ib}$ on gas particle $i$, the rate added
to its total energy is $U_b\cdot F_{ib}$. Equivalently, wall acceleration is
$F_{ib}/m_i$ and specific thermal work is $(U_b-v_i)\cdot F_{ib}/m_i$.
Summing gas-pair work cancels the change in gas-pair kinetic energy. The gas
receives the wall power $-\sum_b U_b\cdot R_b$, with $R_b=-\sum_i F_{ib}$.
An immobile wall can exchange momentum with the gas while supplying zero
mechanical power.

The reflected sum kernel compiled in FP32 and FP64 for both dimensions.
Existing particle-operator tests cover the interior pressure and work law.
Coupled accuracy, long-time containment and CUDA throughput remain open. In
particular, a stage momentum or power balance does not establish local
pressure accuracy or prevent gas centres from crossing the wall. See the
[shared reflected-wall model](crk-analytic-wall-model.md#reflected-walls-in-two-dimensions).

## Numerical limits and experimental controls

- Dissipative A is guarded by default. Explicit `entropyHeating='SwiftLocal'`
  enables the approximate local conversion used in historical comparisons; it
  has measured conservation defects.
- Experimental `entropyHeating='NonlocalPower'` balances continuous global
  viscous power using the discrete thermal-energy sensitivity. It requires
  conductivity off, does not reproduce every local heat rate, and does not
  guarantee exact finite-step conservation or general heat-transport entropy
  production.
- Experimental A `entropyInitialization='ThermalEnergy'` inverts a prescribed
  thermal state for `1 < gamma < 2`. The default `PressureVolume` initialization
  can underinject thermal energy in a sharply localized blast.
- Cold E midpoint predictions can lose positivity despite satisfying the signal
  CFL. The tested source-off Sedov control required CFL 0.0375; 0.15 and 0.075
  failed. No automatic positivity controller or energy floor is provided.
- Native cold Noh/shearing-Noh failures, vortex/shear damping, coarse Sedov
  errors and cost relative to CRKSPH remain limitations. Opt-in
  The inherited `MonotoneLimited` compressible default improves tested Noh
  positivity by bounding the normal jump, but can increase shear/vortex damping.
  Explicit saved `Limited` policies retain their original behavior. This is a
  robustness choice, not a claim of uniformly lower analytical error.
- The shared conductivity strength multiplier is now applied correctly.
  Opt-in thermal-only Hopkins2015 conductivity has a separate signal and
  pressure limiter; it is not a momentum-viscosity selector.

Driven fluid bands have adapter coverage but are not fully physically qualified.
Conservation, endpoint completion and visual appearance alone do not establish
accuracy. The full numerical history and references are in
[PESPH_PLAN.md](../PESPH_PLAN.md).
